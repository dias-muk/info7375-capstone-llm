"""INFO7375 capstone: LLM serving stack ("Design Claude" core).

Architecture:
  Internet -> public ALB :80 -> Gateway (FastAPI, Fargate) -> internal ALB :8080
           -> Inference (llama.cpp llama-server: Fargate CPU by default, or
              ECS Managed Instances with one NVIDIA T4 GPU when -c inference_gpu=true)
  Gateway  -> ElastiCache Redis (per-user token budget, shared by all gateway tasks)
           -> DynamoDB (API keys, conversation history)
  Alarms   -> SNS topic (optional email subscription)

The model file (GGUF) lives in an S3 bucket that is NOT managed by this stack,
so it survives cdk destroy and you do not re-upload ~1.3 GB every session.
An init container (ModelFetcher) copies the model from S3 into a task-local
volume before llama-server starts.

Every value marked SPEC: is a design decision. Override any of them at deploy
time without editing this file, for example:
  cdk deploy -c inference_slots=1 -c alb_idle_timeout_s=15
"""
import os

from aws_cdk import (
    CfnOutput,
    Duration,
    RemovalPolicy,
    Size,
    Stack,
    aws_cloudwatch as cw,
    aws_cloudwatch_actions as cw_actions,
    aws_dynamodb as dynamodb,
    aws_ec2 as ec2,
    aws_ecr_assets as ecr_assets,
    aws_ecs as ecs,
    aws_elasticache as elasticache,
    aws_elasticloadbalancingv2 as elbv2,
    aws_logs as logs,
    aws_s3 as s3,
    aws_secretsmanager as secretsmanager,
    aws_sns as sns,
    aws_sns_subscriptions as subs,
)
from constructs import Construct

# Explicit mapping: CDK construct name -> services/ directory.
# Do not derive directory names with string manipulation (see Week 4 notes).
SERVICE_DIRS = {
    "Gateway": "gateway",
    "Inference": "inference",
    "ModelFetcher": "model_fetcher",
}
SERVICES_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "services")

METRIC_NAMESPACE = "INFO7375/LLM"

# SPEC defaults. Each one can be overridden with -c name=value.
DEFAULTS = {
    # Inference tier sizing
    "inference_cpu": "4096",          # SPEC: Fargate vCPU units (4096 = 4 vCPU)
    "inference_memory": "8192",       # SPEC: MiB. Model + KV cache must fit.
    "inference_count": "2",           # SPEC: number of inference tasks (2: one can fail; LOR balances them)
    "inference_slots": "4",           # SPEC: llama-server --parallel (decode slots)
    "inference_ctx": "8192",          # SPEC: total --ctx-size, SPLIT across slots
    "inference_threads": "4",         # SPEC: --threads, usually = vCPU count
    # GPU option (final project). Off by default, so a failed GPU deploy is one
    # CPU deploy away from working again.
    "inference_gpu": "false",         # SPEC: "true" = ECS Managed Instances with an NVIDIA GPU
    "gpu_instance_type": "g5.xlarge",  # SPEC: 4 vCPU, 16 GiB, 1 NVIDIA A10G. Quota: 8 vCPU = 2 hosts.
                                      # Not g4dn (T4): the llama.cpp CUDA image ships only PTX for sm_75,
                                      # so the driver JIT-compiled kernels mid-request (504 after 110 s, 2026-12-17).
    "gpu_image": "ghcr.io/ggml-org/llama.cpp:server-cuda-b12973",  # SPEC: same llama.cpp build as the CPU image
    "gpu_task_cpu": "3072",           # SPEC: CPU units; leaves room for the ECS agent on a 4 vCPU host
    "gpu_task_memory": "12288",       # SPEC: MiB; the model and KV cache live in GPU memory
    "gpu_layers": "99",               # SPEC: --n-gpu-layers; 99 = every layer on the GPU
    # Gateway tier sizing and behavior
    "gateway_cpu": "512",             # SPEC
    "gateway_memory": "1024",         # SPEC
    "gateway_count": "1",             # SPEC
    "inference_read_timeout_s": "60", # SPEC: max silence between upstream chunks
    "safety_mode": "strict",          # SPEC: off | input | input_output (class) | strict
    "secret_in_prompt": "false",      # SPEC: "true" only to replay Break Scenario D
    "enable_thinking": "false",       # SPEC: Qwen3.5 thinking mode (Break bonus)
    # Gateway admission and request bounds (final project)
    "admission_queue": "0",           # SPEC: requests allowed to wait for a slot, all tasks together.
                                      # 0 after the 2026-12-13 AWS run: a queued request on the slow
                                      # CPU task waited 22 s, then hit the 60 s idle timeout (504).
    "max_tokens_cap": "512",          # SPEC: ceiling on max_tokens (clamped, not rejected)
    "request_deadline_s": "110",      # SPEC: wall-clock limit per generation, below the ALB idle timeout
    # Per-user token budget and conversations (final project)
    "budget_tokens_per_min": "3000",  # SPEC: per keyed user, input+output tokens per window
    "anon_tokens_per_min": "8000",    # SPEC: ONE shared pool for all callers without an API key (TA Artillery runs here)
    "budget_window_s": "60",          # SPEC: budget window length in seconds
    "keyed_reserved_slots": "2",      # SPEC: decode slots anonymous callers cannot take (bulkhead)
    "idempotency_ttl_s": "3600",      # SPEC: how long a finished Idempotency-Key answer is replayed
    "history_turns": "20",            # SPEC: conversation turns loaded per request
    "conversation_ttl_days": "7",     # SPEC: DynamoDB TTL on conversation turns
    "redis_node_type": "cache.t3.micro",  # SPEC: ElastiCache node for the budget counters (W6 size)
    # Alarms
    "alarm_email": "",                # SPEC: optional; subscribed to the alarm topic only when non-empty
    # Network / lifecycle
    "alb_idle_timeout_s": "120",       # SPEC: applies to BOTH ALBs; 120 leaves room for a
                                      # 200-token answer on the slowest Fargate CPU (W12 Scenario C)
    "health_grace_s": "240",          # SPEC: seconds before ECS trusts health checks
}


class LlmServingStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        def ctx(name: str) -> str:
            value = self.node.try_get_context(name)
            return str(value) if value is not None else DEFAULTS[name]

        def ctx_int(name: str) -> int:
            return int(ctx(name))

        model_bucket_name = self.node.try_get_context("model_bucket")
        model_key = self.node.try_get_context("model_key")
        if not model_bucket_name or model_bucket_name.startswith("REPLACE"):
            raise ValueError(
                "Set model_bucket in cdk.json or pass -c model_bucket=NAME. "
                "See RUNBOOK.md step 2."
            )

        # ------------------------------------------------------------------
        # Network
        # ------------------------------------------------------------------
        vpc = ec2.Vpc(self, "Vpc", max_azs=2, nat_gateways=1)
        cluster = ecs.Cluster(self, "Cluster", vpc=vpc, container_insights=True)

        x86 = ecs.RuntimePlatform(
            cpu_architecture=ecs.CpuArchitecture.X86_64,
            operating_system_family=ecs.OperatingSystemFamily.LINUX,
        )

        def image_for(service: str) -> ecs.ContainerImage:
            return ecs.ContainerImage.from_asset(
                os.path.join(SERVICES_ROOT, SERVICE_DIRS[service]),
                platform=ecr_assets.Platform.LINUX_AMD64,
            )

        def log_group(name: str) -> logs.LogGroup:
            return logs.LogGroup(
                self,
                name + "Logs",
                retention=logs.RetentionDays.ONE_WEEK,
                removal_policy=RemovalPolicy.DESTROY,
            )

        idle_timeout = Duration.seconds(ctx_int("alb_idle_timeout_s"))

        # ------------------------------------------------------------------
        # Inference tier: ModelFetcher (init) + llama-server
        # ------------------------------------------------------------------
        model_bucket = s3.Bucket.from_bucket_name(self, "ModelBucket", model_bucket_name)

        use_gpu = ctx("inference_gpu").lower() == "true"
        if use_gpu:
            inf_task = ecs.TaskDefinition(
                self,
                "InferenceTask",
                compatibility=ecs.Compatibility.MANAGED_INSTANCES,
                network_mode=ecs.NetworkMode.AWS_VPC,
                cpu=ctx("gpu_task_cpu"),
                memory_mib=ctx("gpu_task_memory"),
            )
        else:
            inf_task = ecs.FargateTaskDefinition(
                self,
                "InferenceTask",
                cpu=ctx_int("inference_cpu"),
                memory_limit_mib=ctx_int("inference_memory"),
                runtime_platform=x86,
            )
        # Task-local scratch volume: Fargate ephemeral storage, or a host path the
        # agent picks on the managed instance's data volume (both vanish with the task).
        inf_task.add_volume(name="models")
        model_bucket.grant_read(inf_task.task_role)

        inf_logs = log_group("Inference")

        fetcher = inf_task.add_container(
            "ModelFetcher",
            image=image_for("ModelFetcher"),
            essential=False,
            environment={
                "MODEL_BUCKET": model_bucket_name,
                "MODEL_KEY": model_key,
                "MODEL_PATH": "/models/model.gguf",
            },
            logging=ecs.LogDrivers.aws_logs(stream_prefix="fetcher", log_group=inf_logs),
        )
        fetcher.add_mount_points(
            ecs.MountPoint(container_path="/models", source_volume="models", read_only=False)
        )

        threads = str(ctx_int("gpu_task_cpu") // 1024) if use_gpu else ctx("inference_threads")
        server_env = {
            "MODEL_PATH": "/models/model.gguf",
            "LLAMA_PARALLEL": ctx("inference_slots"),
            "LLAMA_CTX": ctx("inference_ctx"),
            "LLAMA_THREADS": threads,
            "LLAMA_PORT": "8080",
        }
        if use_gpu:
            # The upstream CUDA image is pulled straight from ghcr by the GPU host
            # (2.6 GB, too big to rebuild and push from a laptop). Its entrypoint is
            # llama-server, so the flags go in `command`: the same flags as
            # services/inference/entrypoint.sh, plus --n-gpu-layers.
            server_env["LLAMA_GPU_LAYERS"] = ctx("gpu_layers")
            server = inf_task.add_container(
                "Inference",
                image=ecs.ContainerImage.from_registry(ctx("gpu_image")),
                essential=True,
                gpu_count=1,
                command=[
                    "--model", "/models/model.gguf",
                    "--host", "0.0.0.0",
                    "--port", "8080",
                    "--parallel", ctx("inference_slots"),
                    "--ctx-size", ctx("inference_ctx"),
                    "--threads", threads,
                    "--n-gpu-layers", ctx("gpu_layers"),
                    "--metrics",
                    "--jinja",
                    "--temp", "0.7", "--top-p", "0.8", "--top-k", "20", "--min-p", "0.0",
                    "--chat-template-kwargs", '{"enable_thinking":false}',
                ],
                environment=server_env,
                port_mappings=[ecs.PortMapping(container_port=8080)],
                logging=ecs.LogDrivers.aws_logs(stream_prefix="inference", log_group=inf_logs),
            )
        else:
            server = inf_task.add_container(
                "Inference",
                image=image_for("Inference"),
                essential=True,
                environment=server_env,
                port_mappings=[ecs.PortMapping(container_port=8080)],
                logging=ecs.LogDrivers.aws_logs(stream_prefix="inference", log_group=inf_logs),
            )
        server.add_mount_points(
            ecs.MountPoint(container_path="/models", source_volume="models", read_only=True)
        )
        server.add_container_dependencies(
            ecs.ContainerDependency(
                container=fetcher,
                condition=ecs.ContainerDependencyCondition.SUCCESS,
            )
        )

        inf_sg = ec2.SecurityGroup(
            self, "InferenceSg", vpc=vpc, description="Inference tasks", allow_all_outbound=True
        )
        # A deployment whose tasks keep failing stops and rolls back by itself, so
        # CloudFormation never waits hours on a crash loop (2026-12-13 lesson).
        rollback_on_failure = ecs.DeploymentCircuitBreaker(enable=True, rollback=True)
        if use_gpu:
            # ECS Managed Instances: ECS launches, patches and drains the GPU hosts.
            # One task per host (one GPU each), private subnets, egress through the NAT.
            gpu_host_sg = ec2.SecurityGroup(
                self, "GpuHostSg", vpc=vpc, description="GPU container instances", allow_all_outbound=True
            )
            gpu_capacity = ecs.ManagedInstancesCapacityProvider(
                self,
                "GpuCapacity",
                subnets=vpc.private_subnets,
                security_groups=[gpu_host_sg],
                instance_requirements=ec2.InstanceRequirementsConfig(
                    v_cpu_count_min=4,
                    memory_min=Size.gibibytes(16),
                    accelerator_types=[ec2.AcceleratorType.GPU],
                    accelerator_manufacturers=[ec2.AcceleratorManufacturer.NVIDIA],
                    accelerator_count_min=1,
                    allowed_instance_types=[ctx("gpu_instance_type")],
                ),
            )
            cluster.add_managed_instances_capacity_provider(gpu_capacity)
            inf_service = ecs.FargateService(
                self,
                "InferenceGpuService",
                cluster=cluster,
                task_definition=inf_task,
                desired_count=ctx_int("inference_count"),
                security_groups=[inf_sg],
                capacity_provider_strategies=[
                    ecs.CapacityProviderStrategy(
                        capacity_provider=gpu_capacity.capacity_provider_name, weight=1
                    )
                ],
                # Replace one task at a time and never run extra copies: two GPU
                # hosts already use the whole 8 vCPU G-instance quota.
                min_healthy_percent=50,
                max_healthy_percent=100,
                circuit_breaker=rollback_on_failure,
                health_check_grace_period=Duration.seconds(ctx_int("health_grace_s")),
            )
        else:
            inf_service = ecs.FargateService(
                self,
                "InferenceService",
                cluster=cluster,
                task_definition=inf_task,
                desired_count=ctx_int("inference_count"),
                security_groups=[inf_sg],
                enable_execute_command=True,
                circuit_breaker=rollback_on_failure,
                health_check_grace_period=Duration.seconds(ctx_int("health_grace_s")),
            )

        internal_alb = elbv2.ApplicationLoadBalancer(
            self,
            "InternalAlb",
            vpc=vpc,
            internet_facing=False,
            idle_timeout=idle_timeout,
        )
        inf_listener = internal_alb.add_listener(
            "InferenceListener",
            port=8080,
            protocol=elbv2.ApplicationProtocol.HTTP,  # explicit: non-standard port
            open=False,
        )
        inf_listener.add_targets(
            "InferenceTargets",
            port=8080,
            protocol=elbv2.ApplicationProtocol.HTTP,
            targets=[
                inf_service.load_balancer_target(
                    container_name="Inference", container_port=8080
                )
            ],
            health_check=elbv2.HealthCheck(
                path="/health",  # llama-server returns 503 while the model loads
                interval=Duration.seconds(15),
                timeout=Duration.seconds(5),
                healthy_threshold_count=2,
                unhealthy_threshold_count=3,
            ),
            deregistration_delay=Duration.seconds(30),
            # LLM requests vary in length (a few tokens up to max_tokens_cap), so
            # round robin can pile several long generations on one task while the
            # other idles. Least outstanding requests sends each new request to the
            # task with the fewest in flight. The one setting the course never used.
            load_balancing_algorithm_type=elbv2.TargetGroupLoadBalancingAlgorithmType.LEAST_OUTSTANDING_REQUESTS,
        )

        # ------------------------------------------------------------------
        # State: ElastiCache Redis (token budget) + DynamoDB (keys, conversations)
        # ------------------------------------------------------------------
        # Redis holds the per-user token budget counters, so every gateway task
        # sees the same budget (W6 shape: subnet group + single cache.t3.micro node).
        redis_sg = ec2.SecurityGroup(
            self,
            "RedisSg",
            vpc=vpc,
            description="Redis: accept 6379 from the gateway only",
            allow_all_outbound=False,
        )
        # Our VPC has no isolated subnets (W6 had them), so Redis sits in the
        # private subnets with egress; it has no public address either way.
        redis_subnet_group = elasticache.CfnSubnetGroup(
            self,
            "RedisSubnetGroup",
            description="Redis subnet group for the LLM serving stack",
            subnet_ids=vpc.select_subnets(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS).subnet_ids,
        )
        # A one-node replication group, not W6's CfnCacheCluster. Our first deploy
        # proved the W6 notebook right: CfnCacheCluster's RedisEndpoint.Address and
        # .Port came back EMPTY in the task environment, and the gateway crashed on
        # int('') in a restart loop. W6 worked around it with a synth-time lookup
        # and a second deploy; a replication group's PrimaryEndPoint attributes do
        # resolve, so one deploy is enough.
        redis_cluster = elasticache.CfnReplicationGroup(
            self,
            "RedisGroup",
            replication_group_description="Token budget counters for the LLM gateway",
            engine="redis",
            cache_node_type=ctx("redis_node_type"),
            num_cache_clusters=1,
            automatic_failover_enabled=False,
            cache_subnet_group_name=redis_subnet_group.ref,
            security_group_ids=[redis_sg.security_group_id],
        )

        # API keys: one item per key, looked up by a hash of the key, so the
        # table never holds a usable key. On-demand: traffic is bursty and small.
        api_keys_table = dynamodb.Table(
            self,
            "ApiKeysTable",
            partition_key=dynamodb.Attribute(name="key_hash", type=dynamodb.AttributeType.STRING),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            removal_policy=RemovalPolicy.DESTROY,
        )
        # Conversations: pk identifies the conversation, turn orders its messages.
        # TTL deletes old turns at no cost, so the table does not grow forever.
        conversations_table = dynamodb.Table(
            self,
            "ConversationsTable",
            partition_key=dynamodb.Attribute(name="pk", type=dynamodb.AttributeType.STRING),
            sort_key=dynamodb.Attribute(name="turn", type=dynamodb.AttributeType.NUMBER),
            time_to_live_attribute="ttl",
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            removal_policy=RemovalPolicy.DESTROY,
        )

        # ------------------------------------------------------------------
        # Gateway tier
        # ------------------------------------------------------------------
        gw_task = ecs.FargateTaskDefinition(
            self,
            "GatewayTask",
            cpu=ctx_int("gateway_cpu"),
            memory_limit_mib=ctx_int("gateway_memory"),
            runtime_platform=x86,
        )
        # Admin key for /debug/slots and /debug/config: generated by Secrets Manager
        # and injected as an ECS secret (W3/W4 pattern), never written in code.
        admin_key = secretsmanager.Secret(
            self,
            "AdminApiKey",
            description="X-Admin-Key for the gateway debug endpoints",
            generate_secret_string=secretsmanager.SecretStringGenerator(
                exclude_punctuation=True, password_length=32
            ),
            removal_policy=RemovalPolicy.DESTROY,
        )
        # The gateway only READS API keys (a leaked task role cannot mint keys);
        # it reads and appends conversation turns.
        api_keys_table.grant_read_data(gw_task.task_role)
        conversations_table.grant_read_write_data(gw_task.task_role)
        slots_total = ctx_int("inference_slots") * ctx_int("inference_count")
        gw_task.add_container(
            "Gateway",
            image=image_for("Gateway"),
            essential=True,
            environment={
                "INFERENCE_URL": "http://{}:8080".format(internal_alb.load_balancer_dns_name),
                "INFERENCE_READ_TIMEOUT_S": ctx("inference_read_timeout_s"),
                "SAFETY_MODE": ctx("safety_mode"),
                "SECRET_IN_PROMPT": ctx("secret_in_prompt"),
                "ENABLE_THINKING": ctx("enable_thinking"),
                "METRIC_NAMESPACE": METRIC_NAMESPACE,
                "EXPOSE_DEBUG": "true",
                # Capacity the admission controller guards: every decode slot
                # across inference tasks, plus a short queue, shared by gateway tasks.
                "INFERENCE_SLOTS_TOTAL": str(slots_total),
                "ADMISSION_QUEUE": ctx("admission_queue"),
                "GATEWAY_COUNT": ctx("gateway_count"),
                "CTX_PER_SLOT": str(ctx_int("inference_ctx") // ctx_int("inference_slots")),
                "MAX_TOKENS_CAP": ctx("max_tokens_cap"),
                "REQUEST_DEADLINE_S": ctx("request_deadline_s"),
                # Shared token budget (Redis). The endpoint is a CloudFormation
                # GetAtt resolved at deploy time; this replaces the W6 synth-time
                # boto3 lookup, which is not needed.
                "REDIS_HOST": redis_cluster.attr_primary_end_point_address,
                "REDIS_PORT": redis_cluster.attr_primary_end_point_port,
                "BUDGET_TOKENS_PER_MIN": ctx("budget_tokens_per_min"),
                "ANON_TOKENS_PER_MIN": ctx("anon_tokens_per_min"),
                "BUDGET_WINDOW_S": ctx("budget_window_s"),
                # API keys and conversation history (DynamoDB)
                "API_KEYS_TABLE": api_keys_table.table_name,
                "CONVERSATIONS_TABLE": conversations_table.table_name,
                "HISTORY_TURNS": ctx("history_turns"),
                "KEYED_RESERVED_SLOTS": ctx("keyed_reserved_slots"),
                "IDEMPOTENCY_TTL_S": ctx("idempotency_ttl_s"),
                "CONVERSATION_TTL_DAYS": ctx("conversation_ttl_days"),
            },
            secrets={"ADMIN_API_KEY": ecs.Secret.from_secrets_manager(admin_key)},
            port_mappings=[ecs.PortMapping(container_port=8000)],
            logging=ecs.LogDrivers.aws_logs(stream_prefix="gateway", log_group=log_group("Gateway")),
        )
        gw_sg = ec2.SecurityGroup(
            self, "GatewaySg", vpc=vpc, description="Gateway tasks", allow_all_outbound=True
        )
        gw_service = ecs.FargateService(
            self,
            "GatewayService",
            cluster=cluster,
            task_definition=gw_task,
            desired_count=ctx_int("gateway_count"),
            security_groups=[gw_sg],
            enable_execute_command=True,
            circuit_breaker=rollback_on_failure,
            health_check_grace_period=Duration.seconds(60),
        )
        internal_alb.connections.allow_from(
            gw_sg, ec2.Port.tcp(8080), "Gateway to internal ALB"
        )
        # Redis accepts 6379 from the gateway tasks and nothing else (W6 pattern).
        redis_sg.add_ingress_rule(gw_sg, ec2.Port.tcp(6379), "Redis from Gateway")

        public_alb = elbv2.ApplicationLoadBalancer(
            self,
            "PublicAlb",
            vpc=vpc,
            internet_facing=True,
            # Readable public URL: design-claude-<id>.<region>.elb.amazonaws.com (max 32 chars, unique per region)
            load_balancer_name=self.node.try_get_context("public_alb_name") or "design-claude",
            idle_timeout=idle_timeout,
        )
        public_listener = public_alb.add_listener(
            "PublicListener", port=80, protocol=elbv2.ApplicationProtocol.HTTP, open=True
        )
        public_listener.add_targets(
            # New id with the ALB rename: a target group can sit behind only one ALB, so the
            # replacement ALB needs a fresh one (reusing it fails with "cannot be associated").
            "GatewayTargetsDc",
            port=8000,
            protocol=elbv2.ApplicationProtocol.HTTP,
            targets=[gw_service.load_balancer_target(container_name="Gateway", container_port=8000)],
            health_check=elbv2.HealthCheck(path="/health", interval=Duration.seconds(15)),
            deregistration_delay=Duration.seconds(30),
        )

        # ------------------------------------------------------------------
        # Dashboard
        # ------------------------------------------------------------------
        def alb_metric(alb, name, stat, label):
            return cw.Metric(
                namespace="AWS/ApplicationELB",
                metric_name=name,
                dimensions_map={"LoadBalancer": alb.load_balancer_full_name},
                statistic=stat,
                period=Duration.minutes(1),
                label=label,
            )

        def llm_metric(name, stat, label):
            return cw.Metric(
                namespace=METRIC_NAMESPACE,
                metric_name=name,
                dimensions_map={"Service": "gateway"},
                statistic=stat,
                period=Duration.minutes(1),
                label=label,
            )

        dashboard = cw.Dashboard(self, "Dashboard", dashboard_name="info7375-llm-serving")
        dashboard.add_widgets(
            cw.GraphWidget(
                title="Slots: busy vs queued (primary instrument)",
                left=[
                    llm_metric("SlotsBusy", "Maximum", "slots busy"),
                    llm_metric("RequestsQueued", "Maximum", "requests queued in llama-server"),
                ],
                width=12,
            ),
            cw.GraphWidget(
                title="Time to first token (ms)",
                left=[
                    llm_metric("TTFTms", "p50", "TTFT p50"),
                    llm_metric("TTFTms", "p99", "TTFT p99"),
                ],
                width=12,
            ),
        )
        dashboard.add_widgets(
            cw.GraphWidget(
                title="Output tokens/s per request (avg) and inference CPU",
                left=[llm_metric("OutputTokensPerSecond", "Average", "tok/s per request")],
                right=[inf_service.metric_cpu_utilization(period=Duration.minutes(1))],
                width=12,
            ),
            cw.GraphWidget(
                title="Rejections and errors",
                left=[
                    llm_metric("SafetyBlocks", "Sum", "safety blocks"),
                    llm_metric("UpstreamErrors", "Sum", "upstream errors"),
                    alb_metric(public_alb, "HTTPCode_ELB_504_Count", "Sum", "public ALB 504"),
                    alb_metric(public_alb, "HTTPCode_ELB_502_Count", "Sum", "public ALB 502"),
                ],
                width=12,
            ),
        )
        dashboard.add_widgets(
            cw.GraphWidget(
                title="Admission: requests in flight vs limit",
                left=[
                    llm_metric("InFlight", "Maximum", "in flight"),
                    llm_metric("AdmissionLimit", "Maximum", "admission limit"),
                ],
                width=12,
            ),
            cw.GraphWidget(
                title="Fast refusals and cancelled work (gateway)",
                left=[
                    llm_metric("AdmissionRejected", "Sum", "429 overloaded"),
                    llm_metric("RequestTooLarge", "Sum", "413 too large"),
                    llm_metric("MaxTokensClamped", "Sum", "max_tokens clamped"),
                    llm_metric("ClientDisconnects", "Sum", "client gone, generation cancelled"),
                    llm_metric("DeadlineExceeded", "Sum", "deadline exceeded"),
                ],
                width=12,
            ),
        )
        dashboard.add_widgets(
            cw.GraphWidget(
                title="ALB target response time p99 (s)",
                left=[
                    alb_metric(public_alb, "TargetResponseTime", "p99", "public ALB (gateway)"),
                    alb_metric(internal_alb, "TargetResponseTime", "p99", "internal ALB (inference)"),
                ],
                width=24,
            ),
        )
        dashboard.add_widgets(
            cw.GraphWidget(
                title="Per-user token budget",
                left=[
                    llm_metric("BudgetRejected", "Sum", "budget exhausted"),
                    llm_metric("BudgetStoreFallback", "Sum", "Redis unreachable, per-task counters"),
                    llm_metric("AuthRejected", "Sum", "API key rejected"),
                    llm_metric("IdempotentReplays", "Sum", "Idempotency-Key replays (no new generation)"),
                ],
                width=12,
            ),
            cw.GraphWidget(
                title="Conversations",
                left=[
                    llm_metric("ConversationTurnsSaved", "Sum", "turns saved"),
                    llm_metric("ConversationConflicts", "Sum", "write conflicts"),
                ],
                width=12,
            ),
        )

        # ------------------------------------------------------------------
        # Alarms -> SNS topic (W3-W6 pattern: cw.Alarm + cw_actions.SnsAction)
        # ------------------------------------------------------------------
        alarm_topic = sns.Topic(self, "AlarmTopic", display_name="INFO7375-LLM-Alarms")
        if ctx("alarm_email"):
            alarm_topic.add_subscription(subs.EmailSubscription(ctx("alarm_email")))

        def alarm(construct_id, name, description, metric, threshold, periods):
            # Every alarm here fires on "greater than", needs `periods` out of
            # `periods` one-minute datapoints, and treats no data as OK.
            a = cw.Alarm(
                self,
                construct_id,
                alarm_name=name,
                alarm_description=description,
                metric=metric,
                threshold=threshold,
                evaluation_periods=periods,
                datapoints_to_alarm=periods,
                comparison_operator=cw.ComparisonOperator.GREATER_THAN_THRESHOLD,
                treat_missing_data=cw.TreatMissingData.NOT_BREACHING,
            )
            a.add_alarm_action(cw_actions.SnsAction(alarm_topic))
            return a

        alarms = [
            # Target 5xx (gateway errors) + ELB 5xx (502/504 made by the ALB itself).
            # FILL(..., 0): the ALB publishes a count only when it is non-zero, and
            # a plain sum of one present and one missing series is missing.
            alarm(
                "PublicAlb5xxAlarm",
                "info7375-llm-public-alb-5xx",
                "Public ALB 5xx (target + ELB) above 5 in one minute",
                cw.MathExpression(
                    expression="FILL(target5xx, 0) + FILL(elb5xx, 0)",
                    using_metrics={
                        "target5xx": alb_metric(public_alb, "HTTPCode_Target_5XX_Count", "Sum", "target 5xx"),
                        "elb5xx": alb_metric(public_alb, "HTTPCode_ELB_5XX_Count", "Sum", "ELB 5xx"),
                    },
                    label="public ALB 5xx",
                    period=Duration.minutes(1),
                ),
                5,
                1,
            ),
            # Answers legitimately take 15-45 s on CPU; 60 s is the ALB idle timeout.
            alarm(
                "PublicAlbLatencyAlarm",
                "info7375-llm-public-alb-p99",
                "Public ALB TargetResponseTime p99 above 55 s for 3 of 3 minutes (idle timeout is 60 s)",
                alb_metric(public_alb, "TargetResponseTime", "p99", "public ALB p99"),
                55,
                3,
            ),
            alarm(
                "AdmissionRejectedAlarm",
                "info7375-llm-admission-rejected",
                "Gateway 429 overloaded above 20 per minute for 2 of 2 minutes: sustained overload",
                llm_metric("AdmissionRejected", "Sum", "429 overloaded"),
                20,
                2,
            ),
            alarm(
                "RequestsQueuedAlarm",
                "info7375-llm-requests-queued",
                "Requests queued in llama-server above 2 for 3 of 3 minutes: admission lets too much through",
                llm_metric("RequestsQueued", "Maximum", "requests queued in llama-server"),
                2,
                3,
            ),
            alarm(
                "BudgetStoreFallbackAlarm",
                "info7375-llm-budget-store-fallback",
                "Redis unreachable: the token budget is running on per-task counters",
                llm_metric("BudgetStoreFallback", "Sum", "budget store fallback"),
                0,
                1,
            ),
        ]
        dashboard.add_widgets(cw.AlarmStatusWidget(title="Alarms", alarms=alarms, width=24))

        # ------------------------------------------------------------------
        # Outputs
        # ------------------------------------------------------------------
        CfnOutput(self, "PublicAlbDns", value=public_alb.load_balancer_dns_name)
        CfnOutput(self, "ClusterName", value=cluster.cluster_name)
        CfnOutput(self, "GatewayServiceName", value=gw_service.service_name)
        CfnOutput(self, "InferenceServiceName", value=inf_service.service_name)
        CfnOutput(self, "AdminKeySecretArn", value=admin_key.secret_arn)
        CfnOutput(
            self,
            "DashboardUrl",
            value="https://{}.console.aws.amazon.com/cloudwatch/home?region={}#dashboards:name=info7375-llm-serving".format(
                self.region, self.region
            ),
        )
        CfnOutput(self, "ApiKeysTableName", value=api_keys_table.table_name)
        CfnOutput(self, "ConversationsTableName", value=conversations_table.table_name)
        CfnOutput(
            self,
            "RedisEndpoint",
            value="{}:{}".format(
                redis_cluster.attr_primary_end_point_address, redis_cluster.attr_primary_end_point_port
            ),
        )
        CfnOutput(self, "AlarmTopicArn", value=alarm_topic.topic_arn)
