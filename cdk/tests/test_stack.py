"""
test_stack: checks the template that cdk/stack.py generates.   python -m pytest -q tests   (from the cdk folder)

No AWS account, no network and no Docker build: the stack is synthesized in-process (Template.from_stack) and only
the template is read. The model bucket is a dummy name; nothing is looked up.

WHAT IT GUARDS: the settings that open a door, lose data or cost money if they drift (W9/W10 policy-as-test style).
problems() does the judging and returns a list of sentences; an empty list means every guarded rule holds.
The SABOTAGE tests break a copy of the good template one way at a time and check that problems() notices each,
so a silent weakening of the checks themselves fails the suite too.
WHAT IT CANNOT SHOW: that AWS accepts the template, that the gateway reads these variables, or that an alarm fires.
Only a deploy and a load test show that.
"""
import copy
import json
import os
import sys

import pytest

CDK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CDK_DIR)

import aws_cdk as cdk  # noqa: E402
from aws_cdk.assertions import Match, Template  # noqa: E402

from stack import DEFAULTS, LlmServingStack  # noqa: E402

BASE_CONTEXT = {"model_bucket": "dummy-model-bucket", "model_key": "models/dummy.gguf"}

REQUIRED_GATEWAY_ENV = (
    "INFERENCE_URL",
    "INFERENCE_SLOTS_TOTAL",
    "ADMISSION_QUEUE",
    "REDIS_HOST",
    "KEYED_RESERVED_SLOTS",
    "IDEMPOTENCY_TTL_S",
    "REDIS_PORT",
    "API_KEYS_TABLE",
    "CONVERSATIONS_TABLE",
    "BUDGET_TOKENS_PER_MIN",
    "ANON_TOKENS_PER_MIN",
    "BUDGET_WINDOW_S",
    "HISTORY_TURNS",
    "CONVERSATION_TTL_DAYS",
    "SAFETY_MODE",
)
DYNAMODB_WRITE_ACTIONS = {
    "dynamodb:PutItem",
    "dynamodb:UpdateItem",
    "dynamodb:DeleteItem",
    "dynamodb:BatchWriteItem",
    "dynamodb:PartiQLInsert",
    "dynamodb:PartiQLUpdate",
    "dynamodb:PartiQLDelete",
    "dynamodb:DeleteTable",
    "dynamodb:UpdateTable",
}
EXPECTED_OUTPUTS = (
    "PublicAlbDns",
    "ClusterName",
    "GatewayServiceName",
    "InferenceServiceName",
    "AdminKeySecretArn",
    "DashboardUrl",
    "ApiKeysTableName",
    "ConversationsTableName",
    "RedisEndpoint",
    "AlarmTopicArn",
)


def synth(**context):
    """Synthesize the stack in-process, the same way `cdk deploy -c name=value` would see it."""
    app = cdk.App(context={**BASE_CONTEXT, **context})
    return Template.from_stack(LlmServingStack(app, "LlmServingStack"))


# ----------------------------------------------------------------------
# Template readers
# ----------------------------------------------------------------------
def of_type(t, kind):
    return {lid: r for lid, r in t["Resources"].items() if r["Type"] == kind}


def ref_id(value):
    """The logical ID behind {"Ref": id} or {"Fn::GetAtt": [id, attr]}, else None."""
    if isinstance(value, dict):
        if "Ref" in value:
            return value["Ref"]
        if "Fn::GetAtt" in value:
            return value["Fn::GetAtt"][0]
    return None


def mentions(value, logical_id):
    text = json.dumps(value)
    return '"Ref": "{}"'.format(logical_id) in text or '"Fn::GetAtt": ["{}"'.format(logical_id) in text


def as_list(value):
    return value if isinstance(value, list) else [value]


def container(t, name):
    """(task definition logical ID, container definition) for the container called `name`."""
    for lid, td in of_type(t, "AWS::ECS::TaskDefinition").items():
        for c in td["Properties"]["ContainerDefinitions"]:
            if c["Name"] == name:
                return lid, c
    return None, None


def env_of(c):
    return {e["Name"]: e["Value"] for e in (c or {}).get("Environment", [])}


def service_for(t, container_name):
    td_lid, _ = container(t, container_name)
    for svc in of_type(t, "AWS::ECS::Service").values():
        if ref_id(svc["Properties"]["TaskDefinition"]) == td_lid:
            return svc
    return None


def table_ids(t):
    """{"api_keys": lid, "conversations": lid}, found by key schema (not by name)."""
    found = {"api_keys": None, "conversations": None}
    for lid, r in of_type(t, "AWS::DynamoDB::Table").items():
        keys = {k["AttributeName"]: k["KeyType"] for k in r["Properties"].get("KeySchema", [])}
        if keys == {"key_hash": "HASH"}:
            found["api_keys"] = lid
        elif keys == {"pk": "HASH", "turn": "RANGE"}:
            found["conversations"] = lid
    return found


def redis_sg_id(t):
    caches = list(of_type(t, "AWS::ElastiCache::ReplicationGroup").values())
    if len(caches) != 1:
        return None
    sgs = caches[0]["Properties"].get("SecurityGroupIds", [])
    return ref_id(sgs[0]) if len(sgs) == 1 else None


def ingress_rules(t, sg_lid):
    """Inline rules on the security group plus standalone AWS::EC2::SecurityGroupIngress resources on it."""
    rules = list(t["Resources"][sg_lid]["Properties"].get("SecurityGroupIngress", []))
    for r in of_type(t, "AWS::EC2::SecurityGroupIngress").values():
        if ref_id(r["Properties"].get("GroupId")) == sg_lid:
            rules.append(r["Properties"])
    return rules


def role_statements(t, role_lid):
    out = []
    for pol in of_type(t, "AWS::IAM::Policy").values():
        if any(ref_id(r) == role_lid for r in pol["Properties"].get("Roles", [])):
            out.extend(pol["Properties"]["PolicyDocument"]["Statement"])
    return out


def actions_on(t, role_lid, table_lid):
    """Every action the role is allowed on the table, including statements on Resource "*"."""
    actions = set()
    for st in role_statements(t, role_lid):
        if st.get("Effect") != "Allow":
            continue
        if mentions(st.get("Resource"), table_lid) or "*" in as_list(st.get("Resource")):
            actions.update(as_list(st["Action"]))
    return actions


def gateway_task_role(t):
    td_lid, _ = container(t, "Gateway")
    return ref_id(t["Resources"][td_lid]["Properties"].get("TaskRoleArn")) if td_lid else None


# ----------------------------------------------------------------------
# The judge
# ----------------------------------------------------------------------
def problems(t):
    """Everything wrong with the template, as a list of sentences. An empty list means every guarded rule holds."""
    found = []
    resources = t["Resources"]

    # 1. Internal ALB balances inference by least outstanding requests.
    inf_tgs = [r for r in of_type(t, "AWS::ElasticLoadBalancingV2::TargetGroup").values() if r["Properties"].get("Port") == 8080]
    if len(inf_tgs) != 1:
        found.append("expected one inference target group on port 8080, found {}".format(len(inf_tgs)))
    else:
        attrs = {a["Key"]: a["Value"] for a in inf_tgs[0]["Properties"].get("TargetGroupAttributes", [])}
        if attrs.get("load_balancing.algorithm.type") != "least_outstanding_requests":
            found.append("the inference target group does not use least_outstanding_requests (round robin piles long generations on one task)")

    # 2. Redis: one node, reachable only from the gateway SG on 6379, no open egress, private subnets.
    gateway_svc = service_for(t, "Gateway")
    gw_sgs = [ref_id(s) for s in gateway_svc["Properties"]["NetworkConfiguration"]["AwsvpcConfiguration"]["SecurityGroups"]] if gateway_svc else []
    redis_sg = redis_sg_id(t)
    if redis_sg is None or redis_sg not in resources:
        found.append("there must be exactly one Redis cache cluster with exactly one security group")
    else:
        rules = ingress_rules(t, redis_sg)
        if not rules:
            found.append("Redis ingress: no rule lets the gateway reach Redis on 6379")
        for rule in rules:
            open_cidr = any(k in rule for k in ("CidrIp", "CidrIpv6", "SourcePrefixListId"))
            from_gateway = ref_id(rule.get("SourceSecurityGroupId")) in gw_sgs
            only_6379 = rule.get("IpProtocol") == "tcp" and rule.get("FromPort") == 6379 and rule.get("ToPort") == 6379
            if open_cidr or not from_gateway or not only_6379:
                found.append("Redis ingress must be tcp 6379 from the gateway SG only, found: {}".format(json.dumps(rule)))
        for rule in resources[redis_sg]["Properties"].get("SecurityGroupEgress", []):
            if rule.get("CidrIp") == "0.0.0.0/0" or rule.get("IpProtocol") == "-1":
                found.append("the Redis SG allows all outbound traffic (W6: allow_all_outbound=False)")
        groups = list(of_type(t, "AWS::ElastiCache::SubnetGroup").values())
        subnets = [ref_id(s) or "" for g in groups for s in g["Properties"].get("SubnetIds", [])]
        if not subnets or not all("Private" in s for s in subnets):
            found.append("the Redis subnet group must use only the private subnets: {}".format(subnets))

    # 3. ADMIN_API_KEY is an ECS secret from Secrets Manager, and no secret value sits in plain env.
    _, gw = container(t, "Gateway")
    gw_env = env_of(gw)
    secrets = {s["Name"]: s["ValueFrom"] for s in (gw or {}).get("Secrets", [])}
    secret_lids = set(of_type(t, "AWS::SecretsManager::Secret"))
    if "ADMIN_API_KEY" in gw_env:
        found.append("ADMIN_API_KEY is a plain environment variable: it must be an ECS secret from Secrets Manager")
    if ref_id(secrets.get("ADMIN_API_KEY")) not in secret_lids:
        found.append("ADMIN_API_KEY is not injected as an ECS secret from the stack's Secrets Manager secret")
    for td in of_type(t, "AWS::ECS::TaskDefinition").values():
        for c in td["Properties"]["ContainerDefinitions"]:
            for name, value in env_of(c).items():
                if "resolve:secretsmanager" in json.dumps(value):
                    found.append("container {} has a secret VALUE in plain env var {}".format(c["Name"], name))

    # 4. Outputs may carry ARNs, never secret material.
    for name, out in t.get("Outputs", {}).items():
        value = out.get("Value")
        text = json.dumps(value)
        refers_secret = any(mentions(value, lid) for lid in secret_lids)
        if "resolve:secretsmanager" in text or "SecretString" in text or (refers_secret and ref_id(value) not in secret_lids):
            found.append("the output {} carries secret material (only ARNs may be output)".format(name))

    # 5. Both tables: on-demand, deleted with the stack; conversations expire by TTL on `ttl`.
    tables = table_ids(t)
    for label, lid in (("API keys", tables["api_keys"]), ("conversations", tables["conversations"])):
        if lid is None:
            found.append("the {} table is missing (or its key schema changed)".format(label))
            continue
        r = resources[lid]
        if r["Properties"].get("BillingMode") != "PAY_PER_REQUEST" or "ProvisionedThroughput" in r["Properties"]:
            found.append("the {} table is not PAY_PER_REQUEST (on-demand)".format(label))
        if r.get("DeletionPolicy") != "Delete" or r.get("UpdateReplacePolicy") != "Delete":
            found.append("the {} table is not deleted with the stack (DeletionPolicy is not Delete)".format(label))
    if tables["conversations"]:
        ttl = resources[tables["conversations"]]["Properties"].get("TimeToLiveSpecification")
        if ttl != {"AttributeName": "ttl", "Enabled": True}:
            found.append("the conversations table has no TTL on `ttl`: {}".format(ttl))

    # 6. The gateway gets every variable it reads, wired to the real resources.
    for name in REQUIRED_GATEWAY_ENV:
        if name not in gw_env:
            found.append("the gateway container is missing env var {}".format(name))
    host = gw_env.get("REDIS_HOST")
    caches = of_type(t, "AWS::ElastiCache::ReplicationGroup")
    if of_type(t, "AWS::ElastiCache::CacheCluster"):
        found.append("use a one-node ReplicationGroup: CfnCacheCluster's RedisEndpoint GetAtt resolved empty on deploy")
    if "REDIS_HOST" in gw_env and not (isinstance(host, dict) and host.get("Fn::GetAtt", [None, None])[0] in caches
                                       and host["Fn::GetAtt"][1] == "PrimaryEndPoint.Address"):
        found.append("REDIS_HOST must be the replication group's PrimaryEndPoint.Address GetAtt, not a synth-time lookup or a fixed host: {!r}".format(host))
    for name, key in (("API_KEYS_TABLE", "api_keys"), ("CONVERSATIONS_TABLE", "conversations")):
        if name in gw_env and (tables[key] is None or ref_id(gw_env[name]) != tables[key]):
            found.append("{} does not point at the stack's table: {}".format(name, gw_env[name]))

    # 7. INFERENCE_SLOTS_TOTAL = inference_slots x inference_count, read back from the template itself.
    _, inf = container(t, "Inference")
    inf_svc = service_for(t, "Inference")
    try:
        expected = int(env_of(inf)["LLAMA_PARALLEL"]) * int(inf_svc["Properties"]["DesiredCount"])
        if int(gw_env.get("INFERENCE_SLOTS_TOTAL", -1)) != expected:
            found.append("INFERENCE_SLOTS_TOTAL is {} but inference_slots x inference_count is {}".format(gw_env.get("INFERENCE_SLOTS_TOTAL"), expected))
    except (KeyError, TypeError, ValueError) as e:
        found.append("cannot read inference slots or task count from the template: {!r}".format(e))

    # 8. Logs: one week, deleted with the stack.
    for lid, r in of_type(t, "AWS::Logs::LogGroup").items():
        if r["Properties"].get("RetentionInDays") != 7:
            found.append("log group {} keeps logs for {} days, not one week".format(lid, r["Properties"].get("RetentionInDays", "unlimited")))

    # 9. Least privilege: the gateway reads API keys but cannot write them; it can write conversations.
    role = gateway_task_role(t)
    if role is None:
        found.append("the gateway task definition has no task role")
    else:
        if tables["api_keys"]:
            keys_actions = actions_on(t, role, tables["api_keys"])
            if "dynamodb:GetItem" not in keys_actions:
                found.append("the gateway task role cannot read the API keys table")
            writes = sorted(a for a in keys_actions if a in DYNAMODB_WRITE_ACTIONS or a.endswith("*"))
            if writes:
                found.append("the gateway task role has write actions on the API keys table: {}".format(writes))
        if tables["conversations"]:
            conv_actions = actions_on(t, role, tables["conversations"])
            if not {"dynamodb:Query", "dynamodb:PutItem"} <= conv_actions:
                found.append("the gateway task role cannot query and write conversation turns")

    # 10. Every alarm notifies the SNS topic.
    topics = set(of_type(t, "AWS::SNS::Topic"))
    alarms = of_type(t, "AWS::CloudWatch::Alarm")
    if len(alarms) < 5:
        found.append("expected at least 5 alarms, found {}".format(len(alarms)))
    for lid, a in alarms.items():
        if not any(ref_id(x) in topics for x in a["Properties"].get("AlarmActions", [])):
            found.append("alarm {} does not notify the SNS alarm topic".format(lid))

    return found


# ----------------------------------------------------------------------
# Fixtures: synthesize once per module (about one second each)
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def default_template():
    return synth()


@pytest.fixture(scope="module")
def good(default_template):
    return default_template.to_json()


@pytest.fixture(scope="module")
def override():
    return synth(inference_count="3", inference_slots="2").to_json()


@pytest.fixture(scope="module")
def gpu():
    return synth(inference_gpu="true", inference_slots="8", inference_ctx="32768").to_json()


# ----------------------------------------------------------------------
# The real stack
# ----------------------------------------------------------------------
def test_default_stack_has_no_problems(good):
    assert problems(good) == []


def test_context_override_drives_slots_total(override):
    # -c inference_count=3 -c inference_slots=2 gives 6 slots for the admission controller
    _, gw = container(override, "Gateway")
    assert env_of(gw)["INFERENCE_SLOTS_TOTAL"] == "6"
    assert service_for(override, "Inference")["Properties"]["DesiredCount"] == 3
    assert env_of(container(override, "Inference")[1])["LLAMA_PARALLEL"] == "2"
    assert problems(override) == []


def test_default_inference_stays_on_fargate_cpu(good):
    # The GPU path is opt-in: without -c inference_gpu=true nothing GPU-related is created.
    assert of_type(good, "AWS::ECS::CapacityProvider") == {}
    assert service_for(good, "Inference")["Properties"]["LaunchType"] == "FARGATE"
    assert "ResourceRequirements" not in container(good, "Inference")[1]


def test_gpu_option_runs_inference_on_managed_instances(gpu):
    assert problems(gpu) == []
    td_lid, inf = container(gpu, "Inference")
    assert gpu["Resources"][td_lid]["Properties"]["RequiresCompatibilities"] == ["MANAGED_INSTANCES"]
    assert {"Type": "GPU", "Value": "1"} in inf["ResourceRequirements"]
    cmd = inf["Command"]
    assert cmd[cmd.index("--n-gpu-layers") + 1] == DEFAULTS["gpu_layers"]
    assert cmd[cmd.index("--parallel") + 1] == "8"
    assert cmd[cmd.index("--ctx-size") + 1] == "32768"
    assert inf["Image"] == DEFAULTS["gpu_image"]
    (cp_lid, cp), = of_type(gpu, "AWS::ECS::CapacityProvider").items()
    reqs = cp["Properties"]["ManagedInstancesProvider"]["InstanceLaunchTemplate"]["InstanceRequirements"]
    assert reqs["AllowedInstanceTypes"] == [DEFAULTS["gpu_instance_type"]]
    svc = service_for(gpu, "Inference")["Properties"]
    assert [ref_id(x["CapacityProvider"]) for x in svc["CapacityProviderStrategy"]] == [cp_lid]
    # Two GPU hosts fill the 8 vCPU quota: a deployment must not start extra copies.
    assert svc["DeploymentConfiguration"]["MaximumPercent"] == 100
    assert env_of(container(gpu, "Gateway")[1])["INFERENCE_SLOTS_TOTAL"] == "16"


@pytest.mark.parametrize("variant", ["good", "gpu"])
def test_every_service_rolls_back_failed_deployments(variant, request):
    t = request.getfixturevalue(variant)
    for lid, svc in of_type(t, "AWS::ECS::Service").items():
        breaker = svc["Properties"]["DeploymentConfiguration"].get("DeploymentCircuitBreaker")
        assert breaker == {"Enable": True, "Rollback": True}, lid


def test_spec_defaults_reach_the_template(good):
    assert DEFAULTS["inference_count"] == "2"
    assert service_for(good, "Inference")["Properties"]["DesiredCount"] == 2
    env = env_of(container(good, "Gateway")[1])
    assert env["INFERENCE_SLOTS_TOTAL"] == "8"  # 4 slots x 2 tasks
    assert {k: env[k] for k in ("BUDGET_TOKENS_PER_MIN", "ANON_TOKENS_PER_MIN", "BUDGET_WINDOW_S", "HISTORY_TURNS", "CONVERSATION_TTL_DAYS")} == {
        "BUDGET_TOKENS_PER_MIN": "3000",
        "ANON_TOKENS_PER_MIN": "8000",
        "BUDGET_WINDOW_S": "60",
        "HISTORY_TURNS": "20",
        "CONVERSATION_TTL_DAYS": "7",
    }
    assert env["REDIS_PORT"] == {"Fn::GetAtt": ["RedisGroup", "PrimaryEndPoint.Port"]}
    (cache,) = of_type(good, "AWS::ElastiCache::ReplicationGroup").values()
    assert cache["Properties"]["CacheNodeType"] == "cache.t3.micro"
    assert cache["Properties"]["Engine"] == "redis"
    assert cache["Properties"]["NumCacheClusters"] == 1


def test_inference_target_group_uses_lor(default_template):
    default_template.has_resource_properties(
        "AWS::ElasticLoadBalancingV2::TargetGroup",
        {
            "Port": 8080,
            "TargetGroupAttributes": Match.array_with(
                [{"Key": "load_balancing.algorithm.type", "Value": "least_outstanding_requests"}]
            ),
        },
    )
    default_template.resource_count_is("AWS::ElasticLoadBalancingV2::TargetGroup", 2)


def test_alarms_match_spec(good):
    by_name = {a["Properties"]["AlarmName"]: a["Properties"] for a in of_type(good, "AWS::CloudWatch::Alarm").values()}

    def metric_of(p):
        return p["Metrics"][0]["MetricStat"]

    five = by_name["info7375-llm-public-alb-5xx"]
    names = sorted(m["MetricStat"]["Metric"]["MetricName"] for m in five["Metrics"] if "MetricStat" in m)
    assert names == ["HTTPCode_ELB_5XX_Count", "HTTPCode_Target_5XX_Count"]
    assert "target5xx" in five["Metrics"][0]["Expression"] and "elb5xx" in five["Metrics"][0]["Expression"]
    assert all(m["MetricStat"]["Period"] == 60 for m in five["Metrics"] if "MetricStat" in m)
    assert (five["Threshold"], five["EvaluationPeriods"], five["DatapointsToAlarm"]) == (5, 1, 1)

    spec = {
        "info7375-llm-public-alb-p99": ("TargetResponseTime", "p99", 55, 3),
        "info7375-llm-admission-rejected": ("AdmissionRejected", "Sum", 20, 2),
        "info7375-llm-requests-queued": ("RequestsQueued", "Maximum", 2, 3),
        "info7375-llm-budget-store-fallback": ("BudgetStoreFallback", "Sum", 0, 1),
    }
    for name, (metric, stat, threshold, periods) in spec.items():
        p = by_name[name]
        ms = metric_of(p)
        assert (ms["Metric"]["MetricName"], ms["Stat"], ms["Period"]) == (metric, stat, 60), name
        assert (p["Threshold"], p["EvaluationPeriods"], p["DatapointsToAlarm"]) == (threshold, periods, periods), name
    for name in spec:
        if name != "info7375-llm-public-alb-p99":
            dims = metric_of(by_name[name])["Metric"]["Dimensions"]
            assert dims == [{"Name": "Service", "Value": "gateway"}]
            assert metric_of(by_name[name])["Metric"]["Namespace"] == "INFO7375/LLM"
    assert all(p["ComparisonOperator"] == "GreaterThanThreshold" and p["TreatMissingData"] == "notBreaching" for p in by_name.values())


def test_alarm_email_is_optional(good):
    assert of_type(good, "AWS::SNS::Subscription") == {}
    with_email = synth(alarm_email="oncall@example.com").to_json()
    subs = list(of_type(with_email, "AWS::SNS::Subscription").values())
    assert len(subs) == 1
    assert subs[0]["Properties"]["Protocol"] == "email"
    assert subs[0]["Properties"]["Endpoint"] == "oncall@example.com"
    assert problems(with_email) == []


def test_dashboard_has_budget_conversation_and_alarm_widgets(good):
    (dash,) = of_type(good, "AWS::CloudWatch::Dashboard").values()
    body = json.dumps(dash["Properties"]["DashboardBody"])
    for text in ("Per-user token budget", "BudgetRejected", "BudgetStoreFallback", "AuthRejected",
                 "Conversations", "ConversationTurnsSaved", "ConversationConflicts", '\\"type\\":\\"alarm\\"'):
        assert text in body, text


def test_outputs(good):
    assert set(EXPECTED_OUTPUTS) <= set(good["Outputs"])


def test_template_and_source_are_ascii(good):
    # Non-ASCII characters in descriptions break deploys; em dashes are banned in names and descriptions.
    json.dumps(good, ensure_ascii=False).encode("ascii")
    with open(os.path.join(CDK_DIR, "stack.py"), encoding="utf-8") as f:
        f.read().encode("ascii")


# ----------------------------------------------------------------------
# Sabotage: the judge must notice each weakening
# ----------------------------------------------------------------------
def _find(t, kind, pred=lambda lid, r: True):
    return next(r for lid, r in of_type(t, kind).items() if pred(lid, r))


def drop_lor(t):
    tg = _find(t, "AWS::ElasticLoadBalancingV2::TargetGroup", lambda lid, r: r["Properties"]["Port"] == 8080)
    tg["Properties"]["TargetGroupAttributes"] = [
        a for a in tg["Properties"]["TargetGroupAttributes"] if a["Key"] != "load_balancing.algorithm.type"
    ]


def redis_open_to_world(t):
    t["Resources"][redis_sg_id(t)]["Properties"]["SecurityGroupIngress"] = [
        {"CidrIp": "0.0.0.0/0", "IpProtocol": "tcp", "FromPort": 6379, "ToPort": 6379}
    ]


def redis_all_ports(t):
    rule = _find(t, "AWS::EC2::SecurityGroupIngress", lambda lid, r: ref_id(r["Properties"]["GroupId"]) == redis_sg_id(t))
    rule["Properties"].update(IpProtocol="-1", FromPort=0, ToPort=65535)


def redis_from_inference(t):
    rule = _find(t, "AWS::EC2::SecurityGroupIngress", lambda lid, r: ref_id(r["Properties"]["GroupId"]) == redis_sg_id(t))
    inf_sg = service_for(t, "Inference")["Properties"]["NetworkConfiguration"]["AwsvpcConfiguration"]["SecurityGroups"][0]
    rule["Properties"]["SourceSecurityGroupId"] = inf_sg


def redis_egress_open(t):
    t["Resources"][redis_sg_id(t)]["Properties"]["SecurityGroupEgress"] = [{"CidrIp": "0.0.0.0/0", "IpProtocol": "-1"}]


def admin_key_plain_env(t):
    _, gw = container(t, "Gateway")
    gw["Secrets"] = [s for s in gw["Secrets"] if s["Name"] != "ADMIN_API_KEY"]
    gw["Environment"].append({"Name": "ADMIN_API_KEY", "Value": "not-a-real-key-0123456789abcdef"})


def secret_value_in_env(t):
    secret = next(iter(of_type(t, "AWS::SecretsManager::Secret")))
    _, gw = container(t, "Gateway")
    gw["Environment"].append({"Name": "LEAKED", "Value": {"Fn::Join": ["", ["{{resolve:secretsmanager:", {"Ref": secret}, ":SecretString:::}}"]]}})


def secret_value_in_output(t):
    # what CfnOutput(value=admin_key.secret_value.unsafe_unwrap()) would render
    secret = next(iter(of_type(t, "AWS::SecretsManager::Secret")))
    t["Outputs"]["AdminKeyValue"] = {"Value": {"Fn::Join": ["", ["{{resolve:secretsmanager:", {"Ref": secret}, ":SecretString:::}}"]]}}


def drop_ttl(t):
    t["Resources"][table_ids(t)["conversations"]]["Properties"].pop("TimeToLiveSpecification")


def keys_table_provisioned(t):
    props = t["Resources"][table_ids(t)["api_keys"]]["Properties"]
    props["BillingMode"] = "PROVISIONED"
    props["ProvisionedThroughput"] = {"ReadCapacityUnits": 5, "WriteCapacityUnits": 5}


def conversations_retained(t):
    t["Resources"][table_ids(t)["conversations"]].update(DeletionPolicy="Retain", UpdateReplacePolicy="Retain")


def drop_redis_host(t):
    _, gw = container(t, "Gateway")
    gw["Environment"] = [e for e in gw["Environment"] if e["Name"] != "REDIS_HOST"]


def redis_host_w6_hack(t):
    # the Week 6 synth-time lookup fell back to "" when it could not reach AWS
    _, gw = container(t, "Gateway")
    next(e for e in gw["Environment"] if e["Name"] == "REDIS_HOST")["Value"] = ""


def slots_total_ignores_count(t):
    _, gw = container(t, "Gateway")
    next(e for e in gw["Environment"] if e["Name"] == "INFERENCE_SLOTS_TOTAL")["Value"] = DEFAULTS["inference_slots"]


def log_retention_forever(t):
    _find(t, "AWS::Logs::LogGroup")["Properties"].pop("RetentionInDays")


def keys_table_writable(t):
    role, keys = gateway_task_role(t), table_ids(t)["api_keys"]
    st = next(s for s in role_statements(t, role) if mentions(s["Resource"], keys) and "dynamodb:GetItem" in as_list(s["Action"]))
    st["Action"] = as_list(st["Action"]) + ["dynamodb:PutItem"]


def keys_table_wildcard_star(t):
    role = gateway_task_role(t)
    policy = _find(t, "AWS::IAM::Policy", lambda lid, r: any(ref_id(x) == role for x in r["Properties"]["Roles"]))
    policy["Properties"]["PolicyDocument"]["Statement"].append({"Effect": "Allow", "Action": "dynamodb:*", "Resource": "*"})


def alarm_without_action(t):
    _find(t, "AWS::CloudWatch::Alarm")["Properties"].pop("AlarmActions")


SABOTAGE = [
    ("round robin instead of LOR", drop_lor, "least_outstanding_requests"),
    ("Redis open to 0.0.0.0/0", redis_open_to_world, "Redis ingress"),
    ("Redis all ports from the gateway", redis_all_ports, "Redis ingress"),
    ("Redis reachable from inference", redis_from_inference, "Redis ingress"),
    ("Redis SG all outbound", redis_egress_open, "allows all outbound"),
    ("ADMIN_API_KEY in plain env", admin_key_plain_env, "ADMIN_API_KEY is a plain environment variable"),
    ("secret value in plain env", secret_value_in_env, "secret VALUE in plain env"),
    ("secret value in an output", secret_value_in_output, "carries secret material"),
    ("conversations TTL dropped", drop_ttl, "no TTL"),
    ("API keys table PROVISIONED", keys_table_provisioned, "not PAY_PER_REQUEST"),
    ("conversations table RETAIN", conversations_retained, "not deleted with the stack"),
    ("REDIS_HOST missing", drop_redis_host, "missing env var REDIS_HOST"),
    ("REDIS_HOST from the W6 synth-time lookup", redis_host_w6_hack, "REDIS_HOST must be"),
    ("INFERENCE_SLOTS_TOTAL ignores inference_count", slots_total_ignores_count, "INFERENCE_SLOTS_TOTAL is"),
    ("log retention never expires", log_retention_forever, "not one week"),
    ("gateway can PutItem on API keys", keys_table_writable, "write actions on the API keys table"),
    ("gateway gets dynamodb:* on *", keys_table_wildcard_star, "write actions on the API keys table"),
    ("alarm without SNS action", alarm_without_action, "does not notify"),
]


@pytest.mark.parametrize("label,mutate,expect", SABOTAGE, ids=[s[0] for s in SABOTAGE])
def test_sabotage_is_noticed(good, label, mutate, expect):
    broken = copy.deepcopy(good)
    mutate(broken)
    found = problems(broken)
    assert any(expect in f for f in found), "{}: not noticed, problems() said {}".format(label, found)
