# AWS checks, 2026-12-13 (account study, us-east-1)

Stack LlmServingStack, 2 inference tasks (4 vCPU, 8 GB, 4 slots each) behind an internal ALB with
least outstanding requests routing, 1 gateway task, ElastiCache Redis (one-node replication group),
DynamoDB tables for API keys and conversations.

## Deploys
- First deploy: CREATE_COMPLETE after 3,826 s. About 55 minutes of it were ECS restarting the
  gateway: CfnCacheCluster's RedisEndpoint.Address/Port reached the task environment EMPTY
  (int('') crash), although the stack Output showed the address later. W6 warned about exactly
  this. Unblocked by registering a task revision with the real endpoint.
- Fix deploy (Redis as CfnReplicationGroup, PrimaryEndPoint GetAtt; gateway tolerates an empty
  REDIS_PORT): UPDATE_COMPLETE after 665 s; task definition :3 carries the real endpoint; logs
  show "budget_store": "redis".

## Inference hardware (ECS Exec, /proc/cpuinfo)
| Task | CPU | Notes |
|---|---|---|
| 106533966c74... | Intel Xeon Platinum 8259CL (Cascade Lake, 2019) | avx512f; slowest CPU in the class measurements |
| d2880b167170... | Intel Xeon 6975P-C (Granite Rapids, 2024) | avx512f + amx_tile |

## Smoke tests
| Check | Result |
|---|---|
| Class Artillery request (no key) | 200, 24 tokens in 1.8 s, `RateLimit-Policy: "tokens";q=8000;w=60` |
| Stream | delta events, then done |
| /debug/slots without key | 403; /debug/metrics 200 |
| Key created in the AWS table, keyed request | 200; forged key 401 |
| Conversation conv-aws-0001 | turn 1 answered "Your name is **Dias**." |
| 12 concurrent requests (admission limit 9) | 9 x 200, 3 x 429 in 75 ms; slowest 200 in 43 s (below the 60 s ALB idle timeout) |

## Throughput (scripts/measure_throughput.py --slots 8): see aws-2026-12-13-measure-8slots.txt
Single request 12.7 tokens/s, 15.9 s per 200-token answer; 8 at once 7.3 tokens/s each, 31.9 s;
aggregate 36.8 tokens/s; max sustainable rate 0.25 requests/s (class single task: 0.10-0.17).
