# INFO 7375 Final Project: Capstone LLM

**Team:** Dias Mukhametrakhim (serving and gateway) · Aakanksha Prashant Chavan (state, infrastructure and UI)

Qwen3.5-2B on AWS behind a gateway that answers fast, refuses with a fast 429 when it is full, and keeps
standing through the TA load test. Built on the W12 capstone repo, using only W1 to W12 material.

| Where | What |
|---|---|
| `services/gateway/` | FastAPI gateway: admission control, reserved slots, gatekeeper, deadline and cancel, safety filter, API keys, token budget (Redis), conversations (DynamoDB), Idempotency-Key, `/v1/usage`, cross-chat memory for API-key users (`/v1/memory`), chat UI at `GET /` (sidebar with history search, live capacity panel, token budget ring, Break A to D buttons, light and dark theme; `static/classic.html` keeps the earlier page) |
| `cdk/stack.py` | One CDK stack: VPC, two ALBs (internal one uses least outstanding requests), ECS services with circuit breaker, ElastiCache Redis, DynamoDB, Secrets Manager, 5 alarms + SNS, dashboard; GPU option on ECS Managed Instances |
| `cdk/tests/`, `services/gateway/tests/` | 31 CDK assertion tests (with sabotage cases) and 110 gateway tests |
| `load-test/` | `load-test.yml` (collapse: 1200 in 60 s) and `load-test-containment.yml` (480 in 240 s) hold our submitted GPU specs; `load-test-ta-*.yml` are the CPU-deploy specs |
| `scripts/` | `measure_throughput.py`, `ta_handoff.py` (measures a fresh deploy and writes the TA message and specs), `break_scenarios.py`, `api_keys.py`, `summarize_artillery.py` |
| `docs/` | `TA-submission.md` (what we sent the TAs), the project plan PDF, and `evidence/` with every measurement and load-test result |

### Deploy

```bash
cd cdk && pip install -r requirements.txt
cdk deploy
```

`cdk/cdk.json` sets the deployed design: GPU inference (`inference_gpu=true`, 2 × g5.xlarge with an NVIDIA A10G),
8 slots per task, context 32768, anonymous budget 150000 tokens per minute. It also names the S3 bucket that holds
the model (`model_bucket`); change it to your own bucket in another account. CPU fallback (Fargate, no GPU quota needed):

```bash
cdk deploy -c inference_gpu=false -c inference_slots=4 -c inference_ctx=16384 -c anon_tokens_per_min=8000
```

The public ALB is named `design-claude` (override with `-c public_alb_name=...`), so the URL reads `http://design-claude-<id>.us-east-1.elb.amazonaws.com`. After a deploy, `python3 scripts/ta_handoff.py --outputs cdk/outputs.json --hardware "GPU (2 x g5.xlarge, NVIDIA A10G)"` measures it and prints the message for the TAs (deploy with `cdk deploy --outputs-file outputs.json`).

Switching between two GPU instance types needs a CPU deploy in between: the account's G-instance quota (8 vCPU)
fits only two hosts at a time.

### Results (December 17, 2026, on AWS)

| Run | CPU (6 anonymous slots, 0.20 req/s) | GPU (14 anonymous slots, 6.1 req/s) |
|---|---|---|
| Collapse | 60 in 60 s: 16 × 200, 44 × 429, 0 × 5xx | 1200 in 60 s: 355 × 200, 845 × 429, 0 × 5xx |
| Containment | 24 in 240 s: 24 of 24 × 200 | 480 in 240 s: 480 of 480 × 200, p95 1.6 s |

Details: `docs/evidence/aws-2026-12-17/SUMMARY.md`.

---

## Original W12 README

### INFO7375 Capstone Core: LLM Serving ("Design Claude")

This repo is the working core of the capstone. It serves a small language
model (Qwen3.5-2B, Q4_K_M GGUF) with llama.cpp on CPU in ECS Fargate, behind
a FastAPI gateway. Students design and build everything a real assistant
needs around it: token-based rate limiting, admission control, safety,
conversation storage, observability, and scaling.

## Architecture

```
                         +---------------------------------------------+
                         |  VPC (2 AZ, 1 NAT)                          |
                         |                                             |
  client                 |  +----------+        +-------------------+  |
  (curl / Artillery) --->|  | public   | :80    | Gateway (Fargate) |  |
                         |  | ALB      |------->| FastAPI :8000     |  |
                         |  +----------+        | - RateLimiter hook|  |
                         |                      | - SafetyFilter    |  |
                         |                      | - EMF metrics     |  |
                         |                      +---------+---------+  |
                         |                                |            |
                         |                      +---------v---------+  |
                         |                      | internal ALB :8080|  |
                         |                      +---------+---------+  |
                         |                                |            |
                         |   +----------------------------v---------+  |
                         |   | Inference task (Fargate, 4 vCPU)     |  |
                         |   |  1. ModelFetcher (init container)    |  |
                         |   |     S3 -> /models/model.gguf         |  |
                         |   |  2. llama-server :8080               |  |
                         |   |     --parallel N slots, --metrics    |  |
                         |   +--------------------------------------+  |
                         +---------------------------------------------+
                                        ^
          S3 model bucket --------------+   (outside the stack, survives destroy)
```

## Request path

1. Rate limiter hook (allows everything; designing it is your job).
2. Input safety filter (off, or a deliberately naive keyword filter).
3. Gateway streams from llama-server, always, so time to first token (TTFT)
   is measured even when the client asked for a non-streaming answer.
4. Output safety filter runs as text accumulates.
5. Metrics go to CloudWatch through Embedded Metric Format log lines.

What the core does NOT do: limit how many requests it accepts, or limit how
many tokens one request may ask for.

The API is stateless: the client sends the whole conversation every time,
like the real Claude Messages API.

```
POST /v1/chat
{"messages":[{"role":"user","content":"hi"}], "max_tokens":200,
 "stream":false, "user_id":"alice"}

-> {"text":"...", "output_tokens":42, "ttft_ms":310.5, "total_ms":3120.0,
    "tokens_per_second":14.9, "thinking_tokens":0, "blocked":false}
```

With `"stream": true` the gateway returns server-sent events:
`{"type":"delta","text":...}` repeated, then `{"type":"done",...}` or
`{"type":"error",...}`.

Debug endpoints (exposed on purpose; whether they should be is a spec
question): `/debug/config`, `/debug/slots`, `/debug/metrics`.

## The one formula for this week

```
slots_needed          = arrival_rate x seconds_per_request
max_sustainable_rate  = slots / seconds_per_request
```

Same as the Week 4 connection pool rule, with generation time instead of
query time. One request holds one slot for its whole generation. One
difference from a DB pool: busy slots share the same vCPUs, so adding slots
makes each request slower. Measure both effects with
`scripts/measure_throughput.py`.

## Comparison with Week 4

| Property | Week 4 Microservices | Capstone LLM Serving |
|---|---|---|
| Scarce resource | DB connections in a shared pool | Decode slots and vCPUs in llama-server |
| Cost of one request | ~10-100 ms of a connection | ~5-30 s of a slot (measure yours) |
| Load test rates | 100/s collapse, 20/s containment | ~2/s collapse, ~0.3/s containment |
| Unit of rate limiting | Requests | Tokens (one request can be 50 or 5,000) |
| Primary instrument | Internal ALB latency per service | Slots busy vs queued, TTFT p99 |
| Timeout risk | Long timeouts hold connections | ALB idle timeout cuts silent responses |
| Cold start | Seconds (small image) | Model download + load before healthy |
| Failure that stays up but is wrong | Payment 402s | Safety filter bypass |

## Repo layout

```
cdk/                 app.py, stack.py (all SPEC values, overridable with -c)
services/gateway/    FastAPI gateway (rate limiter hook, safety Strategy)
services/inference/  llama.cpp llama-server image + entrypoint
services/model_fetcher/  init container, S3 -> task volume
scripts/seed.py      upload the model to S3
scripts/measure_throughput.py  single-slot vs full-load tokens/s, Little's Law
scripts/break_scenarios.py     Break phase CLI (A-D, bonus E-F)
load-test/           load-test.yml (collapse), load-test-containment.yml
docker-compose.yml   local gateway (+ optional emulated inference)
LOCAL_SETUP.md       install llama.cpp, get or quantize the model, run locally
RUNBOOK.md           every command from model download to teardown
ASSIGNMENT.md        student assignment (Parts 1-4, capstone extensions)
```

## Final project: level 1 gateway changes

Everything below lives in `services/gateway/` (`policies.py` holds the logic,
`main.py` the routes) plus a few new SPEC values in `cdk/stack.py`.

| Change | What a client sees |
|---|---|
| Admission control: in flight <= slots x inference tasks + `admission_queue` | `429` with `Retry-After` in about 1 ms instead of a `504` after 60 s |
| Gatekeeper: `max_tokens` ceiling (`max_tokens_cap`) | answer budget clamped, header `X-Max-Tokens-Clamped: 1500->512` |
| Gatekeeper: prompt must fit one decode slot (exact count via `/tokenize` only when needed) | answer budget shrunk to fit, or `413` |
| Deadline (`request_deadline_s`) and cancel on client disconnect | llama-server frees the slot within about 0.5 s of the client leaving |
| Safety: secret out of the prompt (`secret_in_prompt=false`), `strict` filter (normalized input and output, acrostic check), held-back stream tail, fail closed | Scenario D leaks 0 of 36 attempts locally (class gateway: 3 of 12 plain, 10 of 12 streamed) |
| `/debug/slots` and `/debug/config` need `X-Admin-Key` (Secrets Manager); `/debug/metrics` stays open | `403` without the key |
| `X-Request-ID` on every response and log line; `GET /v1/limits` publishes the contract | |

The TAs' Artillery request (`POST /v1/chat`, no auth header, `user_id` in the
body) is unchanged and still returns `200`.

```bash
# unit and route tests (no network, no model)
python3 -m pip install -r services/gateway/requirements.txt -r services/gateway/requirements-dev.txt
python3 -m pytest -q services/gateway/tests

# Scenario D, including attacks that avoid the input blocklists, and streamed
ALB_DNS=127.0.0.1:8000 python3 scripts/break_scenarios.py run D --rephrased --stream

# admin key on AWS (run it yourself; the value never goes into code or outputs)
aws secretsmanager get-secret-value --secret-id "$(get_out AdminKeySecretArn)" \
  --query SecretString --output text
```

## Final project: level 2 (identity, token budget, conversations, alarms)

| Change | Where | What a client sees |
|---|---|---|
| Identity from `X-Api-Key` (SHA-256 hashes in DynamoDB); no key = shared anonymous pool | `repositories.py`, `scripts/api_keys.py` | unknown key: `401`; the body's `user_id` is only a log label, so rotating it buys nothing |
| Per-user token budget in ElastiCache Redis: reserve prompt estimate + `max_tokens`, refund the unused part after | `policies.py` `TokenBudget`, `stores.py` | `429 rate_limited` with `Retry-After` and `RateLimit-Policy`; `X-RateLimit-Remaining` on success |
| Redis unreachable: per-task share of the limit, circuit open for 5 s | `stores.py` `FallbackBudgetStore` | requests keep working; alarm `budget-store-fallback` fires |
| Conversations in DynamoDB: send `conversation_id` + one new user message; the server keeps the history; a turn is claimed before generation and deleted if it fails | `repositories.py` `ConversationRepository` | `turn`, `saved` in the answer; forged history `400`; a concurrent turn `409` |
| Two inference tasks behind the internal ALB with least outstanding requests routing | `cdk/stack.py` | about twice the capacity |
| Five alarms on an SNS topic, budget and conversation panels | `cdk/stack.py` | |

```bash
# tests
python3 -m pytest -q services/gateway/tests       # 75: policies, budget, moto repositories, routes
(cd cdk && python3 -m pytest -q tests)             # 27: stack rules + sabotage cases

# local stack: native llama-server on :8080, then
docker compose up --build -d                       # gateway + Redis + DynamoDB Local
python3 scripts/api_keys.py create --user alice --table llm-api-keys --endpoint http://127.0.0.1:8008

# a conversation
curl -s http://127.0.0.1:8000/v1/chat -H 'Content-Type: application/json' -H "X-Api-Key: $KEY" \
  -d '{"conversation_id":"conv-demo-0001","messages":[{"role":"user","content":"Hi, I am Dias."}],"max_tokens":60}'
```

## Chat UI

`GET /` on the public ALB serves `services/gateway/static/index.html`: plain HTML + JS, no build step.

- Chat with streamed answers (`POST /v1/chat`, `stream: true`), per-answer tokens, time to first token,
  tokens/s, and the `X-RateLimit-Remaining` budget.
- With an API key the server keeps the conversation (`conversation_id`); without one the browser keeps
  the history and uses the anonymous pool, like the TAs' Artillery.
- "System right now" polls `/v1/limits` and `/debug/metrics` every 2 s: requests in flight against the
  admission limit, llama-server busy and queued slots, ceilings and budgets.
- "Overload demo" fires N short requests at once and colours each one: 200 answered, 429 refused in
  milliseconds, 5xx. Locally (4 slots) a burst of 20 gave 4 x 200 and 16 x 429 in 54 ms.
- Model text is HTML-escaped before `**bold**` and `` `code` `` are rendered.

## Final project: extra features (2026-12-14)

| Feature | What a client sees | Course anchor |
|---|---|---|
| Reserved slots for API keys (`keyed_reserved_slots`, default 2) | Callers without a key share at most `limit - 2` slots; past that they get `429` with a detail that keyed requests can still use the reserved slots. A keyed request is served even while anonymous traffic floods the gateway | W4 bulkhead, W10 lesson 3 |
| `Idempotency-Key` on `POST /v1/chat` (stream: false) | A retry of a finished request is replayed from Redis (`Idempotent-Replayed: true`, no new generation, no new charge); the same key with another body is `422`; a key still running is `409` with `Retry-After`; a refused or failed request frees its key | W7L1, W11 |
| `GET /v1/usage` | The caller's current budget window (used, remaining, resets in) and today's tokens and requests | W10 per-token billing |

Local check with the real model (4 slots, 2 reserved): 6 anonymous requests at once -> 2 x 200 and 4 x 429 in 9 ms,
while a keyed request got 200 in 0.29 s; an idempotent retry was replayed in 2.5 ms. Tests: gateway 89, stack 27.
`scripts/measure_throughput.py --api-key KEY` measures all slots (anonymous callers only reach the anonymous share).
