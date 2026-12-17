# AWS run, 2026-12-15: latest build (reserved slots, Idempotency-Key, /v1/usage), Scenarios B and C

Stack deployed in 409 s on the first try (Redis as a one-node replication group). Context 16384
(4,096 tokens per slot, as in the class Scenario B). Inference tasks: AMD EPYC 9R14 and Intel Xeon 8259CL.

## Capacity (scripts/measure_throughput.py)
| Caller | Slots | Single request | Full load | Aggregate | Max sustainable |
|---|---|---|---|---|---|
| With API key | 8 | 12.8 tok/s, 16.2 s | 6.7 tok/s, 34.2 s | 36.1 tok/s | 0.23 req/s |
| Anonymous (the TAs' Artillery) | 6 | 16.5 tok/s, 12.3 s | 7.6 tok/s, 29.4 s | 31.4 tok/s | 0.20 req/s |

## Scenario B: long prompts from one keyed user during the TA containment test
Containment 24 short requests in 240 s (anonymous). Scenario: same test, plus 6 unique prompts of about
2,890 tokens (64-token answers) from user "attacker" (3,000 tokens/min budget), one every 10 s, starting at 30 s.

| Short requests | Baseline | With long prompts | Change | Class (W12L2) change |
|---|---|---|---|---|
| Answered | 24 of 24 | 22 of 24 (2 x 429 in 27 ms: anonymous share full) | | 12 of 12 |
| Median | 12.5 s | 13.2 s | 1.06x | 3.5x (15.5 -> 54.7 s) |
| Mean | 14.0 s | 23.6 s | 1.7x | 3.6x |
| p95 | 16.5 s | 57.0 s | 3.5x | 5.5x |
| Max | 16.6 s | 80.2 s | 4.8x | 6.6x |

Long prompts: 3 x 200 (TTFT 22.6 / 23.5 / 53.6 s) and 3 x 429 in 0.1 s from the token budget
(`used 2992 of 3000, asked 1496`). The class stack admitted all 6. The token budget halved the
attacker's load and kept the median almost unchanged; the tail still grows, because an admitted long
prefill shares the CPU with everyone (llama-server has no chunked-prefill control here).
With the default context (8192, 2,048 per slot) these prompts get an immediate 413 from the gatekeeper.

Files: b-baseline-containment.json, b-scenario-containment.json, b-scenario-long-prompts.txt.

## Scenario C: ALB idle timeout 15 s, then our default 120 s
| Request (512-token essay) | Idle 15 s | Idle 120 s | Class (W12L2), idle 15 s |
|---|---|---|---|
| Non-stream #1 | 504 at 15.2 s; gateway 499, generation stopped at 182 tokens | 200 in 31.7 s | 504 at 15.1 s; generation ran on to 512 tokens |
| Non-stream #2 | 504 at 15.1 s; stopped at 191 tokens | 200 in 31.5 s | 504 at 15.1 s; ran on to 512 tokens |
| Stream #1 | 200, 40.4 s | 200, 40.3 s | 200, 35.1 s (12 s slower than #2: abandoned work in the background) |
| Stream #2 | 200, 40.4 s | 200, 40.6 s | 200, 23.0 s |

Requests in flight (polled every second) dropped to 0 the moment each 504 happened (c-inflight-idle15.txt).
Our two streams took the same time, so no abandoned generation slowed them.

Files: c-run-idle15.txt, c-inflight-idle15.txt, c-run-idle120.txt.
