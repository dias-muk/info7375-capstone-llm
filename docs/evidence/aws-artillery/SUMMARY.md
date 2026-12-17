# Artillery on AWS, 2026-12-13 (same two inference tasks throughout: Xeon 8259CL + Xeon 6975P-C)

Raw outputs: the `*.json` files here (`artillery run --output`).

| Run | Config | 200 | 429 | 5xx | 200 latency median / max | 429 latency median |
|---|---|---|---|---|---|---|
| Class containment | 12 in 240 s, queue 1, idle 60 s | 12 | 0 | 0 | 13.5 s / 16.6 s | - |
| Class collapse | 30 in 60 s, queue 1, idle 60 s | 19 | 10 | 1 x 504 | 21.8 s / 44.1 s | 28 ms |
| Class collapse | 30 in 60 s, queue 0, idle 120 s | 20 | 10 | 0 | 21.4 s / 43.8 s | 31 ms |
| TA collapse (proposed) | 60 in 60 s, queue 0, idle 120 s | 21 | 39 | 0 | 24.6 s / 43.4 s | 29 ms |
| TA containment (proposed) | 24 in 240 s, queue 0, idle 120 s | 24 | 0 | 0 | 13.5 s / 16.6 s | - |

For comparison, the class stack (W12L2, deployment 4) on the class collapse: 10 x 200 and 20 x 504 at 60 s, with
all 30 answers still generated (goodput about one third).

The single 504 in run 2: gateway log shows status 499, TTFT 22.5 s (the request waited in llama-server's queue),
175 of 200 tokens by the 60 s idle timeout. The gateway saw the disconnect and cancelled generation. Fix: admission
queue 0 (admit only as many requests as decode slots), ALB idle timeout 120 s, request deadline 110 s.

Conservation check: CloudWatch `AdmissionRejected` Sum over the period = 59 = 10 + 10 + 39 Artillery 429s.
`ClientDisconnects` = 1 (the run-2 504). No `UpstreamErrors`, no `BudgetStoreFallback`. All 5 alarms OK.

Numbers to give the TAs: capacity about 0.25 requests/s for 200-token answers (measure again on the day);
containment `duration: 240, arrivalCount: 24`; collapse `duration: 60, arrivalCount: 60`
(`load-test/load-test-ta-*.yml`).
