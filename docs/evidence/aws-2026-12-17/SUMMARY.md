# AWS rehearsal, 2026-12-17 (CPU deploy, 8 slots, 6 anonymous)

URL: http://LlmSer-Publi-rmH1LnkcNpD7-1561954449.us-east-1.elb.amazonaws.com (ctx 16384)

- Class request (POST /v1/chat, max_tokens 200, stream false): 200 in 13.0 s, 200 tokens.
- measure_throughput.py --slots 6 (anonymous): single 13.1 tok/s, 15.5 s; 6 at once 30.3 s, aggregate 30.7 tok/s; max sustainable 0.20 req/s. File: measure-anonymous-6slots.txt
- Collapse (load-test-ta-collapse.yml, 60 in 60 s = 1 req/s): 16 x 200 + 44 x 429, 0 x 5xx. 429 median 30 ms (max 99 ms); 200 median 21.8 s, max 39.1 s.
- After 90 s drain, one normal request: 200 in 15.9 s.
- Containment (load-test-ta-containment.yml, 24 in 240 s = 0.10 req/s): 24 x 200, median 12.7 s, p95 15.8 s, max 16.0 s.
Raw: collapse.json / containment.json (+ .log).

## GPU deploy (2 x g5.xlarge, NVIDIA A10G, 8 slots each, 14 anonymous), same day

- T4 first (g4dn.xlarge): requests sometimes hung 110 s (504) or had 6 s TTFT. Cause: the llama.cpp server-cuda image ships only PTX for sm_75, so the driver JIT-compiled kernels mid-request. A10G (sm_86) has real SASS in the image.
- measure_throughput.py --slots 14: single 230 tok/s, 1.0 s, TTFT 54 ms; 14 at once 2.3 s, aggregate 1220 tok/s; max sustainable 6.14 req/s. File: measure-gpu-g5-anonymous-14slots.txt
- Collapse (load-test-ta-gpu-collapse.yml, 1200 in 60 s = 20 req/s): 355 x 200 + 845 x 429, 0 x 5xx. 429 median 29 ms; 200 median 2.5 s, max 3.0 s.
- After 60 s drain, one normal request: 200 in 0.8 s.
- Containment (load-test-ta-gpu-containment.yml, 480 in 240 s = 2 req/s): 480 x 200, median 0.9 s, p95 1.56 s, max 3.45 s.
Raw: gpu-collapse.json / gpu-containment.json (+ .log). UI screenshot: ui-gpu-screenshot.jpg
