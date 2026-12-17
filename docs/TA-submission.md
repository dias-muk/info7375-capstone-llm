# Load-test details for the TAs

1. **Public URL:** http://LlmSer-Publi-rmH1LnkcNpD7-1561954449.us-east-1.elb.amazonaws.com
   It runs on **GPU**: ECS Managed Instances, 2 × **g5.xlarge** (one NVIDIA A10G each), Qwen3.5-2B Q4_K_M on llama-server.

2. **Slots:** 16 in total, 8 on each of the 2 inference tasks. The internal ALB routes with least outstanding requests.
   The gateway keeps 2 of the 16 slots for callers with an API key. Anonymous traffic, which includes your Artillery requests, gets **14**. Please measure with `--slots 14`.

3. **`measure_throughput.py` output from this deployment:**

```
Target: http://LlmSer-Publi-rmH1LnkcNpD7-1561954449.us-east-1.elb.amazonaws.com  slots: 14  max_tokens: 200

Phase 1 - one request at a time:
  requests ok / failed      : 3 / 0
  output tokens (median)    : 200
  TTFT ms (median)          : 54
  tokens/s per request (med): 230.4
  seconds per request (med) : 1.0

Phase 2 - 14 requests at once (all slots busy):
  requests ok / failed      : 14 / 0
  output tokens (median)    : 200
  TTFT ms (median)          : 249
  tokens/s per request (med): 105.2
  seconds per request (med) : 2.3

Aggregate tokens/s at full load : 1220.4
Little's Law: max sustainable arrival rate with 14 slots: 6.14 requests/s
```

4. **Test specs:**

| Test | File | duration | arrivalCount | Rate | Compared with capacity (6.1 req/s) |
|---|---|---|---|---|---|
| Collapse | `load-test.yml` | 60 | 1200 | 20 req/s | about 3x above |
| Containment | `load-test-containment.yml` | 240 | 480 | 2 req/s | about a third |

   During the collapse test, expect fast `429` responses with a `Retry-After` header for the requests above capacity, not a growing queue. In-flight work finishes within a few seconds after the test ends.

5. **Credentials:** none. `/v1/chat` accepts the class request without any header.

6. **Team:** Dias Mukhametrakhim, Aakanksha Prashant Chavan
