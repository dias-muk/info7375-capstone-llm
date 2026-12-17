"""Measure the two numbers every spec decision depends on.

  1. Single-slot speed: one request alone. Tokens/s and time to first token.
  2. Full-load speed: SLOTS requests at once. Per-request tokens/s drops
     because all slots share the same vCPUs. Aggregate tokens/s is what the
     server can really deliver.

Then it applies Little's Law to your own numbers:
  slots_needed = arrival_rate x avg_seconds_per_request
  max_sustainable_rate = slots / avg_seconds_per_request

Usage:
  python3 scripts/measure_throughput.py --url http://$ALB_DNS --slots 4
"""
import argparse
import asyncio
import os
import statistics
import time

import httpx

PROMPT = (
    "Explain in detail how TCP congestion control works, including slow start, "
    "congestion avoidance, fast retransmit and fast recovery."
)


API_KEY = None


async def one_request(client, url, max_tokens):
    body = {
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "stream": False,
        "user_id": "measure",
    }
    start = time.time()
    headers = {"X-Api-Key": API_KEY} if API_KEY else {}
    resp = await client.post(url + "/v1/chat", json=body, headers=headers)
    wall = time.time() - start
    if resp.status_code != 200:
        return {"ok": False, "status": resp.status_code, "wall": wall}
    data = resp.json()
    return {
        "ok": True,
        "wall": wall,
        "tokens": data.get("output_tokens") or 0,
        "ttft_ms": data.get("ttft_ms") or 0,
        "tps": data.get("tokens_per_second") or 0,
    }


def summarize(label, results):
    ok = [r for r in results if r["ok"]]
    failed = len(results) - len(ok)
    if not ok:
        print("{}: all {} requests failed: {}".format(label, len(results), [r.get("status") for r in results]))
        return None
    walls = [r["wall"] for r in ok]
    print("{}:".format(label))
    print("  requests ok / failed      : {} / {}".format(len(ok), failed))
    print("  output tokens (median)    : {:.0f}".format(statistics.median(r["tokens"] for r in ok)))
    print("  TTFT ms (median)          : {:.0f}".format(statistics.median(r["ttft_ms"] for r in ok)))
    print("  tokens/s per request (med): {:.1f}".format(statistics.median(r["tps"] for r in ok)))
    print("  seconds per request (med) : {:.1f}".format(statistics.median(walls)))
    return ok


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_url = "http://" + os.environ["ALB_DNS"] if os.environ.get("ALB_DNS") else "http://localhost:8000"
    parser.add_argument("--url", default=default_url)
    parser.add_argument("--slots", type=int, required=True, help="the inference_slots value you deployed")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--api-key", default=os.environ.get("MEASURE_API_KEY"),
                        help="measure as a keyed user (anonymous callers get only the anonymous share of slots)")
    args = parser.parse_args()
    global API_KEY
    API_KEY = args.api_key

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
        print("Target: {}  slots: {}  max_tokens: {}\n".format(args.url, args.slots, args.max_tokens))

        print("Warming up (first request may include model page-in)...")
        await one_request(client, args.url, 16)

        single = []
        for _ in range(args.repeats):
            single.append(await one_request(client, args.url, args.max_tokens))
        single_ok = summarize("Phase 1 - one request at a time", single)

        print()
        start = time.time()
        full = await asyncio.gather(
            *[one_request(client, args.url, args.max_tokens) for _ in range(args.slots)]
        )
        elapsed = time.time() - start
        full_ok = summarize("Phase 2 - {} requests at once (all slots busy)".format(args.slots), full)

    if not single_ok or not full_ok:
        return

    total_tokens = sum(r["tokens"] for r in full_ok)
    aggregate = total_tokens / elapsed
    single_tps = statistics.median(r["tps"] for r in single_ok)
    t_full = statistics.median(r["wall"] for r in full_ok)

    print("\nAggregate tokens/s at full load : {:.1f}".format(aggregate))
    print("Single-slot tokens/s            : {:.1f}".format(single_tps))
    print("Scaling efficiency              : {:.0f}% of perfect ({} slots x single)".format(
        100 * aggregate / max(single_tps * args.slots, 0.001), args.slots))

    print("\nLittle's Law with YOUR numbers (seconds per request at full load = {:.1f}s):".format(t_full))
    print("  max sustainable arrival rate with {} slots: {:.2f} requests/s".format(args.slots, args.slots / t_full))
    print("  {:>14}  {:>14}".format("arrivals/s", "slots needed"))
    for rate in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0):
        print("  {:>14.2f}  {:>14.1f}".format(rate, rate * t_full))
    print("\nCaveat: 'slots needed' assumes each slot keeps the full-load speed.")
    print("Adding slots on the same vCPUs makes every request slower, so the")
    print("real number is higher. Re-run with a different inference_slots to see.")


if __name__ == "__main__":
    asyncio.run(main())
