import json, sys
a = json.load(open(sys.argv[1]))["aggregate"]
c = {k: v for k, v in a["counters"].items() if k.startswith(("http.codes", "errors"))}
print(c, "sent:", a["counters"].get("http.requests"))
for k in ("http.response_time.2xx", "http.response_time.4xx", "http.response_time.5xx"):
    v = a["summaries"].get(k)
    if v:
        print("  {:<24} n={:<3} min={:<7} median={:<8} mean={:<8} p95={:<8} max={}".format(k, v["count"], v["min"], v["median"], round(v["mean"]), v["p95"], v["max"]))
