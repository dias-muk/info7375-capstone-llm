"""Everything the TAs asked for, from a fresh deploy, in one run.

  1. Finds the public URL (PublicAlbDns in the cdk outputs file, or ALB_DNS).
  2. Reads /v1/limits: slots deployed and how many an anonymous caller may use.
  3. Sends the TAs' exact class request (no key, max_tokens 200, stream false)
     and requires a 200.
  4. Runs measure_throughput.py against the ALB, as an anonymous caller with
     --slots = the anonymous share (that is what the TAs' traffic gets), and
     checks the Target: line really is the ALB, not localhost.
  5. Derives the two load-test specs from that measurement and prints the
     message for the TAs. Saves everything to the evidence folder.

Usage, from capstone-llm-serving/ after `cdk deploy --outputs-file outputs.json`:
  python3 scripts/ta_handoff.py --outputs cdk/outputs.json
  python3 scripts/ta_handoff.py --url http://localhost:8000      # rehearsal against the local stack
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time

import httpx

TEAM = ["Dias Mukhametrakhim", "Aakanksha Chavan"]
COLLAPSE_FACTOR = 3.0      # collapse arrives at >= 3x the max sustainable rate
CONTAIN_FACTOR = 0.35      # containment stays at <= 35% of it
CLASS_REQUEST = {"messages": [{"role": "user", "content": "What is a load balancer? Answer in two sentences."}],
                 "max_tokens": 200, "stream": False, "user_id": "artillery"}
HERE = os.path.dirname(os.path.abspath(__file__))


def find_url(args):
    if args.url:
        return args.url.rstrip("/")
    if args.outputs:
        data = json.load(open(args.outputs))
        for stack in data.values():
            for k, v in stack.items():
                if k.startswith("PublicAlbDns"):
                    return "http://" + v
        sys.exit("No PublicAlbDns in " + args.outputs)
    if os.environ.get("ALB_DNS"):
        return "http://" + os.environ["ALB_DNS"]
    sys.exit("Give --outputs cdk/outputs.json, --url, or set ALB_DNS")


YML_DIR = os.path.join(HERE, "..", "load-test")


def write_ta_yml(name, kind, n, duration, rate, secs, anon, hardware):
    """Rewrite the header comment and arrivalCount of a TA load-test file so it always
    matches the latest measurement (the plan: files calibrated from our own run)."""
    path = os.path.join(YML_DIR, name)
    body = open(path).read()
    cfg = body[body.index("config:"):]
    cfg, hits = re.subn(r"arrivalCount: \d+", "arrivalCount: {}".format(n), cfg)
    if hits != 1 or "duration: {}".format(duration) not in cfg:
        sys.exit("{}: expected one arrivalCount and duration {}".format(name, duration))
    per_s = n / duration
    if kind == "collapse":
        what = ("COLLAPSE test for the TAs: {n} arrivals in {d} s = {r:.2f} requests/s, {x:.1f}x our capacity.\n"
                "# Little's Law: {r:.2f}/s x {sec:.1f} s = {need:.0f} slots needed; anonymous traffic gets {anon}.\n"
                "# Expect: the requests that fit get 200, the rest 429 in milliseconds, zero 5xx.\n"
                "# After it drains (/v1/limits in_flight 0), one normal request must return 200.")
        what = what.format(n=n, d=duration, r=per_s, x=per_s / rate, sec=secs, need=per_s * secs, anon=anon)
    else:
        what = ("CONTAINMENT test for the TAs: {n} arrivals in {d} s = {r:.3f} requests/s, {x:.0f}% of our capacity.\n"
                "# Little's Law: {r:.3f}/s x {sec:.1f} s = about {busy:.1f} of {anon} anonymous slots busy.\n"
                "# Expect: every request 200, no 429, no 5xx.")
        what = what.format(n=n, d=duration, r=per_s, x=100 * per_s / rate, sec=secs, busy=per_s * secs, anon=anon)
    head = ("# {what}\n#\n"
            "# Calibrated by scripts/ta_handoff.py from measure_throughput.py on {day}:\n"
            "#   {hw}\n"
            "#   {anon} anonymous slots, {sec:.1f} s per 200-token answer at full load\n"
            "#   max sustainable rate = {anon} / {sec:.1f} s = {rate:.2f} requests/s\n"
            "# Re-run scripts/ta_handoff.py after any deploy change; it rewrites this file.\n#\n"
            "# Run: artillery run --target http://$ALB_DNS load-test/{name}\n").format(
        what=what, day=time.strftime("%Y-%m-%d"), hw=hardware, anon=anon, sec=secs, rate=rate, name=name)
    open(path, "w").write(head + cfg)
    return os.path.abspath(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs")
    p.add_argument("--url")
    p.add_argument("--tasks", type=int, default=2, help="inference tasks deployed (inference_count)")
    p.add_argument("--hardware", default="CPU (AWS Fargate, 4 vCPU per inference task)")
    p.add_argument("--no-yml", action="store_true", help="do not rewrite load-test/load-test-ta-*.yml")
    p.add_argument("--save-dir", default=os.path.join(HERE, "..", "..", "evidence",
                                                     "ta-handoff-" + time.strftime("%Y-%m-%d")))
    args = p.parse_args()
    url = find_url(args)
    os.makedirs(args.save_dir, exist_ok=True)
    print("Target URL:", url)

    # 2. limits
    limits = httpx.get(url + "/v1/limits", timeout=15).json()
    slots, anon = limits["inference_slots_total"], limits["anonymous_limit"]
    print("Slots deployed: {}  (admission limit {}, anonymous share {}, reserved for API keys {})".format(
        slots, limits["admission_limit"], anon, limits["keyed_reserved_slots"]))

    # 3. the TAs' exact request
    t0 = time.time()
    r = httpx.post(url + "/v1/chat", json=CLASS_REQUEST, timeout=180)
    took = time.time() - t0
    if r.status_code != 200:
        sys.exit("Class request FAILED: HTTP {} {}".format(r.status_code, r.text[:300]))
    body = r.json()
    print("Class request: HTTP 200 in {:.1f} s, {} output tokens".format(took, body.get("output_tokens", "?")))

    # 4. measure as the TAs' traffic sees it (anonymous, anonymous share of slots)
    env = dict(os.environ)
    env.pop("MEASURE_API_KEY", None)
    cmd = [sys.executable, os.path.join(HERE, "measure_throughput.py"), "--url", url, "--slots", str(anon)]
    print("\nRunning:", " ".join(cmd[1:]), "(about 2 minutes)")
    run = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=900)
    out = run.stdout
    open(os.path.join(args.save_dir, "measure_throughput.txt"), "w").write(out)
    if run.returncode != 0 or "max sustainable arrival rate" not in out:
        sys.exit("measure_throughput.py did not finish (exit {}). Last lines:\n{}\n{}".format(
            run.returncode, out[-600:], (run.stderr or "")[-600:]))
    target = re.search(r"^Target: (\S+)", out, re.M)
    if not target or target.group(1).rstrip("/") != url:
        sys.exit("Target line is {!r}, expected {}: measurement is not against the deploy".format(
            target and target.group(1), url))
    rate = float(re.search(r"max sustainable arrival rate with \d+ slots: ([0-9.]+)", out).group(1))
    failed = re.search(r"Phase 2.*?requests ok / failed\s*: (\d+) / (\d+)", out, re.S)
    if failed and int(failed.group(2)):
        sys.exit("Phase 2 had {} failed requests: see measure_throughput.txt".format(failed.group(2)))
    print(out)

    # 5. specs
    collapse_n = max(60, math.ceil(rate * COLLAPSE_FACTOR * 60))
    contain_n = max(6, math.floor(rate * CONTAIN_FACTOR * 240))
    msg = """Public URL: {url}
Hardware: {hw}
Slots: {slots} decode slots deployed ({tasks} inference task(s) x {per}). Requests without an API key, like
  Artillery's, may use {anon} of them; {res} are reserved for API-key users. Please measure with
  --slots {anon} (or our numbers below), since an anonymous --slots {slots} run gets 429 for {res} of its requests.

measure_throughput.py output (Target line = our ALB):
{out}
Load-test specs (max sustainable rate measured above: {rate:.2f} requests/s):
  load-test.yml (collapse):                duration 60,  arrivalCount {cn}  ({cr:.2f}/s, {cx:.1f}x capacity)
  load-test-containment.yml (containment): duration 240, arrivalCount {kn}  ({kr:.3f}/s, {kx:.0f}% of capacity)

Credentials: none. /v1/chat needs no header; an X-Api-Key is optional.
Team: {team}
""".format(url=url, hw=args.hardware, slots=slots, tasks=args.tasks, per=slots // args.tasks, anon=anon,
           res=limits["keyed_reserved_slots"], out=out.strip(), rate=rate,
           cn=collapse_n, cr=collapse_n / 60, cx=collapse_n / 60 / rate,
           kn=contain_n, kr=contain_n / 240, kx=100 * contain_n / 240 / rate, team=", ".join(TEAM))
    if not args.no_yml:
        secs = float(re.search(r"seconds per request at full load = ([0-9.]+)s", out).group(1))
        for name, kind, n, d in (("load-test-ta-collapse.yml", "collapse", collapse_n, 60),
                                 ("load-test-ta-containment.yml", "containment", contain_n, 240)):
            print("updated", write_ta_yml(name, kind, n, d, rate, secs, anon, args.hardware))
    path = os.path.join(args.save_dir, "message-for-tas.txt")
    open(path, "w").write(msg)
    print("=" * 72 + "\nMESSAGE FOR THE TAs (saved to {})\n".format(os.path.abspath(path)) + "=" * 72)
    print(msg)


if __name__ == "__main__":
    main()
