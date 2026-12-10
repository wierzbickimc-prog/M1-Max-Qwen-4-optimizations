#!/usr/bin/env python3
"""Replay a multi-turn, tool-using agent conversation against splash_ab.py configurations.

Each turn sends the whole conversation again, as OpenCode does: the earlier replies
(content and tool calls, without their reasoning) and canned tool results. The
server's Done line gives each turn's TTFT and how much of the prompt came from
cache or had to be prefilled again.
"""

import argparse
import contextlib
import datetime as dt
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import time
import urllib.request

import splash_ab as ab

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a text file from the workspace.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                       "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "run_tests", "description": "Run the project's test suite and return its output.",
        "parameters": {"type": "object", "properties": {"target": {"type": "string"}},
                       "required": ["target"]}}},
]
SYSTEM = ("You are a coding agent working in a Python repository. Use the tools when you need "
          "file contents or test results; otherwise answer directly and concisely.")
FOLLOW_UPS = [
    "Write validate_report to report_check.py and run the tests for it.",
    "The test for duplicate fields fails with KeyError on line 41. Fix the function.",
    "Add a test for an empty string and for trailing whitespace, then run the tests again.",
    "Summarize what you changed in three bullet points.",
    "Now also accept lowercase record IDs and explain any risk that introduces.",
]
DONE = re.compile(r"Done · request .*?input ([\d,]+)(?: · cached ([\d,]+))?(?: · deduplicated ([\d,]+))?"
                  r".*?TTFT ([\d.]+)s · ([\d.]+) tok/s")


def tool_result(call):
    name = call["function"]["name"]
    if name == "run_tests":
        return "collected 9 items\n\ntest_report_check.py ........F\nFAILED test_duplicate_fields - KeyError: 'status'\n1 failed, 8 passed in 0.21s"
    return "# report_check.py\nfrom typing import Dict\n\ndef validate_report(text: str) -> Dict[str, str]:\n    ...\n"


def chat(model, messages, max_tokens):
    payload = {"model": model, "messages": messages, "tools": TOOLS, "max_tokens": max_tokens}
    req = urllib.request.Request(f"http://127.0.0.1:{ab.PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with ab.HTTP.open(req, timeout=900) as r:
        return json.load(r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--label", default="agent")
    args = parser.parse_args()
    named, places, entry = ab.configs("qwen4-splash-mlx")
    ledger = (ab.ROOT / ".local/qwen4/ledger-lookup.txt").read_text().strip()
    out = ab.ROOT / "results" / f"{dt.datetime.now():%Y%m%d-%H%M%S}-{args.label}"
    out.mkdir(parents=True)
    (out / "settings.json").write_text(json.dumps({"configs": {k: named[k] for k in args.configs},
                                                   "follow_ups": FOLLOW_UPS, "tools": TOOLS}, indent=2))
    print(f"Saving to {out}", flush=True)
    env = dict(os.environ, **entry.get("env", {}))
    rows = []
    with (out / "results.jsonl").open("w") as records:
        for rnd in range(1, args.rounds + 1):
            for name in (args.configs if rnd % 2 else list(reversed(args.configs))):
                log_path = out / f"round-{rnd}-{name}.log"
                cwd, extra = places[name]
                with log_path.open("w") as log:
                    proc = subprocess.Popen(named[name], cwd=cwd, env={**env, **extra}, stdout=log,
                                            stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    ab.wait_ready(proc, entry["served_model"])
                    print(f"round {rnd} {name}", flush=True)
                    messages = [{"role": "system", "content": SYSTEM},
                                {"role": "user", "content": ledger}]
                    users = iter(FOLLOW_UPS)
                    for turn in range(14):
                        offset = len(log_path.read_text(errors="replace"))
                        reply = chat(entry["served_model"], messages, args.max_tokens)
                        time.sleep(0.3)
                        found = DONE.findall(log_path.read_text(errors="replace")[offset:])
                        msg = reply["choices"][0]["message"]
                        calls = msg.get("tool_calls") or []
                        if found:
                            inp, cached, dedup, ttft, tps = found[-1]
                            num = lambda v: int(v.replace(",", "")) if v else 0
                            row = {"round": rnd, "config": name, "turn": turn, "input": num(inp),
                                   "cached": num(cached), "deduplicated": num(dedup),
                                   "ttft_s": float(ttft), "tok_s": float(tps),
                                   "output": reply["usage"]["completion_tokens"], "tool_calls": len(calls)}
                            rows.append(row)
                            records.write(json.dumps(row) + "\n")
                            records.flush()
                            print(f"  turn {turn:2} input {row['input']:6} cached {row['cached']:6} "
                                  f"dedup {row['deduplicated']:5} TTFT {row['ttft_s']:5.2f}s "
                                  f"{row['tok_s']:5.1f} tok/s calls {len(calls)}", flush=True)
                        kept = {"role": "assistant", "content": msg.get("content") or ""}
                        if calls:
                            kept["tool_calls"] = calls
                        messages.append(kept)
                        if calls:
                            for call in calls:
                                messages.append({"role": "tool", "tool_call_id": call["id"],
                                                 "content": tool_result(call)})
                            continue
                        nxt = next(users, None)
                        if nxt is None:
                            break
                        messages.append({"role": "user", "content": nxt})
                finally:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
    print("\nfollow-up turns (turn > 0): median TTFT, mean uncached and deduplicated tokens")
    for name in args.configs:
        s = [r for r in rows if r["config"] == name and r["turn"] > 0]
        if s:
            print(f"  {name:18} n={len(s):2} TTFT {statistics.median(r['ttft_s'] for r in s):5.2f}s  "
                  f"uncached {statistics.mean(r['input'] - r['cached'] for r in s):7.0f}  "
                  f"dedup {statistics.mean(r['deduplicated'] for r in s):6.0f}  "
                  f"decode {statistics.median(r['tok_s'] for r in s):5.1f} tok/s")


if __name__ == "__main__":
    main()
