#!/usr/bin/env python3
"""A/B Splash server configurations derived from the SwiftBar Qwen4 launcher entry.

Each configuration is the daily SwiftBar command with some flags replaced or removed,
so a comparison changes only what it names. Servers restart for every round, the
order alternates between rounds, and each request gets a fresh cache salt.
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
import uuid

ROOT = Path(__file__).resolve().parent
LAUNCHER = Path.home() / "DwarfStar/launcher/models.json"
PORT = 8184
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
# OpenCode sends no sampling or effort; "daily" sampling is what the SwiftBar defaults apply.
DAILY_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
SERVER_ONLY_DEFAULTS = ("--reasoning-effort", "--sampling-default", "--thinking-token-budget")


def set_flag(cmd, flag, value=None):
    """Replace every occurrence of flag (and its value) with one, or drop it when value is None."""
    out, i = [], 0
    while i < len(cmd):
        if cmd[i] == flag:
            i += 2
            continue
        out.append(cmd[i])
        i += 1
    if value is not None:
        out += [flag, str(value)]
    return out


NEW_BUILD = Path.home() / "Library/Application Support/Splash-M1/1.8.0-m1"
QWEN4 = ROOT / ".local/qwen4"


def on_build(cmd, build):
    """Run cmd on the packaged 1.8.0-m1 build instead of the local 1.7.6 source build."""
    if build == "176":
        return cmd
    return [str(NEW_BUILD / "python/bin/python3"), "-u", str(NEW_BUILD / "install/launcher.py"), *cmd[3:]]


def configs(base_id):
    entry = next(m for m in json.loads(LAUNCHER.read_text())["models"] if m["id"] == base_id)
    daily = set_flag(entry["cmd"], "--port", PORT)
    engine = daily
    for flag in SERVER_ONLY_DEFAULTS:
        engine = set_flag(engine, flag)
    bench = engine
    for flag, value in (("--max-concurrent-requests", 1), ("--max-context", 4096),
                        ("--idle-release", "off"), ("--max-memory", None)):
        bench = set_flag(bench, flag, value)
    inco = str(QWEN4 / "dflash2-inco")
    named = {
        # bench.py's qwen4-splash-mlx flags: the 80.8 tok/s README setting
        "bench": bench,
        # SwiftBar's engine flags (3 lanes, 256K, 36G) without its reasoning and sampling defaults
        "daily-engine": engine,
        "daily-1lane": set_flag(engine, "--max-concurrent-requests", 1),
        "daily-4k": set_flag(engine, "--max-context", 4096),
        # the exact SwiftBar command, asked as OpenCode asks
        "swiftbar": daily,
        # the same SwiftBar command on 1.8.0-m1, with the RadixArk draft it ran with and Inco's
        # SwiftBar with the whole PLE n-gram table loaded instead of streamed through a row cache
        "swiftbar-ple": set_flag(daily, "--ple-memory", "off"),
        "daily-engine-ple": set_flag(engine, "--ple-memory", "off"),
        "swiftbar-ple-48g": set_flag(set_flag(daily, "--ple-memory", "off"), "--max-memory", "48G"),
        "daily-engine-ple-48g": set_flag(set_flag(engine, "--ple-memory", "off"), "--max-memory", "48G"),
        "swiftbar-48g": set_flag(daily, "--max-memory", "48G"),
        "v180-radix": on_build(daily, "180"),
        "v180-inco": on_build(set_flag(daily, "--draft-model", inco), "180"),
        "v180-radix-engine": on_build(engine, "180"),
        "v180-inco-engine": on_build(set_flag(engine, "--draft-model", inco), "180"),
    }
    places = {name: (str(NEW_BUILD), {"SPLASH_DATA_DIR": str(QWEN4 / "splash-data-180")})
              if name.startswith("v180") else (entry["dir"], {}) for name in named}
    return named, places, entry


def wait_ready(process, model, timeout=600):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with {process.returncode} during startup")
        with contextlib.suppress(OSError, ValueError, KeyError):
            with HTTP.open(f"http://127.0.0.1:{PORT}/v1/models", timeout=2) as r:
                if any(m["id"] == model for m in json.load(r)["data"]):
                    return
        time.sleep(1)
    raise RuntimeError("server did not become ready")


def request(model, prompt, max_tokens, mode):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "stream": True,
               "stream_options": {"include_usage": True}, "cache_salt": uuid.uuid4().hex}
    if mode == "greedy":
        payload.update(temperature=0, reasoning_effort="none")
    elif mode == "sampled":
        payload.update(DAILY_SAMPLING, reasoning_effort="none")
    # mode "opencode": nothing else, the server's defaults apply
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    first = last = usage = None
    reasoning_chars = content_chars = 0
    texts = []
    with HTTP.open(req, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            event = line[5:].strip()
            if event == b"[DONE]":
                break
            chunk = json.loads(event)
            if chunk.get("error"):
                raise RuntimeError(chunk["error"])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                text = delta.get("content") or ""
                thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if text or thought:
                    last = time.perf_counter()
                    first = first or last
                    content_chars += len(text)
                    texts.append(thought + text)
                    reasoning_chars += len(thought)
    count = usage["completion_tokens"]
    return {"ttft_s": first - start, "tokens": count,
            "decode_tok_s": (count - 1) / (last - first) if count > 1 and last > first else None,
            "reasoning_chars": reasoning_chars, "content_chars": content_chars,
            "text": "".join(texts)}


def gpu_busy(pattern="cnn_campaign.py|neural_campaign.py|ranker_campaign.py"):
    """Whether another known GPU job (another session's training) is running now."""
    return subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0


DONE = re.compile(r"Done · request .*?· ([\d.]+) tok/s · ([\d.]+) tok/cycle")


def server_done_lines(log_path, offset):
    text = log_path.read_text(errors="replace")[offset:]
    return [(float(a), float(b)) for a, b in DONE.findall(text)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--modes", nargs="+", default=["greedy", "sampled"],
                        help="greedy, sampled (SwiftBar sampling, thinking off) or opencode (no overrides)")
    parser.add_argument("--base", default="qwen4-splash-mlx", help="SwiftBar launcher entry id")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--label", default="ab")
    args = parser.parse_args()

    named, places, entry = configs(args.base)
    unknown = set(args.configs) - set(named)
    if unknown:
        parser.error(f"unknown configs {sorted(unknown)}; choose from {sorted(named)}")
    prompts = {p.stem: p.read_text().strip() for p in sorted((ROOT / "prompts").glob("*.txt"))}
    out = ROOT / "results" / f"{dt.datetime.now():%Y%m%d-%H%M%S}-{args.label}"
    out.mkdir(parents=True)
    env = dict(os.environ, **entry.get("env", {}))
    (out / "settings.json").write_text(json.dumps({
        "configs": {k: named[k] for k in args.configs}, "modes": args.modes,
        "rounds": args.rounds, "max_tokens": args.max_tokens,
        "revision": (Path(entry["dir"]) / "revision").read_text().strip(),
        "daily_sampling": DAILY_SAMPLING,
        "inco_draft_revision": (QWEN4 / "dflash2-inco/revision").read_text().strip()}, indent=2) + "\n")
    print(f"Saving to {out}", flush=True)
    rows = []
    with (out / "results.jsonl").open("w") as records:
        for rnd in range(1, args.rounds + 1):
            order = args.configs if rnd % 2 else list(reversed(args.configs))
            for name in order:
                log_path = out / f"round-{rnd}-{name}.log"
                with log_path.open("w") as log:
                    cwd, extra = places[name]
                    proc = subprocess.Popen(named[name], cwd=cwd, env={**env, **extra}, stdout=log,
                                            stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    t0 = time.monotonic()
                    wait_ready(proc, entry["served_model"])
                    print(f"round {rnd} {name}: ready in {time.monotonic() - t0:.0f}s", flush=True)
                    request(entry["served_model"], "Reply with the single word ready.", 8, "greedy")
                    for mode in args.modes:
                        pinned = "--reasoning-effort" in named[name]
                        if pinned and mode not in ("opencode", "greedy"):
                            continue  # pinned reasoning effort: only OpenCode-style requests are meaningful
                        if not pinned and mode == "opencode":
                            continue
                        for pname, prompt in prompts.items():
                            offset = len(log_path.read_text(errors="replace"))
                            busy = gpu_busy()
                            m = request(entry["served_model"], prompt, args.max_tokens, mode)
                            m["other_gpu_job"] = busy or gpu_busy()
                            time.sleep(0.3)
                            done = server_done_lines(log_path, offset)
                            if done:
                                m["server_tok_s"], m["tok_per_cycle"] = done[-1]
                            row = {"round": rnd, "config": name, "mode": mode, "prompt": pname, **m}
                            rows.append(row)
                            records.write(json.dumps(row) + "\n")
                            records.flush()
                            print(f"  {mode:8} {pname:20} {m['decode_tok_s'] or 0:6.1f} tok/s "
                                  f"{m.get('tok_per_cycle', 0):4.2f} tok/cyc {m['ttft_s']:5.2f}s TTFT "
                                  f"{m['tokens']} tok", flush=True)
                    with contextlib.suppress(OSError):
                        with HTTP.open(f"http://127.0.0.1:{PORT}/status", timeout=5) as r:
                            log_path.with_suffix(".status.json").write_bytes(r.read())
                finally:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
    print("\nmedians")
    for name in args.configs:
        for mode in args.modes:
            s = [r for r in rows if r["config"] == name and r["mode"] == mode and r["decode_tok_s"]]
            if not s:
                continue
            md = lambda k: statistics.median(r[k] for r in s if r.get(k) is not None)
            print(f"  {name:14} {mode:8} n={len(s):2}  {md('decode_tok_s'):6.1f} tok/s  "
                  f"{md('tok_per_cycle'):4.2f} tok/cyc  {md('ttft_s'):5.2f}s TTFT")


if __name__ == "__main__":
    main()
