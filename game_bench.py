#!/usr/bin/env python3
"""Compare Qwen4 35B and Flash Next across reasoning efforts on game-building prompts."""

import argparse
import datetime as dt
import html
import json
from pathlib import Path
import random
import re
import shutil
import signal
import socket
import statistics
import subprocess
import time
import uuid

import bench


GAMES = ("blocks", "bombs", "sokoban", "merge")
CHECKER = bench.ROOT / "games/check.cjs"
PLAYWRIGHT = bench.LOCAL / "scene-browser/node_modules/playwright-core"
# Vendor presets, identical on both model cards.
INSTRUCT = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
            "presence_penalty": 1.5, "repetition_penalty": 1.0}
THINKING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
            "presence_penalty": 0.0, "repetition_penalty": 1.0}
# Not a vendor preset: tests whether the instruct presence penalty hurts code.
INSTRUCT_PP0 = {**INSTRUCT, "presence_penalty": 0.0}
MODELS = {"qwen4": "qwen4-splash-mlx", "flash": "splash-iq3-exact"}
# Each template accepts different efforts. Qwen4 has no medium; on Flash Next high means xhigh.
EFFORTS = {"qwen4": ("low", "high", "xhigh"), "flash": ("low", "medium", "xhigh")}


def cells(model):
    rows = [("off", "none", INSTRUCT), ("off-pp0", "none", INSTRUCT_PP0)]
    rows += [(effort, effort, THINKING) for effort in EFFORTS[model]]
    return [{"model": model, "cell": name, "effort": effort, "sampling": sampling}
            for name, effort, sampling in rows]


def extract_html(text):
    blocks = [block for block in re.findall(r"```(?:html)?[ \t]*\n(.*?)\n```", text, re.S)
              if "<" in block]
    if blocks:
        return max(blocks, key=len)
    match = re.search(r"(<!doctype html.*</html>|<html.*</html>)", text, re.S | re.I)
    return match.group(1) if match else None


class WallTimeout(Exception):
    pass


def alarm(_signum, _frame):
    raise WallTimeout


def generate(case, prompt, args, seed):
    engine = MODELS[case["model"]]
    sampling = {**case["sampling"], "reasoning_effort": case["effort"], "seed": seed}
    if case["effort"] != "none":
        sampling["thinking_token_budget"] = args.think_budget
    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(args.timeout)
    try:
        return bench.measure(engine, prompt, args.max_tokens, sampling={**sampling, "cache_salt": uuid.uuid4().hex})
    finally:
        signal.alarm(0)


def grade(game, folder):
    run = subprocess.run(["node", str(CHECKER), str(PLAYWRIGHT), game, str(folder / "index.html"), str(folder)],
                         capture_output=True, text=True, timeout=300)
    report = folder / "browser.json"
    if run.returncode or not report.is_file():
        return {"error": run.stderr[-500:], "passed": 0, "total": 0, "loaded": False}
    return json.loads(report.read_text())


def run_case(case, game, number, seed, args, out):
    folder = out / f"round-{number}-{game}" / f"{case['model']}-{case['cell']}"
    folder.mkdir(parents=True)
    row = {**case, "game": game, "round": number, "seed": seed, "score": 0.0,
           "dir": str(folder.relative_to(out))}
    prompt = (bench.ROOT / f"games/{game}.txt").read_text().strip()
    started = time.perf_counter()
    try:
        result = generate(case, prompt, args, seed)
    except WallTimeout:
        return {**row, "error": f"generation exceeded {args.timeout}s", "elapsed_s": args.timeout, "restart": True}
    except (OSError, ValueError) as exc:
        return {**row, "error": str(exc), "elapsed_s": time.perf_counter() - started, "restart": True, "infra": True}
    (folder / "response.md").write_text(result.pop("response"))
    reasoning = result.pop("reasoning")
    (folder / "reasoning.md").write_text(reasoning)
    response = (folder / "response.md").read_text()
    row.update(result, reasoning_chars=len(reasoning), response_chars=len(response))
    usage = result["usage"]
    tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if tokens is None:  # estimate from the character share
        tokens = round(usage["completion_tokens"] * len(reasoning) / max(1, len(reasoning) + len(response)))
    row["reasoning_tokens"] = tokens
    row["budget_hit"] = case["effort"] != "none" and tokens >= 0.97 * args.think_budget
    page = extract_html(response)
    if page is None:
        return {**row, "error": "no complete HTML in the answer"}
    (folder / "index.html").write_text(page)
    try:
        report = grade(game, folder)
    except subprocess.TimeoutExpired:
        return {**row, "error": "browser grading timed out"}
    clean = not report.get("page_errors") and not report.get("external_requests")
    row.update(loaded=report["loaded"], passed=report["passed"], total=report["total"], clean=clean,
               score=report["passed"] / report["total"] if report["total"] else 0.0)
    row["ship"] = bool(clean and row["score"] == 1 and result["finish_reason"] == "stop")
    return row


def summarize(out):
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    groups = {}
    for row in rows:
        groups.setdefault((row["model"], row["cell"]), []).append(row)
    lines = ["| Model | Cell | Games | Mean checks passed | Fully passing | Median time | Median tokens "
             "| Median thinking | Budget hits | Passing score per minute |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for (model, cell), items in sorted(groups.items()):
        median = lambda key: statistics.median([key(i) for i in items if "usage" in i] or [0])
        score = statistics.mean(item["score"] for item in items)
        minutes = sum(item["elapsed_s"] for item in items) / 60
        lines.append(f"| {model} | {cell} | {len(items)} | {score:.0%} | {sum(bool(i.get('ship')) for i in items)} "
                     f"| {median(lambda i: i['elapsed_s']):.0f} s "
                     f"| {median(lambda i: i.get('usage', {}).get('completion_tokens', 0)):.0f} "
                     f"| {median(lambda i: i.get('reasoning_tokens', 0)):.0f} "
                     f"| {sum(bool(i.get('budget_hit')) for i in items)} "
                     f"| {sum(i['score'] for i in items) / max(minutes, 1e-9):.2f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    # Blind gallery: shuffled, unlabeled entries for visual scoring; key.json maps them back.
    key, parts = {}, ["<!doctype html><meta charset=utf-8><title>Blind review</title>"
                      "<style>body{font:14px system-ui;margin:24px}img{width:480px;margin:4px}</style>"
                      "<p>Score each 0-10 for art, readability and game feel, then open key.json.</p>"]
    playable = [row for row in rows if row.get("loaded")]
    random.Random(7).shuffle(playable)
    for game in GAMES:
        parts.append(f"<h2>{html.escape(game)}</h2>")
        for row in (row for row in playable if row["game"] == game):
            label = f"E{len(key) + 1:02d}"
            key[label] = row["dir"]
            folder = out / "blind" / label
            folder.mkdir(parents=True, exist_ok=True)
            for name in ("index.html", "start.png", "played.png"):
                source = out / row["dir"] / name
                if source.is_file():
                    shutil.copyfile(source, folder / name)
            parts.append(f"<h3>{label} <a href='blind/{label}/index.html'>play</a></h3>"
                         f"<img src='blind/{label}/start.png'><img src='blind/{label}/played.png'>")
    (out / "gallery.html").write_text("\n".join(parts))
    (out / "key.json").write_text(json.dumps(key, indent=2) + "\n")
    print("\n".join(lines))


def regrade(out):
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    for row in rows:
        folder = out / row["dir"]
        if (folder / "index.html").is_file():
            report = grade(row["game"], folder)
            clean = not report.get("page_errors") and not report.get("external_requests")
            row.update(loaded=report["loaded"], passed=report["passed"], total=report["total"], clean=clean,
                       score=report["passed"] / report["total"] if report["total"] else 0.0)
            row["ship"] = bool(clean and row["score"] == 1 and row.get("finish_reason") == "stop")
            print(f"{row['dir']}: {row['passed']}/{row['total']}", flush=True)
    (out / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    shutil.rmtree(out / "blind", ignore_errors=True)
    summarize(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=bench.positive, default=120, help="time budget for whole rounds")
    parser.add_argument("--rounds", type=bench.positive, default=3, help="maximum rounds; one game each")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--cells", nargs="+", help="run only these cells, as name or model:name; off-pp0 runs only when named")
    parser.add_argument("--seed-base", type=int, default=1000)
    parser.add_argument("--regrade", type=Path, help="grade a finished run again and rebuild its summary")
    parser.add_argument("--games", nargs="+", choices=GAMES, default=list(GAMES))
    parser.add_argument("--context", type=bench.positive, default=49152)
    parser.add_argument("--max-tokens", type=bench.positive, default=24576)
    parser.add_argument("--think-budget", type=bench.positive, default=8192, help="same safety cap for every effort")
    parser.add_argument("--timeout", type=bench.positive, default=750, help="seconds per generation")
    args = parser.parse_args()
    if args.regrade:
        return regrade(args.regrade.resolve())
    if not (PLAYWRIGHT / "package.json").is_file():
        parser.error("Install the browser checker dependency as shown in README.md.")
    with socket.socket() as probe:
        if probe.connect_ex((bench.HOST, 8010)) == 0:
            parser.error("A model server is on port 8010. Stop it in SwiftBar so both models fit in memory.")
    signal.signal(signal.SIGTERM, bench.exit_on_signal)
    if shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-ims", "-w", str(__import__("os").getpid())])
    launches = {model: bench.launch_command(MODELS[model], args.context) for model in args.models}
    now = dt.datetime.now().astimezone()
    out = bench.ROOT / "results" / now.strftime("games-%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    (out / "settings.json").write_text(json.dumps({
        **vars(args), "started_at": now.isoformat(),
        "cell_definitions": [case for model in args.models for case in cells(model)],
        "prompts": {game: (bench.ROOT / f"games/{game}.txt").read_text() for game in args.games},
        "launches": {model: launch[0] for model, launch in launches.items()},
    }, indent=2) + "\n")
    print(f"Saving results to {out}", flush=True)
    began, longest = time.monotonic(), 0.0
    with bench.local_lock(), (out / "results.jsonl").open("w") as records:
        for number in range(1, args.rounds + 1):
            used = time.monotonic() - began
            # Only whole rounds, so every cell sees the same games. Allow 8% overrun.
            if number > 1 and used + longest > args.minutes * 60 * 1.08:
                print(f"Stopping after {number - 1} rounds ({used / 60:.0f} min used).")
                break
            round_start = time.monotonic()
            game = args.games[(number - 1) % len(args.games)]
            seed = 1000 + number
            for model in (args.models if number % 2 else args.models[::-1]):
                cases = [case for case in cells(model) if (case["cell"] != "off-pp0" if not args.cells else
                             {case["cell"], f"{model}:{case['cell']}"} & set(args.cells))]
                if not cases:
                    continue
                shift = (number - 1) % len(cases)  # rotate order against thermal drift
                queue, retried, starts = cases[shift:] + cases[:shift], set(), 0
                while queue:
                    starts += 1
                    log_path = out / f"round-{number}-{model}-{starts}.log"
                    try:
                        with log_path.open("w") as log, bench.server(MODELS[model], launches[model], log) as process:
                            bench.wait_ready(MODELS[model], process)
                            bench.measure(MODELS[model], "Reply with the single word ready.", 8)
                            while queue:
                                case = queue[0]
                                row = run_case(case, game, number, args.seed_base + number, args, out)
                                restart = row.pop("restart", False)
                                if row.pop("infra", False) and case["cell"] not in retried:
                                    # A server fault is not a model result: keep the evidence and retry once.
                                    retried.add(case["cell"])
                                    (out / row["dir"]).rename(out / f"{row['dir']}-fault")
                                    print(f"{model} {case['cell']} server fault, retrying: {row['error']}", flush=True)
                                    break
                                queue.pop(0)
                                records.write(json.dumps(row) + "\n")
                                records.flush()
                                print(f"[{(time.monotonic() - began) / 60:5.1f}m] {game:8} {model:5} {case['cell']:8} "
                                      f"{row.get('passed', 0)}/{row.get('total', 0)} in {row['elapsed_s']:.0f}s "
                                      f"thinking={row.get('reasoning_tokens', 0)} {row.get('error', '')}", flush=True)
                                if restart:  # an abandoned request must not delay the next timing
                                    break
                    except (OSError, ValueError) as exc:
                        print(f"{model} server failed: {exc} See {log_path}", flush=True)
                        if starts >= len(cases) + 2:
                            break
            longest = max(longest, time.monotonic() - round_start)
    if (out / "results.jsonl").stat().st_size:
        summarize(out)


if __name__ == "__main__":
    main()
