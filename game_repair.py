#!/usr/bin/env python3
"""Let OpenCode repair failed games from game_bench.py runs, then grade them again."""

import argparse
import datetime as dt
import json
from pathlib import Path
import shutil
import signal
import subprocess
import os

import bench
import game_bench
import scene_bench


def repair_prompt(game, report):
    rules = (bench.ROOT / f"games/{game}.txt").read_text().split("Reply with the complete file")[0].strip()
    failed = [check["name"] for check in report["checks"] if not check["pass"]]
    lines = ["index.html in this directory is a game written for the specification below. A tester found "
             "failures. Read the file, find the causes and fix them in index.html. Keep the game's design.",
             "", "Specification:", rules, "", "Failed checks:", *(f"- {name}" for name in failed)]
    if report.get("page_errors"):
        lines += ["", "Page errors:", *(f"- {error}" for error in report["page_errors"][:5])]
    if not report.get("loaded"):
        lines += ["", "The tester could not find window.game.state() after loading the page."]
    return "\n".join(lines)


def pick(runs, chosen, limit):
    """Failed answers from the chosen model:cell settings, in run order."""
    found = []
    for run in runs:
        for line in (run / "results.jsonl").read_text().splitlines():
            row = json.loads(line)
            key = f"{row['model']}:{row['cell']}"
            source = run / row["dir"]
            if key in chosen and not row.get("ship") and (source / "browser.json").is_file():
                found.append((key, row, source))
    return [item for key in chosen for item in [f for f in found if f[0] == key][:limit]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="game_bench.py result folders")
    parser.add_argument("--cells", nargs="+", required=True, help="settings to repair, as model:cell")
    parser.add_argument("--limit", type=bench.positive, default=4, help="failed games per setting")
    parser.add_argument("--context", type=bench.positive, default=98304)
    parser.add_argument("--max-tokens", type=bench.positive, default=32768)
    parser.add_argument("--think-budget", type=bench.positive, default=8192)
    parser.add_argument("--timeout", type=bench.positive, default=900)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, bench.exit_on_signal)
    if shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-ims", "-w", str(os.getpid())])
    jobs = pick([run.resolve() for run in args.runs], args.cells, args.limit)
    if not jobs:
        parser.error("No failed games for those settings.")
    out = bench.ROOT / "results" / dt.datetime.now().strftime("games-repair-%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    (out / "settings.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    print(f"Saving results to {out} ({len(jobs)} repairs)", flush=True)
    with bench.local_lock(), (out / "results.jsonl").open("w") as records:
        for key in args.cells:
            model, cell = key.split(":")
            engine = game_bench.MODELS[model]
            setting = next(c for c in game_bench.cells(model) if c["cell"] == cell)
            mine = [job for job in jobs if job[0] == key]
            for number, (_, before, source) in enumerate(mine, 1):
                folder = out / f"{model}-{cell}-{number}-{before['game']}"
                folder.mkdir()
                report = json.loads((source / "browser.json").read_text())
                prompt = repair_prompt(before["game"], report)
                (folder / "prompt.txt").write_text(prompt + "\n")
                config = scene_bench.opencode_config(engine, args.context, args.max_tokens, args.timeout, "greedy")
                options = config["provider"]["benchmark"]["models"][bench.MODEL_IDS[engine]]["options"]
                options.update(setting["sampling"], reasoningEffort=setting["effort"])
                if setting["effort"] != "none":
                    options["thinking_token_budget"] = args.think_budget
                config["permission"]["read"] = "allow"
                row = {"model": model, "cell": cell, "game": before["game"], "source": str(source),
                       "before": before["passed"], "total": before["total"]}
                try:
                    with (folder / "server.log").open("w") as log, \
                            bench.server(engine, bench.launch_command(engine, args.context), log) as process:
                        bench.wait_ready(engine, process)
                        bench.measure(engine, "Reply with the single word ready.", 8)
                        row.update(scene_bench.run_opencode(folder, config, prompt, args.timeout,
                                                            (source / "index.html").read_text()))
                    after = game_bench.grade(before["game"], folder)
                    row.update(after=after["passed"], loaded=after["loaded"],
                               clean=not after.get("page_errors") and not after.get("external_requests"))
                    row["fixed"] = bool(row["clean"] and after["total"] and after["passed"] == after["total"])
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    row["error"] = str(exc)
                records.write(json.dumps(row) + "\n")
                records.flush()
                print(f"{key} {before['game']}: {row['before']} -> {row.get('after')}/{row['total']} "
                      f"in {row.get('elapsed_s', 0):.0f}s {'timeout' if row.get('timed_out') else ''} "
                      f"{row.get('error', '')}", flush=True)


if __name__ == "__main__":
    main()
