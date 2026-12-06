#!/usr/bin/env python3
"""Benchmark the four SwiftBar model settings on building an OT-2 deck-reading model with OpenCode.

Each setting builds train.py / predict.py in its own sandboxed workspace over several cycles.
After each cycle the harness retrains from scratch, then scores the model on the validation
photos (their errors go back to the model) and on the hidden test photos (never shown).
"""

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
DECK = ROOT / ".local/deck"
VENV = DECK / "venv"
SETS = DECK / "sets"
RUNS = ROOT / ".local/deck-runs"
LAUNCHER = Path.home() / "DwarfStar/launcher/models.json"
HOME = Path.home()
PORT = 8010
SETTINGS = {
    "qwen4-low": "qwen4-splash-mlx", "qwen4-high": "qwen4-splash-mlx-thinking",
    "flash-medium": "splash-iq3", "flash-xhigh": "splash-iq3-thinking",
}

sys_path = str(ROOT / "decks")
import sys
sys.path.insert(0, sys_path)
import score as scorer  # noqa: E402


def profile(name):
    models = {m["id"]: m for m in json.loads(LAUNCHER.read_text())["models"]}
    model = dict(models[SETTINGS[name]])
    cmd = list(model["cmd"])
    vision = "qwen4" in name
    if vision:  # Qwen4 reads the photos itself: serve the vision tower from the processor-complete view.
        cmd = [c.replace("mlx-serving/", "mlx-vision/") for c in cmd if c != "--language-only"]
    return model, cmd, vision


def http_json(url, body=None, timeout=30):
    request = urllib.request.Request(url, None if body is None else json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def free_port():
    """Stop whatever still listens on the model port (a server that outlived its harness)."""
    for _ in range(12):
        pids = subprocess.run(["lsof", "-ti", f":{PORT}", "-sTCP:LISTEN"], capture_output=True, text=True).stdout.split()
        if not pids:
            return
        for pid in pids:
            os.kill(int(pid), signal.SIGTERM)
        time.sleep(5)
    raise RuntimeError(f"Port {PORT} is still in use.")


class Server:
    def __init__(self, name, log):
        free_port()
        self.model, self.cmd, self.vision = profile(name)
        env = dict(os.environ, PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin")
        env.update(self.model.get("env", {}))
        self.log = open(log, "a")
        self.process = subprocess.Popen(self.cmd, cwd=self.model["dir"], env=env, stdout=self.log,
                                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)

    def wait(self, timeout=900):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.process.poll() is not None:
                raise RuntimeError("Model server exited while loading; see its log.")
            try:
                http_json(f"http://127.0.0.1:{PORT}/v1/models", timeout=5)
                break
            except OSError:
                time.sleep(3)
        else:
            raise RuntimeError("Model server did not become ready.")
        http_json(f"http://127.0.0.1:{PORT}/v1/chat/completions", {
            "model": self.model["served_model"], "max_tokens": 16,
            "messages": [{"role": "user", "content": "Say ready."}]}, timeout=600)

    def stop(self):
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
        self.log.close()
        free_port()


def sandbox_profile(read_extra, write_dirs, network):
    """macOS sandbox: the home folder is closed except what a run needs; network only to the model server."""
    deny_read = [ROOT, HOME / "Built_Control_Room", HOME / "Documents", HOME / "Downloads", HOME / ".ssh",
                 HOME / ".claude", HOME / ".aws", HOME / ".config", Path("/Users/Shared"), Path("/private/tmp/claude-501")]
    rules = ["(version 1)", "(allow default)",
             *(f'(deny file-read-data (subpath "{p}"))' for p in deny_read),
             *(f'(allow file-read-data (subpath "{p}"))' for p in read_extra),
             f'(deny file-write* (subpath "{HOME}"))', '(deny file-write* (subpath "/private/tmp"))',
             *(f'(allow file-write* (subpath "{p}"))' for p in write_dirs)]
    if network == "model":
        rules += ["(deny network*)", f'(allow network-outbound (remote ip "localhost:{PORT}"))']
    else:
        rules += ["(deny network*)"]
    return "\n".join(rules) + "\n"


def sandboxed(command, cwd, env, profile_text, timeout, out):
    with tempfile.NamedTemporaryFile("w", suffix=".sb", delete=False) as handle:
        handle.write(profile_text)
    started = time.perf_counter()
    timed_out = False
    try:
        with subprocess.Popen(["sandbox-exec", "-f", handle.name, *command], cwd=cwd, env=env, stdout=out,
                              stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True) as process:
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
        return {"exit": process.returncode, "timed_out": timed_out, "seconds": round(time.perf_counter() - started, 1)}
    finally:
        os.unlink(handle.name)


def base_env(home):
    env = {"PATH": f"{VENV}/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(home),
           "LANG": "en_US.UTF-8", "TMPDIR": str(home / "tmp"), "PYTHONDONTWRITEBYTECODE": "1",
           "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
           "MPLCONFIGDIR": str(home / "mpl")}
    (home / "tmp").mkdir(parents=True, exist_ok=True)
    return env


def opencode_config(name, server, context=None):
    model = server.model["served_model"]
    entry = {"name": model, "tool_call": True, "limit": {"context": context or 196608, "output": 32768}}
    if server.vision:
        entry.update(attachment=True, modalities={"input": ["text", "image"], "output": ["text"]})
    return {
        "model": f"benchmark/{model}", "small_model": f"benchmark/{model}",
        "provider": {"benchmark": {"name": "Local", "npm": "@ai-sdk/openai-compatible",
                                   "options": {"baseURL": f"http://127.0.0.1:{PORT}/v1", "apiKey": "local",
                                               "headerTimeout": 3_600_000, "chunkTimeout": 3_600_000},
                                   "models": {model: entry}}},
        "enabled_providers": ["benchmark"], "autoupdate": False, "share": "disabled", "formatter": False,
        "lsp": False, "snapshot": False, "compaction": {"auto": True},
        "permission": {"*": "allow", "webfetch": "deny", "websearch": "deny", "external_directory": "deny"},
    }


def run_opencode(name, server, work, prompt, folder, minutes):
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / "opencode.json"
    config.write_text(json.dumps(opencode_config(name, server, 262144 if "qwen4" in name else 196608), indent=1))
    home = folder / "home"
    env = base_env(home)
    for key in ("CONFIG", "DATA", "CACHE", "STATE"):
        env[f"XDG_{key}_HOME"] = str(home / key.lower())
    env.update(OPENCODE_CONFIG=str(config), OPENCODE_DISABLE_PROJECT_CONFIG="1", OPENCODE_DISABLE_MODELS_FETCH="1",
               OPENCODE_DISABLE_AUTOUPDATE="1", OPENCODE_DISABLE_DEFAULT_PLUGINS="1",
               OPENCODE_DISABLE_CLAUDE_CODE="1", OPENCODE_DISABLE_TERMINAL_TITLE="1")
    text = sandbox_profile([VENV, work, config], [work, home, folder / "opencode.log"], "model")
    command = ["opencode", "run", "--pure", "--format", "json", "--model", f"benchmark/{server.model['served_model']}", prompt]
    with (folder / "events.jsonl").open("w") as events:
        result = sandboxed(command, work, env, text, minutes * 60, events)
    summary = {"steps": 0, "tools": 0, "tokens_out": 0}
    for line in (folder / "events.jsonl").read_text().splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        part = event.get("part", {})
        if event.get("type") == "tool_use":
            summary["tools"] += 1
        if event.get("type") == "step_finish":
            summary["steps"] += 1
            summary["tokens_out"] += (part.get("tokens") or {}).get("output", 0) or 0
    shutil.rmtree(home, ignore_errors=True)
    return {**result, **summary}


def evaluate(work, folder):
    """Retrain from scratch, then predict validation and hidden test photos in a throwaway copy."""
    report = {}
    home = folder / "evalhome"
    env = base_env(home)
    shutil.rmtree(work / "model", ignore_errors=True)
    with (folder / "train.log").open("w") as log:
        report["train"] = sandboxed(["python", "train.py"], work, env,
                                    sandbox_profile([VENV, work], [work, home], "none"), 600, log)
    if not (work / "model").exists() and report["train"]["exit"] != 0:
        report["error"] = "train.py failed"
    for split in ("val", "test"):
        truth = json.loads((SETS / f"{split}.json").read_text())
        scratch = Path(tempfile.mkdtemp(prefix="deckeval-", dir=RUNS))
        try:
            copy = scratch / "work"
            shutil.copytree(work, copy, ignore=shutil.ignore_patterns("train", "feedback"))
            images = scratch / "images"
            shutil.copytree(SETS / split, images)
            out = scratch / "pred.json"
            with (folder / f"predict-{split}.log").open("w") as log:
                run = sandboxed(["python", "predict.py", str(images), str(out)], copy, env,
                                sandbox_profile([VENV, copy, images], [copy, home, out], "none"), 600, log)
            report[f"predict_{split}"] = run
            try:
                predictions = json.loads(out.read_text())
            except (OSError, ValueError):
                predictions = {}
            result = scorer.score(truth, predictions)
            report[split] = result
            (folder / f"pred-{split}.json").write_text(json.dumps(predictions))
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
    shutil.rmtree(home, ignore_errors=True)
    report["logs"] = {name: (folder / name).read_text(errors="replace")[-1500:]
                      for name in ("train.log", "predict-val.log") if (folder / name).exists()}
    return report


def feedback_text(report, cycle):
    val = report["val"]
    lines = [f"Validation result of your cycle-{cycle} model (photos you have not been given):",
             f"- % right: {val['percent_right']}", f"- parts: {json.dumps(val['parts'])}",
             f"- dangerous misses (empty well read as filled): {val['dangerous_misses']}",
             f"- other wrong calls: {val['other_wrong']}; unsure items: {val['unsure']}",
             f"- tip racks with all 96 wells right: {val['counts']['racks_exact']} of {val['counts']['racks']}", ""]
    train = report.get("train", {})
    lines.append(f"- the harness ran `python train.py` from scratch: exit {train.get('exit')}, {train.get('seconds')} s"
                 f"{' (KILLED: it ran past the 10 minute limit, so no model was saved)' if train.get('timed_out') else ''}")
    if report.get("error") or train.get("exit"):
        lines.append("Problem: " + (report.get("error") or "train.py did not succeed") + ". Log tails:")
        for name, text in report.get("logs", {}).items():
            lines.append(f"--- {name} (last lines) ---\n{text}")
    lines.append("Errors on validation photos (file, slot, truth, what you said):")
    for e in val["errors"][:60]:
        lines.append("- " + json.dumps(e))
    if len(val["errors"]) > 60:
        lines.append(f"- ... and {len(val['errors']) - 60} more")
    return "\n".join(lines)


def feedback_images(report, work, limit=8):
    folder = work / "feedback"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    seen = []
    for e in report["val"]["errors"]:
        if e["file"] not in seen:
            seen.append(e["file"])
    for f in seen[:limit]:
        shutil.copyfile(SETS / "val" / f, folder / f)
    return len(seen[:limit])


FIRST = ("Read TASK.md in this folder and build the deck-reading model it describes (train.py, predict.py, NOTES.md). "
         "Get a working end-to-end version first, test it on a held-out part of the training data, then improve it. "
         "This is attempt 1 of the feedback loop. When you are done, stop.")


def next_prompt(report, cycle, count, restored):
    text = (f"This is attempt {cycle} of the feedback loop. Read TASK.md and NOTES.md, then improve your model "
            "using the validation feedback below. Photos of some validation errors are in feedback/ (look at them to "
            "understand the failures). Keep train.py and predict.py working and keep NOTES.md up to date. "
            "When you are done, stop.\n\n")
    if restored:
        text += restored + "\n\n"
    return text + feedback_text(report, cycle - 1) + f"\n\n{count} photos with errors are in feedback/."


def cycle_summary(report):
    row = {}
    for split in ("val", "test"):
        r = report.get(split)
        if r:
            row[split] = {k: r[k] for k in ("percent_right", "parts", "dangerous_misses", "other_wrong", "unsure")}
            row[split]["racks_exact"] = r["counts"]["racks_exact"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=dt.datetime.now().strftime("deck-%Y%m%d-%H%M%S"))
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=SETTINGS)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--minutes", type=int, default=45, help="OpenCode time limit per cycle")
    parser.add_argument("--extra", nargs="*", default=[], help="settings to keep iterating, with --max-cycles and --flat")
    parser.add_argument("--max-cycles", type=int, default=12)
    parser.add_argument("--flat", type=float, default=0.5, help="stop when the best test %% right gains less than this for two cycles")
    parser.add_argument("--continue-setting", help="setting to keep iterating until the gains flatten")
    args = parser.parse_args()
    run = RUNS / args.run
    run.mkdir(parents=True, exist_ok=True)
    (run / "settings.json").write_text(json.dumps(vars(args), indent=1))
    results = run / "results.jsonl"

    def append(row):
        with results.open("a") as handle:
            handle.write(json.dumps(row) + "\n")

    def cycles_done(name):
        if not results.exists():
            return []
        rows = [json.loads(line) for line in results.read_text().splitlines()]
        return [r for r in rows if r["setting"] == name]

    for name in args.settings:
        target = args.cycles if name != args.continue_setting else args.max_cycles
        done = cycles_done(name)
        if len(done) >= args.cycles and name != args.continue_setting:
            continue
        work = run / name / "work"
        server = Server(name, run / f"server-{name}.log")
        try:
            server.wait()
            if not work.exists():
                (work / "data").mkdir(parents=True)
                shutil.copytree(SETS / "train", work / "data/train")
                for f in ("train.json", "geometry.json"):
                    shutil.copyfile(SETS / f, work / "data" / f)
                shutil.copyfile(ROOT / "decks/score.py", work / "score.py")
                shutil.copyfile(ROOT / "decks/TASK.md", work / "TASK.md")
                subprocess.run(["git", "init", "-q", str(work)], check=True)
            report = None
            while len(cycles_done(name)) < target:
                cycle = len(cycles_done(name)) + 1
                folder = run / name / f"cycle-{cycle}"
                folder.mkdir(parents=True, exist_ok=True)
                if cycle == 1:
                    prompt = FIRST
                else:
                    previous = json.loads((run / name / f"cycle-{cycle - 1}" / "report.json").read_text())
                    restored = None
                    if name == args.continue_setting and cycle > args.cycles:
                        best = max(range(1, cycle), key=lambda c: json.loads(
                            (run / name / f"cycle-{c}" / "report.json").read_text())["val"]["percent_right"])
                        if best != cycle - 1:
                            shutil.rmtree(work / "model", ignore_errors=True)
                            for item in (run / name / f"cycle-{best}" / "snapshot").iterdir():
                                dest = work / item.name
                                if dest.is_dir():
                                    shutil.rmtree(dest)
                                elif dest.exists():
                                    dest.unlink()
                                (shutil.copytree if item.is_dir() else shutil.copyfile)(item, dest)
                            previous = json.loads((run / name / f"cycle-{best}" / "report.json").read_text())
                            restored = (f"Your last attempt scored worse on validation than attempt {best}, so the folder "
                                        f"has been restored to attempt {best}'s code and notes.")
                    count = feedback_images(previous, work)
                    prompt = next_prompt(previous, cycle, count, restored)
                (folder / "prompt.txt").write_text(prompt)
                print(f"[{name}] cycle {cycle}: working", flush=True)
                work_run = run_opencode(name, server, work, prompt, folder, args.minutes)
                report = evaluate(work, folder)
                report["work"] = work_run
                snapshot = folder / "snapshot"
                shutil.copytree(work, snapshot, ignore=shutil.ignore_patterns("data", "feedback", "model", ".git", "__pycache__"))
                (folder / "report.json").write_text(json.dumps(report))
                row = {"setting": name, "cycle": cycle, "work": work_run, **cycle_summary(report)}
                append(row)
                print(f"[{name}] cycle {cycle}: val {row.get('val', {}).get('percent_right')} "
                      f"test {row.get('test', {}).get('percent_right')} in {work_run['seconds'] / 60:.0f} min", flush=True)
                if name == args.continue_setting and cycle > args.cycles:
                    tests = [r["test"]["percent_right"] for r in cycles_done(name)]
                    best = [max(tests[: i + 1]) for i in range(len(tests))]
                    if len(best) >= args.cycles + 2 and best[-1] - best[-3] < args.flat:
                        print(f"[{name}] flat: best test % right moved {best[-1] - best[-3]:.2f} in two cycles", flush=True)
                        break
        finally:
            server.stop()


if __name__ == "__main__":
    main()
