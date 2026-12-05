#!/usr/bin/env python3
"""Run and grade a one-prompt OpenCode scene benchmark on the local engines."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import stat
import subprocess
import tempfile
from threading import Event
import time

import bench


PROMPT = bench.ROOT / "scenes/windfall-beacon.txt"
CHECKER = bench.ROOT / "scenes/check.cjs"
PLAYWRIGHT = bench.LOCAL / "scene-browser/node_modules/playwright-core"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def opencode_config(engine, context, max_tokens, timeout, sampling):
    model = bench.MODEL_IDS[engine]
    selected_model = f"benchmark/{model}"
    reasoning = "off" if engine in (*bench.QWEN4_PROFILES, *bench.QWEN4_OMLX_PROFILES) else "none"
    model_options = {"reasoningEffort": reasoning, "temperature": 0}
    if sampling == "instruct":
        model_options.update(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0)
    return {
        "model": selected_model,
        "small_model": selected_model,
        "provider": {
            "benchmark": {
                "name": "Local Benchmark",
                "npm": "@ai-sdk/openai-compatible",
                "options": {
                    "baseURL": bench.endpoint(engine),
                    "apiKey": "local",
                    "headerTimeout": timeout * 1000,
                    "chunkTimeout": timeout * 1000,
                },
                "models": {
                    model: {
                        "name": model, "tool_call": True,
                        "limit": {"context": context, "output": max_tokens},
                        "options": model_options,
                    }
                },
            }
        },
        "enabled_providers": ["benchmark"],
        "autoupdate": False,
        "share": "disabled",
        "formatter": False,
        "lsp": False,
        "snapshot": False,
        "compaction": {"auto": False},
        "permission": {"*": "deny", "edit": {"*": "deny", "index.html": "allow"}},
    }


def run_opencode(run, config, prompt, timeout, initial_html=None):
    config_path = run / "opencode.json"
    write_json(config_path, config)
    with tempfile.TemporaryDirectory(prefix="scene-bench-") as scratch:
        scratch = Path(scratch).resolve()
        project = scratch / "project"
        project.mkdir()
        subprocess.run(["git", "init", "-q", str(project)], check=True)
        if initial_html is not None:
            (project / "index.html").write_text(initial_html)
        env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL", "TMPDIR") if key in os.environ}
        for name in ("CONFIG", "DATA", "CACHE", "STATE"):
            env[f"XDG_{name}_HOME"] = str(scratch / name.lower())
        env.update(
            OPENCODE_CONFIG=str(config_path),
            OPENCODE_DISABLE_PROJECT_CONFIG="1",
            OPENCODE_DISABLE_MODELS_FETCH="1",
            OPENCODE_DISABLE_AUTOUPDATE="1",
            OPENCODE_DISABLE_DEFAULT_PLUGINS="1",
            OPENCODE_DISABLE_CLAUDE_CODE="1",
            OPENCODE_DISABLE_TERMINAL_TITLE="1",
        )
        command = ["opencode", "run", "--pure", "--format", "json",
                   "--model", config["model"], prompt]
        with (run / "events.jsonl").open("w") as events, (run / "opencode.log").open("w") as log:
            with ThreadPoolExecutor(max_workers=1) as watcher:
                done = Event()
                started_ns = time.time_ns()
                started = time.perf_counter()
                timed_out = False
                snapshots = watcher.submit(watch_saves, project / "index.html", run, started_ns, done)
                try:
                    with subprocess.Popen(command, cwd=project, env=env, stdout=events, stderr=log,
                                          start_new_session=True) as process:
                        try:
                            process.wait(timeout=timeout)
                        except subprocess.TimeoutExpired:
                            timed_out = True
                        finally:
                            if process.poll() is None:
                                os.killpg(process.pid, signal.SIGTERM)
                                try:
                                    process.wait(timeout=5)
                                except subprocess.TimeoutExpired:
                                    os.killpg(process.pid, signal.SIGKILL)
                                    process.wait()
                    elapsed = time.perf_counter() - started
                finally:
                    done.set()
                versions = snapshots.result()
        output = project / "index.html"
        files = sorted(path.name for path in project.iterdir() if path.name != ".git")
        if output.is_file() and not output.is_symlink():
            shutil.copyfile(output, run / output.name)
        return {"elapsed_s": round(elapsed, 3), "opencode_started_ms": started_ns // 1_000_000,
                "exit_code": process.returncode,
                "timed_out": timed_out, "files": files, "saves": versions,
                **event_summary(run / "events.jsonl")}


def read_events(path):
    with path.open() as events:
        for line in events:
            try:
                yield json.loads(line)
            except ValueError:
                continue


def event_summary(path):
    steps, tools, errors = [], [], []
    for event in read_events(path):
        part = event.get("part", {})
        if event.get("type") == "error":
            errors.append(event.get("error"))
        if event.get("type") == "tool_use":
            tools.append({"name": part.get("tool"), "status": part.get("state", {}).get("status")})
        if event.get("type") == "step_finish":
            steps.append({key: part.get(key) for key in ("reason", "tokens")})
    return {"steps": steps, "tools": tools, "errors": errors}


def file_stamp(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return info.st_ino, info.st_size, info.st_mtime_ns


def watch_saves(source, run, started_ns, done):
    """Capture stable on-disk versions; replay them after the timed session."""
    versions = []
    seen = set()
    observed = copied = None
    while True:
        finished = done.is_set()
        current = file_stamp(source)
        if current is not None and current != copied and (current == observed or finished):
            try:
                content = source.read_bytes()
            except FileNotFoundError:
                content = None
            if content is not None and current == file_stamp(source):
                copied = current
                digest = hashlib.sha256(content).digest()
                if digest not in seen:
                    seen.add(digest)
                    folder = run / "saves" / f"{len(versions) + 1:03d}"
                    folder.mkdir(parents=True)
                    (folder / source.name).write_bytes(content)
                    versions.append({"path": str(folder.relative_to(run)),
                                     "elapsed_s": round(max(0, current[2] - started_ns) / 1e9, 3)})
        if finished:
            return versions
        observed = current
        done.wait(0.02)


def check_scene(run):
    if not (run / "index.html").is_file():
        return {"pass": False, "error": "OpenCode produced no index.html."}
    with (run / "browser.log").open("w") as log:
        result = subprocess.run(["node", str(CHECKER), str(PLAYWRIGHT), str(run)],
                                stdout=log, stderr=subprocess.STDOUT, timeout=900)
    report = run / "browser.json"
    if not report.is_file() or result.returncode:
        raise RuntimeError(f"The browser verifier failed. See {run / 'browser.log'}.")
    return json.loads(report.read_text())


def first_playable_save(run, versions, final_browser):
    final = run / "index.html"
    final_content = final.read_bytes() if final.is_file() else None
    for version in versions:
        folder = run / version["path"]
        if (folder / "index.html").read_bytes() == final_content:
            browser = final_browser
            screenshots = "."
        else:
            browser = check_scene(folder)
            screenshots = version["path"]
        if browser["pass"]:
            return {**version, "browser_artifacts": screenshots}
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engines", nargs="+", choices=bench.ENGINES,
                        default=[bench.SPLASH, bench.FORK])
    parser.add_argument("--rounds", type=bench.positive, default=1)
    parser.add_argument("--context", type=bench.positive, default=32768)
    parser.add_argument("--max-tokens", type=bench.positive, default=16384)
    parser.add_argument("--sampling", choices=("instruct", "greedy"), default="instruct")
    parser.add_argument("--timeout", type=bench.positive, default=480,
                        help="Maximum OpenCode runtime per attempt, in seconds.")
    args = parser.parse_args()
    if len(set(args.engines)) != len(args.engines):
        parser.error("Choose each engine once.")
    if args.max_tokens >= args.context:
        parser.error("--max-tokens must be smaller than --context.")
    if not CHECKER.is_file() or not (PLAYWRIGHT / "package.json").is_file():
        parser.error("Install the browser checker dependency as shown in README.md.")
    signal.signal(signal.SIGTERM, bench.exit_on_signal)
    if shutil.which("caffeinate"):
        # Sleep pauses the attempt timer but not the save timestamps, so keep the Mac awake.
        subprocess.Popen(["caffeinate", "-ims", "-w", str(os.getpid())])
    engines ={engine: bench.launch_command(engine, args.context) for engine in args.engines}
    opencode_version = subprocess.check_output(["opencode", "--version"], text=True).strip()
    playwright_version = json.loads((PLAYWRIGHT / "package.json").read_text())["version"]
    prompt = PROMPT.read_text().strip()
    now = dt.datetime.now().astimezone()
    out = bench.ROOT / "results" / now.strftime("windfall-beacon-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    (out / "prompt.txt").write_text(prompt + "\n")
    write_json(out / "settings.json", {
        **vars(args), "started_at": now.isoformat(), "opencode": opencode_version,
        "playwright": playwright_version, "platform": platform.platform(),
        "launches": {engine: launch[0] for engine, launch in engines.items()},
    })
    print(f"Saving results to {out}", flush=True)
    with bench.local_lock(), (out / "results.jsonl").open("w") as records:
        for number in range(1, args.rounds + 1):
            order = args.engines if number % 2 else reversed(args.engines)
            for engine in order:
                run = out / f"round-{number}-{engine}"
                run.mkdir()
                result = {"engine": engine, "round": number, "pass": False}
                print(f"Round {number}: starting {engine}", flush=True)
                try:
                    with (run / "server.log").open("w") as log, bench.server(engine, engines[engine], log) as process:
                        bench.wait_ready(engine, process)
                        bench.measure(engine, "Reply with the single word ready.", 8)
                        config = opencode_config(engine, args.context, args.max_tokens, args.timeout, args.sampling)
                        result.update(run_opencode(run, config, prompt, args.timeout))
                    print(f"  OpenCode ran for {result['elapsed_s']:.1f}s. Checking the scene.", flush=True)
                    result["browser"] = check_scene(run)
                    result["first_playable"] = first_playable_save(run, result["saves"], result["browser"])
                    result["pass"] = (result["exit_code"] == 0 and not result["timed_out"]
                                      and not result["errors"] and result["files"] == ["index.html"]
                                      and result["browser"]["pass"])
                    if result["first_playable"]:
                        print(f"  First playable save at {result['first_playable']['elapsed_s']:.1f}s.", flush=True)
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    result["error"] = str(exc)
                write_json(run / "result.json", result)
                records.write(json.dumps(result) + "\n")
                records.flush()
                print(f"  {'PASS' if result['pass'] else 'FAIL'} ({run.name})", flush=True)


if __name__ == "__main__":
    main()
