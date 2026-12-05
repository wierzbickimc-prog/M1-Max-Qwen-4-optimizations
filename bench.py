#!/usr/bin/env python3
"""Run a local Qwen server or benchmark the same prompts across servers."""

import argparse
import contextlib
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import platform
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid


ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".local"
HOST = "127.0.0.1"
SPLASH = "splash-q2"
SPLASH_Q3 = "splash-iq3"
SPLASH_Q4 = "splash-iq4xs"
SPLASH_Q3_EXACT = "splash-iq3-exact"
FORK = "dwarf-q2"
Q3 = "dwarf-iq3"
Q4 = "dwarf-q4"
QWEN4_PROFILES = {
    "qwen4-q4": (),
    "qwen4-mtp1": ("--spec-draft-n-max", "1"),
    "qwen4-mtp2": ("--spec-draft-n-max", "2"),
    "qwen4-mtp3": ("--spec-draft-n-max", "3"),
    "qwen4-mtp3-q8": ("--spec-draft-n-max", "3"),
    "qwen4-ple-resident": ("--lazy-mode", "off"),
    "qwen4-prefill1024": ("--ubatch-size", "1024"),
    "qwen4-mtp1-prefill1024": ("--spec-draft-n-max", "1", "--ubatch-size", "1024"),
    "qwen4-mtp1-ple-resident": ("--spec-draft-n-max", "1", "--lazy-mode", "off"),
    "qwen4-dflash-base": (),
    "qwen4-dflash2": ("--spec-draft-n-max", "5"),
}
QWEN4_DFLASH_BUILD = ("qwen4-dflash-base", "qwen4-dflash2")
QWEN4_SPLASH_PROFILES = {
    "qwen4-splash": (),
    "qwen4-splash-ple-resident": ("--ple-memory", "off"),
    "qwen4-splash-verify-all": ("--ple-memory", "off", "--verify-rows", "all"),
    "qwen4-splash-mlx": (),
}
QWEN4_OMLX_PROFILES = {"qwen4-omlx": False, "qwen4-omlx-mtp1": True}
QWEN4_MLX_MODEL = "Qwen4-35B-A3B-oQ4e-mtp"
ENGINES = (SPLASH, FORK, Q3, Q4, SPLASH_Q3, SPLASH_Q4, SPLASH_Q3_EXACT,
           *QWEN4_PROFILES, *QWEN4_SPLASH_PROFILES, *QWEN4_OMLX_PROFILES)
SPLASH_ENGINES = (SPLASH, SPLASH_Q3, SPLASH_Q4, SPLASH_Q3_EXACT)
PORTS = {**dict.fromkeys(SPLASH_ENGINES, 8181), **dict.fromkeys((FORK, Q3, Q4), 8182),
         **dict.fromkeys(QWEN4_PROFILES, 8183), **dict.fromkeys(QWEN4_SPLASH_PROFILES, 8184),
         **dict.fromkeys(QWEN4_OMLX_PROFILES, 8186)}
MODEL_IDS = {
    SPLASH: "local/flash-next-q2",
    SPLASH_Q3: "local/flash-next-iq3",
    SPLASH_Q4: "local/flash-next-iq4xs",
    SPLASH_Q3_EXACT: "local/flash-next-iq3-exact",
    FORK: "qwen3.8-flash-next-chat",
    Q3: "qwen3.8-flash-next-chat",
    Q4: "qwen3.8-flash-next-chat",
    **dict.fromkeys(QWEN4_PROFILES, "local/qwen4-35b-a3b-q4"),
    **dict.fromkeys(QWEN4_SPLASH_PROFILES, "local/qwen4-35b-a3b-q4"),
    **dict.fromkeys((*QWEN4_OMLX_PROFILES, "qwen4-splash-mlx"), "local/qwen4-35b-a3b-oq4e"),
}
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def endpoint(engine):
    return f"http://{HOST}:{PORTS[engine]}/v1"


def iq3_weights():
    # ISTA's IQ3_XXS pair: our first shard plus the shared n-gram table (byte-identical across quants).
    first = LOCAL / "iq3" / "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
    return first, first.with_name(first.name.replace("00001-of", "00002-of"))


def qwen4_weights():
    gguf = LOCAL / "qwen4/gguf"
    return [gguf / f"Qwen4-35B-A3B-Q4_K_M-{index:05d}-of-00003.gguf" for index in range(1, 4)]


def qwen4_mlx_files(checkpoint):
    index = checkpoint / "model.safetensors.index.json"
    if not index.is_file():
        raise ValueError(f"Missing {index}. See README.md for the MLX checkpoint setup.")
    shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    return [index, checkpoint / "config.json", checkpoint / "tokenizer_config.json",
            *(checkpoint / shard for shard in shards)]


def launch_command(engine, context):
    env = os.environ.copy()
    models = Path(env.get("LLM_BENCH_MODELS", "~/DwarfStar/models/flash-next")).expanduser().resolve()
    q2 = models / "Q2_0" / "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"
    table = q2.with_name(q2.name.replace("00001-of", "00002-of"))
    if engine in QWEN4_PROFILES:
        directory = LOCAL / ("qwen4/llama-dflash-build/bin"
                             if engine in QWEN4_DFLASH_BUILD else "qwen4/llama")
        binary = directory / "llama-server"
        shards = qwen4_weights()
        paths = [binary, *shards]
        env = {key: value for key, value in env.items() if not key.startswith("LLAMA_ARG_")}
        command = [str(binary), "-m", str(shards[0]), "--alias", MODEL_IDS[engine], "--host", HOST,
                   "--port", str(PORTS[engine]), "--ctx-size", str(context), "--parallel", "1",
                   "--n-gpu-layers", "all", "--flash-attn", "on", "--reasoning", "off",
                   "--reasoning-effort", "off", "--cache-ram", "0"]
        profile = QWEN4_PROFILES[engine]
        if engine == "qwen4-dflash2":
            draft = LOCAL / "qwen4/dflash2/Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
            spec_type = "draft-dflash2"
        elif "--spec-draft-n-max" in profile:
            quant = "Q8_0" if engine == "qwen4-mtp3-q8" else "Q4_0"
            draft = shards[0].with_name(f"mtp-Qwen4-35B-A3B-{quant}.gguf")
            spec_type = "draft-mtp"
        else:
            draft = None
        if draft is not None:
            paths.append(draft)
            command += ["--spec-type", spec_type, "--spec-draft-model", str(draft),
                        "--spec-draft-ngl", "all"]
        command += profile
    elif engine in QWEN4_SPLASH_PROFILES:
        directory = LOCAL / "qwen4/splash-m1"
        binary = directory / ".venv/bin/python"
        draft = LOCAL / "qwen4/dflash2"
        paths = [binary, directory / "build/splash", draft / "config.json", draft / "model.safetensors"]
        if engine == "qwen4-splash-mlx":
            weights = LOCAL / "qwen4/mlx-serving" / QWEN4_MLX_MODEL
            paths.extend([*qwen4_mlx_files(weights), weights / "tokenizer.json", weights / "chat_template.jinja"])
        else:
            shards = qwen4_weights()
            weights = shards[0]
            paths.extend(shards)
        env.pop("SPLASH_API_KEY", None)
        xcode = Path("/Applications/Xcode.app/Contents/Developer")
        if xcode.is_dir():
            env.setdefault("DEVELOPER_DIR", str(xcode))
        env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                   SPLASH_DATA_DIR=str(LOCAL / "qwen4/splash-data"))
        command = [str(binary), "-u", str(directory / "install/launcher.py"), "serve",
                   "--model", MODEL_IDS[engine], "--model-dir", str(weights),
                   "--draft-model", str(draft), "--language-only", "--host", HOST,
                   "--port", str(PORTS[engine]), "--max-context", str(context),
                   "--max-concurrent-requests", "1", "--max-cache-disk", "0", "--idle-release", "off",
                   "--weights", "original", "--kv-format", "bf16", "--cached-states", "exact",
                   "--expert-memory", "off", *QWEN4_SPLASH_PROFILES[engine]]
    elif engine in QWEN4_OMLX_PROFILES:
        directory = LOCAL / "qwen4/omlx"
        binary = directory / "venv/bin/omlx"
        base_path = directory / f"{engine}-{context}"
        models = LOCAL / "qwen4/mlx-models"
        checkpoint = models / QWEN4_MLX_MODEL
        paths = [binary, *qwen4_mlx_files(checkpoint), checkpoint / "tokenization_qwen4.py",
                 checkpoint / "encoding_qwen4.py", checkpoint / "tiktoken.model"]
        model_settings = {
            "model_alias": MODEL_IDS[engine], "max_context_window": context, "enable_thinking": False,
            "qwen4_ple_ssd_offload": True, "trust_remote_code": True,
            "mtp_enabled": QWEN4_OMLX_PROFILES[engine],
        }
        if QWEN4_OMLX_PROFILES[engine]:
            model_settings["mtp_fixed_depth"] = 1
        base_path.mkdir(parents=True, exist_ok=True)
        (base_path / "model_settings.json").write_text(json.dumps({
            "version": 3, "models": {QWEN4_MLX_MODEL: model_settings},
        }, indent=2) + "\n")
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                   HF_MODULES_CACHE=str(directory / "modules"))
        command = [str(binary), "serve", "--headless", "--no-hf-cache", "--no-cache",
                   "--max-concurrent-requests", "1",
                   "--host", HOST, "--port", str(PORTS[engine]), "--base-path", str(base_path),
                   "--model-dir", str(models)]
    elif engine in SPLASH_ENGINES:
        directory = LOCAL / "splash"
        binary = directory / "python/bin/python3"
        draft = LOCAL / "flash-next-dflash2"
        weights = q2
        if engine in (SPLASH_Q3, SPLASH_Q3_EXACT):
            weights, table = iq3_weights()
        if engine == SPLASH_Q4:
            # Unsloth UD-IQ4_XS, a standard 4-bit GGUF; Splash cannot read the Dwarf Star Q4 pack.
            weights = LOCAL / "iq4/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf"
            table = weights.with_name(weights.name.replace("00001-of", "00004-of"))
        paths = (binary, weights, table, draft / "config.json", draft / "model.safetensors")
        env.pop("SPLASH_API_KEY", None)
        env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                   SPLASH_DATA_DIR=str(LOCAL / "splash-data"))
        command = [str(binary), "-u", str(directory / "install/launcher.py"), "serve",
                   "--model", MODEL_IDS[engine], "--model-dir", str(weights),
                   "--draft-model", str(draft), "--host", HOST, "--port", str(PORTS[engine]),
                   "--max-context", str(context), "--max-concurrent-requests", "1",
                   "--max-cache-disk", "0", "--idle-release", "off"]
        if engine == SPLASH_Q3_EXACT:
            # Precision test: keep weights as stored and the KV cache and cached states at full precision.
            command += ["--weights", "original", "--kv-format", "bf16", "--cached-states", "exact"]
        else:
            command += ["--weights", "auto"]
    else:
        directory = LOCAL / ("ds4-upstream" if engine == Q4 else "ds4-fork")
        binary = directory / "ds4-server"
        env = {key: value for key, value in env.items() if not key.startswith("DS4_")}
        command = [str(binary), "--metal", "--mtp", "--ctx", str(context),
                   "--host", HOST, "--port", str(PORTS[engine])]
        if engine == Q4:
            weights = directory / "gguf/Qwen3.8-Flash-Next-Q4.gguf"
            paths = (binary, weights)
            command += ["--ssd-streaming", "--prefill-chunk", "128"]
        else:
            weights = q2
            if engine == Q3:
                weights, table = iq3_weights()
            mtp = models / "Qwen3.8-Flash-Next-MTP-block.gguf"
            paths = (binary, weights, table, mtp)
            env.update(DS4_QWEN_NGRAM_GGUF=str(table), DS4_QWEN_MTP_GGUF=str(mtp),
                       DS4_QWEN4_MOE_TAILS="1")
            command += ["--prefill-chunk", "1024"]
        command += ["-m", str(weights)]
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Missing {path}. See README.md for model and engine paths.")
    return command, directory, env


def check_port(engine):
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind((HOST, PORTS[engine]))
        except OSError as exc:
            raise ValueError(f"Port {PORTS[engine]} is unavailable: {exc}") from exc


@contextlib.contextmanager
def local_lock():
    LOCAL.mkdir(exist_ok=True)
    with (LOCAL / "server.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("A server or benchmark from this project is already running.") from exc
        yield


@contextlib.contextmanager
def server(engine, launch, output=None):
    check_port(engine)
    command, directory, env = launch
    process = subprocess.Popen(command, cwd=directory, env=env, stdout=output,
                               stderr=subprocess.STDOUT, start_new_session=True)
    try:
        yield process
    finally:
        if process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def wait_ready(engine, process, timeout=300):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise ValueError(f"{engine} exited with status {process.returncode} during startup.")
        try:
            if engine in QWEN4_PROFILES:
                with HTTP.open(f"http://{HOST}:{PORTS[engine]}/health", timeout=2):
                    pass
            with HTTP.open(f"{endpoint(engine)}/models", timeout=2) as response:
                models = json.load(response)["data"]
            if any(model["id"] == MODEL_IDS[engine] for model in models):
                return
        except OSError:
            pass
        time.sleep(1)
    raise ValueError(f"{engine} did not advertise {MODEL_IDS[engine]} within {timeout} seconds.")


def measure(engine, prompt, max_tokens, *, sampling=None):
    payload = {"model": MODEL_IDS[engine], "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "none",
               "stream": True, "stream_options": {"include_usage": True}}
    if engine in QWEN4_PROFILES or engine in QWEN4_OMLX_PROFILES:
        payload.update(reasoning_effort="off", cache_prompt=False)
    elif engine in QWEN4_SPLASH_PROFILES:
        payload["cache_salt"] = uuid.uuid4().hex
    if sampling is not None:
        payload.update(sampling)
    request = urllib.request.Request(f"{endpoint(engine)}/chat/completions",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    first = last = usage = finish = timings = None
    content, reasoning = [], []
    try:
        with HTTP.open(request, timeout=180) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                event = line[5:].strip()
                if event == b"[DONE]":
                    break
                chunk = json.loads(event)
                if chunk.get("error"):
                    raise ValueError(f"{engine} returned {chunk['error']}")
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if chunk.get("timings"):
                    timings = chunk["timings"]
                for choice in chunk.get("choices", []):
                    finish = choice.get("finish_reason") or finish
                    delta = choice.get("delta", {})
                    text = delta.get("content") or ""
                    thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if text or thought:
                        last = time.perf_counter()
                        if first is None:
                            first = last
                        content.append(text)
                        reasoning.append(thought)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise ValueError(f"{engine} returned HTTP {exc.code}: {detail}") from exc
    elapsed = time.perf_counter() - start
    if finish is None or first is None or usage is None or not usage.get("completion_tokens"):
        raise ValueError(f"{engine} did not return a complete stream with token usage.")
    count = usage["completion_tokens"]
    decode_rate = (count - 1) / (last - first) if count > 1 and last > first else None
    result = {"usage": usage, "ttft_s": first - start, "elapsed_s": elapsed,
              "decode_tok_s": decode_rate, "finish_reason": finish,
              "response": "".join(content), "reasoning": "".join(reasoning)}
    if timings is not None:
        result["server_timings"] = timings
    return result


def compare(args):
    engines = args.engines
    launches = {engine: launch_command(engine, args.context) for engine in engines}
    prompts = sorted((ROOT / "prompts").glob("*.txt"))
    if args.prompt:
        prompts = [args.prompt.resolve()]
    if args.quick:
        prompts = prompts[:1]
    cases = {path.stem: path.read_text().strip() for path in prompts}
    if not cases or not all(cases.values()):
        raise ValueError("Provide at least one nonempty prompt file.")
    max_tokens = args.max_tokens or (128 if args.quick else 400)
    now = dt.datetime.now().astimezone()
    out = ROOT / "results" / now.strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    settings = {"started_at": now.isoformat(), "platform": platform.platform(),
                "context": args.context, "max_tokens": max_tokens, "rounds": args.rounds,
                "temperature": 0, "reasoning_effort": "none", "prompts": cases, "engines": {}}
    for engine, (command, directory, env) in launches.items():
        entry = {"command": command, "model_id": MODEL_IDS[engine]}
        if engine in QWEN4_PROFILES:
            entry["version"] = subprocess.check_output([command[0], "--version"], cwd=directory,
                                                        env=env, stderr=subprocess.STDOUT, text=True).strip()
            entry["reasoning_effort"] = "off"
            if engine in QWEN4_DFLASH_BUILD:
                with contextlib.suppress(FileNotFoundError):
                    entry["revision"] = (LOCAL / "qwen4/llama-dflash-src/revision").read_text().strip()
        elif engine in QWEN4_SPLASH_PROFILES:
            entry["version"] = subprocess.check_output(command[:3] + ["--version"], cwd=directory,
                                                        env=env, text=True).strip()
            with contextlib.suppress(FileNotFoundError):
                entry["revision"] = (directory / "revision").read_text().strip()
        elif engine in QWEN4_OMLX_PROFILES:
            entry["version"] = subprocess.check_output([command[0], "--version"], cwd=directory,
                                                        env=env, text=True).strip()
            entry["reasoning_effort"] = "off"
            base_path = Path(command[command.index("--base-path") + 1])
            entry["model_settings"] = json.loads((base_path / "model_settings.json").read_text())
        elif engine in SPLASH_ENGINES:
            entry["version"] = subprocess.check_output(command[:3] + ["--version"], cwd=directory,
                                                        env=env, text=True).strip()
            entry["draft_revision"] = (LOCAL / "flash-next-dflash2/revision").read_text().strip()
        else:
            entry["revision"] = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                         cwd=directory, text=True).strip()
            entry["environment"] = {key: val for key, val in env.items() if key.startswith("DS4_")}
        settings["engines"][engine] = entry
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Saving results to {out}", flush=True)
    results = []
    with (out / "results.jsonl").open("w") as records:
        for round_number in range(1, args.rounds + 1):
            order = engines if round_number % 2 else reversed(engines)
            for engine in order:
                log_path = out / f"round-{round_number}-{engine}.log"
                print(f"Round {round_number}: starting {engine}", flush=True)
                try:
                    with log_path.open("w") as log, server(engine, launches[engine], log) as process:
                        wait_ready(engine, process)
                        measure(engine, "Reply with the single word ready.", 8)
                        for name, prompt in cases.items():
                            metrics = measure(engine, prompt, max_tokens)
                            result = {"engine": engine, "round": round_number, "prompt": name, **metrics}
                            records.write(json.dumps(result, ensure_ascii=False) + "\n")
                            records.flush()
                            results.append(result)
                            rate = metrics['decode_tok_s']
                            speed = f"{rate:.1f} tok/s" if rate is not None else "decode rate unavailable"
                            count = metrics['usage']['completion_tokens']
                            print(f"  {name}: {speed}, {metrics['ttft_s']:.2f}s TTFT, {count} tokens", flush=True)
                        if engine in QWEN4_SPLASH_PROFILES:
                            with contextlib.suppress(OSError):
                                with HTTP.open(f"http://{HOST}:{PORTS[engine]}/status", timeout=5) as response:
                                    log_path.with_suffix(".status.json").write_bytes(response.read())
                except (OSError, ValueError) as exc:
                    raise ValueError(f"{exc} Server log: {log_path}") from exc
    for engine in engines:
        rows = [result for result in results if result["engine"] == engine]
        ttft = statistics.median(row["ttft_s"] for row in rows)
        rates = [row["decode_tok_s"] for row in rows if row["decode_tok_s"] is not None]
        speed = f"{statistics.median(rates):.1f} tok/s" if rates else "decode rate unavailable"
        print(f"{engine}: median {speed}, {ttft:.2f}s TTFT ({len(rows)} requests)")


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def exit_on_signal(signum, _frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    serve = subparsers.add_parser("serve", help="serve one engine for Cline or curl")
    serve.add_argument("engine", choices=ENGINES)
    run = subparsers.add_parser("compare", help="run local coding prompts and save results")
    run.add_argument("--engines", choices=ENGINES, nargs="+", default=[SPLASH, FORK])
    run.add_argument("--rounds", type=positive, default=2)
    run.add_argument("--max-tokens", type=positive)
    run.add_argument("--prompt", type=Path, help="use one custom text file instead of the bundled prompts")
    run.add_argument("--quick", action="store_true", help="use one prompt and a 128-token default cap")
    for command in (serve, run):
        command.add_argument("--context", type=positive, default=4096)
    args = parser.parse_args()
    for signum in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(signum, exit_on_signal)
    try:
        with local_lock():
            if args.action == "compare":
                compare(args)
            else:
                print(f"{endpoint(args.engine)}  •  {MODEL_IDS[args.engine]}", flush=True)
                with server(args.engine, launch_command(args.engine, args.context)) as process:
                    return process.wait()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
