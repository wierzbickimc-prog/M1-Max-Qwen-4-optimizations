# Local LLM Bench

Benchmark local Qwen models on an Apple M1 Max with 64 GiB of unified memory.

## Qwen4-35B-A3B

The Qwen4 GGUF profiles use the same ggml-org Q4_K_M text target. Qwen4 and Flash Next share Gated DeltaNet, Qwen sparse attention, hyper-connections, the PLE n-gram table, and a native MTP layer. Qwen4 shrinks the backbone from 48 layers and 512 routed experts to 40 layers and 256. Its quantized PLE table adds roughly 11 GB to the download. [Qwen4 release](https://github.com/QwenLM/Qwen4) · [GGUF packaging](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)

### M1 Max results from December 4, 2026

These are medians of three single-user coding requests on the 24-core GPU, with a 4K context, greedy decoding, and a 400-token output cap. All three requests reached the cap in each configuration.

| Configuration | Decode (tok/s) | TTFT (s) | Draft acceptance |
| --- | ---: | ---: | ---: |
| llama.cpp baseline | 40.4 | 0.54 | |
| MTP depth 1, Q4_0 | 52.3 | 0.58 | 85% |
| MTP depth 2, Q4_0 | 50.2 | 0.57 | 61% |
| MTP depth 3, Q4_0 | 43.7 | 0.58 | 44% |
| MTP depth 3, Q8_0 | 42.7 | 0.61 | 48% |
| Patched llama.cpp baseline | 40.5 | 0.53 | |
| Patched llama.cpp with DFlash2, depth 5 | 54.9 | 0.55 | 46% |
| Splash M1 with DFlash2 and streamed PLE | 74.0 | 0.34 | |
| Splash M1 with DFlash2 and resident PLE | 76.7 | 0.34 | |
| Splash M1 with resident PLE and full draft verification | 76.3 | 0.34 | |

MTP depth 1 improved the stock llama.cpp median by 30%. DFlash2 improved the patched llama.cpp median by 36%. Splash combines its own Apple7 Metal kernels, verifier and safetensors draft. Keeping the PLE table resident raised its peak Metal allocation from 21.6 to 32.4 GiB. Both Splash paths kept all routed experts resident. [MTP results](results/20261204-101139-628168/results.jsonl) · [llama.cpp DFlash2 results](results/20261204-101413-177059/results.jsonl) · [Splash results](results/20261204-101533-814465/results.jsonl)

On a 12,091-token ledger prompt with a 32K limit, both Splash profiles returned both reference IDs and statuses correctly. Streaming the table reached 77.6 tok/s after 18.9 s to first token and peaked at 21.8 GiB of Metal allocations. Loading it in full reached 79.6 tok/s after 19.0 s and peaked at 32.5 GiB. The streamed profile is the lower-memory choice at this context. The stock llama.cpp 1,024-token physical batch reduced TTFT from 25.4 to 23.2 s at roughly 39 tok/s decode. MTP depth 1 and the larger batch together reached 51.6 tok/s after 25.6 s to first token. Each configuration had one request. [Long-prompt results](results/20261204-101740-745085/results.jsonl) · [Combined MTP and prefill result](results/20261204-103030-388245/results.jsonl)

At a 1,024-token cap, Qwen4 passed the retry-deadline and SQLite transaction checks. It returned a list inside the interval result when a disjoint input pair was itself a list. Flash Next IQ3 passed the interval and transaction checks and skipped the mandatory first attempt when the deadline had already passed. Qwen4 reached the output cap on all three prompts. The stock and depth-2 MTP runs had identical check outcomes. [Qwen4 answers](results/20261204-100910-591558/results.jsonl) · [Flash Next answers](results/qwen4-flash-reference-20261204-094944-129041/results.jsonl)

In one 32K Windfall Beacon OpenCode trial, streamed Splash saved a first HTML file at 118.7 s and four versions in 313.1 s. The agent exhausted its context while revising. The browser failed all four versions on movement or steering to the first beacon. The earlier Flash Next IQ3 exact run passed one of three full attempts. [Qwen4 scene result](results/windfall-beacon-20261204-102148-743847/round-1-qwen4-splash/result.json) · [Flash Next scene results](results/windfall-beacon-20261203-140949-510602/results.jsonl)

The installed Dwarf Star fork rejects Qwen4's 2,048-wide GGUF. MTPLX 2.13.3 registers the Flash Next `qwen4_exp` family, and its Qwen4 optimized-speed repository had no weights when checked. The MTP depth sweep tests the same tuning lever in llama.cpp. [Installed Dwarf Star revision](https://github.com/paperniuk/ds4/tree/31a6c7321876f483bd7e14235d6a43f2f64a6753) · [MTPLX release](https://github.com/youssofal/MTPLX/releases/tag/v2.13.3)

### Quality recheck

With the same Q4_K_M GGUF and a 2,048-token cap, stock llama.cpp passed two of three checks on its first implementation. Both Splash modes passed one of three on the first implementation and two of three on their final implementation. Splash showed a faulty retry function before correcting it later in the answer. All three configurations failed the same interval edge case and passed all three two-turn invoice lookup probes. [Coding answers](results/20261204-110646-344993/results.jsonl) · [Tool probes](results/qwen4-tools-20261204-111421-961279/results.jsonl)

The fixed-token audit compared 516 next-token distributions on identical GGUF weights and BF16 KV storage, across windows up to 8,192 tokens. The engines agreed on the top token in 97.1% of positions. Perplexity on the same reference tokens was 3.20 in llama.cpp and 3.18 in Splash. The streamed and resident Splash PLE runs produced bit-identical logits at all 516 tested positions. These probes cover one fixed token stream and three coding prompts. [Fidelity summary](results/qwen4-fidelity-20261204-110922-831841/aggregate.json) · [Per-window scores](results/qwen4-fidelity-20261204-110922-831841/summary.json)

The retry answers diverged after 18 common reply tokens. At that prefix, the fixed-token test reproduced the split in the streamed answers. llama.cpp ranked “exception” higher and Splash ranked “clock” higher. The native Qwen4 tokenizer and official fast tokenizer produced identical token IDs for the matched coding prompts, the ledger prompt, and a Unicode and whitespace probe. [Retry divergence](results/qwen4-fidelity-20261204-110922-831841/retry-divergence.json) · [Tokenizer parity](results/qwen4-fidelity-20261204-110922-831841/tokenizer-parity.json)

Two additional runs of the retry prompt kept the distinction. Across all three attempts, llama.cpp passed with its first implementation three times. Splash with the streamed GGUF passed zero times on the first implementation and once on the final implementation. [Repeated retry answers](results/20261204-111904-198610/results.jsonl)

### MLX comparison

The MLX tests use the same pinned [oQ4e checkpoint](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/1818a053e7a73515b84be7661dd628c4db7e375f) in both engines. Splash uses its usual DFlash2 draft and Qwen's published fast tokenizer. oMLX uses the checkpoint's native tokenizer and runs once with MTP disabled and once with depth 1. All runs used the same coding prompts, a 4K context limit, and a 2,048-token output cap. Each setting had three requests.

| Configuration | Median decode | Median TTFT | First implementations | Final implementations |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp GGUF | 41.3 tok/s | 0.55 s | 2/3 | 2/3 |
| llama.cpp GGUF with MTP depth 1 | 53.2 tok/s | 0.58 s | 2/3 | 2/3 |
| Splash GGUF | 72.0 tok/s | 0.34 s | 1/3 | 2/3 |
| Splash MLX | 80.8 tok/s | 0.35 s | 1/3 | 2/3 |
| oMLX MLX | 57.3 tok/s | 0.84 s | 1/3 | 1/3 |
| oMLX MLX with MTP depth 1 | 66.1 tok/s | 0.65 s | 1/3 | 1/3 |

The MLX checkpoint raised Splash's median decode by 12% in this sample. Splash still presented a faulty retry implementation before correcting it. Both oMLX runs gave identical answers and allowed a retry exactly at the deadline. The GGUF-to-MLX comparison changes the quantization along with the weight format. [Splash MLX results](results/20261204-113031-047005/results.jsonl) · [oMLX results](results/20261204-113151-301201/results.jsonl) · [oMLX MTP results](results/20261204-113324-932399/results.jsonl)

llama.cpp with depth-1 MTP improved median decode by 29% and matched the baseline's pass and fail outcomes on all three prompts. Its first retry implementation met the deadline requirements. [MTP answers](results/20261204-114005-945969/results.jsonl) · [First implementation scores](results/20261204-114005-945969/grade-first.jsonl)

On the 12,091-token ledger prompt at a 32K context limit, Splash MLX reached 83.1 tok/s with 18.95 s to first token. oMLX MTP reached 51.5 tok/s with 27.41 s to first token. Both retrieved the correct references and statuses. Both reached the 384-token cap partway through the requested validation code. Each of the three MLX configurations also passed all three two-turn invoice tool probes. [Long-prompt results](results/20261204-113657-605507/results.jsonl) · [Tool probes](results/qwen4-tools-20261204-113820-711978/results.jsonl)

### Flash Next decision rerun

The matched rerun used a 32K context and disabled thinking. All three profiles passed six grounded RAG questions with the same retrieved evidence. Median prompt processing was 679 tok/s on Qwen4 Splash MLX, 444 tok/s on Qwen4 llama.cpp MTP and 331 tok/s on Flash Next IQ3 Splash. Median decode on the three Python prompts was 79, 52 and 43 tok/s respectively. [Responses](results/flash-qwen4-direct-20261204-140558-415509/results.jsonl) · [Token rates](results/flash-qwen4-direct-20261204-140558-415509/token-rates.csv)

Flash Next passed the interval edge case that both Qwen4 profiles missed. Qwen4 llama.cpp MTP passed the retry case that Flash Next and Qwen4 Splash MLX missed. All three passed the SQLite checks. [First implementations](results/flash-qwen4-direct-20261204-140558-415509/coding-first.jsonl) · [Final implementations](results/flash-qwen4-direct-20261204-140558-415509/coding-final.jsonl)

Both Qwen4 profiles passed the one-shot game, generating the HTML in 28 seconds on Splash MLX and 38 seconds in llama.cpp. Flash Next finished generating in 79 seconds and placed beacons beyond the skiff's movement bounds. All three completed their responses within the 12,288-token cap. [Browser checks](results/flash-qwen4-direct-20261204-140558-415509/direct-scores.jsonl)

All three agents produced a passing Windfall Beacon build. Qwen4 llama.cpp MTP saved its first passing version at 71 seconds, Qwen4 Splash MLX at 76 seconds, and Flash Next IQ3 at 121 seconds. Flash Next alone completed the Signal Garden repair cleanly before the cutoff, with a passing save at 34 seconds and a clean exit at 38 seconds. Qwen4 llama.cpp MTP saved a passing repair at 32 seconds and continued until the 180-second deadline. Qwen4 Splash MLX reached the context limit while revising and left a direction-control regression. A result-writing error interrupted scoring after the two Splash MLX attempts. Their saved artifacts and logs were recovered before the comparison was compiled. [Agent results](results/flash-qwen4-agent-20261204-141640-214003/results.jsonl)

### Reproduce the runs

Start the streamed Splash profile on port 8184 with a 32K context. Use `http://127.0.0.1:8184/v1` with model ID `local/qwen4-35b-a3b-q4`. If the existing Flash Next server has its weights resident, release them first using its idle-only `POST /v1/memory/release` endpoint.

```sh
python3 bench.py serve qwen4-splash --context 32768
```

| Experiment | Profiles |
| --- | --- |
| Native MTP draft depth with the Q4_0 head | `qwen4-q4`, `qwen4-mtp1`, `qwen4-mtp2`, `qwen4-mtp3` |
| Draft precision at depth 3 | `qwen4-mtp3`, `qwen4-mtp3-q8` |
| Resident PLE | `qwen4-ple-resident`, `qwen4-mtp1-ple-resident` |
| Larger physical prefill batch | `qwen4-q4`, `qwen4-prefill1024`, `qwen4-mtp1-prefill1024` |
| RadixArk DFlash2 in llama.cpp | `qwen4-dflash-base`, `qwen4-dflash2` |
| RadixArk DFlash2 in the Splash M1/M2 port | `qwen4-splash`, `qwen4-splash-ple-resident`, `qwen4-splash-verify-all` |
| oQ4e MLX weights in Splash and oMLX 0.8.5 | `qwen4-splash-mlx`, `qwen4-omlx`, `qwen4-omlx-mtp1` |

The llama.cpp profiles load `.local/qwen4/llama/llama-server` from [build b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977). Use the pinned target and MTP sidecars below. The benchmark runs text-only, with one slot and reasoning off, and disables prompt reuse for the timed requests.

```sh
.local/hf-venv/bin/hf download ggml-org/Qwen4-35B-A3B-GGUF \
  Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf \
  Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf \
  mtp-Qwen4-35B-A3B-Q4_0.gguf mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --revision 06c1bf24df22f0045948928730f4ac8169a81f30 --local-dir .local/qwen4/gguf
python3 bench.py compare --engines qwen4-q4 qwen4-mtp1 qwen4-mtp2 qwen4-mtp3
```

The Splash Qwen4 profiles use the [M1/M2 port of 1.7.6](https://github.com/paperniuk/splash/pull/119) at `310faedd6dab77e276a949534d5aed6f378110b5`, built in `.local/qwen4/splash-m1` with `make all install-environment`. The release from upstream requires M3 or later. The llama.cpp DFlash2 profile uses [the Qwen4 DFlash2 patch](https://github.com/ggml-org/llama.cpp/pull/33695) at `c57ff65f950d89a03d9f30aa3807ef6e964c81c1`. Both DFlash2 tests use the [Qwen4-specific draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) under `.local/qwen4/dflash2`. Splash reads its original safetensors. The patched llama.cpp build reads `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` from the same directory.

For the MLX runs, put the pinned oQ4e snapshot under `.local/qwen4/mlx-models/Qwen4-35B-A3B-oQ4e-mtp`. The oMLX profiles use its bundled native tokenizer and `.local/qwen4/omlx/venv/bin/omlx` from oMLX 0.8.5, with xgrammar 0.2.9 for tool calls. Splash reads a symlinked view of the same weights under `.local/qwen4/mlx-serving/Qwen4-35B-A3B-oQ4e-mtp`. Place the official Qwen4 `tokenizer-compat` files under `.local/qwen4/target-config/tokenizer-compat` and run `python3 .local/qwen4/prepare-oq4e.py` from this directory to build that view.

Repeat the longer coding comparison with the same output cap.

```sh
python3 bench.py compare --engines qwen4-q4 qwen4-mtp1 qwen4-splash qwen4-splash-mlx qwen4-omlx qwen4-omlx-mtp1 \
  --context 4096 --max-tokens 2048 --rounds 1
```

## Game-building reasoning benchmark

`game_bench.py` compares Qwen4 35B (Splash MLX) with Flash Next IQ3 (Splash, full precision) across their reasoning efforts. Each answer is one HTML game built from one prompt. Stop any SwiftBar server first, then run:

```sh
python3 game_bench.py
```

| Model | Cells | Sampling |
| --- | --- | --- |
| Both | `off` | Vendor instruct preset: temperature 0.7, top-p 0.8, top-k 20, min-p 0, presence penalty 1.5 |
| Qwen4 | `low`, `high`, `xhigh` | Vendor thinking preset: temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 0 |
| Flash Next | `low`, `medium`, `xhigh` | Same thinking preset |
| Both, opt-in | `off-pp0` | Instruct preset with presence penalty 0 |

Presets come from the [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Flash Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) model cards. The default is three rounds (falling blocks, bomb grid, Sokoban) of eight cells, with a `--minutes 120` budget that only starts whole rounds. A fourth game, a 2048-style merge, is available through `--games`. Every thinking cell gets the same 8,192-token thinking cap, a 24,576-token output cap and a 750-second limit.

Prompts in [games/](games/) state exact rules and a `window.game` hook. [games/check.cjs](games/check.cjs) scores 10 to 12 behavior checks per game with key presses in Chrome. The files in `games/reference/` pass all checks and exist to test the grader. Each run writes `results.jsonl`, `summary.md` and a blind `gallery.html` for visual scoring under `results/games-*`.

Test the presence penalty separately with `python3 game_bench.py --cells off off-pp0`.

[Results and recommendations from December 5, 2026](GAME_BENCH_RESULTS.md). `game_repair.py` gives failed answers one OpenCode repair attempt.

## Qwen4 speed study from December 9, 2026

This study looked for more Qwen4 decode speed without changing outputs: same sampling, thinking effort, weights and KV precision. `splash_ab.py` builds each server configuration from the live SwiftBar launcher entry and changes only the flags it names, restarting servers every round in alternating order. `agent_turns.py` replays a tool-using, multi-turn conversation and reads each turn's cache use from the server log. Medians below come from three coding prompts with a 2,048-token cap (1,024 in Test 0). "Pooled" is total tokens over total decode time.

**Where daily speed goes.** 1,963 logged SwiftBar requests decoded at 59–63 tok/s from 8K to 250K tokens of context. In Test 0 on 1.7.6, the bench flags reached 83.8 tok/s greedy. SwiftBar's server flags (3 lanes, 256K context, 36G cap) cost about 3–5%. The daily sampling preset and low-effort thinking brought it to 64.8 tok/s, because the draft's accepted tokens per cycle fell from 4.2 to 3.0. [Test 0](results/20261209-174708-test0/results.jsonl)

| Change, with the SwiftBar sampling preset | Before | After | Cost |
| --- | ---: | ---: | --- |
| Splash 1.7.6-m1 → 1.8.0-m1 with Inco's DFlash2 draft, thinking low | 66.6 tok/s | 68.7 tok/s | none |
| Same, thinking off | 76.6 tok/s | 78.0 tok/s | none |
| Resident PLE table (`--ple-memory off`) on 1.7.6, thinking low | 66.8 tok/s | 70.4 tok/s | `--max-memory 48G` |
| Same, thinking off | 76.0 tok/s | 75.1 tok/s | `--max-memory 48G` |

Each decode gain is within the spread between rounds. With RadixArk's draft, 1.8.0 was 2% slower than 1.7.6. Under the 36G cap, a resident PLE table leaves 106K tokens of context and one lane, so the server refuses `--max-context 262144`. In the agent replay, 1.8.0 prefilled none of the previous reply again (1.7.6 averaged 77 tokens a turn), and its slowest follow-up TTFT fell from 2.6 to 0.4 s. Its median TTFT stayed at 0.3 s. Greedy answers differ between runs on both builds, so text comparison cannot check determinism. [Upgrade A/B](results/20261209-182031-upgrade180/results.jsonl) · [Agent replay](results/20261209-192918-agent180/results.jsonl) · [Resident PLE](results/20261209-200338-ple/results.jsonl)

In the upgrade A/B, another job used the GPU from 19:01. Leave out round 3 of `v180-radix-engine` and `v180-inco-engine` from those results, and in the agent replay round 2 of `v180-inco` overlapped it as well. The resident PLE results record an `other_gpu_job` flag; no request overlapped.

Since December 10, both Qwen4 SwiftBar profiles run Splash 1.8.0-m1 with Inco's draft and otherwise unchanged flags. Because `splash_ab.py` reads the live launcher entry, its `swiftbar` configuration now means 1.8.0. Each run's `settings.json` records the exact commands.

## Qwen3.8 Flash Next

The Q2 runs use the same ISTA GSQ-RCO Q2_0 target shards. Splash uses DFlash2 and Dwarf Star uses MTP, so the measurements compare the two serving stacks as configured.

## First local baseline

Two rounds on December 2, 2026 produced six timed requests per engine. Prompts were 105–184 tokens, and all responses reached the 400-token cap. Compare coding quality with a larger output cap. [Raw results](results/20261202-183930-783729/results.jsonl) · [Run settings](results/20261202-183930-783729/settings.json)

| Engine | Median decode | Median time to first token |
| --- | ---: | ---: |
| Splash M1/M2 | 52.0 tok/s | 0.69 s |
| Dwarf Star fork | 39.5 tok/s | 0.87 s |

## Run the comparison

```sh
cd "$HOME/Desktop/Local LLM Bench"
python3 bench.py compare
```

The default uses two rounds in alternating engine order, with three coding prompts in each round and one request at a time. Each server warms up once after launch. Requests use greedy sampling, reasoning disabled, a 4,096-token context limit, and up to 400 output tokens. The context limit includes the prompt and generated output. The following commands run a quick test or use a larger coding prompt.

```sh
python3 bench.py compare --quick --rounds 1
python3 bench.py compare --context 32768 --prompt /absolute/path/to/prompt.txt
```

Each run writes `settings.json`, server logs, and `results.jsonl` under `results/`. Time to first token (TTFT) is measured at the HTTP client. Decode rate uses the server-reported output token count and the time between the first and last streamed output. Chunking, early stops, and token accounting can affect this estimate. Compare the `usage` and `finish_reason` fields alongside speed. Cline tool calls and longer prompts can change throughput.

For a quality comparison, rerun with `--max-tokens 1024` and review the saved responses against the prompt requirements. Mark each requirement as pass or fail and record truncation separately. For the included prompts, check endpoint-touching and input mutation in the interval solution, deadline checks and exception propagation in the retry solution, and atomic rollback and missing-account handling in the transfer solution.

## Benchmark a game scene in OpenCode

[Windfall Beacon](scenes/windfall-beacon.txt) asks OpenCode to build a playable harbor scene in one HTML file. Each attempt starts with an empty project and one prompt. OpenCode can write and revise `index.html` within that attempt. The browser plays the submitted file with external requests blocked. The runner uses local Q2 weights by default, warms each server once, and starts a fresh OpenCode session for each attempt.

Use OpenCode, Node.js, and Google Chrome. Install the browser driver once and run the comparison.

```sh
npm install --prefix .local/scene-browser --no-audit --no-fund --save-exact playwright-core@1.65.2
python3 scene_bench.py
```

Use `--rounds 3` for a repeat comparison with alternating engine order. `--engines`, `--context`, `--max-tokens`, and `--timeout` control the run settings. Defaults are a 32,768-token context, up to 16,384 output tokens per request, and an eight-minute limit per attempt. The local provider uses the same timeout for response headers and stream chunks so a buffered file write can use the attempt's full budget.

The default `--sampling instruct` sends temperature 0.7, top-p 0.8, top-k 20, and min-p 0 with thinking disabled. This uses the instruct settings supported by Dwarf Star. Use `--sampling greedy` to send temperature 0 explicitly. [Qwen model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next#best-practices)

| Metric | How to score it |
| --- | --- |
| One-shot success | Pass when OpenCode exits within the time limit and produces only `index.html`, and the final file passes the browser checks for movement, proximity gating, all three activations, the counter, completion, reset, script errors, and external requests. |
| Time to first playable save | After the run, replay saved versions in order and record the timestamp of the earliest version that passes the browser checks, including runs that keep editing until the cutoff. |
| OpenCode runtime | Measure wall-clock time from OpenCode launch until it exits or reaches the cutoff. Server warm-up and browser grading happen outside this interval. |
| Niceness | Inspect the initial, first-beacon, and completed screenshots. Score each item below from 0 to 2 and total them out of 10. |

For the visual review, use 0 for absent or poor, 1 for adequate, and 2 for distinctive and effective.

- **Composition and depth**. How clearly the scene is arranged and how well the terrain, dock, and water convey space.
- **Lighting and atmosphere**. How well the palette, water treatment, and change from dusk to lit harbor work together.
- **Art and detail**. How much care and character the skiff, beacon structures, and harbor details show.
- **Readability**. How readily the player can spot the skiff, targets, controls, and progress.
- **Visual feedback**. How clearly an activation changes the scene and how well the completion view rewards the player.

The runner saves the exact prompt, settings, HTML, OpenCode events, browser checks, and screenshots under `results/windfall-beacon-*`. Each attempt polls for stable changes to `index.html` and keeps distinct versions in `saves/`. The browser tests directional and turn-and-thrust controls. It counter-steers to stop a drifting skiff, and when a scene keeps its heading private it infers the heading from the skiff's movement under thrust. The completion message counts as shown only when it is rendered at visible opacity. On macOS the runner keeps the Mac awake with `caffeinate`, because sleep pauses the attempt timer but not the save timestamps. The screenshots support a manual visual score.

## Use with Cline

Start one engine at a time. Use a 32,768-token context for an initial Cline session.

```sh
python3 bench.py serve splash-q2 --context 32768
# Or run this after stopping Splash with Ctrl+C.
python3 bench.py serve dwarf-q2 --context 32768
```

In Cline choose **OpenAI Compatible** and enter the matching Base URL and Model ID. If the API Key field requires a value, enter `local`. Set the context window to the value passed to `--context`. [Cline provider documentation](https://docs.cline.bot/provider-config/openai-compatible)

| Engine | Base URL | Model ID |
| --- | --- | --- |
| Splash | `http://127.0.0.1:8181/v1` | `local/flash-next-q2` |
| Dwarf Star | `http://127.0.0.1:8182/v1` | `qwen3.8-flash-next-chat` |

## Models kept on this Mac

SwiftBar uses `~/DwarfStar/launcher` and switches one server at a time on `http://127.0.0.1:8010/v1`.

| SwiftBar profile | Effort | Context | Model ID |
| --- | --- | ---: | --- |
| 1 · Qwen4 35B · Low | `low` | 262,144 tokens | `local/qwen4-35b-a3b-oq4e` |
| 2 · Qwen4 35B · High | `high` | 262,144 tokens | `local/qwen4-35b-a3b-oq4e` |
| 3 · Flash Next IQ3 · Medium | `medium` | 196,608 tokens | `local/flash-next-iq3` |
| 4 · Flash Next IQ3 · XHigh | `xhigh` | 196,608 tokens | `local/flash-next-iq3` |

These are the four settings repeated in the [game benchmark](GAME_BENCH_RESULTS.md). All use temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 0, repetition penalty 1.0 and a 16,384-token thinking cap. The server fixes the effort, so choose it in SwiftBar. OpenCode's reply limit is 32,768 tokens for both models. There is no thinking-off profile; the previous files are saved with the suffix `.bak-20261205-bench-best4`.

OpenCode defaults to Qwen4. When serving Flash Next through SwiftBar, select Flash Next IQ3 in OpenCode. Qwen4 llama.cpp remains available through the benchmark runner with its depth-1 Q4_0 draft. The unused Qwen4 Q8 MTP sidecar and the GGUF conversion of the Qwen4 DFlash2 draft were moved to Trash on December 4, 2026. Qwen4 Splash MLX uses the original DFlash2 safetensors draft.

## Try higher quants

**Dwarf Star IQ3_XXS.** The fork supports ISTA's `IQ3_XXS` target. Restore or download the IQ3 target shard, the shared Q2 n-gram shard, and the Flash Next MTP sidecar before running the comparison. The first shard adds about 47 GB of disk usage. Start at 4,096 tokens and check memory pressure before increasing context. [Model files](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main/IQ3_XXS)

```sh
mkdir -p .local/iq3
file=Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
curl -fL -C - -o ".local/iq3/$file.part" \
  "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/main/IQ3_XXS/$file" && \
  mv ".local/iq3/$file.part" ".local/iq3/$file"
python3 bench.py compare --engines dwarf-q2 dwarf-iq3
```

**Dwarf Star streamed Q4.** The upstream Q4 pack uses 165.11 GiB on disk and 69.74 GiB for model and MTP weights before context. The launcher enables Metal expert streaming and a 128-token prefill chunk. The pinned downloader uses the Hugging Face `hf` CLI. This comparison also changes the Dwarf Star build and model packaging. [Upstream Qwen setup](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/docs/QWEN38_FLASH_NEXT.md)

```sh
(cd .local/ds4-upstream && DS4_GGUF_DIR=./gguf sh ./download_model.sh qwen38-q4k)
python3 bench.py compare --engines dwarf-q2 dwarf-q4
```

IQ3 and Q4 are optional downloads. The baseline uses the existing model directory at `~/DwarfStar/models/flash-next`. Set `LLM_BENCH_MODELS` to point to another directory with the same layout.

## Local engine builds

| Component | Installed version |
| --- | --- |
| [Splash M1/M2](https://github.com/paperniuk/splash/releases/tag/1.7.5-m1) | `1.7.5-m1`, release archive SHA-256 `fc445fd239ed1b7d9565c7b09db7166fe3f0f0bcc182b50a780eab754ebe22d3` |
| [Splash DFlash2 draft](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6) | `a22a1744e85c17364dcc54a6a420af7135d4c7f6` |
| [Splash M1/M2 for Qwen4](https://github.com/paperniuk/splash/releases/tag/1.8.0-m1) | `1.8.0-m1` in `~/Library/Application Support/Splash-M1`, archive checked by the installer's SHA-256; engine SHA-256 `e8f172398fb781dfe52250048b7131f3d560643775ff66416b2d9c0accbcc14b` |
| [Inco Qwen4 DFlash2 draft](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c5a9152602aa9af9165e518f1df3aa09688217fe) | `c5a9152602aa9af9165e518f1df3aa09688217fe`, in `.local/qwen4/dflash2-inco` |
| [Dwarf Star fork](https://github.com/paperniuk/ds4/tree/31a6c7321876f483bd7e14235d6a43f2f64a6753) | `31a6c7321876f483bd7e14235d6a43f2f64a6753` |
| [Upstream Dwarf Star](https://github.com/antirez/ds4/tree/b3f50180ec2c7324892be1f50bc83555ccb8d5e7) | `b3f50180ec2c7324892be1f50bc83555ccb8d5e7` |

Builds, the Splash draft, and the Splash runtime cache live under `.local/`. The launcher binds to loopback and uses local model files. The benchmark runner uses the Python 3 standard library and records Dwarf Star revisions with Git.
