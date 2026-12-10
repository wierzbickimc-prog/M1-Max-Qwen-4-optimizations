# Game-building benchmark, December 5, 2026

Qwen4 35B (Splash MLX, oQ4e) against Qwen3.8 Flash Next (Splash, IQ3_XXS at full precision) on an M1 Max with 64 GiB. Each answer is one HTML game from one prompt, scored by 10 to 12 rule checks in Chrome.

## Recommendations

1. **Use Qwen4 at `low` effort with the thinking preset for game building.** It averaged 91% over eight games with a 3.0-minute median, and no answer fell below 70%.
2. **Do not rely on thinking-off for one-shot games.** Qwen4 `off` averaged 47% and Flash Next `off` 44%, with four games each.
3. **Follow a failed first draft with one agent repair that names the failures.** Six of eight repairs passed every check.
4. **Use Qwen4 `high` as the second attempt.** It scored 98% on the repeat run and 69% on the first, including one 1/10 Sokoban.
5. **Skip `xhigh` on both models.** It cost the most time and did not score higher.
6. **Flash Next is not worth its time on this task.** Its best setting, `medium`, averaged 63% at a 13-minute median.

## Top settings, eight games each

Main run plus repeat run with new seeds.

| Setting | Mean checks passed | Fully passing | Games under 25% | Median time | Total time | Thinking cap hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 `low` | 91% | 4 | 0 | 177 s | 28 min | 1 |
| Qwen4 `high` | 83% | 4 | 1 | 282 s | 40 min | 2 |
| Flash Next `medium` | 63% | 4 | 2 | 781 s | 94 min | 6 |
| Flash Next `xhigh` | 56% | 2 | 3 | 942 s | 126 min | 8 |

Fully passing means every check passed with no page errors or external requests.

## All settings, main run (four games each)

| Model | Setting | Mean checks passed | Fully passing | Median time |
| --- | --- | ---: | ---: | ---: |
| Qwen4 | `off` | 47% | 0 | 103 s |
| Qwen4 | `off-pp0` | 59% | 0 | 96 s |
| Qwen4 | `low` | 91% | 2 | 177 s |
| Qwen4 | `high` | 69% | 1 | 282 s |
| Qwen4 | `xhigh` | 50% | 2 | 350 s |
| Flash Next | `off` | 44% | 1 | 234 s |
| Flash Next | `off-pp0` | 28% | 0 | 202 s |
| Flash Next | `low` | 57% | 1 | 531 s |
| Flash Next | `medium` | 75% | 3 | 799 s |
| Flash Next | `xhigh` | 64% | 1 | 942 s |

## Checks passed by game (main run, repeat run)

| Setting | Falling blocks | Bomb grid | Sokoban | Merge |
| --- | --- | --- | --- | --- |
| Qwen4 `low` | 11, 11 of 12 | 12, 12 of 12 | 10, 10 of 10 | 8, 8 of 11 |
| Qwen4 `high` | 9, 12 of 12 | 11, 12 of 12 | 1, 9 of 10 | 11, 11 of 11 |
| Flash Next `medium` | 0, 12 of 12 | 12, 5 of 12 | 10, 6 of 10 | 11, 0 of 11 |
| Flash Next `xhigh` | 8, 12 of 12 | no file twice | 9, 9 of 10 | 11, 0 of 11 |

Both Flash Next `xhigh` bomb-grid answers ran into the 32,768-token output limit.

## Agent repair in OpenCode

One attempt per failed answer, 8,192-token thinking cap per request, 15-minute limit.

| Setting | Game | Before | After | Time |
| --- | --- | ---: | ---: | ---: |
| Qwen4 `low` | Falling blocks | 11/12 | 12/12 | 756 s |
| Qwen4 `low` | Merge | 8/11 | 11/11 | 250 s |
| Qwen4 `low` | Falling blocks | 11/12 | 12/12, with a page error | 84 s |
| Qwen4 `low` | Merge | 8/11 | 11/11 | 505 s |
| Flash Next `medium` | Falling blocks | 0/12 | 12/12 | 514 s |
| Flash Next `medium` | Bomb grid | 5/12 | 12/12 | 345 s |
| Flash Next `medium` | Sokoban | 6/10 | 6/10, timed out | 900 s |
| Flash Next `medium` | Merge | 0/11 | 9/11, with a page error | 282 s |

The repair prompt included the names of the failed checks. A vaguer bug report would likely do worse.

## Other findings

- **Effort does not bound thinking length.** Qwen4 `low` used 2,189 to 16,384 thinking tokens. All three Flash Next thinking levels hit the 16,384 cap on most main-run games, so they were poorly separated.
- **Presence penalty showed no consistent effect.** Setting it to 0 with thinking off moved Qwen4 from 47% to 59% and Flash Next from 44% to 28%.
- **Speed.** Median decode was 87 tok/s (Qwen4, thinking off), 65 (Qwen4, thinking), 45 (Flash Next, off) and 33 (Flash Next, thinking).

## Limits

- Eight games per top setting and four per other setting. Single games swung from 0 to full marks between seeds, so gaps under about 20 points are not meaningful.
- This compares complete serving setups, including quantization and draft model.
- Scores cover rule behavior only. Looks and game feel were not scored.
- One early misreading of a rule can fail several checks at once.
- A few answers use random pieces or tiles where the rules forbid it, so their scores move by one or two checks between gradings.
- The bomb-grid rules did not say whether `load()` receives the map as rows or as one string. The grader now accepts either, and the main run was regraded. The original scores are in `results-original-grading.jsonl`.
- Calibration used a different cap and rules text and is excluded.

## Settings and data

Thinking off: temperature 0.7, top-p 0.8, top-k 20, min-p 0, presence penalty 1.5 (0 for `off-pp0`). Thinking on: temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 0. Context 49,152, output cap 32,768, thinking cap 16,384, 20 minutes per generation.

Raw answers, screenshots and blind galleries for visual scoring are in these local folders, which Git ignores:

- [Main run](results/games-20261205-120219/summary.md) · [gallery](results/games-20261205-120219/gallery.html)
- [Repeat run](results/games-20261205-164427/summary.md) · [gallery](results/games-20261205-164427/gallery.html)
- [Agent repairs](results/games-repair-20261205-193841/results.jsonl)
