# OT-2 deck-reading benchmark: Qwen4 35B and Flash Next building a computer-vision model

Four SwiftBar settings each built a deck-photo reader in a sandboxed OpenCode workspace, with 3 feedback attempts. The better setting then kept iterating until its best hidden-test score gained less than 0.5 points over two attempts. Qwen4 high and Qwen4 low were both iterated (Qwen4 high by % right, Qwen4 low because it had the fewest dangerous misses).

![% right per attempt](DECK_BENCH_graph.png)

## Setup
- 185 unique ALH-01 photos (Nov 25, Nov 30, Dec 2, Dec 4). Answer key built by checking operator notes against enlarged, straightened crops of every tip rack. One note error found: Nov 30 photos listed as "H1 removed" actually have H1 filled and A12 empty.
- Split by scene: 99 training, 37 validation (errors go back to the model), 49 hidden test (never shown). Hidden test = all of Nov 30 (single tips pulled from a 20 µL rack, 21 photos), plus some Dec 2 mixed decks, 200 µL racks, Echo plates, reservoirs.
- Each attempt: up to 45 min of OpenCode work, then the harness retrains from scratch (10 min CPU cap, 4 GB), predicts validation and test in a throwaway copy, scores.
- Models run in a macOS sandbox (no read of answer key or other projects, no writes outside their folder, no network except the model server). Qwen4 used its own vision; Flash was text-only.
- Settings exactly as in SwiftBar (sampling, thinking budget 16,384). Qwen4 served with vision enabled.
- % right = mean of labware (occupied and empty slots), 20/200 tip type, wells (recall on present and on missing tips). "Unsure" counts as wrong. Guessing "all empty" scores 16.7%.
- Baseline = committed deck check (Built_Control_Room HEAD), asked about a tip rack in every slot plus the true racks' wells.

## % right by attempt (hidden test / validation)
| Setting | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Qwen4 high | 71.0 / 73.8 | 88.4 / 88.1 | **91.1 / 91.7** | 91.1 / 91.7 | 90.1 / 85.1 | |
| Qwen4 low | 44.1 / 48.1 | 0 / 0 (train over 10 min) | 80.9 / 74.3 | **82.9 / 78.4** | 76.1 / 72.8 | 51.9 / 55.8 |
| Flash medium | 90.9 / 80.8 | 86.9 / 81.5 | 86.9 / 81.5 | | | |
| Flash xhigh | 0 | 0 | 0 (never wrote train.py / predict.py) | | | |
| Baseline | 90.9 / 60.6 | | | | | |

Qwen4 high flattened at attempt 3 (best 91.1). Qwen4 low flattened after attempt 4 (best 82.9).

## False negative / false positive DPMO (the lean six sigma view)
False negative = missing tip read as filled (a robot would try to pick up a tip that is not there). False positive = filled tip read as missing (false alarm). Opportunities = wells that truly are missing / truly filled. Sigma level uses the standard 1.5 shift table.

**Hidden test, all 49 photos** (744 missing-tip wells, 3,672 filled wells)
| | FN DPMO | FP DPMO | Unsure DPMO | Wrong slot DPMO |
|---|---|---|---|---|
| Baseline | 21,505 (16) ≈3.5σ | 4,357 (16) | 43,705 | 7,435 |
| Qwen4 high, attempt 3 | 118,280 (88) ≈2.7σ | 14,706 (54) | 0 | 18,587 |
| Qwen4 low, attempt 4 | 75,269 (56) ≈2.9σ | 4,630 (17) | 6,793 | 111,524 |
| Qwen4 low, attempt 3 | 47,043 (35) | 37,854 (139) | 74,049 | 111,524 |
| Flash medium, attempt 1 | 125,000 (93) | 62,636 (230) | 0 | 91,078 |

**Nov 30 only: single tips pulled from a 20 µL rack, the one slice the baseline never saw** (88 missing, 1,928 filled)
| | FN DPMO | FP DPMO | Unsure DPMO |
|---|---|---|---|
| Baseline | **0** | **0** | 92,758 |
| Qwen4 high, attempt 3 | 772,727 (68 of 88) | 4,668 | 0 |
| Qwen4 low, attempt 4 | 318,182 (28 of 88) | 0 | 8,929 |
| Qwen4 low, attempt 3 | 193,182 (17 of 88) | 25,415 | 44,643 |
| Flash medium, attempt 3 | 693,182 (61 of 88) | 71,058 | 0 |

Full per-attempt numbers: `.local/deck-dpmo.json` (made by `decks/dpmo.py`).

## Findings
1. **No model beat the committed baseline on safety.** On Nov 30 the baseline made zero false calls and said "unsure" on 9% of wells. The best model (Qwen4 low) still missed 17 to 28 of the 88 pulled tips.
2. **% right overstates the models.** It pools wells across photos, so photos with whole racks full or empty dominate. Qwen4 high's 91% hides that it misses 77% of single pulled tips.
3. **More thinking does not win, finishing does.** Flash xhigh spent all 45 minutes exploring three times and delivered nothing (0%). Flash medium delivered 90.9% on its first attempt. Qwen4 low lost an attempt to a training script that ran past 10 minutes. Qwen4 high had the best % right, but low had fewer dangerous misses. One run per setting, so treat differences between Qwen4 high and low as weak.
4. **Feedback helps, then hurts.** Qwen4 high improved 71 to 91 over three attempts and then stalled. Qwen4 low peaked at attempt 4 and then fell to 52% by attempt 6. Validation errors were shown to the model each time, so validation scores are optimistic. The hidden test is the honest number.
5. **The approach was classic image processing, not deep learning.** Both leaders straighten each slot with the supplied corners (a proper perspective transform was the key fix), normalise brightness per photo, compute hand-built colour/edge/ring features, and fit tree ensembles (ExtraTrees for Qwen4 high; random forest, gradient boosting and logistic regression for Flash medium). Training takes 40 to 100 seconds.
6. **Speed:** decode 60-78 tok/s on Qwen4 and 33-37 on Flash, almost flat out to 140k-token prompts.

## Caveats
- The baseline was built from Nov 25, Dec 2 and Dec 4 photos, so its all-test numbers are partly in-sample. Nov 30 is the fair slice but has only 88 missing-tip opportunities.
- The baseline was told which racks exist and their size (as in production), the models were not.
- A fresh, new-day photo set (about 30 photos) would be a cleaner holdout.
- One run per setting, three to six attempts. Sampling is not fixed, so reruns will differ.
- Harness incident: a restart mid-run briefly recorded a bogus attempt; it was removed and rerun. Flash xhigh and Qwen4 low attempt 2 were not rerun (their failures were the models').
