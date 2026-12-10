#!/usr/bin/env python3
"""False negative / false positive DPMO per setting, per attempt and for the committed baseline.

Defect to catch: a missing tip. False negative = missing tip read as filled (the dangerous miss).
False positive = filled tip read as missing (false alarm). Opportunities for each are the wells that
truly are missing / filled. 'Unsure' wells are reported apart. Slot calls are counted the same way.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / ".local/deck-runs/deck-20261205-a"
SETS = ROOT / ".local/deck/sets"


def dpmo(truth, preds):
    c = dict(fn=0, miss=0, fp=0, fill=0, unsure=0, wells=0, slot_wrong=0, slot_unsure=0, slots=0)
    for item in truth:
        p = preds.get(item["file"], {})
        reads = p.get("wells", {}) if isinstance(p.get("wells"), dict) else {}
        for slot, want in item["wells"].items():
            got = reads.get(slot)
            got = got if isinstance(got, str) and len(got) == 96 else "?" * 96
            for w, g in zip(want, got):
                c["wells"] += 1
                c["miss" if w == "0" else "fill"] += 1
                if g == "?":
                    c["unsure"] += 1
                elif g != w:
                    c["fn" if w == "0" else "fp"] += 1
        slots = p.get("slots", {}) if isinstance(p.get("slots"), dict) else {}
        for slot, want in item["slots"].items():
            if want == "ignore":
                continue
            c["slots"] += 1
            got = slots.get(slot, "unsure")
            if got == "unsure" or got not in ("empty", "tip20", "tip200", "agar", "echo", "pcr", "reservoir", "gel"):
                c["slot_unsure"] += 1
            elif got != want:
                c["slot_wrong"] += 1
    m = lambda a, b: round(1e6 * a / b) if b else None
    return {"FN_dpmo": m(c["fn"], c["miss"]), "FP_dpmo": m(c["fp"], c["fill"]), "unsure_dpmo": m(c["unsure"], c["wells"]),
            "slot_wrong_dpmo": m(c["slot_wrong"], c["slots"]), "FN": c["fn"], "missing_wells": c["miss"],
            "FP": c["fp"], "filled_wells": c["fill"], "unsure_wells": c["unsure"]}


def main():
    out = {}
    for split in ("val", "test"):
        truth = json.loads((SETS / f"{split}.json").read_text())
        views = {"all": truth}
        if split == "test":
            views["nov30"] = [t for t in truth if t["day"] == "2026-11-30"]
        base = json.loads((ROOT / f".local/deck/baseline/{split}.json").read_text())
        for view, rows in views.items():
            out[f"baseline/{split}/{view}"] = dpmo(rows, base)
            for d in sorted(RUN.iterdir()):
                for cyc in sorted(d.glob("cycle-*"), key=lambda p: int(p.name.split("-")[1])) if d.is_dir() else []:
                    f = cyc / f"pred-{split}.json"
                    if f.exists():
                        out[f"{d.name}/{cyc.name}/{split}/{view}"] = dpmo(rows, json.loads(f.read_text()))
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
