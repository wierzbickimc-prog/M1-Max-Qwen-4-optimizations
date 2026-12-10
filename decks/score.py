#!/usr/bin/env python3
"""Score deck readings against the answer key.

% right is the mean of three equally weighted parts:
  labware   mean of accuracy on occupied slots and accuracy on empty slots
  tip type  tip rack slots given the right size (20 or 200)
  wells     mean of recall on filled wells and recall on empty wells
"unsure" and unanswered items count as not right. A dangerous miss is an empty well called filled.
"""

import argparse
import json
from pathlib import Path

CLASSES = ("empty", "tip20", "tip200", "agar", "echo", "pcr", "reservoir", "gel")
ROWS = "ABCDEFGH"
NAMES = [f"{r}{c}" for r in ROWS for c in range(1, 13)]


def ratio(right, total):
    return right / total if total else None


def mean(*values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def score(truth, predictions):
    """truth: list of {file, slots, wells}. predictions: {file: {slots, wells}}."""
    n = dict.fromkeys(("occ", "occ_ok", "emp", "emp_ok", "tip", "tip_ok", "fill", "fill_ok", "gone", "gone_ok",
                       "dangerous", "wrong_slot", "wrong_size", "false_missing", "unsure_slot", "unsure_well",
                       "racks", "racks_exact", "photos_unanswered"), 0)
    errors = []
    for item in truth:
        raw = predictions.get(item["file"]) if isinstance(predictions, dict) else None
        if not isinstance(raw, dict):
            n["photos_unanswered"] += 1
            raw = {}
        slots = raw.get("slots") if isinstance(raw.get("slots"), dict) else {}
        reads = raw.get("wells") if isinstance(raw.get("wells"), dict) else {}
        for slot, want in item["slots"].items():
            if want == "ignore":
                continue
            got = slots.get(slot)
            got = got if got in CLASSES else "unsure"
            kind = "emp" if want == "empty" else "occ"
            n[kind] += 1
            n[kind + "_ok"] += got == want
            if want.startswith("tip"):
                n["tip"] += 1
                n["tip_ok"] += got == want
                n["wrong_size"] += got.startswith("tip") and got != want
            if got == "unsure":
                n["unsure_slot"] += 1
            elif got != want:
                n["wrong_slot"] += 1
            if got != want:
                errors.append({"file": item["file"], "slot": int(slot), "truth": want, "read": got})
        for slot, want in item["wells"].items():
            got = reads.get(slot)
            got = got if isinstance(got, str) and len(got) == 96 else "?" * 96
            bad = {"missing tip read as filled (DANGEROUS)": [], "filled well read as empty": [], "unsure": []}
            for name, w, g in zip(NAMES, want, got):
                kind = "fill" if w == "1" else "gone"
                n[kind] += 1
                n[kind + "_ok"] += g == w
                if g not in "01":
                    n["unsure_well"] += 1
                    bad["unsure"].append(name)
                elif g != w:
                    n["dangerous" if w == "0" else "false_missing"] += 1
                    bad["missing tip read as filled (DANGEROUS)" if w == "0" else "filled well read as empty"].append(name)
            n["racks"] += 1
            n["racks_exact"] += got == want
            if got != want:
                errors.append({"file": item["file"], "slot": int(slot), "truth": item["slots"][slot],
                               "wells": {k: v for k, v in bad.items() if v}})
    parts = {
        "occupied_slots": ratio(n["occ_ok"], n["occ"]), "empty_slots": ratio(n["emp_ok"], n["emp"]),
        "tip_type": ratio(n["tip_ok"], n["tip"]), "filled_wells": ratio(n["fill_ok"], n["fill"]),
        "missing_wells": ratio(n["gone_ok"], n["gone"]),
    }
    parts["labware"] = mean(parts["occupied_slots"], parts["empty_slots"])
    parts["wells"] = mean(parts["filled_wells"], parts["missing_wells"])
    total = mean(parts["labware"], parts["tip_type"], parts["wells"])
    return {"percent_right": round(100 * total, 2),
            "parts": {k: None if v is None else round(100 * v, 2) for k, v in parts.items()},
            "dangerous_misses": n["dangerous"],
            "other_wrong": n["wrong_slot"] + n["false_missing"],
            "unsure": n["unsure_slot"] + n["unsure_well"],
            "counts": n, "errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    result = score(json.loads(args.truth.read_text()), json.loads(args.predictions.read_text()))
    result.pop("errors")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
