#!/usr/bin/env python3
"""Verified answer key for the 185 ALH-01 deck photos, and the day-based split.

Group numbers refer to .local/deck/groups.json (made by .local/deck/sheets.py). Every group was
checked on contact sheets, and every tip rack on perspective-rectified crops. The one operator-note
error found: groups 69 and 70 say H1 was removed, but H1 is filled and A12 is the empty well.
"""

import json
from pathlib import Path

DECK = Path(__file__).resolve().parent.parent / ".local/deck"
ROWS = "ABCDEFGH"
ALL = [f"{r}{c}" for r in ROWS for c in range(1, 13)]


def wells(missing=(), filled=None):
    """96 characters in row order (A1..A12, B1..): 1 filled, 0 empty."""
    if filled is not None:
        return "".join("1" if w in filled else "0" for w in ALL)
    return "".join("0" if w in missing else "1" for w in ALL)


def columns(*cols):
    return {f"{r}{c}" for r in ROWS for c in cols}


def build(groups):
    labels = {}

    def put(g, slots=None, racks=None):
        slot_map = {str(s): "empty" for s in range(1, 12)}
        slot_map.update({str(k): v for k, v in (slots or {}).items()})
        rack_map = {}
        for slot, (size, filled) in (racks or {}).items():
            slot_map[str(slot)] = f"tip{size}"
            if slot >= 4:  # No agreed well grid exists for the front row.
                rack_map[str(slot)] = filled
        labels[g] = {"slots": slot_map, "wells": rack_map}

    def slot_of(g):
        return int(groups[g]["key"][4])

    # Nov 25: one rack moved through every slot. The 200 rack lacks columns 1 and 12,
    # the 20 rack lacks columns 11 and 12.
    for g in range(0, 11):
        put(g, racks={g + 1: (200, wells(columns(1, 12)))})
    for g in range(11, 22):
        put(g, racks={g - 10: (20, wells(columns(11, 12)))})
    series = [(range(22, 23), 20, columns(2, 6)), (range(23, 24), 200, columns(4, 11)),
              (range(24, 27), 20, columns(2, 6)), (range(27, 31), 200, columns(2, 6)),
              (range(31, 35), 20, columns(*range(5, 13))), (range(35, 39), 200, set()),
              (range(39, 43), 20, set())]
    for ids, size, gone in series:
        for g in ids:
            put(g, racks={slot_of(g): (size, wells(gone))})
    for g in range(43, 48):
        put(g, {slot_of(g): "echo"})
    put(48, {9: "reservoir"})
    put(49, {6: "gel", 3: "ignore"})
    for g in range(50, 55):
        put(g, {slot_of(g): "agar"})
    put(55, {4: "agar", 8: "echo"})
    put(56, {4: "agar"})
    full = wells()
    put(57, {4: "agar", 7: "pcr", 8: "pcr", 9: "reservoir"}, {10: (20, full), 11: (200, full)})
    put(58, {4: "agar", 7: "echo", 8: "pcr", 9: "reservoir"}, {10: (20, full), 11: (200, full)})

    # Nov 30: single tips removed from the 20 rack in slot 11. Notes are written column then row.
    def series_30(first, order):
        put(first, racks={11: (20, full)})
        for n in range(1, len(order) + 1):
            put(first + n, racks={11: (20, wells(set(order[:n])))})

    series_30(59, ["H4", "H12", "A4", "C12", "D6", "D1", "F9", "B8", "D10", "H1", "E4"])
    for g in (69, 70):
        gone = {"H4", "H12", "A4", "C12", "D6", "D1", "F9", "B8", "D10", "A12"}
        put(g, racks={11: (20, wells(gone | ({"E4"} if g == 70 else set())))})
    series_30(71, ["A12", "C12", "E12", "A11", "A10", "H5"])

    # Dec 2: mixed decks.
    put(78)
    base = {7: "pcr", 9: "reservoir"}
    agar = [1, 2, 3, 4]
    for g, count, rack_slots in ((79, 1, (10,)), (80, 2, (10,)), (81, 3, (10,)), (82, 4, (10, 11)),
                                 (83, 4, (10,)), (84, 4, (10, 11))):
        put(g, {**base, **{s: "agar" for s in agar[:count]}}, {s: (20, full) for s in rack_slots})
    put(85, racks={10: (20, full), 11: (20, full)})
    put(86, racks={10: (20, wells(set(ALL))), 11: (20, wells(set(ALL)))})
    put(87, racks={10: (200, full), 11: (200, wells(columns(11, 12)))})
    put(88, {1: "agar", 2: "agar", 3: "agar", 4: "agar", 7: "pcr"})

    # Dec 4: one Echo plate or one reservoir in each slot.
    for g in range(89, 100):
        put(g, {slot_of(g): "echo"})
    for g in range(100, 112):
        put(g, {slot_of(g): "reservoir"})

    # Photos without notes: an exposure series, a rack check and two Nov 30 shared stills.
    mixed = {5: "echo", 6: "gel", 3: "ignore"}
    sparse = wells(filled={"A12", "B12", "C12", "D12", "H12"})
    for g in range(112, 119):
        put(g, mixed, {10: (20, sparse), 11: (200, wells(columns(1, 12)))})
    put(119, racks={11: (200, wells(columns(1, 12)))})
    put(120, {6: "ignore"}, {11: (20, full)})  # Slot 6 holds a lidded box of unknown size.
    put(121, racks={11: (20, wells({"D5"}))})
    return labels


# Photos of one scene always stay in one split.
HIDDEN = [*range(59, 79), 80, 82, 84, 86, 87, 88, 119, 120, 121, 28, 96, 99, 107]
VALIDATION = [79, 81, 83, 85, *range(112, 119), 90, 93, 100, 106, 25, 29, 33, 37, 41, 52, 55, 58]


def main():
    groups = json.loads((DECK / "groups.json").read_text())
    labels = build(groups)
    assert sorted(labels) == list(range(len(groups)))
    photos = []
    for g, group in enumerate(groups):
        split = "test" if g in HIDDEN else "val" if g in VALIDATION else "train"
        day = group["key"][0] if group["key"][0].startswith("2026") else ("2026-11-30" if g >= 120 else "2026-11-25")
        photos += [{"id": i, "group": g, "day": day, "split": split, **labels[g]} for i in group["ids"]]
    (DECK / "labels.json").write_text(json.dumps(photos, indent=1) + "\n")
    for split in ("train", "val", "test"):
        mine = [p for p in photos if p["split"] == split]
        classes, filled, empty = {}, 0, 0
        for p in mine:
            for v in p["slots"].values():
                classes[v] = classes.get(v, 0) + 1
            filled += sum(w.count("1") for w in p["wells"].values())
            empty += sum(w.count("0") for w in p["wells"].values())
        print(split, len(mine), "photos", dict(sorted(classes.items())), "wells filled", filled, "empty", empty)


if __name__ == "__main__":
    main()
