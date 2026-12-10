#!/usr/bin/env python3
"""Copy the photos into train / val / test folders with their answer keys and the deck geometry."""

import json
from pathlib import Path
import shutil

DECK = Path(__file__).resolve().parent.parent / ".local/deck"
SLOTS = [
    [[335, 866], [813, 844], [386, 1072], [891, 1061]], [[831, 844], [1152, 822], [900, 1059], [1257, 1039]],
    [[1167, 822], [1433, 797], [1285, 1038], [1524, 981]], [[305, 645], [734, 645], [346, 871], [814, 846]],
    [[751, 645], [1050, 633], [827, 846], [1145, 825]], [[1068, 639], [1316, 631], [1164, 821], [1426, 800]],
    [[269, 467], [671, 476], [305, 647], [728, 643]], [[688, 479], [991, 482], [745, 641], [1041, 633]],
    [[1005, 485], [1273, 496], [1066, 633], [1310, 630]], [[244, 301], [620, 329], [268, 464], [655, 476]],
    [[632, 329], [917, 353], [671, 476], [985, 482]],
]
# Centres of wells A1, A12, H1, H12 at the top of the tips. Slots 5 and 8 were refitted on the
# Nov 25 racks: the older right-hand corners were about two thirds of a column short.
GRIDS = {
    "tip20": {4: [[435, 592], [786, 591], [482, 761], [846, 742]], 5: [[890, 593], [1156, 593], [960, 735], [1223, 723]],
              6: [[1228, 595], [1419, 595], [1306, 713], [1495, 703]], 7: [[379, 397], [708, 408], [417, 523], [753, 535]],
              8: [[810, 423], [1065, 437], [863, 531], [1121, 542]], 9: [[1134, 440], [1327, 449], [1192, 539], [1394, 541]],
              10: [[335, 211], [641, 248], [365, 327], [686, 354]], 11: [[735, 259], [971, 286], [783, 361], [1028, 381]]},
    "tip200": {4: [[432, 593], [786, 593], [480, 762], [848, 745]], 5: [[883, 590], [1158, 595], [955, 734], [1222, 723]],
               6: [[1227, 590], [1421, 593], [1304, 713], [1497, 705]], 7: [[380, 393], [706, 410], [416, 527], [756, 538]],
               8: [[805, 423], [1063, 436], [864, 531], [1120, 542]], 9: [[1133, 441], [1329, 449], [1191, 539], [1395, 544]],
               10: [[333, 214], [639, 250], [363, 330], [684, 355]], 11: [[732, 259], [969, 287], [780, 362], [1025, 381]]},
}


def main():
    photos = json.loads((DECK / "labels.json").read_text())
    sets = DECK / "sets"
    shutil.rmtree(sets, ignore_errors=True)
    for split in ("train", "val", "test"):
        (sets / split).mkdir(parents=True)
        truth = []
        for p in (p for p in photos if p["split"] == split):
            shutil.copyfile(DECK / "photos" / f"{p['id']}.jpg", sets / split / f"{p['id']}.jpg")
            truth.append({"file": f"{p['id']}.jpg", "day": p["day"], "group": p["group"],
                          "slots": p["slots"], "wells": p["wells"]})
        (sets / f"{split}.json").write_text(json.dumps(truth, indent=1) + "\n")
    geometry = {"image_size": [1920, 1080],
                "corner_order": "back-left, back-right, front-left, front-right (as seen in the image)",
                "slots": {str(i + 1): q for i, q in enumerate(SLOTS)},
                "tip_well_grids": {"order": "centres of wells A1, A12, H1, H12", **GRIDS}}
    (sets / "geometry.json").write_text(json.dumps(geometry) + "\n")


if __name__ == "__main__":
    main()
