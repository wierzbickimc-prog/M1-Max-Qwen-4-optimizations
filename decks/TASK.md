# Task: build a model that reads Opentrons OT-2 deck photos

You work for a lab that runs an Opentrons OT-2 robot with a fixed camera (ALH-01). Before each run
a photo of the deck is taken. Build a computer-vision model that looks at one photo and reports:

1. **What labware sits in each of the 11 deck slots** (or that the slot is empty).
2. **For tip racks, whether they hold 20 µL or 200 µL tips.**
3. **For each tip rack in slots 4-11, which of the 96 wells still hold a tip and which are empty.**
   Missing tips matter most: a robot that tries to pick up a tip that is not there ruins the run.
   Calling an empty well "filled" is the worst mistake you can make. If you cannot tell, say `?`.

## Data (in this folder)

- `data/train/*.jpg`: 99 training photos (1920x1080, same camera, same upright view).
- `data/train.json`: the answer for each training photo (list of `{file, day, group, slots, wells}`).
  - `slots`: `{"1": "empty", ..., "11": "tip20"}`. Classes: `empty`, `tip20`, `tip200`, `agar`
    (agar plate), `echo` (Echo plate), `pcr` (PCR plate), `reservoir`, `gel` (LightBench gel with
    its green adapter). A slot marked `ignore` is not scored; leave it as you like.
  - `wells`: for each tip rack in slots 4-11, a string of 96 characters in the order A1, A2 ... A12,
    B1 ... H12. `1` = tip present, `0` = tip missing. Slots 1-3 are never scored for wells.
  - `group`: photos with the same group are repeats of one scene. Keep them together when you
    split data for your own testing.
- `data/geometry.json`: pixel coordinates in the 1920x1080 image. `slots` gives the four corners of
  each slot (back-left, back-right, front-left, front-right). `tip_well_grids` gives, for slots 4-11,
  the centres of wells A1, A12, H1, H12 at the tip tops for a 20 µL and a 200 µL rack. Column 1 is
  at the left of the image, row A at the back. The camera can shift by a few pixels between days.
- `score.py`: the scoring script. Use it on your own held-out part of the training data:
  `python score.py data/train.json my_predictions.json` (only meaningful on photos you did not train on).
- Other photos from other days exist that you cannot see. Lighting changes between days, and the
  camera exposure alternates between two levels.

## What to deliver

- `train.py`: run as `python train.py`. Reads only `data/train` and `data/train.json`, writes everything it learned into `model/`. It must finish in **10 minutes on CPU** (4 threads, no GPU) and use under 4 GB of RAM.
- `predict.py`: run as `python predict.py IMAGE_DIR OUT.json`. Reads `model/` and any `.jpg` in IMAGE_DIR, writes one JSON object `{"<file name>": {"slots": {"1": "empty", ..., "11": "tip20"}, "wells": {"10": "<96 chars of 1, 0, ?>"}}}`. Give `wells` only for tip racks in slots 4-11. It must handle 50 photos in under 3 minutes, and it has **no network access** and must not rely on anything outside this folder.
- Slot values: one of `empty, tip20, tip200, agar, echo, pcr, reservoir, gel, unsure`. `unsure` is allowed but counts as not right.
- `NOTES.md`: keep a short log of what you tried, what worked, and what you would try next. A later session may continue your work and will only have this file and your code.

## Scoring

% right = mean of three parts: labware (average of correct-on-occupied-slots and correct-on-empty-slots), tip type (right 20/200 call on tip racks), wells (average of recall on present tips and recall on missing tips). `unsure` and `?` are never right. Dangerous misses (an empty well read as filled) are counted and reported separately.

## Rules

- Python at `python` has numpy, scipy, scikit-learn, Pillow, torch and torchvision (CPU). No internet, no pretrained weights. Do not install packages.
- Work only inside this folder. Do not look for the other days' photos or answers anywhere else.
- Plan your time: you have a limited session, so get a working end-to-end version first, then improve it.
