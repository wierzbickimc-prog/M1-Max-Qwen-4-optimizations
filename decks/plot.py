#!/usr/bin/env python3
"""Draw % right per attempt for every setting, with the committed baseline as a dashed line."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
rows = [json.loads(l) for l in (ROOT / ".local/deck-runs/deck-20261205-a/results.jsonl").read_text().splitlines()]
BASE = {"val": 60.63, "test": 90.92}
COLORS = {"qwen4-high": (31, 119, 180), "qwen4-low": (214, 39, 40), "flash-medium": (44, 160, 44), "flash-xhigh": (120, 120, 120)}
NAMES = {"qwen4-high": "Qwen4 35B high", "qwen4-low": "Qwen4 35B low", "flash-medium": "Flash Next medium", "flash-xhigh": "Flash Next xhigh"}
font = ImageFont.load_default(size=15)
small = ImageFont.load_default(size=13)
W, H = 1500, 700
img = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(img)
maxc = max(r["cycle"] for r in rows)
for panel, (split, title) in enumerate((("test", "Hidden test photos (never shown to the models)"), ("val", "Validation photos (drive the feedback)"))):
    x0, x1, y0, y1 = 70 + panel * 740, 70 + panel * 740 + 620, 90, 560
    d.text((x0, 40), title, fill="black", font=font)
    for v in range(0, 101, 20):
        y = y1 - (y1 - y0) * v / 100
        d.line([x0, y, x1, y], fill=(225, 225, 225))
        d.text((x0 - 38, y - 8), f"{v}%", fill=(90, 90, 90), font=small)
    for c in range(1, maxc + 1):
        x = x0 + (x1 - x0) * (c - 1) / (maxc - 1)
        d.text((x - 4, y1 + 8), str(c), fill=(90, 90, 90), font=small)
    d.text((x0 + 230, y1 + 32), "attempt (feedback cycle)", fill=(90, 90, 90), font=small)
    pos = lambda c, v: (x0 + (x1 - x0) * (c - 1) / (maxc - 1), y1 - (y1 - y0) * v / 100)
    yb = pos(1, BASE[split])[1]
    for x in range(int(x0), int(x1), 14):
        d.line([x, yb, x + 7, yb], fill="black", width=2)
    d.text((x1 - 190, yb - 20), f"committed baseline {BASE[split]:.1f}%", fill="black", font=small)
    for name, color in COLORS.items():
        pts = [pos(r["cycle"], r[split]["percent_right"]) for r in rows if r["setting"] == name]
        if len(pts) > 1:
            d.line(pts, fill=color, width=3)
        for p in pts:
            d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=color)
for i, (name, color) in enumerate(COLORS.items()):
    x = 70 + i * 290
    d.line([x, 655, x + 30, 655], fill=color, width=4)
    d.text((x + 38, 647), NAMES[name], fill="black", font=font)
d.text((70, 10), "Reading OT-2 deck photos: % right by attempt (attempts 1-3 for every setting; two settings continued until gains flattened)", fill="black", font=font)
img.save(ROOT / "DECK_BENCH_graph.png")
