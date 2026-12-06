#!/usr/bin/env node
"use strict";
// Read photos with the committed ALH-01 deck check (Built_Control_Room HEAD) and write
// predictions in the benchmark's format. The check verifies a run plan, so it is asked about a
// 20 or 200 µL rack in every slot, plus every well of the racks the answer key says are there.
// Its own slot reading is used, not the plan. A copy of the code is instrumented to return it.
// Usage: baseline.js DECK_REPO TRUTH.json PHOTO_DIR OUT.json
const { execFileSync } = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const [repo, truthFile, dir, out] = process.argv.slice(2);
const temp = fs.mkdtempSync(path.join(os.tmpdir(), "baseline-"));
const show = (name) => execFileSync("git", ["-C", repo, "show", `HEAD:./${name}`], { maxBuffer: 1 << 28 }).toString();
let code = show("deck_preflight.js");
const edit = (from, to) => {
  if (!code.includes(from)) throw new Error(`Baseline code changed: ${from}`);
  code = code.replace(from, to);
};
edit("    tips[index].seen = summarizeTipWells(present);",
  "    tips[index].calls = { present, missing, unknown };\n    tips[index].seen = summarizeTipWells(present);");
edit("  return { placementWarnings, tipWarnings, warnings: [...placementWarnings, ...tipWarnings], tips, alignment };\n}\n\n// Agar",
  "  return { placementWarnings, tipWarnings, tips, alignment, seen: Object.fromEntries(seen) };\n}\n\n// Agar");
fs.writeFileSync(path.join(temp, "deck.js"), code);
fs.writeFileSync(path.join(temp, "reference.js"), show("deck_preflight_reference.js"));
const deck = require(path.join(temp, "deck.js"));
const reference = require(path.join(temp, "reference.js"));

function decode(source) {
  const file = path.join(temp, "photo.bmp");
  execFileSync("/usr/bin/sips", ["-s", "format", "bmp", source, "--out", file], { stdio: "ignore" });
  const bmp = fs.readFileSync(file);
  const start = bmp.readUInt32LE(10), topDown = bmp.readInt32LE(22) < 0;
  const frame = new Uint8ClampedArray(1920 * 1080 * 4);
  for (let y = 0; y < 1080; y++) {
    for (let x = 0; x < 1920; x++) {
      const from = start + (topDown ? y : 1079 - y) * 5760 + x * 3, to = (y * 1920 + x) * 4;
      frame.set([bmp[from + 2], bmp[from + 1], bmp[from], 255], to);
    }
  }
  return frame;
}

const rows = [..."ABCDEFGH"];
const all = rows.flatMap((r) => Array.from({ length: 12 }, (_, i) => `${r}${i + 1}`));
const loadName = (size) => `opentrons_96_filtertiprack_${size}ul`;
const results = {};
const started = Date.now();
for (const item of JSON.parse(fs.readFileSync(truthFile))) {
  const frame = decode(path.join(dir, item.file));
  const racks = Object.keys(item.wells).map((slot) => ({ slot, size: item.slots[slot].slice(3) }));
  const plan = {
    warnings: [],
    labware: Array.from({ length: 11 }, (_, i) => {
      const slot = String(i + 1);
      return { slot, loadName: loadName(racks.find((r) => r.slot === slot)?.size || 20) };
    }),
    tips: racks.map(({ slot, size }) => ({ slot, loadName: loadName(size), wells: all })),
  };
  const read = deck.classifyDeckPreflight(frame, plan, reference);
  const slots = {}, wells = {};
  for (let slot = 1; slot <= 11; slot++) {
    const type = read.seen?.[String(slot)];
    slots[slot] = type && type !== "rack" ? type : "unsure";
  }
  for (const tip of read.tips) {
    if (!tip.calls) continue;
    wells[tip.slot] = all.map((w) => tip.calls.present.includes(w) ? "1" : tip.calls.missing.includes(w) ? "0" : "?").join("");
  }
  results[item.file] = { slots, wells };
}
fs.writeFileSync(out, JSON.stringify(results));
fs.rmSync(temp, { recursive: true });
console.log(`${Object.keys(results).length} photos in ${((Date.now() - started) / 1000).toFixed(1)} s`);
