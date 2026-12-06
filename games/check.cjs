// Usage: node check.cjs <playwright> <game> <index.html> <output-dir>
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const [, , playwright, game, source, output] = process.argv;
const { chromium } = require(playwright);
const URL_ = "http://game.test/";
const same = assert.deepStrictEqual;

const grid = rows => { const b = rows.map(r => r.slice()); while (b.length < 4) b.push([0, 0, 0, 0]); return b; };
const well = (bottom = []) => [...Array(20 - bottom.length).fill(".........."), ...bottom];
const cells = c => c.map(x => x.join(",")).sort();

const suites = {
  merge(t) {
    const move = async (board, key, extra = {}) => { await t.load({ board: grid(board), score: 0, spawns: [], ...extra }); await t.press(key); return t.state(); };
    return {
      "new game has two tiles": async () => { const s = await t.state(); const v = s.board.flat().filter(Boolean); assert(v.length === 2 && v.every(x => x === 2 || x === 4)); same(s.status, "playing"); },
      "four equal tiles make two pairs": async () => { const s = await move([[2, 2, 2, 2]], "ArrowLeft"); same(s.board, grid([[4, 4, 0, 0]])); same(s.score, 8); },
      "merged tile does not merge again": async () => same((await move([[4, 0, 4, 8]], "ArrowLeft")).board, grid([[8, 8, 0, 0]])),
      "merge starts at the leading side": async () => same((await move([[2, 2, 2, 0]], "ArrowRight")).board, grid([[0, 0, 2, 4]])),
      "vertical moves": async () => { const s = await move([[2, 0, 0, 0], [2, 0, 0, 0], [4, 0, 0, 0]], "ArrowDown"); same(s.board.map(r => r[0]), [0, 0, 4, 4]); },
      "loaded spawn is used": async () => { const s = await move([[0, 0, 0, 2]], "ArrowLeft", { spawns: [{ r: 3, c: 3, v: 4 }] }); same(s.board, [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 4]]); },
      "no-op move spawns nothing": async () => same((await move([[2, 4, 0, 0]], "ArrowLeft", { spawns: [{ r: 3, c: 3, v: 4 }] })).board, grid([[2, 4, 0, 0]])),
      "undo restores board and score": async () => { await move([[2, 2, 0, 0]], "ArrowLeft", { spawns: [{ r: 2, c: 2, v: 2 }] }); await t.press("u"); const s = await t.state(); same(s.board, grid([[2, 2, 0, 0]])); same(s.score, 0); },
      "2048 wins and locks input": async () => { const s = await move([[1024, 1024, 0, 0]], "ArrowLeft"); same(s.status, "won"); await t.press("ArrowRight"); same((await t.state()).board, s.board); },
      "full board without merges loses": async () => { const s = await move([[0, 4, 8, 16], [32, 64, 128, 256], [2, 4, 8, 16], [32, 64, 128, 256]], "ArrowLeft", { spawns: [{ r: 0, c: 3, v: 2 }] }); same(s.status, "lost"); },
      "R starts a new game": async () => { await move([[1024, 1024, 0, 0]], "ArrowLeft"); await t.press("r"); const s = await t.state(); same(s.status, "playing"); same(s.score, 0); same(s.board.flat().filter(Boolean).length, 2); },
    };
  },
  sokoban(t) {
    const go = async (map, ...keys) => { await t.load({ map }); for (const k of keys) await t.press(k); return t.state(); };
    const R = "ArrowRight", L = "ArrowLeft";
    return {
      "built-in level is well formed": async () => { const s = await t.state(); const all = s.map.join(""); const boxes = (all.match(/[$*]/g) || []).length; assert(boxes >= 2); same(boxes, (all.match(/[.*+]/g) || []).length); same((all.match(/[@+]/g) || []).length, 1); },
      "moves and counts": async () => { const s = await go(["######", "#@ $.#", "######"], R); same(s.map[1], "# @$.#"); same([s.moves, s.pushes], [1, 0]); },
      "wall blocks": async () => { const s = await go(["#####", "#@  #", "#####"], L); same(s.map[1], "#@  #"); same(s.moves, 0); },
      "pushes a box": async () => { const s = await go(["######", "#@$ .#", "######"], R); same(s.map[1], "# @$.#"); same([s.moves, s.pushes], [1, 1]); },
      "box cannot enter wall": async () => same((await go(["####", "#@$#", "####"], R)).map[1], "#@$#"),
      "two boxes cannot be pushed": async () => same((await go(["######", "#@$$ #", "######"], R)).map[1], "#@$$ #"),
      "goal characters": async () => { let s = await go(["#######", "#@$. .#", "#  $  #", "#######"], R); same(s.map[1], "# @* .#"); await t.press(R); s = await t.state(); same(s.map[1], "#  +$.#"); },
      "solving sets flag and locks": async () => { const s = await go(["######", "#@$. #", "######"], R); same(s.solved, true); await t.press(R); same((await t.state()).map[1], "# @* #"); },
      "unlimited undo": async () => { const s = await go(["#######", "#@ $ .#", "#######"], R, R, "u", "u"); same(s.map[1], "#@ $ .#"); same([s.moves, s.pushes], [0, 0]); },
      "R restarts loaded level": async () => { const s = await go(["#######", "#@ $ .#", "#######"], R, R, "r"); same(s.map[1], "#@ $ .#"); same(s.moves, 0); },
    };
  },
  blocks(t) {
    const go = async (bottom, queue, ...keys) => { await t.load({ board: well(bottom), queue }); for (const k of keys) await (k === "tick" ? t.tick() : t.press(k)); return t.state(); };
    const L = "ArrowLeft", R = "ArrowRight", U = "ArrowUp", S = " ";
    return {
      "spawn cells": async () => { for (const [type, want] of [["I", [[0, 3], [0, 4], [0, 5], [0, 6]]], ["O", [[0, 4], [0, 5], [1, 4], [1, 5]]], ["T", [[0, 4], [1, 3], [1, 4], [1, 5]]]]) same(cells((await go([], [type])).piece.cells), cells(want)); },
      "moves stop at walls": async () => same(cells((await go([], ["O"], L, L, L, L, L, L)).piece.cells), cells([[0, 0], [0, 1], [1, 0], [1, 1]])),
      "tick is one row and no auto gravity": async () => { await go([], ["O"], "tick"); await t.wait(1500); same(cells((await t.state()).piece.cells), cells([[1, 4], [1, 5], [2, 4], [2, 5]])); },
      "tick locks a grounded piece": async () => { const s = await go([], ["O", "I"], ...Array(19).fill("tick")); same(s.board[19], "....##...."); same(s.piece.type, "I"); },
      "hard drop locks": async () => { const s = await go([], ["O", "T"], S); same(s.board.slice(18), ["....##....", "....##...."]); same(s.piece.type, "T"); },
      "single line scores and shifts": async () => { const s = await go(["#.........", "###....###"], ["I", "O"], S); same(s.board[19], "#........."); same([s.lines, s.score], [1, 100]); },
      "double line scores 300": async () => { const s = await go(["####..####", "####..####"], ["O"], S); same([s.lines, s.score], [2, 300]); same(s.board, well()); },
      "I rotates to vertical": async () => { const c = (await go([], ["I"], "tick", "tick", "tick", U)).piece.cells; same(new Set(c.map(x => x[1])).size, 1); same(new Set(c.map(x => x[0])).size, 4); },
      "four rotations return T": async () => { const a = await go([], ["T"], "tick", "tick", "tick"); for (let i = 0; i < 4; i++) await t.press(U); same(cells((await t.state()).piece.cells), cells(a.piece.cells)); },
      "four lines score 800": async () => { const row = "#########."; await go([row, row, row, row], ["I", "O"], "tick", "tick", "tick", U); for (let i = 0; i < 9; i++) await t.press(R); await t.press(S); const s = await t.state(); same([s.lines, s.score], [4, 800]); },
      "blocked spawn ends game": async () => { const s = await go(Array(18).fill("....#....."), ["O", "O"], L, L, L, L, S); assert(s.status === "playing"); await go(Array(18).fill("....##...."), ["O", "O"], S); const e = await t.state(); same(e.status, "over"); },
      "R restarts": async () => { const s = await go(["####..####"], ["O"], S, "r"); same([s.score, s.lines, s.status], [0, 0, "playing"]); same(s.board, well()); },
    };
  },
  bombs(t) {
    const L = "ArrowLeft", R = "ArrowRight", U = "ArrowUp", D = "ArrowDown", S = " ";
    const go = async (map, ...keys) => { await t.load({ map }); for (const k of keys) await (k === "tick" ? t.tick() : t.press(k)); return t.state(); };
    const three = ["tick", "tick", "tick"];
    const room = ["#########", "#@......#", "#.#.....#", "#.......#", "#......E#", "#########"];
    return {
      "built-in level has enemies": async () => { const s = await t.state(); assert(s.enemies.length >= 1 && Array.isArray(s.player)); same(s.status, "playing"); },
      "movement and walls": async () => same((await go(room, L, R, D)).player, [1, 2]),
      "bomb fuse counts down": async () => { const s = await go(room, S, R, "tick"); same(s.bombs, [{ r: 1, c: 1, fuse: 2 }]); },
      "no automatic ticks after load": async () => { await go(room, S, R); await t.wait(1500); same((await t.state()).bombs[0].fuse, 3); },
      "bomb blocks and two bomb limit": async () => { const s = await go(room, S, R, L, S, R, S); same(s.player, [1, 3]); same(s.bombs.length, 2); },
      "escape survives behind range": async () => { const s = await go(room, S, R, R, R, ...three); same(s.bombs, []); same(s.player, [1, 4]); same(s.status, "playing"); },
      "own blast kills at range two": async () => { const s = await go(room, S, R, R, ...three); same(s.status, "lost"); same(s.player, null); },
      "wall shields": async () => { const s = await go(["#######", "#@#E..#", "#.....#", "#######"], S, D, R, ...three); same(s.enemies.length, 1); },
      "crate stops blast": async () => { const s = await go(["########", "#@xE...#", "#.#....#", "#......#", "########"], S, D, D, R, ...three); same(s.crates, []); same(s.enemies, [[1, 3]]); same(s.status, "playing"); },
      "killing all enemies wins": async () => { const s = await go(["######", "#@.E.#", "#.#..#", "#....#", "######"], S, D, D, R, ...three); same(s.status, "won"); same(s.enemies, []); },
      "chain reaction": async () => { const s = await go(["##########", "#@.......#", "#.#.#.####", "#.......E#", "##########"], S, R, R, "tick", S, R, D, D, R, "tick", "tick"); same(s.bombs, []); },
      "R restarts level": async () => { const s = await go(room, S, R, R, ...three, "r"); same(s.status, "playing"); same(s.player, [1, 1]); same(s.bombs, []); },
    };
  },
};

(async () => {
  const html = fs.readFileSync(source, "utf8");
  const report = { game, loaded: false, checks: [], page_errors: [], external_requests: [] };
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  const open = async () => {
    const context = await browser.newContext({ viewport: { width: 1280, height: 720 } });
    await context.route("**/*", route => {
      if (route.request().url() === URL_) return route.fulfill({ contentType: "text/html; charset=utf-8", body: html });
      if (!/^(data|blob):|favicon/.test(route.request().url())) report.external_requests.push(route.request().url());
      return route.abort();
    });
    const page = await context.newPage();
    page.on("pageerror", error => report.page_errors.push(error.message));
    await page.goto(URL_);
    await page.waitForFunction(() => window.game && typeof window.game.state === "function", null, { timeout: 5000 });
    return { context, page };
  };
  try {
    const first = await open();
    report.loaded = true;
    await first.page.waitForTimeout(800);
    await first.page.screenshot({ path: path.join(output, "start.png") });
    for (const key of ["ArrowLeft", "ArrowUp", " ", "ArrowRight", "ArrowDown", "ArrowRight", " "]) {
      await first.page.keyboard.press(key, { delay: 40 });
      await first.page.waitForTimeout(150);
    }
    await first.page.waitForTimeout(500);
    await first.page.screenshot({ path: path.join(output, "played.png") });
    await first.context.close();
  } catch (error) { report.error = error.message.split("\n")[0]; }
  let page, asText = false;
  const t = {
    state: () => page.evaluate(() => window.game.state()),
    load: async setup => { await page.evaluate(s => window.game.load(s), asText && setup.map ? { ...setup, map: setup.map.join("\n") } : setup); await page.waitForTimeout(80); },
    press: async key => { await page.keyboard.press(key, { delay: 40 }); await page.waitForTimeout(80); },
    tick: async () => { await page.evaluate(() => window.game.tick()); },
    wait: ms => page.waitForTimeout(ms),
  };
  const runSuite = async () => {
    const checks = [];
    for (const [name, check] of Object.entries(suites[game](t))) {
      const entry = { name, pass: false };
      let context, timer;
      try {
        assert(report.loaded, "game did not load");
        ({ context, page } = await open());
        await Promise.race([check(), new Promise((_, no) => { timer = setTimeout(() => no(new Error("check timed out")), 15000); })]);
        entry.pass = true;
      } catch (error) { entry.error = error.message.slice(0, 300); }
      clearTimeout(timer);
      if (context) await context.close().catch(() => {});
      checks.push(entry);
    }
    return checks;
  };
  // The bomb and Sokoban rules do not say whether load() gets a map as rows or as one string,
  // so grade both ways and keep the format the game understands better.
  const count = checks => checks.filter(c => c.pass).length;
  report.checks = await runSuite();
  if (["bombs", "sokoban"].includes(game) && report.loaded && count(report.checks) < report.checks.length) {
    asText = true;
    const text = await runSuite();
    if (count(text) > count(report.checks)) { report.checks = text; report.map_format = "text"; }
  }
  await browser.close();
  report.page_errors = [...new Set(report.page_errors)].slice(0, 20);
  report.external_requests = [...new Set(report.external_requests)].slice(0, 20);
  report.passed = report.checks.filter(c => c.pass).length;
  report.total = report.checks.length;
  fs.writeFileSync(path.join(output, "browser.json"), JSON.stringify(report, null, 2) + "\n");
  console.log(`${report.passed}/${report.total}`);
  process.exit(0);
})().catch(error => { console.error(error); process.exit(1); });
