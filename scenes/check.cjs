const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");

const [, , playwright, output] = process.argv;
const { chromium } = require(playwright);
const url = "http://windfall.scene.test/";
// Hold a tapped key about as long as a person does, so scenes that poll keys once per frame see it.
const KEY_HOLD_MS = 100;
const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

function validPoint(point) {
  return point && [point.x, point.y].every(value => Number.isFinite(value) && value >= 0 && value <= 1);
}

function validateInitial(state) {
  assert(validPoint(state.player), "The skiff must have normalized coordinates.");
  assert(Array.isArray(state.beacons) && state.beacons.length === 3, "Expected three beacons.");
  for (const beacon of state.beacons) {
    assert(validPoint(beacon) && beacon.lit === false, "Expected a normalized, unlit beacon.");
    assert(distance(beacon, state.player) >= 0.12, "A beacon starts too close to the skiff.");
  }
  assert.equal(state.complete, false, "The scene starts unfinished.");
}

async function stateOf(page) {
  return page.evaluate(() => window.sceneState());
}

async function expectObjective(page, count) {
  const objective = page.locator("#objective");
  assert(await objective.isVisible(), "The objective counter is hidden.");
  assert.match(await objective.innerText(), new RegExp(`\\b${count}\\s*/\\s*3\\b`));
}

// Playwright's isVisible() ignores opacity, so a panel faded to opacity 0 counts as visible.
// Treat the completion message as shown only when it and every ancestor render it opaquely.
function completionShown() {
  const element = document.getElementById("completion");
  if (!element) return false;
  const box = element.getBoundingClientRect();
  if (box.width === 0 || box.height === 0) return false;
  for (let node = element; node; node = node.parentElement) {
    const style = getComputedStyle(node);
    if (style.display === "none" || style.visibility === "hidden" || Number(style.opacity) < 0.1) return false;
  }
  return true;
}

async function expectCompletion(page, shown, message) {
  // Allow time for fade transitions in either direction.
  try {
    await page.waitForFunction(shown => window.sceneBenchmarkCompletionShown() === shown, shown, { timeout: 3000 });
  } catch (error) {
    if (error.name !== "TimeoutError") throw error;
    throw new Error(message);
  }
}

async function restart(page) {
  // Let the scene draw after R so values read from drawing are not from before the reset.
  await page.keyboard.press("r", { delay: KEY_HOLD_MS });
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
}

async function holdUntil(page, key, predicate, arguments_, timeout, description) {
  // In motion-heading mode, hold thrust while turning so the heading can be observed.
  const keys = page.sceneBenchmarkThrustWhileTurning && key !== "ArrowUp" ? ["ArrowUp", key] : [key];
  for (const held of keys) await page.keyboard.down(held);
  try {
    await page.waitForFunction(predicate, arguments_, { timeout });
  } catch (error) {
    if (error.name !== "TimeoutError") throw error;
    throw new Error(description);
  } finally {
    for (const held of keys.reverse()) await page.keyboard.up(held);
  }
}

async function brake(page, axis, direction, key) {
  // A skiff with momentum keeps drifting after release; counter-steer like a player would.
  await page.waitForTimeout(120);
  if (!(await page.evaluate(window_ => window.sceneBenchmarkDrifting(window_), { axis, direction }))) return;
  await page.keyboard.down(key);
  try {
    await page.waitForFunction(arguments_ => !window.sceneBenchmarkDrifting(arguments_), { axis, direction },
      { timeout: 3000 });
  } catch (error) {
    if (error.name !== "TimeoutError") throw error;
  } finally {
    await page.keyboard.up(key);
  }
}

async function verifyReversal(page, start) {
  const direction = start.player.x < 0.5 ? 1 : -1;
  const keys = direction === 1 ? ["ArrowRight", "ArrowLeft"] : ["ArrowLeft", "ArrowRight"];
  const moved = ({ x, direction }) => direction * (window.sceneState().player.x - x) >= 0.012;
  await holdUntil(page, keys[0], moved, { x: start.player.x, direction }, 4000,
    `${keys[0]} did not move the skiff.`);
  const after = await stateOf(page);
  await holdUntil(page, keys[1], moved, { x: after.player.x, direction: -direction }, 4000,
    `The skiff could not reverse from ${keys[0]} to ${keys[1]} after releasing the first key.`);
  await restart(page);
}

async function steer(page, index) {
  // Home in on each axis with held keys, using the state only as a readout.
  for (let attempt = 0; attempt < 12; attempt++) {
    let state = await stateOf(page);
    const target = state.beacons[index];
    if (distance(state.player, target) < 0.059) return;
    for (const axis of ["x", "y"]) {
      state = await stateOf(page);
      const delta = target[axis] - state.player[axis];
      if (Math.abs(delta) < 0.025) continue;
      const direction = Math.sign(delta);
      const keys = axis === "x" ? ["ArrowLeft", "ArrowRight"] : ["ArrowUp", "ArrowDown"];
      const key = keys[Number(direction > 0)];
      await holdUntil(page, key, ({ index, axis, direction }) => {
        const state = window.sceneState();
        return direction * (state.beacons[index][axis] - state.player[axis]) <= 0.025;
      }, { index, axis, direction }, 30000, `${key} did not reach beacon ${index + 1} on the ${axis} axis.`);
      await brake(page, axis, direction, keys[Number(direction < 0)]);
    }
  }
  throw new Error(`The skiff could not steer within range of beacon ${index + 1}.`);
}

async function verifyHeadingControls(page, start) {
  const turned = ({ angle, direction }) => {
    const difference = window.sceneBenchmarkHeading() - angle;
    return direction * Math.atan2(Math.sin(difference), Math.cos(difference)) >= 0.1;
  };
  for (const [key, direction] of [["ArrowLeft", -1], ["ArrowRight", 1]]) {
    const angle = await page.evaluate(() => window.sceneBenchmarkHeading());
    await holdUntil(page, key, turned, { angle, direction }, page.sceneBenchmarkThrustWhileTurning ? 4000 : 2000,
      `${key} did not turn the skiff.`);
  }
  await restart(page);
  await holdUntil(page, "ArrowUp", origin => {
    const current = window.sceneState().player;
    return Math.hypot(current.x - origin.x, current.y - origin.y) >= 0.02;
  }, start.player, 3000, "ArrowUp did not propel the skiff.");
  await restart(page);
}

async function canReadHeading(page) {
  if (await page.evaluate(() => Number.isFinite(window.sceneBenchmarkHeading()))) return true;
  // A canvas scene can keep physics private while drawing the heading each frame.
  await page.evaluate(() => {
    const rotate = CanvasRenderingContext2D.prototype.rotate;
    CanvasRenderingContext2D.prototype.rotate = function (angle) {
      if (/\bat drawSkiff\b/.test(new Error().stack)) window.sceneBenchmarkDrawnHeading = angle;
      return rotate.call(this, angle);
    };
  });
  try {
    await page.waitForFunction(() => Number.isFinite(window.sceneBenchmarkHeading()), null, { timeout: 500 });
    return true;
  } catch (error) {
    if (error.name !== "TimeoutError") throw error;
  }
  // Otherwise infer the heading from the direction of travel under thrust.
  await page.evaluate(() => { window.sceneBenchmarkUseMotion = true; });
  await restart(page);
  try {
    await holdUntil(page, "ArrowUp", () => Number.isFinite(window.sceneBenchmarkHeading()), null, 3000, "");
  } catch {
    return false;
  }
  await restart(page);
  page.sceneBenchmarkThrustWhileTurning = true;
  return true;
}

async function steerByHeading(page, index) {
  for (let attempt = 0; attempt < 60; attempt++) {
    const route = await page.evaluate(i => window.sceneBenchmarkRoute(i), index);
    if (route.distance < 0.058) return;
    if (Math.abs(route.angle) > 0.06) {
      const key = route.angle < 0 ? "ArrowLeft" : "ArrowRight";
      await holdUntil(page, key, i => Math.abs(window.sceneBenchmarkRoute(i).angle) <= 0.055,
        index, 8000, `The skiff could not turn toward beacon ${index + 1}.`);
    }
    const started = await page.evaluate(() => performance.now());
    await holdUntil(page, "ArrowUp", ({ index, started }) => {
      const route = window.sceneBenchmarkRoute(index);
      return route.distance < 0.058 || Math.abs(route.angle) > 0.22 || performance.now() - started >= 900;
    }, { index, started }, 2000, "The skiff could not advance under thrust.");
  }
  throw new Error(`The skiff could not steer within range of beacon ${index + 1}.`);
}

async function verify() {
  const html = await fs.readFile(path.join(output, "index.html"), "utf8");
  const browser = await chromium.launch({ channel: "chrome", chromiumSandbox: true });
  const report = {
    browser: browser.version(), pass: false, checks: [], page_errors: [],
    external_requests: [], policy_violations: [],
  };
  try {
    const context = await browser.newContext({
      viewport: { width: 1280, height: 720 },
      deviceScaleFactor: 1,
      serviceWorkers: "block",
      acceptDownloads: false,
    });
    await context.route("**/*", route => {
      const request = route.request();
      const address = request.url();
      if (address === url && request.isNavigationRequest()) {
        return route.fulfill({
          contentType: "text/html; charset=utf-8",
          headers: {
            "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; media-src data: blob:; font-src data:; connect-src 'none';",
          },
          body: html,
        });
      }
      report.external_requests.push(address);
      return route.abort();
    });
    const page = await context.newPage();
    page.setDefaultTimeout(4000);
    await page.exposeBinding("reportPolicyViolation", (_, detail) => report.policy_violations.push(detail));
    await page.addInitScript(`window.sceneBenchmarkCompletionShown = ${completionShown};`);
    await page.addInitScript(() => {
      addEventListener("securitypolicyviolation", event => {
        window.reportPolicyViolation({ resource: event.blockedURI, directive: event.effectiveDirective });
      });
      // Sample the skiff each frame to estimate velocity and, if needed, heading from motion.
      const track = [];
      const sample = () => {
        try {
          const { x, y } = window.sceneState().player;
          const t = performance.now();
          track.push({ t, x, y });
          while (track.length > 2 && track[0].t < t - 400) track.shift();
          const recent = track.find(point => point.t >= t - 150);
          if (recent && Math.hypot(x - recent.x, y - recent.y) > 0.0015) {
            window.sceneBenchmarkMotionHeading = Math.atan2(y - recent.y, x - recent.x);
          }
        } catch {}
        requestAnimationFrame(sample);
      };
      requestAnimationFrame(sample);
      window.sceneBenchmarkVelocity = () => {
        const last = track[track.length - 1];
        const first = track.find(point => point.t >= last.t - 100) ?? track[0];
        const seconds = Math.max((last.t - first.t) / 1000, 1e-3);
        return { x: (last.x - first.x) / seconds, y: (last.y - first.y) / seconds };
      };
      window.sceneBenchmarkDrifting = ({ axis, direction }) =>
        direction * window.sceneBenchmarkVelocity()[axis] > 0.004;
      window.sceneBenchmarkHeading = () => window.sceneState().player.angle ?? window.player?.angle ??
        window.sceneBenchmarkDrawnHeading ??
        (window.sceneBenchmarkUseMotion ? window.sceneBenchmarkMotionHeading : undefined);
      window.sceneBenchmarkRoute = index => {
        const { player, beacons } = window.sceneState();
        const dx = beacons[index].x - player.x;
        const dy = beacons[index].y - player.y;
        const error = Math.atan2(dy, dx) - window.sceneBenchmarkHeading();
        return { distance: Math.hypot(dx, dy), angle: Math.atan2(Math.sin(error), Math.cos(error)) };
      };
    });
    page.on("pageerror", error => report.page_errors.push(error.message));
    page.on("dialog", dialog => dialog.dismiss());
    await page.goto(url, { waitUntil: "load", timeout: 8000 });
    await page.screenshot({ path: path.join(output, "initial.png") });
    await page.waitForFunction(() => typeof window.sceneState === "function");
    const start = await stateOf(page);
    validateInitial(start);
    await expectObjective(page, 0);
    const completion = page.locator("#completion");
    assert(!(await page.evaluate(() => window.sceneBenchmarkCompletionShown())), "The completion message is already visible.");
    report.checks.push("Starts with three unlit beacons and a visible counter.");

    await page.keyboard.press("Space", { delay: KEY_HOLD_MS });
    assert(!(await stateOf(page)).beacons.some(beacon => beacon.lit), "Space lit a distant beacon.");
    report.checks.push("Space out of range leaves the beacons unlit.");

    let navigate = steer;
    try {
      await verifyReversal(page, start);
      report.steering = "directional";
      report.checks.push("The skiff can reverse direction after a key is released.");
    } catch (error) {
      if (!error.message.endsWith("did not move the skiff.") || !(await canReadHeading(page))) throw error;
      await restart(page);
      await verifyHeadingControls(page, start);
      report.steering = "turn-and-thrust";
      report.checks.push("Left and right turn the skiff, and up propels it.");
      navigate = steerByHeading;
    }

    for (let index = 0; index < 3; index++) {
      await navigate(page, index);
      await page.keyboard.press("Space", { delay: KEY_HOLD_MS });
      await page.waitForFunction(i => window.sceneState().beacons[i].lit === true, index);
      const state = await stateOf(page);
      assert.equal(state.beacons.filter(beacon => beacon.lit).length, index + 1);
      await expectObjective(page, index + 1);
      if (index === 0) await page.screenshot({ path: path.join(output, "first-beacon.png") });
    }
    report.checks.push("Arrow keys and Space activate each beacon and update the counter.");
    assert.equal((await stateOf(page)).complete, true);
    await expectCompletion(page, true, "The completion message is hidden.");
    assert((await completion.innerText()).trim(), "The completion message is empty.");
    await page.screenshot({ path: path.join(output, "complete.png"), animations: "disabled" });
    report.checks.push("A visible completion message appears at 3/3.");

    await restart(page);
    const reset = await stateOf(page);
    validateInitial(reset);
    assert(distance(start.player, reset.player) <= 0.001, "Restart did not reset the skiff.");
    await expectObjective(page, 0);
    await expectCompletion(page, false, "Restart leaves the completion message visible.");
    report.checks.push("R resets the skiff, objective and completion message.");

    assert.deepEqual(report.page_errors, [], "The scene raised a browser exception.");
    assert.deepEqual(report.external_requests, [], "The scene tried to load an external resource.");
    assert.deepEqual(report.policy_violations, [], "The browser blocked a scene resource or script.");
    report.checks.push("The scene ran without browser exceptions or external resources.");
    report.pass = true;
  } catch (error) {
    report.error = error.message;
  } finally {
    await browser.close();
    await fs.writeFile(path.join(output, "browser.json"), JSON.stringify(report, null, 2) + "\n");
  }
}

verify().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
