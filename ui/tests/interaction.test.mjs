import test from "node:test";
import assert from "node:assert/strict";
import { clampEffortForModel, cleanText, frameLoop } from "../src/interaction.ts";

test("effort selection follows model stops and defaults", () => {
  const model = { efforts: ["low", "high"], default_effort: "high" };
  assert.equal(clampEffortForModel(model, "low").idx, 0);
  assert.equal(clampEffortForModel(model, "max").value, "high");
  assert.equal(clampEffortForModel({ efforts: ["ultra"] }, "low").idx, 0);
});

test("dynamic UI labels use a single clean line", () => {
  assert.equal(cleanText("Modell (4) — High\nextra"), "Modell 4 High");
});

test("one frame at a time, none while hidden, including a zero frame id", () => {
  const queue = new Map();
  let next = 0;
  globalThis.requestAnimationFrame = fn => { queue.set(next, fn); return next++; };
  globalThis.cancelAnimationFrame = id => queue.delete(id);
  let draws = 0;
  const update = frameLoop(() => draws++);
  update(true);
  update(true);
  assert.equal(queue.size, 1);
  update(false);
  assert.equal(queue.size, 0);
  update(true);
  queue.get(1)(16);
  queue.delete(1);
  update(true);
  assert.equal(draws, 1);
  assert.equal(queue.size, 1);
  update(false);
  assert.equal(queue.size, 0);
});
