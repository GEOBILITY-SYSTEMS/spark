import * as THREE from "three";
import { expect, test, vi } from "vitest";
import { SplatAccumulator } from "../../src/SplatAccumulator";
import { SplatEdit } from "../../src/SplatEdit";
import { SplatGenerator } from "../../src/SplatGenerator";

test("registered generators receive timer deltas and edits, respecting visibility and layers", () => {
  const timer = new THREE.Timer();
  vi.spyOn(timer, "getElapsed").mockReturnValue(12);
  vi.spyOn(timer, "getDelta").mockReturnValue(0.025);
  const previous = new SplatAccumulator();
  previous.time = 9;
  const visible = new SplatGenerator({ update: vi.fn() });
  const hidden = new SplatGenerator({ update: vi.fn() });
  const excluded = new SplatGenerator({ update: vi.fn() });
  excluded.layers.set(1);
  const parent = new THREE.Group();
  parent.visible = false;
  parent.add(hidden);
  const edit = new SplatEdit();
  const next = new SplatAccumulator();
  const result = next.prepareGenerate({
    renderer: {} as THREE.WebGLRenderer,
    timer,
    camera: new THREE.PerspectiveCamera(),
    sortRadial: true,
    renderSize: new THREE.Vector2(256, 256),
    previous,
    generators: new Set([visible, hidden, excluded]).values(),
    globalEdits: new Set([edit]).values(),
  });
  expect(result.visibleGenerators).toEqual([visible]);
  for (const object of [visible, hidden]) {
    expect(object.frameUpdate).toHaveBeenCalledWith(
      expect.objectContaining({
        time: 12,
        deltaTime: 0.025,
        globalEdits: [edit],
      }),
    );
  }
  expect(excluded.frameUpdate).not.toHaveBeenCalled();
  timer.dispose();
});

test("accumulators grow geometrically and allocate the LoD capacity hint once the selection is a quarter of it", () => {
  const hinted = new SplatAccumulator();
  expect(
    hinted.ensureGenerate({ maxSplats: 10_000, capacityHint: 2_000_000 }),
  ).toBe(true);
  expect(hinted.maxSplats).toBeLessThan(500_000);
  hinted.ensureGenerate({ maxSplats: 500_000, capacityHint: 2_000_000 });
  expect(hinted.maxSplats).toBeGreaterThanOrEqual(2_000_000);
  expect(
    hinted.ensureGenerate({ maxSplats: 1_900_000, capacityHint: 2_000_000 }),
  ).toBe(false);

  const growing = new SplatAccumulator();
  growing.ensureGenerate({ maxSplats: 10_000 });
  const initial = growing.maxSplats;
  expect(growing.ensureGenerate({ maxSplats: initial + 1 })).toBe(true);
  expect(growing.maxSplats).toBeGreaterThanOrEqual(2 * initial);

  const layer = 2048 * 2048;
  const large = new SplatAccumulator();
  large.ensureGenerate({ maxSplats: 3_000_000 });
  large.ensureGenerate({ maxSplats: 3_100_000 });
  expect(large.maxSplats).toBe(layer);

  for (const accumulator of [hinted, growing, large]) accumulator.dispose();
});
