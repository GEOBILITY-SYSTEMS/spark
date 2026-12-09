import type * as THREE from "three";
import { expect, test, vi } from "vitest";
import { SplatFileType } from "../../src/defines";
import { PagedSplats, SplatPager } from "../../src/SplatPager";

function createPagedSplats() {
  const gl = {
    getParameter: vi.fn(() => false),
    pixelStorei: vi.fn(),
    bindBuffer: vi.fn(),
    texSubImage2D: vi.fn(),
  };
  const renderer = {
    getContext: () => gl,
    initTexture: vi.fn(),
    state: {
      activeTexture: vi.fn(),
      bindTexture: vi.fn(),
      unbindTexture: vi.fn(),
    },
    properties: { get: () => ({ __webglTexture: {} }) },
  } as unknown as THREE.WebGLRenderer;
  const paged = new PagedSplats({
    pager: { renderer } as unknown as SplatPager,
    rootUrl: "splats.spz",
    fileType: SplatFileType.SPZ,
  });
  return { paged, gl };
}

const rowsOf = (texture: THREE.DataTexture) => texture.image.height;

test("LoD index updates alternate between two textures and keep the latest indices for CPU readers", () => {
  const { paged, gl } = createPagedSplats();
  const first = new Uint32Array(2 * 16384);
  const second = new Uint32Array(2 * 16384);
  const third = new Uint32Array(2 * 16384);

  paged.update(20_000, first);
  const textureA = paged.dynoIndices.value;
  paged.update(20_000, second);
  const textureB = paged.dynoIndices.value;
  paged.update(20_000, third);

  expect(textureB).not.toBe(textureA);
  expect(paged.dynoIndices.value).toBe(textureA);
  expect(paged.indices).toBe(third);
  expect(paged.numSplats).toBe(20_000);
  expect(gl.texSubImage2D).toHaveBeenCalledTimes(3);
  expect(gl.texSubImage2D.mock.calls[2][8]).toBe(third);
});

test("LoD index textures grow with headroom and are released on dispose", () => {
  const { paged } = createPagedSplats();
  paged.update(20_000, new Uint32Array(2 * 16384));
  const small = paged.dynoIndices.value;
  expect(rowsOf(small)).toBeGreaterThan(2);

  paged.update(400_000, new Uint32Array(25 * 16384));
  const grown = paged.dynoIndices.value;
  expect(rowsOf(grown)).toBeGreaterThan(25);

  const disposeSmall = vi.spyOn(small, "dispose");
  const disposeGrown = vi.spyOn(grown, "dispose");
  paged.update(400_000, new Uint32Array(25 * 16384));
  expect(disposeSmall).toHaveBeenCalledTimes(1);

  const current = paged.dynoIndices.value;
  const disposeCurrent = vi.spyOn(current, "dispose");
  paged.dispose();
  expect(disposeGrown).toHaveBeenCalledTimes(1);
  expect(disposeCurrent).toHaveBeenCalledTimes(1);
  expect(paged.indices.length).toBe(0);
});

test("An empty LoD selection uploads no index rows", () => {
  const { paged, gl } = createPagedSplats();
  paged.update(0, new Uint32Array(0));
  expect(paged.numSplats).toBe(0);
  expect(gl.texSubImage2D).not.toHaveBeenCalled();
});

test("Fetched chunks page in at most pagesPerFrame per frame and upload right away", () => {
  const renderer = {
    initTexture: vi.fn(),
  } as unknown as THREE.WebGLRenderer;
  const onUpdate = vi.fn();
  const pager = new SplatPager({
    renderer,
    maxSplats: 8 * 65536,
    pagesPerFrame: 2,
    onUpdate,
  });
  const splats = {} as PagedSplats;
  const fetched = (pager as unknown as { fetched: unknown[] }).fetched;
  for (let chunk = 0; chunk < 5; chunk++) {
    fetched.push({
      splats,
      chunk,
      data: {
        numSplats: 65536,
        packedArray: new Uint32Array(65536 * 4),
        extra: {},
      },
    });
  }
  vi.mocked(renderer.initTexture).mockClear();

  pager.beginFrame();
  expect(pager.lodTreeUpdates).toHaveLength(2);
  expect(onUpdate).toHaveBeenCalled();
  expect(renderer.initTexture).toHaveBeenCalledWith(pager.packedTexture.value);

  pager.beginFrame();
  expect(pager.lodTreeUpdates).toHaveLength(4);
  pager.beginFrame();
  expect(pager.lodTreeUpdates).toHaveLength(5);
  expect(pager.isPending()).toBe(true);
  pager.consumeLodTreeUpdates();
  expect(pager.isPending()).toBe(false);
});

test("Chunked LoD index updates upload in pieces and apply only while current", async () => {
  const { paged, gl } = createPagedSplats();
  const rows = 200;
  const indices = new Uint32Array(rows * 16384);
  expect(await paged.updateChunked(rows * 16384, indices)).toBe(true);
  const calls = gl.texSubImage2D.mock.calls;
  expect(calls.length).toBeGreaterThan(1);
  expect(calls.reduce((sum, call) => sum + call[5], 0)).toBe(rows);
  expect(calls[1][3]).toBe(calls[0][5]);
  expect(calls[1][9]).toBe(calls[0][5] * 4096 * 4);
  expect(paged.indices).toBe(indices);

  const shown = paged.dynoIndices.value;
  const stale = new Uint32Array(rows * 16384);
  expect(await paged.updateChunked(rows * 16384, stale, () => false)).toBe(
    false,
  );
  expect(paged.indices).toBe(indices);
  expect(paged.dynoIndices.value).toBe(shown);
});
