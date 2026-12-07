import type * as THREE from "three";
import { expect, test, vi } from "vitest";
import { SplatFileType } from "../../src/defines";
import { PagedSplats, type SplatPager } from "../../src/SplatPager";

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
