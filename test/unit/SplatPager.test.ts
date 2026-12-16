import type * as THREE from "three";
import { expect, test, vi } from "vitest";
import { PagedSplats, SplatPager } from "../../src/SplatPager";
import { SplatFileType } from "../../src/defines";

function createPagedSplats() {
  const gl = {
    getParameter: vi.fn(() => false),
    pixelStorei: vi.fn(),
    bindBuffer: vi.fn(),
    texSubImage2D: vi.fn(),
  };
  // Like Three.js, a restored context starts with new texture objects.
  let glTextures = new WeakMap<object, { __webglTexture: object }>();
  const restoreContext = () => {
    glTextures = new WeakMap();
  };
  const renderer = {
    getContext: () => gl,
    initTexture: vi.fn(),
    state: {
      activeTexture: vi.fn(),
      bindTexture: vi.fn(),
      unbindTexture: vi.fn(),
    },
    properties: {
      get: (texture: object) => {
        let props = glTextures.get(texture);
        if (!props) {
          props = { __webglTexture: {} };
          glTextures.set(texture, props);
        }
        return props;
      },
    },
  } as unknown as THREE.WebGLRenderer;
  const paged = new PagedSplats({
    pager: { renderer } as unknown as SplatPager,
    rootUrl: "splats.spz",
    fileType: SplatFileType.SPZ,
  });
  return { paged, gl, restoreContext };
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

test("A chunked LoD index update does not apply after dispose or a newer update", async () => {
  const { paged } = createPagedSplats();
  const disposed = paged.updateChunked(10, new Uint32Array(16384));
  paged.dispose();
  expect(await disposed).toBe(false);
  expect(paged.numSplats).toBe(0);
  expect(paged.indices.length).toBe(0);

  const fresh = createPagedSplats().paged;
  const rows = 200;
  const older = fresh.updateChunked(
    rows * 16384,
    new Uint32Array(rows * 16384),
  );
  const newer = new Uint32Array(16384);
  fresh.update(5, newer);
  expect(await older).toBe(false);
  expect(fresh.indices).toBe(newer);
  expect(fresh.numSplats).toBe(5);
});

test("Short LoD index arrays are padded to whole texture rows", () => {
  const { paged, gl } = createPagedSplats();
  paged.update(1, new Uint32Array([30]));
  const uploaded = gl.texSubImage2D.mock.calls[0][8] as Uint32Array;
  expect(uploaded.length).toBe(16384);
  expect(uploaded[0]).toBe(30);
  expect(paged.indices).toBe(uploaded);
});

function createPagerWithFetched(pagesPerFrame: number, chunks: number) {
  const renderer = {
    initTexture: vi.fn(),
  } as unknown as THREE.WebGLRenderer;
  const onUpdate = vi.fn();
  const pager = new SplatPager({
    renderer,
    maxSplats: 8 * 65536,
    pagesPerFrame,
    onUpdate,
  });
  const splats = {} as PagedSplats;
  const fetched = (pager as unknown as { fetched: unknown[] }).fetched;
  for (let chunk = 0; chunk < chunks; chunk++) {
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
  return { pager, renderer, onUpdate };
}

test("A page budget of zero still pages in one chunk per frame", () => {
  const { pager } = createPagerWithFetched(0, 2);
  pager.beginFrame();
  expect(pager.lodTreeUpdates).toHaveLength(1);
  pager.beginFrame();
  expect(pager.lodTreeUpdates).toHaveLength(2);
});

test("A disposed pager drops queued chunks and uploads", async () => {
  const { pager, renderer } = createPagerWithFetched(1, 3);
  pager.beginFrame();
  pager.consumeLodTreeUpdates();
  pager.dispose();
  vi.mocked(renderer.initTexture).mockClear();
  pager.beginFrame();
  pager.processUploads();
  await pager.processUploadsChunked();
  expect(pager.lodTreeUpdates).toHaveLength(0);
  expect(pager.isPending()).toBe(false);
  expect(renderer.initTexture).not.toHaveBeenCalled();
});

test("Fetching pauses while decoded chunks wait for frames", () => {
  const splats = {
    fetchDecodeChunk: vi.fn(() => new Promise(() => {})),
  } as unknown as PagedSplats;

  // Two fetchers and one page per frame allow four chunks in flight or waiting.
  const { pager: room } = createPagerWithFetched(1, 1);
  room.numFetchers = 2;
  room.fetchPriority = [{ splats, chunk: 10 }];
  room.driveFetchers();
  expect(splats.fetchDecodeChunk).toHaveBeenCalledTimes(1);

  vi.mocked(splats.fetchDecodeChunk).mockClear();
  const { pager: full } = createPagerWithFetched(1, 4);
  full.numFetchers = 2;
  full.autoDrive = true;
  full.fetchPriority = [{ splats, chunk: 10 }];
  full.driveFetchers();
  expect(splats.fetchDecodeChunk).not.toHaveBeenCalled();

  // Paging one in makes room again.
  full.beginFrame();
  expect(splats.fetchDecodeChunk).toHaveBeenCalledTimes(1);
});

test("Standalone paged splats upload their indices again after a context restore", () => {
  const { paged, gl } = createPagedSplats();
  const renderer = paged.pager?.renderer as unknown as {
    domElement: EventTarget;
    initTexture: ReturnType<typeof vi.fn>;
  };
  renderer.domElement = new EventTarget();
  paged.update(1, new Uint32Array([30]));
  gl.texSubImage2D.mockClear();
  renderer.initTexture.mockClear();

  renderer.domElement.dispatchEvent(new Event("webglcontextrestored"));
  expect(renderer.initTexture).toHaveBeenCalledWith(paged.dynoIndices.value);
  expect(gl.texSubImage2D).toHaveBeenCalledTimes(1);
  expect((gl.texSubImage2D.mock.calls[0][8] as Uint32Array)[0]).toBe(30);

  paged.dispose();
  gl.texSubImage2D.mockClear();
  renderer.domElement.dispatchEvent(new Event("webglcontextrestored"));
  expect(gl.texSubImage2D).not.toHaveBeenCalled();
});

test("Clearing paged splats stops listening for restores and drops the CPU indices", () => {
  const { paged } = createPagedSplats();
  const renderer = paged.pager?.renderer as unknown as {
    domElement: EventTarget;
  };
  const canvas = new EventTarget();
  const remove = vi.spyOn(canvas, "removeEventListener");
  renderer.domElement = canvas;
  paged.update(1, new Uint32Array([30]));
  paged.clear();
  expect(remove).toHaveBeenCalledWith(
    "webglcontextrestored",
    paged.restoreIndices,
  );
  expect(paged.indices.length).toBe(0);
});

test("An index update that is already stale uploads nothing", async () => {
  const { paged, gl } = createPagedSplats();
  const initTexture = paged.pager?.renderer.initTexture as ReturnType<
    typeof vi.fn
  >;
  initTexture.mockClear();
  expect(
    await paged.updateChunked(16384, new Uint32Array(16384), () => false),
  ).toBe(false);
  expect(initTexture).not.toHaveBeenCalled();
  expect(gl.texSubImage2D).not.toHaveBeenCalled();
});

test("Fractional page budgets round down and invalid ones mean no limit", () => {
  const { pager } = createPagerWithFetched(1.5, 3);
  pager.beginFrame();
  expect(pager.lodTreeUpdates).toHaveLength(1);

  const { pager: unlimited } = createPagerWithFetched(Number.NaN, 3);
  unlimited.beginFrame();
  expect(unlimited.lodTreeUpdates).toHaveLength(3);
});

test("A chunked index upload starts over when the context is restored meanwhile", async () => {
  const { paged, gl, restoreContext } = createPagedSplats();
  const initTexture = paged.pager?.renderer.initTexture as ReturnType<
    typeof vi.fn
  >;
  const rows = 200;
  const indices = new Uint32Array(rows * 16384);
  const update = paged.updateChunked(rows * 16384, indices);
  expect(gl.texSubImage2D).toHaveBeenCalledTimes(1);
  restoreContext();
  initTexture.mockClear();

  expect(await update).toBe(true);
  const startRows = gl.texSubImage2D.mock.calls.map((call) => call[3]);
  expect(startRows[0]).toBe(0);
  expect(startRows[1]).toBe(0);
  const restarted = gl.texSubImage2D.mock.calls.slice(1);
  expect(restarted.reduce((sum, call) => sum + call[5], 0)).toBe(rows);
  expect(initTexture).toHaveBeenCalledWith(paged.dynoIndices.value);
  expect(paged.indices).toBe(indices);
});

test("Disposed paged splats ignore index updates that arrive late", async () => {
  const { paged, gl } = createPagedSplats();
  const renderer = paged.pager?.renderer as unknown as {
    domElement: EventTarget;
  };
  const canvas = new EventTarget();
  const listen = vi.spyOn(canvas, "addEventListener");
  renderer.domElement = canvas;
  paged.dispose();

  expect(await paged.updateChunked(1, new Uint32Array([30]))).toBe(false);
  paged.update(1, new Uint32Array([30]));
  expect(paged.numSplats).toBe(0);
  expect(paged.indicesTextures).toHaveLength(0);
  expect(gl.texSubImage2D).not.toHaveBeenCalled();
  expect(listen).not.toHaveBeenCalled();
});
