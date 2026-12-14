import * as THREE from "three";
import { afterEach, expect, test, vi } from "vitest";
import { SparkRenderer } from "../../src/SparkRenderer";
import { SplatAccumulator } from "../../src/SplatAccumulator";
import { SplatGenerator } from "../../src/SplatGenerator";
import { SplatMesh } from "../../src/SplatMesh";
import type { PagedSplats } from "../../src/SplatPager";
import { SplatWorker } from "../../src/SplatWorker";

const renderers: SparkRenderer[] = [];
function createRenderer(
  options: Partial<ConstructorParameters<typeof SparkRenderer>[0]> = {},
) {
  const renderer = new SparkRenderer({
    renderer: {
      getContext: () => ({ getExtension: () => null }),
    } as unknown as THREE.WebGLRenderer,
    ...options,
  });
  renderers.push(renderer);
  return renderer;
}
function createWorker() {
  const worker = Object.create(SplatWorker.prototype) as SplatWorker;
  worker.worker = { terminate: vi.fn() } as unknown as Worker;
  worker.messages = {};
  worker.queue = null;
  worker.worker.postMessage = vi.fn();
  return worker;
}

afterEach(async () => {
  await Promise.all(renderers.splice(0).map((renderer) => renderer.shutdown()));
  vi.useRealTimers();
  vi.restoreAllMocks();
});

test("shutdown is idempotent, cancels scheduled work and releases owned LoD textures once", async () => {
  vi.useFakeTimers();
  const renderer = createRenderer();
  const texture = new THREE.DataTexture();
  const dispose = vi.spyOn(texture, "dispose");
  renderer.lodInstances.set(new SplatMesh(), {
    lodId: 1,
    numSplats: 0,
    indices: new Uint32Array(),
    texture,
  });
  const update = vi.fn();
  renderer.updateTimeoutId = setTimeout(update, 10);
  renderer.sortTimeoutId = setTimeout(update, 10);
  const shutdown = renderer.shutdown();
  expect(renderer.shutdown()).toBe(shutdown);
  renderer.dispose();
  await shutdown;
  await vi.runAllTimersAsync();
  expect(update).not.toHaveBeenCalled();
  expect(dispose).toHaveBeenCalledTimes(1);
  expect(renderer.lodInstances.size).toBe(0);
});

test("borrowed LoD data survives unregistering and shutting down a layer renderer", async () => {
  const source = createRenderer();
  const layer = createRenderer({
    enableDriveLod: false,
    ownsLodInstances: false,
    renderer: source.renderer,
  });
  const mesh = new SplatMesh();
  const texture = new THREE.DataTexture();
  const dispose = vi.spyOn(texture, "dispose");
  source.lodInstances.set(mesh, {
    lodId: 1,
    numSplats: 0,
    indices: new Uint32Array(),
    texture,
  });
  layer.lodInstances = source.lodInstances;
  layer.register(mesh);
  layer.unregister(mesh);
  await layer.shutdown();
  expect(source.lodInstances.size).toBe(1);
  expect(dispose).not.toHaveBeenCalled();
  await source.shutdown();
  expect(dispose).toHaveBeenCalledTimes(1);
});

test("shutdown waits for an in-flight GPU readback without starting a worker afterwards", async () => {
  const renderer = createRenderer();
  renderer.readPause = 0;
  renderer.sortDirty = true;
  let finish!: () => void;
  const readback = new Promise<void>((resolve) => {
    finish = resolve;
  });
  const internal = renderer as unknown as {
    driveSort(): Promise<void>;
    readbackDepth(): Promise<void>;
  };
  vi.spyOn(internal, "readbackDepth").mockReturnValue(readback);
  const dispose = vi.spyOn(renderer.geometry, "dispose");
  const sorting = internal.driveSort();
  const shutdown = renderer.shutdown();
  await Promise.resolve();
  expect(dispose).not.toHaveBeenCalled();
  finish();
  await Promise.all([sorting, shutdown]);
  expect(dispose).toHaveBeenCalledTimes(1);
  expect(renderer.sortWorker).toBeNull();
});

test("shutdown terminates unresponsive worker calls and waits for the shared context layers", async () => {
  const source = createRenderer();
  const layer = createRenderer({
    renderer: source.renderer,
    enableDriveLod: false,
    ownsLodInstances: false,
  });
  const other = createRenderer();
  const worker = createWorker();
  source.sortWorker = worker;
  source.readPause = 0;
  source.sortDirty = true;
  const internal = source as unknown as {
    driveSort(): Promise<void>;
    readbackDepth(): Promise<void>;
  };
  vi.spyOn(internal, "readbackDepth").mockResolvedValue(undefined);
  const sorting = internal.driveSort();
  await Promise.resolve();
  await Promise.resolve();
  expect(Object.keys(worker.messages)).toHaveLength(1);
  const layerDispose = vi.spyOn(layer.geometry, "dispose");
  const otherDispose = vi.spyOn(other.geometry, "dispose");
  await SparkRenderer.shutdownAll(source.renderer);
  await sorting;
  expect(worker.worker.terminate).toHaveBeenCalledTimes(1);
  expect(layerDispose).toHaveBeenCalledTimes(1);
  expect(otherDispose).not.toHaveBeenCalled();
  await expect(worker.call("sortSplats32", {} as never)).rejects.toThrow(
    "Worker terminate",
  );
});

test("shared fullscreen resources remain available until the last renderer shuts down", async () => {
  const first = createRenderer();
  const second = createRenderer();
  const material = new THREE.RawShaderMaterial({
    uniforms: { input: { value: new THREE.Texture() } },
  });
  const dispose = vi.spyOn(material, "dispose");
  const textureDispose = vi.spyOn(material.uniforms.input.value, "dispose");
  SplatAccumulator.fullScreenQuad.material = material;
  await first.shutdown();
  expect(dispose).not.toHaveBeenCalled();
  await second.shutdown();
  expect(dispose).toHaveBeenCalledTimes(1);
  expect(textureDispose).toHaveBeenCalledTimes(1);
  expect(SplatAccumulator.fullScreenQuad.material).not.toBe(material);
});

test("shutdown cancels an in-flight LoD traversal without waiting for the worker", async () => {
  const renderer = createRenderer();
  const worker = createWorker();
  renderer.lodWorker = worker;
  renderer.lodDirty = true;
  const internal = renderer as unknown as {
    driveLod(options: {
      visibleGenerators: SplatMesh[];
      camera: THREE.Camera;
      scene: THREE.Scene;
    }): void;
  };
  internal.driveLod({
    visibleGenerators: [],
    camera: new THREE.PerspectiveCamera(),
    scene: new THREE.Scene(),
  });
  expect(Object.keys(worker.messages)).toHaveLength(1);
  const dispose = vi.spyOn(renderer.material, "dispose");
  await renderer.shutdown();
  expect(worker.worker.terminate).toHaveBeenCalledTimes(1);
  expect(dispose).toHaveBeenCalledTimes(1);
  expect(worker.queue).toBeNull();
});

test("sort buffers follow the generated splats, not the accumulator's reserve", async () => {
  const renderer = createRenderer();
  renderer.readPause = 0;
  renderer.sortDirty = true;
  const current = renderer.current as unknown as {
    numSplats: number;
    maxSplats: number;
  };
  current.numSplats = 1_400_000;
  current.maxSplats = 8_388_608;
  const internal = renderer as unknown as {
    driveSort(): Promise<void>;
    readbackDepth(): Promise<void>;
  };
  vi.spyOn(internal, "readbackDepth").mockResolvedValue();
  const worker = createWorker();
  let sizes: { readback: number; ordering: number } | undefined;
  vi.spyOn(worker, "call").mockImplementation((_name, args) => {
    const { readback, ordering } = args as {
      readback: Uint32Array;
      ordering: Uint32Array;
    };
    sizes = { readback: readback.length, ordering: ordering.length };
    return Promise.reject(new Error("stop after sizing"));
  });
  renderer.sortWorker = worker;
  await expect(internal.driveSort()).rejects.toThrow("stop after sizing");
  expect(sizes?.ordering).toBeGreaterThanOrEqual(1_400_000);
  expect(sizes?.ordering).toBeLessThanOrEqual(1_400_000 * 1.25 + 16384);
  expect(sizes?.readback).toBe(sizes?.ordering);
});

// Runs explicit updates up to generation, recording which generators each
// one generates. A registered mesh that is not in the scene stands for a
// paged mesh whose shared pager another renderer is refilling.
function trackGeneration(renderer: SparkRenderer) {
  const internal = renderer as unknown as {
    driveLod(): void;
    driveSort(): Promise<void>;
  };
  vi.spyOn(internal, "driveLod").mockImplementation(() => {});
  vi.spyOn(internal, "driveSort").mockResolvedValue();
  const generated: unknown[][] = [];
  const prepare = SplatAccumulator.prototype.prepareGenerate;
  vi.spyOn(SplatAccumulator.prototype, "prepareGenerate").mockImplementation(
    function (this: SplatAccumulator, args) {
      const prepared = prepare.call(this, args);
      return {
        ...prepared,
        generate: () => {
          generated.push(prepared.visibleGenerators);
        },
      };
    },
  );
  let finish = () => {};
  const pager = { applying: false, applied: Promise.resolve() };
  const startApply = () => {
    pager.applying = true;
    pager.applied = new Promise<void>((resolve) => {
      finish = () => {
        pager.applying = false;
        resolve();
      };
    });
  };
  const shared = new SplatMesh();
  shared.paged = { pager } as unknown as PagedSplats;
  renderer.registerSplatGenerator(shared);
  return { generated, startApply, finishApply: () => finish() };
}

test("an explicit update waits for a LoD result applied by the renderer driving a shared pager", async () => {
  const renderer = createRenderer();
  const { generated, startApply, finishApply } = trackGeneration(renderer);
  const scene = new THREE.Scene();
  const generator = new SplatGenerator({ numSplats: 0 });
  scene.add(generator);
  renderer.registerSplatGenerator(generator);
  startApply();
  let done = false;
  const update = renderer
    .update({ scene, camera: new THREE.PerspectiveCamera() })
    .then(() => {
      done = true;
    });
  await new Promise((resolve) => setTimeout(resolve, 0));
  expect(done).toBe(false);
  expect(generated).toEqual([]);
  finishApply();
  await update;
  expect(generated).toEqual([[generator]]);
});

test("an explicit update generates the scene as it was when called", async () => {
  const renderer = createRenderer();
  const { generated, startApply, finishApply } = trackGeneration(renderer);
  const scene = new THREE.Scene();
  const generator = new SplatGenerator({ numSplats: 0 });
  generator.visible = false;
  scene.add(generator);
  renderer.registerSplatGenerator(generator);
  const camera = new THREE.PerspectiveCamera();

  // Shown just for the call, as exports do, with nothing uploading: the
  // generation happens before the call returns.
  generator.visible = true;
  const first = renderer.update({ scene, camera });
  generator.visible = false;
  expect(generated).toEqual([[generator]]);
  await first;

  // The same while a shared pager is refilled: the selection is kept across
  // the wait.
  startApply();
  generator.visible = true;
  const second = renderer.update({ scene, camera });
  generator.visible = false;
  finishApply();
  await second;
  expect(generated).toEqual([[generator], [generator]]);
});
