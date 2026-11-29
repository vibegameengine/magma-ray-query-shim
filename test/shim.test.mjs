import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import vm from "node:vm";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  installMagmaRayQueryShim,
  transpileWgsl,
  RAY_QUERY_FEATURE_NAME,
  ACCELERATION_STRUCTURE_INPUT,
} from "../dist/index.mjs";

const require = createRequire(import.meta.url);
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

function makeMockDevice({ hasRayQuery = false } = {}) {
  globalThis.GPUBufferUsage = {
    MAP_READ: 0x0001,
    MAP_WRITE: 0x0002,
    COPY_SRC: 0x0004,
    COPY_DST: 0x0008,
    INDEX: 0x0010,
    VERTEX: 0x0020,
    UNIFORM: 0x0040,
    STORAGE: 0x0080,
    INDIRECT: 0x0100,
    QUERY_RESOLVE: 0x0200,
  };

  const written = [];
  const createdShaders = [];
  const createdBgls = [];
  const createdBgs = [];

  const device = {
    features: new Set(hasRayQuery ? ["ray-query"] : []),
    createBuffer(desc) {
      return { ...desc, destroyed: false, destroy() { this.destroyed = true; } };
    },
    queue: {
      writeBuffer(buf, offset, data) {
        written.push({ buf, offset, byteLength: data.byteLength });
      },
    },
    createBindGroupLayout(desc) {
      createdBgls.push(desc);
      return { desc };
    },
    createBindGroup(desc) {
      createdBgs.push(desc);
      return { desc };
    },
    createShaderModule(desc) {
      createdShaders.push(desc);
      return { desc };
    },
    createCommandEncoder() {
      return { finish() { return {}; } };
    },
  };

  return { device, written, createdShaders, createdBgls, createdBgs };
}

test("native hardware pass-through does not wrap device methods", () => {
  const { device } = makeMockDevice({ hasRayQuery: true });
  const origCreateBuffer = device.createBuffer;
  const origCreateShader = device.createShaderModule;

  const res = installMagmaRayQueryShim(device);
  assert.equal(res.mode, "hardware");
  assert.equal(res.device, device);
  assert.equal(device.createBuffer, origCreateBuffer);
  assert.equal(device.createShaderModule, origCreateShader);
});

test("software BVH mode patches device, transpiles WGSL, and packs BLAS/TLAS", () => {
  const { device, written, createdShaders, createdBgls, createdBgs } = makeMockDevice({ hasRayQuery: false });
  const res = installMagmaRayQueryShim(device);
  assert.equal(res.mode, "software-bvh");
  assert.equal(RAY_QUERY_FEATURE_NAME, "ray-query");
  assert.equal(ACCELERATION_STRUCTURE_INPUT, 0x0800);
  assert.equal(GPUBufferUsage.ACCELERATION_STRUCTURE_INPUT, 0x0800);

  // Vertex buffer with 1 triangle
  const verts = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const vbuf = device.createBuffer({
    size: verts.byteLength,
    usage: GPUBufferUsage.ACCELERATION_STRUCTURE_INPUT | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(vbuf, 0, verts);

  const blas = device.createBlas({ geometries: [{ vertexFormat: "float32x3", vertexCount: 3 }] });
  const tlas = device.createTlas({ maxInstances: 4 });

  const enc = device.createCommandEncoder();
  enc.buildAccelerationStructures(
    [{ blas, geometries: [{ vertexBuffer: vbuf, vertexCount: 3, vertexStride: 12 }] }],
    [{ tlas, instances: [{ blas, transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], customData: 42, mask: 0xff }] }]
  );

  // Packed TLAS upload should have happened
  assert.ok(written.some((w) => w.buf === tlas._gpuBuffer && w.byteLength > 0));

  // Bind group layout & bind group rewriting
  const bgl = device.createBindGroupLayout({
    entries: [{ binding: 0, visibility: 4, accelerationStructure: {} }],
  });
  assert.deepEqual(createdBgls[0].entries[0].buffer, { type: "read-only-storage" });
  assert.equal(createdBgls[0].entries[0].accelerationStructure, undefined);

  device.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: tlas }] });
  assert.equal(createdBgs[0].entries[0].resource.buffer, tlas._gpuBuffer);

  // WGSL transpilation
  const wgsl = `
    enable magma_ray_query;
    @group(0) @binding(0) var myScene: acceleration_structure;
    fn main() {
      var rq: ray_query;
      rayQueryInitialize(&rq, myScene, RayDesc(0u, 0xffu, 0.001, 100.0, vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0)));
    }
  `;
  device.createShaderModule({ code: wgsl });
  const outCode = createdShaders[0].code;
  assert.ok(!outCode.includes("enable magma_ray_query;"));
  assert.ok(outCode.includes("var<storage, read> myScene: array<vec4<f32>>;"));
  assert.ok(outCode.includes("rayQueryInitialize(&rq, 0u,"));
  assert.ok(outCode.includes("struct RayIntersection"));

  // Non-RT WGSL is untouched
  const plain = "@compute @workgroup_size(1) fn main() {}";
  assert.equal(transpileWgsl(plain), plain);
});

test("forceSoftware overrides native ray-query", () => {
  const { device } = makeMockDevice({ hasRayQuery: true });
  const res = installMagmaRayQueryShim(device, { forceSoftware: true });
  assert.equal(res.mode, "software-bvh");
});

test("CommonJS and browser global bundles load cleanly", () => {
  const cjs = require("../dist/index.cjs");
  assert.equal(typeof cjs.installMagmaRayQueryShim, "function");
  assert.equal(typeof cjs.transpileWgsl, "function");
  assert.equal(cjs.RAY_QUERY_FEATURE_NAME, "ray-query");

  const globalCode = fs.readFileSync(path.join(root, "dist", "magma-rt-shim.global.js"), "utf8");
  const sandbox = { window: {} };
  vm.runInNewContext(globalCode, sandbox);
  assert.equal(typeof sandbox.window.installMagmaRayQueryShim, "function");
  assert.equal(sandbox.window.MagmaRayQueryShim.RAY_QUERY_FEATURE_NAME, "ray-query");
});
