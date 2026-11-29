# @vibegameengine/magma-ray-query-shim

**[Live Interactive WebGPU Ray Tracing Showcase (Crytek Sponza 262k + Falcor SVGF + TAA) →](https://vibegameengine.github.io/magma-ray-query-shim/)**

Write **WebGPU hardware ray tracing** games once using inline ray queries (`enable magma_ray_query;`):

| Runtime | Mode | Overhead |
| :--- | :--- | :--- |
| **Magma / Bedrock / MegaBrowser** (with `magma_rt.dll` + DXR 1.1 GPU) | Native DXR 1.1 (`"hardware"`) | **Zero** — pass-through, no JS wrappers |
| **Chrome / Firefox / Edge / Safari** or non-DXR GPUs | Software 2-level 8-bin SAH BVH compute (`"software-bvh"`) | Automatic drop-in fallback |

> This package is an **external developer SDK polyfill**, not part of the Magma engine binary.

## Install

```bash
npm install @vibegameengine/magma-ray-query-shim
```

Or drop in the global browser bundle:

```html
<script src="dist/magma-rt-shim.global.js"></script>
```

## Quick Start

```ts
import { installMagmaRayQueryShim, RAY_QUERY_FEATURE_NAME } from "@vibegameengine/magma-ray-query-shim";

const adapter = await navigator.gpu.requestAdapter();
const requiredFeatures: GPUFeatureName[] = [];
if (adapter!.features.has(RAY_QUERY_FEATURE_NAME as GPUFeatureName)) {
  requiredFeatures.push(RAY_QUERY_FEATURE_NAME as GPUFeatureName);
}

const device = await adapter!.requestDevice({ requiredFeatures });
const { mode } = installMagmaRayQueryShim(device);
console.log("Ray tracing backend:", mode); // "hardware" on Magma DXR, "software-bvh" elsewhere
```

### Build BLAS / TLAS

```ts
const vertexBuffer = device.createBuffer({
  size: vertices.byteLength,
  usage: GPUBufferUsage.ACCELERATION_STRUCTURE_INPUT | GPUBufferUsage.COPY_DST,
});
device.queue.writeBuffer(vertexBuffer, 0, vertices);

const blas = device.createBlas({
  geometries: [{ vertexFormat: "float32x3", vertexCount: 3 }],
});
const tlas = device.createTlas({ maxInstances: 16 });

const encoder = device.createCommandEncoder();
encoder.buildAccelerationStructures(
  [{ blas, geometries: [{ vertexBuffer, vertexCount: 3, vertexStride: 12 }] }],
  [{
    tlas,
    instances: [{
      blas,
      transform: [1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0], // row-major 3x4
      customData: 42,
      mask: 0xff,
    }],
  }]
);
device.queue.submit([encoder.finish()]);
```

### WGSL (`enable magma_ray_query;`)

```wgsl
enable magma_ray_query;

@group(0) @binding(0) var scene: acceleration_structure;

fn tracePrimary(origin: vec3<f32>, dir: vec3<f32>) -> RayIntersection {
  var rq: ray_query;
  rayQueryInitialize(&rq, scene, RayDesc(0u, 0xffu, 0.001, 1000.0, origin, dir));
  rayQueryProceed(&rq);
  return rayQueryGetCommittedIntersection(&rq);
}
```

#### Supported WGSL Types & Builtins
- Types: `acceleration_structure`, `ray_query`, `RayDesc`, `RayIntersection`
- Builtins: `rayQueryInitialize`, `rayQueryProceed`, `rayQueryConfirmIntersection`, `rayQueryTerminate`, `rayQueryGetCommittedIntersection`, `rayQueryGetCandidateIntersection`
- `RayIntersection` fields: `kind`, `t`, `instance_custom_data`, `instance_index`, `geometry_index`, `primitive_index`, `barycentrics`, `front_face`, `object_to_world`, `world_to_object`

## Options

```ts
installMagmaRayQueryShim(device, {
  forceSoftware: false,       // set true to test software BVH even on Magma DXR
  tlasBufferBytes: 4 * 1024 * 1024, // initial packed BVH buffer size (bytes)
});
```

## License

MIT
