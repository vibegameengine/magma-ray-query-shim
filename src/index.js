import { buildBlasBVH, pushTri } from "./bvh.js";
import { packTlasToBuffer } from "./tlas.js";
import { transpileWgsl } from "./wgsl.js";

export const RAY_QUERY_FEATURE_NAME = "ray-query";
export const ACCELERATION_STRUCTURE_INPUT = 0x0800;

const AS_INPUT_FLAG = 0x0800;

function ensureBufferUsageFlag() {
  if (typeof GPUBufferUsage !== "undefined" && GPUBufferUsage.ACCELERATION_STRUCTURE_INPUT === undefined) {
    try {
      Object.defineProperty(GPUBufferUsage, "ACCELERATION_STRUCTURE_INPUT", { value: AS_INPUT_FLAG });
    } catch (_) {}
  }
}

function patchBufferMirror(device, cpuBufferCopies) {
  const origCreateBuffer = device.createBuffer.bind(device);
  device.createBuffer = function (desc) {
    const hasAsFlag = (desc.usage & AS_INPUT_FLAG) !== 0;
    const cleanDesc = hasAsFlag
      ? { ...desc, usage: (desc.usage & ~AS_INPUT_FLAG) | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }
      : desc;
    const buf = origCreateBuffer(cleanDesc);
    if (hasAsFlag) cpuBufferCopies.set(buf, new Uint8Array(desc.size));
    return buf;
  };

  const origWriteBuffer = device.queue.writeBuffer.bind(device.queue);
  device.queue.writeBuffer = function (buf, bufferOffset, data, dataOffset = 0, size) {
    const mirror = cpuBufferCopies.get(buf);
    if (mirror) {
      const srcBytes = ArrayBuffer.isView(data)
        ? new Uint8Array(
            data.buffer,
            data.byteOffset + dataOffset * data.BYTES_PER_ELEMENT,
            size !== undefined ? size * data.BYTES_PER_ELEMENT : data.byteLength - dataOffset * data.BYTES_PER_ELEMENT
          )
        : new Uint8Array(data, dataOffset, size !== undefined ? size : data.byteLength - dataOffset);
      mirror.set(srcBytes, bufferOffset);
    }
    return origWriteBuffer(buf, bufferOffset, data, dataOffset, size);
  };
  return { origCreateBuffer, origWriteBuffer };
}

function patchAccelerationConstructors(device, origCreateBuffer, options) {
  device.createBlas = function (desc) {
    return {
      _isSoftBlas: true,
      label: desc.label || "",
      _desc: desc,
      _bvh: null,
      destroy() { this._bvh = null; },
    };
  };

  device.createTlas = function (desc) {
    const initialSize = Math.max(options.tlasBufferBytes || 4 * 1024 * 1024, (1 + (desc.maxInstances || 1) * 9) * 16);
    const gpuBuf = origCreateBuffer({
      label: (desc.label || "softTlas") + "_buf",
      size: initialSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    return {
      _isSoftTlas: true,
      label: desc.label || "",
      _desc: desc,
      _gpuBuffer: gpuBuf,
      _capacity: initialSize,
      destroy() {
        if (this._gpuBuffer) {
          this._gpuBuffer.destroy();
          this._gpuBuffer = null;
        }
      },
    };
  };
}

function patchBindingAndShaderMethods(device) {
  const origCreateBGL = device.createBindGroupLayout.bind(device);
  device.createBindGroupLayout = function (desc) {
    const entries = desc.entries.map((e) => {
      if (e.accelerationStructure === undefined) return e;
      const copy = { ...e };
      delete copy.accelerationStructure;
      copy.buffer = { type: "read-only-storage" };
      return copy;
    });
    return origCreateBGL({ ...desc, entries });
  };

  const origCreateBG = device.createBindGroup.bind(device);
  device.createBindGroup = function (desc) {
    const entries = desc.entries.map((e) =>
      e.resource && e.resource._isSoftTlas ? { binding: e.binding, resource: { buffer: e.resource._gpuBuffer } } : e
    );
    const bg = origCreateBG({ ...desc, entries });
    bg._softBgDesc = desc;
    return bg;
  };

  const origCreateShaderModule = device.createShaderModule.bind(device);
  device.createShaderModule = function (desc) {
    return origCreateShaderModule({ ...desc, code: transpileWgsl(desc.code) });
  };
}

function appendGeometryTriangles(tris, geometry, geomIdx, cpuBufferCopies) {
  const vBytes = cpuBufferCopies.get(geometry.vertexBuffer);
  if (!vBytes) return;
  const vView = new DataView(vBytes.buffer, vBytes.byteOffset, vBytes.byteLength);
  const vOff = geometry.vertexOffset || 0;
  const vStride = geometry.vertexStride || 12;
  const readVert = (vi) => {
    const o = vOff + vi * vStride;
    return [vView.getFloat32(o + 0, true), vView.getFloat32(o + 4, true), vView.getFloat32(o + 8, true)];
  };

  if (geometry.indexBuffer && geometry.indexCount > 0) {
    const iBytes = cpuBufferCopies.get(geometry.indexBuffer);
    if (!iBytes) return;
    const iView = new DataView(iBytes.buffer, iBytes.byteOffset, iBytes.byteLength);
    const iOff = geometry.indexOffset || 0;
    const is16 = geometry.indexFormat === "uint16";
    const triCount = Math.floor(geometry.indexCount / 3);
    for (let p = 0; p < triCount; p++) {
      const i0 = is16 ? iView.getUint16(iOff + (p * 3 + 0) * 2, true) : iView.getUint32(iOff + (p * 3 + 0) * 4, true);
      const i1 = is16 ? iView.getUint16(iOff + (p * 3 + 1) * 2, true) : iView.getUint32(iOff + (p * 3 + 1) * 4, true);
      const i2 = is16 ? iView.getUint16(iOff + (p * 3 + 2) * 2, true) : iView.getUint32(iOff + (p * 3 + 2) * 4, true);
      pushTri(tris, { a: readVert(i0), b: readVert(i1), c: readVert(i2), primIdx: p, geomIdx });
    }
    return;
  }

  const triCount = Math.floor(geometry.vertexCount / 3);
  for (let p = 0; p < triCount; p++) {
    pushTri(tris, { a: readVert(p * 3), b: readVert(p * 3 + 1), c: readVert(p * 3 + 2), primIdx: p, geomIdx });
  }
}

function patchCommandEncoder(device, hooks) {
  const { cpuBufferCopies, origCreateBuffer, origWriteBuffer } = hooks;
  const origCreateEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = function (desc) {
    const enc = origCreateEncoder(desc);
    enc.buildAccelerationStructures = function (blasBuilds, tlasBuilds = []) {
      for (const entry of blasBuilds) {
        const tris = [];
        for (let gi = 0; gi < entry.geometries.length; gi++) {
          appendGeometryTriangles(tris, entry.geometries[gi], gi, cpuBufferCopies);
        }
        entry.blas._bvh = buildBlasBVH(tris);
      }
      for (const entry of tlasBuilds) {
        const packed = packTlasToBuffer(entry.tlas, entry.instances);
        if (packed.byteLength > entry.tlas._capacity) {
          entry.tlas._gpuBuffer.destroy();
          entry.tlas._capacity = Math.max(packed.byteLength, entry.tlas._capacity * 2);
          entry.tlas._gpuBuffer = origCreateBuffer({
            label: (entry.tlas.label || "softTlas") + "_buf",
            size: entry.tlas._capacity,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          });
        }
        origWriteBuffer(entry.tlas._gpuBuffer, 0, packed);
      }
    };
    return enc;
  };
}

function installMagmaRayQueryShim(device, options = {}) {
  const hasNative = !options.forceSoftware && device.features && device.features.has("ray-query");
  if (hasNative) return { mode: "hardware", device };

  ensureBufferUsageFlag();
  const cpuBufferCopies = new WeakMap();
  const { origCreateBuffer, origWriteBuffer } = patchBufferMirror(device, cpuBufferCopies);
  patchAccelerationConstructors(device, origCreateBuffer, options);
  patchBindingAndShaderMethods(device);
  patchCommandEncoder(device, { cpuBufferCopies, origCreateBuffer, origWriteBuffer });
  return { mode: "software-bvh", device };
}

export { installMagmaRayQueryShim, transpileWgsl };
export default installMagmaRayQueryShim;
