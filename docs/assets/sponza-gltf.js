// Real Khronos Crytek Sponza glTF 2.0 PBR loader for WebGPU Ray Query (`enable magma_ray_query;`).
// Loads all 262,267 triangles into a unified BLAS + per-vertex Normal, Tangent, UV
// + 3 real PBR texture arrays: Albedo (sRGB 512), Normal Map (linear 256), MetallicRoughness (linear 256).
window.SponzaGLTF = (function () {
  "use strict";

  const BASE_URL = "https://cdn.jsdelivr.net/gh/KhronosGroup/glTF-Sample-Assets@main/Models/Sponza/glTF/";
  const SCALE = 0.008;
  const ALBEDO_SIZE = 512;
  const PBR_SIZE = 256;

  function readAccessor(gltf, bin, accIdx) {
    const acc = gltf.accessors[accIdx];
    const bv = gltf.bufferViews[acc.bufferView];
    const byteOffset = (bv.byteOffset || 0) + (acc.byteOffset || 0);
    const numComp = acc.type === "SCALAR" ? 1 : acc.type === "VEC2" ? 2 : acc.type === "VEC3" ? 3 : 4;
    const stride = bv.byteStride || 0;
    const ct = acc.componentType;
    const Ctor = ct === 5126 ? Float32Array : ct === 5125 ? Uint32Array : Uint16Array;
    const elemBytes = Ctor.BYTES_PER_ELEMENT;

    if (!stride || stride === numComp * elemBytes) {
      return new Ctor(bin, byteOffset, acc.count * numComp);
    }
    const out = new Ctor(acc.count * numComp);
    const dv = new DataView(bin, byteOffset);
    for (let i = 0; i < acc.count; i++) {
      const base = i * stride;
      for (let c = 0; c < numComp; c++) {
        const off = base + c * elemBytes;
        out[i * numComp + c] =
          ct === 5126 ? dv.getFloat32(off, true) :
          ct === 5125 ? dv.getUint32(off, true) : dv.getUint16(off, true);
      }
    }
    return out;
  }

  async function uploadTexLayer(device, texArray, layer, size, uri, fallbackRgba) {
    if (uri) {
      try {
        const resp = await fetch(BASE_URL + uri);
        if (resp.ok) {
          const blob = await resp.blob();
          const bmp = await createImageBitmap(blob, { resizeWidth: size, resizeHeight: size, resizeQuality: "medium" });
          device.queue.copyExternalImageToTexture(
            { source: bmp },
            { texture: texArray, origin: [0, 0, layer] },
            [size, size]
          );
          bmp.close();
          return true;
        }
      } catch (err) {
        console.warn("Texture fallback:", uri, err);
      }
    }
    const solid = new Uint8Array(size * size * 4);
    for (let i = 0; i < size * size * 4; i += 4) {
      solid[i] = fallbackRgba[0];
      solid[i + 1] = fallbackRgba[1];
      solid[i + 2] = fallbackRgba[2];
      solid[i + 3] = fallbackRgba[3];
    }
    device.queue.writeTexture(
      { texture: texArray, origin: [0, 0, layer] },
      solid,
      { bytesPerRow: size * 4, rowsPerImage: size },
      [size, size, 1]
    );
    return false;
  }

  async function loadPbrTextureArrays(device, gltf, onProgress) {
    const matCount = gltf.materials.length;
    const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT;

    const albedoArr = device.createTexture({ label: "sponzaAlbedoArr", size: [ALBEDO_SIZE, ALBEDO_SIZE, matCount], format: "rgba8unorm-srgb", usage });
    const normalArr = device.createTexture({ label: "sponzaNormalArr", size: [PBR_SIZE, PBR_SIZE, matCount], format: "rgba8unorm", usage });
    const mrArr     = device.createTexture({ label: "sponzaMrArr",     size: [PBR_SIZE, PBR_SIZE, matCount], format: "rgba8unorm", usage });

    // Pre-fill flat neutral defaults so rendering starts IMMEDIATELY while textures stream in background!
    const initMatData = new Float32Array(matCount * 8);
    for (let mi = 0; mi < matCount; mi++) {
      const mat = gltf.materials[mi];
      const pbr = mat.pbrMetallicRoughness || {};
      const bf = pbr.baseColorFactor || [1, 1, 1, 1];
      const alphaCutoff = mat.alphaMode === "MASK" ? (mat.alphaCutoff !== undefined ? mat.alphaCutoff : 0.5) : 0.0;
      const metalF = pbr.metallicFactor !== undefined ? pbr.metallicFactor : 0.0;
      const roughF = pbr.roughnessFactor !== undefined ? pbr.roughnessFactor : 0.85;
      initMatData[mi * 8 + 0] = bf[0];
      initMatData[mi * 8 + 1] = bf[1];
      initMatData[mi * 8 + 2] = bf[2];
      initMatData[mi * 8 + 3] = alphaCutoff;
      initMatData[mi * 8 + 4] = metalF;
      initMatData[mi * 8 + 5] = roughF;
      initMatData[mi * 8 + 6] = 0.0; // enabled as soon as normal map streams in
      initMatData[mi * 8 + 7] = 0.0;
    }
    const matBuf = device.createBuffer({
      size: initMatData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(matBuf, 0, initMatData);

    // Stream all 75 PBR textures asynchronously with concurrency limit (6 at a time) so browser never stalls
    let doneCount = 0;
    const streamOne = async (mi) => {
      const mat = gltf.materials[mi];
      const pbr = mat.pbrMetallicRoughness || {};
      const bf = pbr.baseColorFactor || [1, 1, 1, 1];
      const metalF = pbr.metallicFactor !== undefined ? pbr.metallicFactor : 0.0;
      const roughF = pbr.roughnessFactor !== undefined ? pbr.roughnessFactor : 0.85;

      const albedoUri = pbr.baseColorTexture !== undefined ? gltf.images[gltf.textures[pbr.baseColorTexture.index].source].uri : null;
      const normalUri = mat.normalTexture !== undefined ? gltf.images[gltf.textures[mat.normalTexture.index].source].uri : null;
      const mrUri     = pbr.metallicRoughnessTexture !== undefined ? gltf.images[gltf.textures[pbr.metallicRoughnessTexture.index].source].uri : null;

      const [, hasNorm, hasMr] = await Promise.all([
        uploadTexLayer(device, albedoArr, mi, ALBEDO_SIZE, albedoUri, [Math.round(bf[0]*255), Math.round(bf[1]*255), Math.round(bf[2]*255), 255]),
        uploadTexLayer(device, normalArr, mi, PBR_SIZE, normalUri, [128, 128, 255, 255]),
        uploadTexLayer(device, mrArr,     mi, PBR_SIZE, mrUri,     [255, Math.round(roughF*255), Math.round(metalF*255), 255]),
      ]);
      const patch = new Float32Array([hasMr ? 1.0 : metalF, hasMr ? 1.0 : roughF, hasNorm ? 1.0 : 0.0, 0.0]);
      device.queue.writeBuffer(matBuf, (mi * 8 + 4) * 4, patch);
      doneCount++;
      if (onProgress) onProgress(`Streaming PBR textures (${doneCount}/${matCount})…`, doneCount === matCount);
    };

    const queue = Array.from({ length: matCount }, (_, i) => i);
    const workers = Array.from({ length: 6 }, async () => {
      while (queue.length) await streamOne(queue.shift());
    });
    const streamDone = Promise.all(workers);
    return { albedoArr, normalArr, mrArr, matBuf, streamDone };
  }

  async function load(device, onProgress) {
    if (onProgress) onProgress("Fetching Khronos Crytek Sponza glTF…");
    const [gltfResp, binResp] = await Promise.all([
      fetch(BASE_URL + "Sponza.gltf"),
      fetch(BASE_URL + "Sponza.bin"),
    ]);
    if (!gltfResp.ok || !binResp.ok) {
      throw new Error(`Failed to fetch Sponza glTF (${gltfResp.status}/${binResp.status})`);
    }
    const [gltf, bin] = await Promise.all([gltfResp.json(), binResp.arrayBuffer()]);

    let totalVerts = 0;
    let totalIndices = 0;
    for (const mesh of gltf.meshes) {
      for (const prim of mesh.primitives) {
        totalVerts += gltf.accessors[prim.attributes.POSITION].count;
        totalIndices += gltf.accessors[prim.indices].count;
      }
    }
    const totalTris = totalIndices / 3;

    if (onProgress) onProgress(`Unpacking ${totalTris.toLocaleString()} triangles + tangents…`);
    const allPos = new Float32Array(totalVerts * 3);
    // 3 vec4s per vertex: [nx, ny, nz, u], [tx, ty, tz, tw], [v, 0, 0, 0]
    const allVAttr = new Float32Array(totalVerts * 12);
    const allIndices = new Uint32Array(totalIndices);
    const triMatIds = new Uint32Array(totalTris);

    let vOff = 0, iOff = 0, tOff = 0;
    for (const mesh of gltf.meshes) {
      for (const prim of mesh.primitives) {
        const mi = prim.material !== undefined ? prim.material : 0;
        const pos = readAccessor(gltf, bin, prim.attributes.POSITION);
        const nrm = prim.attributes.NORMAL !== undefined ? readAccessor(gltf, bin, prim.attributes.NORMAL) : null;
        const tan = prim.attributes.TANGENT !== undefined ? readAccessor(gltf, bin, prim.attributes.TANGENT) : null;
        const uv  = prim.attributes.TEXCOORD_0 !== undefined ? readAccessor(gltf, bin, prim.attributes.TEXCOORD_0) : null;
        const ind = readAccessor(gltf, bin, prim.indices);

        const vCount = pos.length / 3;
        for (let i = 0; i < vCount; i++) {
          const vp = (vOff + i) * 3;
          allPos[vp + 0] = pos[i * 3 + 0] * SCALE;
          allPos[vp + 1] = pos[i * 3 + 1] * SCALE;
          allPos[vp + 2] = pos[i * 3 + 2] * SCALE;

          const va = (vOff + i) * 12;
          allVAttr[va + 0] = nrm ? nrm[i * 3 + 0] : 0;
          allVAttr[va + 1] = nrm ? nrm[i * 3 + 1] : 1;
          allVAttr[va + 2] = nrm ? nrm[i * 3 + 2] : 0;
          allVAttr[va + 3] = uv  ? uv[i * 2 + 0] : 0;
          allVAttr[va + 4] = tan ? tan[i * 4 + 0] : 1;
          allVAttr[va + 5] = tan ? tan[i * 4 + 1] : 0;
          allVAttr[va + 6] = tan ? tan[i * 4 + 2] : 0;
          allVAttr[va + 7] = tan ? tan[i * 4 + 3] : 1;
          allVAttr[va + 8] = uv  ? uv[i * 2 + 1] : 0;
        }
        for (let i = 0; i < ind.length; i++) {
          allIndices[iOff++] = vOff + ind[i];
        }
        const pTris = ind.length / 3;
        triMatIds.fill(mi, tOff, tOff + pTris);
        tOff += pTris;
        vOff += vCount;
      }
    }

    const vAttrBuf = device.createBuffer({ size: allVAttr.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(vAttrBuf, 0, allVAttr);

    const idxAttrBuf = device.createBuffer({ size: allIndices.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(idxAttrBuf, 0, allIndices);

    const triMatBuf = device.createBuffer({ size: triMatIds.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(triMatBuf, 0, triMatIds);

    const texPromise = loadPbrTextureArrays(device, gltf, onProgress);

    if (onProgress) onProgress(`Building unified SAH BVH (${totalTris.toLocaleString()} tris)…`);
    const tBvh0 = performance.now();

    const vb = device.createBuffer({ size: allPos.byteLength, usage: GPUBufferUsage.ACCELERATION_STRUCTURE_INPUT | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(vb, 0, allPos);

    const ib = device.createBuffer({ size: allIndices.byteLength, usage: GPUBufferUsage.ACCELERATION_STRUCTURE_INPUT | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(ib, 0, allIndices);

    const blas = device.createBlas({
      label: "sponza_unified",
      geometries: [{
        vertexFormat: "float32x3",
        maxVertexCount: totalVerts,
        indexFormat: "uint32",
        maxPrimitiveCount: totalTris,
        flags: 1,
      }],
    });
    const tlas = device.createTlas({ label: "sponzaRealTlas", maxInstances: 1 });
    const enc = device.createCommandEncoder();
    enc.buildAccelerationStructures(
      [{
        blas,
        geometries: [{
          vertexBuffer: vb,
          vertexStride: 12,
          vertexCount: totalVerts,
          vertexFormat: "float32x3",
          indexBuffer: ib,
          indexFormat: "uint32",
          indexCount: totalIndices,
          flags: 1,
        }],
      }],
      [{
        tlas,
        instances: [{ blas, transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], customIndex: 0 }],
      }]
    );
    device.queue.submit([enc.finish()]);
    const bvhMs = Math.round(performance.now() - tBvh0);

    const { albedoArr, normalArr, mrArr, matBuf, streamDone } = await texPromise;
    return {
      tlas,
      vAttrBuf,
      idxAttrBuf,
      triMatBuf,
      albedoArr,
      normalArr,
      mrArr,
      matBuf,
      streamDone,
      instanceCount: 1,
      triCount: totalTris,
      bvhMs,
    };
  }

  return { load };
})();
