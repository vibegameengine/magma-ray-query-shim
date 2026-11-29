// Real Khronos Crytek Sponza glTF 2.0 loader for WebGPU Ray Query (`enable magma_ray_query;`).
// Merges all 262,267 triangles into a single unified BLAS + per-triangle `triMatIds[]` buffer
// to eliminate overlapping AABB traversal overhead on both software-bvh and DXR 1.1.
window.SponzaGLTF = (function () {
  "use strict";

  const BASE_URL = "https://cdn.jsdelivr.net/gh/KhronosGroup/glTF-Sample-Assets@main/Models/Sponza/glTF/";
  const SCALE = 0.008; // Matches Sponza.gltf root node scale
  const TEX_SIZE = 512;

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

  async function loadTextureArray(device, gltf, onProgress) {
    const matCount = gltf.materials.length;
    const texArray = device.createTexture({
      label: "sponzaAlbedoArray",
      size: [TEX_SIZE, TEX_SIZE, matCount],
      format: "rgba8unorm-srgb",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });

    const matParams = new Float32Array(matCount * 4);
    const canvas = document.createElement("canvas");
    canvas.width = TEX_SIZE;
    canvas.height = TEX_SIZE;
    const ctx2d = canvas.getContext("2d", { willReadFrequently: true });

    let loaded = 0;
    const tasks = gltf.materials.map(async (mat, mi) => {
      const pbr = mat.pbrMetallicRoughness || {};
      const bf = pbr.baseColorFactor || [1, 1, 1, 1];
      const alphaCutoff = mat.alphaMode === "MASK" ? (mat.alphaCutoff !== undefined ? mat.alphaCutoff : 0.5) : 0.0;
      matParams[mi * 4 + 0] = bf[0];
      matParams[mi * 4 + 1] = bf[1];
      matParams[mi * 4 + 2] = bf[2];
      matParams[mi * 4 + 3] = alphaCutoff;

      const texRef = pbr.baseColorTexture;
      if (texRef !== undefined) {
        const imgIdx = gltf.textures[texRef.index].source;
        const uri = gltf.images[imgIdx].uri;
        try {
          const resp = await fetch(BASE_URL + uri);
          const blob = await resp.blob();
          const bmp = await createImageBitmap(blob, { resizeWidth: TEX_SIZE, resizeHeight: TEX_SIZE, resizeQuality: "medium" });
          device.queue.copyExternalImageToTexture(
            { source: bmp },
            { texture: texArray, origin: [0, 0, mi] },
            [TEX_SIZE, TEX_SIZE]
          );
          bmp.close();
          loaded++;
          if (onProgress) onProgress(`Loading Sponza textures (${loaded}/${matCount})…`);
          return;
        } catch (err) {
          console.warn("Texture fallback for mat", mi, uri, err);
        }
      }
      ctx2d.fillStyle = `rgb(${Math.round(bf[0] * 255)},${Math.round(bf[1] * 255)},${Math.round(bf[2] * 255)})`;
      ctx2d.fillRect(0, 0, TEX_SIZE, TEX_SIZE);
      device.queue.copyExternalImageToTexture(
        { source: canvas },
        { texture: texArray, origin: [0, 0, mi] },
        [TEX_SIZE, TEX_SIZE]
      );
      loaded++;
      if (onProgress) onProgress(`Loading Sponza textures (${loaded}/${matCount})…`);
    });

    await Promise.all(tasks);
    const matBuf = device.createBuffer({
      size: matParams.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(matBuf, 0, matParams);
    return { texArray, matBuf };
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

    // Pre-count total vertices and indices to allocate flat typed arrays directly
    let totalVerts = 0;
    let totalIndices = 0;
    for (const mesh of gltf.meshes) {
      for (const prim of mesh.primitives) {
        totalVerts += gltf.accessors[prim.attributes.POSITION].count;
        totalIndices += gltf.accessors[prim.indices].count;
      }
    }
    const totalTris = totalIndices / 3;

    if (onProgress) onProgress(`Unpacking ${totalTris.toLocaleString()} Sponza triangles…`);
    const allPos = new Float32Array(totalVerts * 3);
    const allVAttr = new Float32Array(totalVerts * 8); // 2 vec4s per vert: [nx, ny, nz, u, v, 0, 0, 0]
    const allIndices = new Uint32Array(totalIndices);
    const triMatIds = new Uint32Array(totalTris);

    let vOff = 0;
    let iOff = 0;
    let tOff = 0;
    for (const mesh of gltf.meshes) {
      for (const prim of mesh.primitives) {
        const mi = prim.material !== undefined ? prim.material : 0;
        const pos = readAccessor(gltf, bin, prim.attributes.POSITION);
        const nrm = prim.attributes.NORMAL !== undefined ? readAccessor(gltf, bin, prim.attributes.NORMAL) : null;
        const uv = prim.attributes.TEXCOORD_0 !== undefined ? readAccessor(gltf, bin, prim.attributes.TEXCOORD_0) : null;
        const ind = readAccessor(gltf, bin, prim.indices);

        const vCount = pos.length / 3;
        for (let i = 0; i < vCount; i++) {
          const vp = (vOff + i) * 3;
          allPos[vp + 0] = pos[i * 3 + 0] * SCALE;
          allPos[vp + 1] = pos[i * 3 + 1] * SCALE;
          allPos[vp + 2] = pos[i * 3 + 2] * SCALE;

          const va = (vOff + i) * 8;
          allVAttr[va + 0] = nrm ? nrm[i * 3 + 0] : 0;
          allVAttr[va + 1] = nrm ? nrm[i * 3 + 1] : 1;
          allVAttr[va + 2] = nrm ? nrm[i * 3 + 2] : 0;
          allVAttr[va + 3] = uv ? uv[i * 2 + 0] : 0;
          allVAttr[va + 4] = uv ? uv[i * 2 + 1] : 0;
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

    const vAttrBuf = device.createBuffer({
      size: allVAttr.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(vAttrBuf, 0, allVAttr);

    const idxAttrBuf = device.createBuffer({
      size: allIndices.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(idxAttrBuf, 0, allIndices);

    const triMatBuf = device.createBuffer({
      size: triMatIds.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(triMatBuf, 0, triMatIds);

    const texPromise = loadTextureArray(device, gltf, onProgress);

    if (onProgress) onProgress(`Building unified SAH BVH (${totalTris.toLocaleString()} tris)…`);
    const tBvh0 = performance.now();

    const vb = device.createBuffer({
      size: allPos.byteLength,
      usage: GPUBufferUsage.ACCELERATION_STRUCTURE_INPUT | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(vb, 0, allPos);

    const ib = device.createBuffer({
      size: allIndices.byteLength,
      usage: GPUBufferUsage.ACCELERATION_STRUCTURE_INPUT | GPUBufferUsage.COPY_DST,
    });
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

    const { texArray, matBuf } = await texPromise;
    return {
      tlas,
      vAttrBuf,
      idxAttrBuf,
      triMatBuf,
      texArray,
      matBuf,
      instanceCount: 1,
      triCount: totalTris,
      bvhMs,
    };
  }

  return { load };
})();
