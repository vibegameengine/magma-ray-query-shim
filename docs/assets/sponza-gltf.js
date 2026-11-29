// Real Khronos Crytek Sponza glTF 2.0 loader for WebGPU Ray Query (`enable magma_ray_query;`).
// Loads authentic 262,267-triangle Sponza geometry, normals, UVs, and 25 PBR baseColor textures
// into per-material BLASes + a unified texture_2d_array<f32> for real-time path tracing.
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

    // Material metadata: vec4(baseR, baseG, baseB, roughness)
    const matParams = new Float32Array(matCount * 4);
    const canvas = document.createElement("canvas");
    canvas.width = TEX_SIZE;
    canvas.height = TEX_SIZE;
    const ctx2d = canvas.getContext("2d", { willReadFrequently: true });

    let loaded = 0;
    const tasks = gltf.materials.map(async (mat, mi) => {
      const pbr = mat.pbrMetallicRoughness || {};
      const bf = pbr.baseColorFactor || [1, 1, 1, 1];
      const rough = pbr.roughnessFactor !== undefined ? pbr.roughnessFactor : 0.78;
      matParams[mi * 4 + 0] = bf[0];
      matParams[mi * 4 + 1] = bf[1];
      matParams[mi * 4 + 2] = bf[2];
      matParams[mi * 4 + 3] = rough;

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
      // Solid fallback color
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

    // Group primitives by material (25 materials) so each material is a BLAS + TLAS instance!
    const matCount = gltf.materials.length;
    const buckets = Array.from({ length: matCount }, () => ({
      pos: [],
      nrmUv: [], // packed vec4(nx, ny, nz, u) + vec4(v, 0, 0, 0) -> actually 2 vec4s per vertex? Let's pack vec4(nx,ny,nz,u) and separate uvs? Even cleaner: 2 vec4s per vertex!
      idx: [],
      vertCount: 0,
    }));

    if (onProgress) onProgress("Unpacking 262,267 Sponza triangles…");
    for (const mesh of gltf.meshes) {
      for (const prim of mesh.primitives) {
        const mi = prim.material !== undefined ? prim.material : 0;
        const b = buckets[mi];
        const pos = readAccessor(gltf, bin, prim.attributes.POSITION);
        const nrm = prim.attributes.NORMAL !== undefined ? readAccessor(gltf, bin, prim.attributes.NORMAL) : null;
        const uv = prim.attributes.TEXCOORD_0 !== undefined ? readAccessor(gltf, bin, prim.attributes.TEXCOORD_0) : null;
        const ind = readAccessor(gltf, bin, prim.indices);

        const baseVert = b.vertCount;
        const vCount = pos.length / 3;
        for (let i = 0; i < vCount; i++) {
          b.pos.push(pos[i * 3] * SCALE, pos[i * 3 + 1] * SCALE, pos[i * 3 + 2] * SCALE);
          const nx = nrm ? nrm[i * 3] : 0;
          const ny = nrm ? nrm[i * 3 + 1] : 1;
          const nz = nrm ? nrm[i * 3 + 2] : 0;
          const u = uv ? uv[i * 2] : 0;
          const v = uv ? uv[i * 2 + 1] : 0;
          b.nrmUv.push(nx, ny, nz, u, v, 0, 0, 0);
        }
        for (let i = 0; i < ind.length; i++) {
          b.idx.push(baseVert + ind[i]);
        }
        b.vertCount += vCount;
      }
    }

    // Concatenate global indexed vertex attributes & global triangle indices across all material buckets
    let totalVerts = 0;
    let totalIndices = 0;
    const matTriOffsets = new Uint32Array(matCount);
    const activeMats = [];
    for (let mi = 0; mi < matCount; mi++) {
      const b = buckets[mi];
      if (b.idx.length === 0) continue;
      matTriOffsets[mi] = totalIndices / 3;
      activeMats.push({ mi, b, vertBase: totalVerts });
      totalVerts += b.vertCount;
      totalIndices += b.idx.length;
    }

    const globalVAttr = new Float32Array(totalVerts * 8); // 2 vec4s per vertex: [nx, ny, nz, u, v, 0, 0, 0]
    const globalIndices = new Uint32Array(totalIndices);
    let vCur = 0, iCur = 0;
    for (const { b, vertBase } of activeMats) {
      globalVAttr.set(b.nrmUv, vCur);
      vCur += b.nrmUv.length;
      for (let k = 0; k < b.idx.length; k++) {
        globalIndices[iCur++] = vertBase + b.idx[k];
      }
    }

    const vAttrBuf = device.createBuffer({
      size: globalVAttr.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(vAttrBuf, 0, globalVAttr);

    const idxAttrBuf = device.createBuffer({
      size: globalIndices.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(idxAttrBuf, 0, globalIndices);

    const triOffBuf = device.createBuffer({
      size: Math.max(16, matTriOffsets.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(triOffBuf, 0, matTriOffsets);

    // Load 25 real Sponza diffuse textures in parallel while building BLASes
    const texPromise = loadTextureArray(device, gltf, onProgress);

    if (onProgress) onProgress("Building 2-level SAH BVH (262k tris)…");
    const tBvh0 = performance.now();
    const blasBuilds = [];
    const instances = [];
    const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];

    for (const { mi, b } of activeMats) {
      const posF32 = new Float32Array(b.pos);
      const idxU32 = new Uint32Array(b.idx);
      const vb = device.createBuffer({
        size: posF32.byteLength,
        usage: GPUBufferUsage.ACCELERATION_STRUCTURE_INPUT | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(vb, 0, posF32);

      const ib = device.createBuffer({
        size: idxU32.byteLength,
        usage: GPUBufferUsage.ACCELERATION_STRUCTURE_INPUT | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(ib, 0, idxU32);

      const blas = device.createBlas({
        label: `sponza_mat_${mi}`,
        geometries: [{
          vertexFormat: "float32x3",
          maxVertexCount: b.vertCount,
          indexFormat: "uint32",
          maxPrimitiveCount: idxU32.length / 3,
          flags: 1,
        }],
      });
      blasBuilds.push({
        blas,
        geometries: [{
          vertexBuffer: vb,
          vertexStride: 12,
          vertexCount: b.vertCount,
          vertexFormat: "float32x3",
          indexBuffer: ib,
          indexFormat: "uint32",
          indexCount: idxU32.length,
          flags: 1,
        }],
      });
      instances.push({ blas, transform: identity, customIndex: mi });
    }

    const tlas = device.createTlas({ label: "sponzaRealTlas", maxInstances: instances.length });
    const enc = device.createCommandEncoder();
    enc.buildAccelerationStructures(blasBuilds, [{ tlas, instances }]);
    device.queue.submit([enc.finish()]);
    const bvhMs = Math.round(performance.now() - tBvh0);

    const { texArray, matBuf } = await texPromise;
    return {
      tlas,
      vAttrBuf,
      idxAttrBuf,
      triOffBuf,
      texArray,
      matBuf,
      instanceCount: instances.length,
      triCount: totalIndices / 3,
      bvhMs,
    };
  }

  return { load };
})();
