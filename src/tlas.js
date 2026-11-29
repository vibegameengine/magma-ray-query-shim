export function invert3x4(m) {
  const a00 = m[0], a01 = m[1], a02 = m[2], tx = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], ty = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], tz = m[11];

  const c00 = a11 * a22 - a12 * a21;
  const c01 = -(a10 * a22 - a12 * a20);
  const c02 = a10 * a21 - a11 * a20;
  const det = a00 * c00 + a01 * c01 + a02 * c02;
  const invDet = Math.abs(det) > 1e-12 ? 1.0 / det : 0.0;

  const r00 = c00 * invDet;
  const r01 = -(a01 * a22 - a02 * a21) * invDet;
  const r02 = (a01 * a12 - a02 * a11) * invDet;
  const r10 = c01 * invDet;
  const r11 = (a00 * a22 - a02 * a20) * invDet;
  const r12 = -(a00 * a12 - a02 * a10) * invDet;
  const r20 = c02 * invDet;
  const r21 = -(a00 * a21 - a01 * a20) * invDet;
  const r22 = (a00 * a11 - a01 * a10) * invDet;

  const itx = -(r00 * tx + r01 * ty + r02 * tz);
  const ity = -(r10 * tx + r11 * ty + r12 * tz);
  const itz = -(r20 * tx + r21 * ty + r22 * tz);
  return [r00, r01, r02, itx, r10, r11, r12, ity, r20, r21, r22, itz];
}

export function transformAABB(min, max, m) {
  const outMin = [Infinity, Infinity, Infinity];
  const outMax = [-Infinity, -Infinity, -Infinity];
  for (let ix = 0; ix < 2; ix++) {
    const x = ix ? max[0] : min[0];
    for (let iy = 0; iy < 2; iy++) {
      const y = iy ? max[1] : min[1];
      for (let iz = 0; iz < 2; iz++) {
        const z = iz ? max[2] : min[2];
        const wx = m[0] * x + m[1] * y + m[2] * z + m[3];
        const wy = m[4] * x + m[5] * y + m[6] * z + m[7];
        const wz = m[8] * x + m[9] * y + m[10] * z + m[11];
        if (wx < outMin[0]) outMin[0] = wx;
        if (wy < outMin[1]) outMin[1] = wy;
        if (wz < outMin[2]) outMin[2] = wz;
        if (wx > outMax[0]) outMax[0] = wx;
        if (wy > outMax[1]) outMax[1] = wy;
        if (wz > outMax[2]) outMax[2] = wz;
      }
    }
  }
  return { min: outMin, max: outMax };
}

const IDENTITY_3X4 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];

function computeRightChildren(nodes) {
  const rightOf = new Int32Array(nodes.length);
  function calcSubtree(idx) {
    if (nodes[idx].count > 0) return 1;
    const leftIdx = idx + 1;
    const leftSize = calcSubtree(leftIdx);
    const rightIdx = leftIdx + leftSize;
    rightOf[idx] = rightIdx;
    return 1 + leftSize + calcSubtree(rightIdx);
  }
  if (nodes.length > 0) calcSubtree(0);
  return rightOf;
}

function packInstance(views, layout, inst, index) {
  const { f32, u32 } = views;
  const { instOffset, blasMap, blasNodeOffsets, blasTriOffsets } = layout;
  const bIdx = blasMap.get(inst.blas);
  const bvh = inst.blas._bvh;
  const o2w = inst.transform && inst.transform.length === 12 ? inst.transform : IDENTITY_3X4;
  const w2o = invert3x4(o2w);
  const wBox = bvh ? transformAABB(bvh.rootMin, bvh.rootMax, o2w) : { min: [0, 0, 0], max: [0, 0, 0] };

  const base = (instOffset + index * 9) * 4;
  for (let k = 0; k < 12; k++) f32[base + k] = o2w[k];
  for (let k = 0; k < 12; k++) f32[base + 12 + k] = w2o[k];
  f32[base + 24] = wBox.min[0];
  f32[base + 25] = wBox.min[1];
  f32[base + 26] = wBox.min[2];
  u32[base + 27] = (inst.customIndex || 0) >>> 0;
  f32[base + 28] = wBox.max[0];
  f32[base + 29] = wBox.max[1];
  f32[base + 30] = wBox.max[2];
  u32[base + 31] = (inst.mask !== undefined ? inst.mask : 0xff) >>> 0;
  u32[base + 32] = blasNodeOffsets[bIdx] >>> 0;
  u32[base + 33] = blasTriOffsets[bIdx] >>> 0;
  u32[base + 34] = (inst.flags || 0) >>> 0;
  u32[base + 35] = 0;
}

function packBlasData(views, offsets, bvh) {
  const { f32, u32 } = views;
  const { nodesOffset, trisOffset, nOff, tOff } = offsets;
  const nodes = bvh.nodes;
  const rightOf = computeRightChildren(nodes);

  for (let ni = 0; ni < nodes.length; ni++) {
    const nd = nodes[ni];
    const base = (nodesOffset + (nOff + ni) * 2) * 4;
    f32[base + 0] = nd.min[0];
    f32[base + 1] = nd.min[1];
    f32[base + 2] = nd.min[2];
    u32[base + 3] = (nd.count > 0 ? nd.leftOrFirst : rightOf[ni]) >>> 0;
    f32[base + 4] = nd.max[0];
    f32[base + 5] = nd.max[1];
    f32[base + 6] = nd.max[2];
    u32[base + 7] = nd.count >>> 0;
  }

  const tris = bvh.tris;
  for (let ti = 0; ti < tris.length; ti++) {
    const tr = tris[ti];
    const base = (trisOffset + (tOff + ti) * 3) * 4;
    f32[base + 0] = tr.v0[0];
    f32[base + 1] = tr.v0[1];
    f32[base + 2] = tr.v0[2];
    u32[base + 3] = tr.primIdx >>> 0;
    f32[base + 4] = tr.e1[0];
    f32[base + 5] = tr.e1[1];
    f32[base + 6] = tr.e1[2];
    u32[base + 7] = tr.geomIdx >>> 0;
    f32[base + 8] = tr.e2[0];
    f32[base + 9] = tr.e2[1];
    f32[base + 10] = tr.e2[2];
    u32[base + 11] = 0;
  }
}

export function packTlasToBuffer(_tlas, instances) {
  const blasMap = new Map();
  const blasList = [];
  for (const inst of instances) {
    if (!blasMap.has(inst.blas)) {
      blasMap.set(inst.blas, blasList.length);
      blasList.push(inst.blas);
    }
  }

  let totalNodes = 0;
  let totalTris = 0;
  const blasNodeOffsets = [];
  const blasTriOffsets = [];
  for (const b of blasList) {
    blasNodeOffsets.push(totalNodes);
    blasTriOffsets.push(totalTris);
    totalNodes += b._bvh ? b._bvh.nodes.length : 1;
    totalTris += b._bvh ? b._bvh.tris.length : 0;
  }

  const instCount = instances.length;
  const instOffset = 1;
  const nodesOffset = instOffset + instCount * 9;
  const trisOffset = nodesOffset + totalNodes * 2;
  const ab = new ArrayBuffer(Math.max(4, trisOffset + totalTris * 3) * 16);
  const views = { f32: new Float32Array(ab), u32: new Uint32Array(ab) };

  views.u32[0] = instCount;
  views.u32[1] = instOffset;
  views.u32[2] = nodesOffset;
  views.u32[3] = trisOffset;

  const layout = { instOffset, blasMap, blasNodeOffsets, blasTriOffsets };
  for (let i = 0; i < instCount; i++) packInstance(views, layout, instances[i], i);

  for (let bi = 0; bi < blasList.length; bi++) {
    const bvh = blasList[bi]._bvh;
    if (!bvh) continue;
    packBlasData(views, { nodesOffset, trisOffset, nOff: blasNodeOffsets[bi], tOff: blasTriOffsets[bi] }, bvh);
  }
  return new Uint8Array(ab);
}
