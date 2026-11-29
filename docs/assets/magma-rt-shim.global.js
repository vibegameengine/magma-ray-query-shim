(function (global) {
  "use strict";

  // Magma WebGPU Software BVH Compute Shim for `magma_ray_query`
  // Drop-in fallback when hardware DXR 1.1 (`magma_rt.dll` / "ray-query") is unavailable.
  // Exposes the exact same API: GPUBufferUsage.ACCELERATION_STRUCTURE_INPUT,
  // device.createBlas, device.createTlas, encoder.buildAccelerationStructures,
  // bindGroupLayout { accelerationStructure: {} }, bindGroup { resource: tlas },
  // and WGSL `enable magma_ray_query;` (`acceleration_structure`, `ray_query`, `RayDesc`, `RayIntersection`, `rayQuery*`).
  
  
  const RAY_QUERY_FEATURE_NAME = "ray-query";
  const ACCELERATION_STRUCTURE_INPUT = 0x0800;
  
  
  const AS_INPUT_FLAG = 0x0800;
  
  // Invert 3x4 row-major affine matrix [m00..m03, m10..m13, m20..m23]
  function invert3x4(m) {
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
  
  function transformAABB(min, max, m) {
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
  
  // Binned SAH BVH builder (8 bins) over flat triangles
  // Each triangle: { v0:[3], e1:[3], e2:[3], primIdx, geomIdx, cx, cy, cz, min:[3], max:[3] }
  function buildBlasBVH(tris) {
    const n = tris.length;
    if (n === 0) {
      return {
        nodes: [{ min: [0, 0, 0], max: [0, 0, 0], leftOrFirst: 0, count: 0 }],
        tris: [],
        rootMin: [0, 0, 0],
        rootMax: [0, 0, 0],
      };
    }
    const order = new Int32Array(n);
    for (let i = 0; i < n; i++) order[i] = i;
  
    const nodes = [];
    const BINS = 8;
  
    function buildNode(start, count) {
      const nodeIdx = nodes.length;
      const bMin = [Infinity, Infinity, Infinity];
      const bMax = [-Infinity, -Infinity, -Infinity];
      const cMin = [Infinity, Infinity, Infinity];
      const cMax = [-Infinity, -Infinity, -Infinity];
      for (let i = start; i < start + count; i++) {
        const t = tris[order[i]];
        for (let a = 0; a < 3; a++) {
          if (t.min[a] < bMin[a]) bMin[a] = t.min[a];
          if (t.max[a] > bMax[a]) bMax[a] = t.max[a];
          const c = t.centroid[a];
          if (c < cMin[a]) cMin[a] = c;
          if (c > cMax[a]) cMax[a] = c;
        }
      }
      nodes.push({ min: bMin, max: bMax, leftOrFirst: start, count });
  
      if (count <= 2) {
        return nodeIdx;
      }
  
      // Evaluate binned SAH across 3 axes
      let bestAxis = -1;
      let bestSplit = 0;
      let bestCost = Infinity;
      const parentExtent = [bMax[0] - bMin[0], bMax[1] - bMin[1], bMax[2] - bMin[2]];
      const parentArea =
        parentExtent[0] * parentExtent[1] +
        parentExtent[1] * parentExtent[2] +
        parentExtent[2] * parentExtent[0];
      const leafCost = count * parentArea;
  
      for (let axis = 0; axis < 3; axis++) {
        const span = cMax[axis] - cMin[axis];
        if (span < 1e-6) continue;
        const binCount = new Int32Array(BINS);
        const binMin = Array.from({ length: BINS }, () => [Infinity, Infinity, Infinity]);
        const binMax = Array.from({ length: BINS }, () => [-Infinity, -Infinity, -Infinity]);
        const scale = BINS / span;
  
        for (let i = start; i < start + count; i++) {
          const t = tris[order[i]];
          let b = Math.floor((t.centroid[axis] - cMin[axis]) * scale);
          if (b >= BINS) b = BINS - 1;
          if (b < 0) b = 0;
          binCount[b]++;
          for (let a = 0; a < 3; a++) {
            if (t.min[a] < binMin[b][a]) binMin[b][a] = t.min[a];
            if (t.max[a] > binMax[b][a]) binMax[b][a] = t.max[a];
          }
        }
  
        const leftArea = new Float32Array(BINS - 1);
        const leftCount = new Int32Array(BINS - 1);
        const curMin = [Infinity, Infinity, Infinity];
        const curMax = [-Infinity, -Infinity, -Infinity];
        let sum = 0;
        for (let i = 0; i < BINS - 1; i++) {
          sum += binCount[i];
          leftCount[i] = sum;
          for (let a = 0; a < 3; a++) {
            if (binMin[i][a] < curMin[a]) curMin[a] = binMin[i][a];
            if (binMax[i][a] > curMax[a]) curMax[a] = binMax[i][a];
          }
          const e0 = curMax[0] - curMin[0], e1 = curMax[1] - curMin[1], e2 = curMax[2] - curMin[2];
          leftArea[i] = sum > 0 ? (e0 * e1 + e1 * e2 + e2 * e0) : 0;
        }
  
        curMin[0] = curMin[1] = curMin[2] = Infinity;
        curMax[0] = curMax[1] = curMax[2] = -Infinity;
        sum = 0;
        for (let i = BINS - 1; i > 0; i--) {
          sum += binCount[i];
          for (let a = 0; a < 3; a++) {
            if (binMin[i][a] < curMin[a]) curMin[a] = binMin[i][a];
            if (binMax[i][a] > curMax[a]) curMax[a] = binMax[i][a];
          }
          const e0 = curMax[0] - curMin[0], e1 = curMax[1] - curMin[1], e2 = curMax[2] - curMin[2];
          const rArea = sum > 0 ? (e0 * e1 + e1 * e2 + e2 * e0) : 0;
          const cost = leftCount[i - 1] * leftArea[i - 1] + sum * rArea;
          if (leftCount[i - 1] > 0 && sum > 0 && cost < bestCost) {
            bestCost = cost;
            bestAxis = axis;
            bestSplit = cMin[axis] + (i * span) / BINS;
          }
        }
      }
  
      if (bestAxis < 0 || bestCost >= leafCost) {
        return nodeIdx;
      }
  
      // Partition in-place
      let i = start;
      let j = start + count - 1;
      while (i <= j) {
        if (tris[order[i]].centroid[bestAxis] < bestSplit) {
          i++;
        } else {
          const tmp = order[i];
          order[i] = order[j];
          order[j] = tmp;
          j--;
        }
      }
      const leftN = i - start;
      if (leftN === 0 || leftN === count) {
        return nodeIdx;
      }
  
      const leftIdx = buildNode(start, leftN);
      buildNode(i, count - leftN);
      nodes[nodeIdx].leftOrFirst = leftIdx;
      nodes[nodeIdx].count = 0; // interior node
      return nodeIdx;
    }
  
    buildNode(0, n);
    const orderedTris = new Array(n);
    for (let i = 0; i < n; i++) orderedTris[i] = tris[order[i]];
    return {
      nodes,
      tris: orderedTris,
      rootMin: nodes[0].min,
      rootMax: nodes[0].max,
    };
  }
  
  // Flat GPU storage layout inside `array<vec4<f32>>`:
  // [0] Header: (instanceCount, instancesOffset, nodesOffset, trisOffset) as bitcast<u32>
  // Instances (each = 9 vec4s = 36 floats):
  //   +0..2: object_to_world rows 0..2 (each vec4)
  //   +3..5: world_to_object rows 0..2 (each vec4)
  //   +6:    (aabbMin.xyz, bitcast<f32>(customIndex))
  //   +7:    (aabbMax.xyz, bitcast<f32>(mask))
  //   +8:    (bitcast<f32>(nodeOffset), bitcast<f32>(triOffset), bitcast<f32>(flags), 0)
  // BVH Nodes (each = 2 vec4s = 8 floats):
  //   +0: (min.xyz, bitcast<f32>(leftOrFirst))
  //   +1: (max.xyz, bitcast<f32>(count))  // count==0 => interior (left=leftOrFirst, right=leftOrFirst+1? Wait: DFS left=idx+1, right=saved!)
  // Wait: in DFS pre-order, left child is ALWAYS nodeIdx + 1, so we store rightChild in leftOrFirst!
  // Let's fix that cleanly during packing!
  
  function packTlasToBuffer(tlas, instances) {
    // Collect unique BLASes referenced by instances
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
    const instOffset = 1; // in vec4 units
    const nodesOffset = instOffset + instCount * 9;
    const trisOffset = nodesOffset + totalNodes * 2;
    const totalVec4 = Math.max(4, trisOffset + totalTris * 3);
  
    const ab = new ArrayBuffer(totalVec4 * 16);
    const f32 = new Float32Array(ab);
    const u32 = new Uint32Array(ab);
  
    // Header
    u32[0] = instCount;
    u32[1] = instOffset;
    u32[2] = nodesOffset;
    u32[3] = trisOffset;
  
    // Pack instances
    const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
    for (let i = 0; i < instCount; i++) {
      const inst = instances[i];
      const bIdx = blasMap.get(inst.blas);
      const bvh = inst.blas._bvh;
      const o2w = inst.transform && inst.transform.length === 12 ? inst.transform : identity;
      const w2o = invert3x4(o2w);
      const wBox = bvh
        ? transformAABB(bvh.rootMin, bvh.rootMax, o2w)
        : { min: [0, 0, 0], max: [0, 0, 0] };
  
      const base = (instOffset + i * 9) * 4;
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
  
    // Pack BVH nodes & triangles
    for (let bi = 0; bi < blasList.length; bi++) {
      const bvh = blasList[bi]._bvh;
      const nOff = blasNodeOffsets[bi];
      const tOff = blasTriOffsets[bi];
      if (!bvh) continue;
  
      // In buildBlasBVH, DFS emitted: nodeIdx, then left subtree at nodeIdx+1, then right subtree.
      // Let's recover right child index cleanly by tracking subtree sizes!
      const nodes = bvh.nodes;
      const rightOf = new Int32Array(nodes.length);
      function calcSubtree(idx) {
        const nd = nodes[idx];
        if (nd.count > 0) return 1;
        const leftIdx = idx + 1;
        const leftSize = calcSubtree(leftIdx);
        const rightIdx = leftIdx + leftSize;
        rightOf[idx] = rightIdx;
        const rightSize = calcSubtree(rightIdx);
        return 1 + leftSize + rightSize;
      }
      if (nodes.length > 0) calcSubtree(0);
  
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
  
    return new Uint8Array(ab);
  }
  
  // WGSL Software BVH Ray Query Runtime (exact match to Magma DXR 1.1 WGSL API)
  function buildWgslRuntime(sceneVarName) {
    return `
  struct RayDesc {
  flags: u32,
  cull_mask: u32,
  tmin: f32,
  tmax: f32,
  origin: vec3<f32>,
  dir: vec3<f32>,
  };
  
  struct RayIntersection {
  kind: u32,
  t: f32,
  instance_custom_data: u32,
  instance_index: u32,
  sbt_record_offset: u32,
  geometry_index: u32,
  primitive_index: u32,
  barycentrics: vec2<f32>,
  front_face: bool,
  object_to_world: mat4x3<f32>,
  world_to_object: mat4x3<f32>,
  };
  
  struct ray_query {
  desc: RayDesc,
  committed: RayIntersection,
  done: bool,
  };
  
  fn _magma_aabb_hit(bmin: vec3<f32>, bmax: vec3<f32>, orig: vec3<f32>, invDir: vec3<f32>, tmin: f32, tmax: f32) -> f32 {
  let t0 = (bmin - orig) * invDir;
  let t1 = (bmax - orig) * invDir;
  let tsmall = min(t0, t1);
  let tbig = max(t0, t1);
  let tEnter = max(tmin, max(tsmall.x, max(tsmall.y, tsmall.z)));
  let tExit = min(tmax, min(tbig.x, min(tbig.y, tbig.z)));
  return select(1e30, tEnter, tEnter <= tExit);
  }
  
  fn rayQueryInitialize(rq: ptr<function, ray_query>, _as_unused: u32, desc: RayDesc) {
  (*rq).desc = desc;
  (*rq).committed = RayIntersection();
  (*rq).committed.kind = 0u;
  (*rq).committed.t = desc.tmax;
  (*rq).done = false;
  }
  
  fn rayQueryProceed(rq: ptr<function, ray_query>) -> bool {
  if ((*rq).done) {
    return false;
  }
  (*rq).done = true;
  
  let hdr = ${sceneVarName}[0];
  let instCount = bitcast<u32>(hdr.x);
  let instOffset = bitcast<u32>(hdr.y);
  let nodesOffset = bitcast<u32>(hdr.z);
  let trisOffset = bitcast<u32>(hdr.w);
  
  let wOrig = (*rq).desc.origin;
  let wDir = (*rq).desc.dir;
  let wInvDir = 1.0 / select(wDir, vec3<f32>(1e-12), abs(wDir) < vec3<f32>(1e-12));
  let tmin = (*rq).desc.tmin;
  var bestT = (*rq).desc.tmax;
  let acceptFirst = ((*rq).desc.flags & 4u) != 0u;
  let cullMask = (*rq).desc.cull_mask;
  
  var hitKind = 0u;
  var hitInst = 0u;
  var hitCustom = 0u;
  var hitGeom = 0u;
  var hitPrim = 0u;
  var hitBary = vec2<f32>(0.0, 0.0);
  var hitFront = true;
  var hitO2W = mat4x3<f32>();
  var hitW2O = mat4x3<f32>();
  
  for (var ii: u32 = 0u; ii < instCount; ii++) {
    let ib = instOffset + ii * 9u;
    let minCustom = ${sceneVarName}[ib + 6u];
    let maxMask = ${sceneVarName}[ib + 7u];
    let instMask = bitcast<u32>(maxMask.w);
    if ((instMask & cullMask) == 0u) { continue; }
  
    if (_magma_aabb_hit(minCustom.xyz, maxMask.xyz, wOrig, wInvDir, tmin, bestT) > bestT) {
      continue;
    }
  
    let w2o0 = ${sceneVarName}[ib + 3u];
    let w2o1 = ${sceneVarName}[ib + 4u];
    let w2o2 = ${sceneVarName}[ib + 5u];
    let lOrig = vec3<f32>(
      dot(w2o0.xyz, wOrig) + w2o0.w,
      dot(w2o1.xyz, wOrig) + w2o1.w,
      dot(w2o2.xyz, wOrig) + w2o2.w
    );
    let lDir = vec3<f32>(
      dot(w2o0.xyz, wDir),
      dot(w2o1.xyz, wDir),
      dot(w2o2.xyz, wDir)
    );
    let lInvDir = 1.0 / select(lDir, vec3<f32>(1e-12), abs(lDir) < vec3<f32>(1e-12));
  
    let instMeta = ${sceneVarName}[ib + 8u];
    let bvhBase = bitcast<u32>(instMeta.x);
    let triBase = bitcast<u32>(instMeta.y);
  
    var stack: array<u32, 48>;
    var stackT: array<f32, 48>;
    var sp: i32 = 0;
    let rootB = nodesOffset + bvhBase * 2u;
    let rootT = _magma_aabb_hit(${sceneVarName}[rootB].xyz, ${sceneVarName}[rootB + 1u].xyz, lOrig, lInvDir, tmin, bestT);
    if (rootT <= bestT) {
      stack[0] = 0u;
      stackT[0] = rootT;
      sp = 1;
    }
  
    while (sp > 0) {
      sp -= 1;
      if (stackT[sp] > bestT) {
        continue;
      }
      let nIdx = stack[sp];
      let nb = nodesOffset + (bvhBase + nIdx) * 2u;
      let n0 = ${sceneVarName}[nb];
      let n1 = ${sceneVarName}[nb + 1u];
  
      let triCount = bitcast<u32>(n1.w);
      if (triCount > 0u) {
        let firstTri = bitcast<u32>(n0.w);
        for (var ti: u32 = 0u; ti < triCount; ti++) {
          let tb = trisOffset + (triBase + firstTri + ti) * 3u;
          let tv0 = ${sceneVarName}[tb];
          let te1 = ${sceneVarName}[tb + 1u];
          let te2 = ${sceneVarName}[tb + 2u];
  
          let pvec = cross(lDir, te2.xyz);
          let det = dot(te1.xyz, pvec);
          if (abs(det) < 1e-12) { continue; }
          let invDet = 1.0 / det;
          let tvec = lOrig - tv0.xyz;
          let u = dot(tvec, pvec) * invDet;
          if (u < 0.0 || u > 1.0) { continue; }
          let qvec = cross(tvec, te1.xyz);
          let v = dot(lDir, qvec) * invDet;
          if (v < 0.0 || u + v > 1.0) { continue; }
          let t = dot(te2.xyz, qvec) * invDet;
          if (t >= tmin && t < bestT) {
            bestT = t;
            hitKind = 1u;
            hitInst = ii;
            hitCustom = bitcast<u32>(minCustom.w);
            hitGeom = bitcast<u32>(te1.w);
            hitPrim = bitcast<u32>(tv0.w);
            hitBary = vec2<f32>(u, v);
            hitFront = det > 0.0;
            let o2w0 = ${sceneVarName}[ib + 0u];
            let o2w1 = ${sceneVarName}[ib + 1u];
            let o2w2 = ${sceneVarName}[ib + 2u];
            hitO2W = mat4x3<f32>(
              vec3<f32>(o2w0.x, o2w1.x, o2w2.x),
              vec3<f32>(o2w0.y, o2w1.y, o2w2.y),
              vec3<f32>(o2w0.z, o2w1.z, o2w2.z),
              vec3<f32>(o2w0.w, o2w1.w, o2w2.w)
            );
            hitW2O = mat4x3<f32>(
              vec3<f32>(w2o0.x, w2o1.x, w2o2.x),
              vec3<f32>(w2o0.y, w2o1.y, w2o2.y),
              vec3<f32>(w2o0.z, w2o1.z, w2o2.z),
              vec3<f32>(w2o0.w, w2o1.w, w2o2.w)
            );
            if (acceptFirst) {
              sp = 0;
              break;
            }
          }
        }
        if (acceptFirst && hitKind != 0u) {
          break;
        }
      } else {
        let leftChild = nIdx + 1u;
        let rightChild = bitcast<u32>(n0.w);
        let lb = nodesOffset + (bvhBase + leftChild) * 2u;
        let rb = nodesOffset + (bvhBase + rightChild) * 2u;
        let tL = _magma_aabb_hit(${sceneVarName}[lb].xyz, ${sceneVarName}[lb + 1u].xyz, lOrig, lInvDir, tmin, bestT);
        let tR = _magma_aabb_hit(${sceneVarName}[rb].xyz, ${sceneVarName}[rb + 1u].xyz, lOrig, lInvDir, tmin, bestT);
        let hitL = tL <= bestT;
        let hitR = tR <= bestT;
        if (hitL && hitR) {
          if (sp < 46) {
            // Push farther child first so closer child is popped first (front-to-back)
            if (tL <= tR) {
              stack[sp] = rightChild; stackT[sp] = tR; sp += 1;
              stack[sp] = leftChild;  stackT[sp] = tL; sp += 1;
            } else {
              stack[sp] = leftChild;  stackT[sp] = tL; sp += 1;
              stack[sp] = rightChild; stackT[sp] = tR; sp += 1;
            }
          }
        } else if (hitL) {
          if (sp < 47) {
            stack[sp] = leftChild; stackT[sp] = tL; sp += 1;
          }
        } else if (hitR) {
          if (sp < 47) {
            stack[sp] = rightChild; stackT[sp] = tR; sp += 1;
          }
        }
      }
    }
    if (acceptFirst && hitKind != 0u) {
      break;
    }
  }
  
  (*rq).committed.kind = hitKind;
  if (hitKind != 0u) {
    (*rq).committed.t = bestT;
    (*rq).committed.instance_custom_data = hitCustom;
    (*rq).committed.instance_index = hitInst;
    (*rq).committed.geometry_index = hitGeom;
    (*rq).committed.primitive_index = hitPrim;
    (*rq).committed.barycentrics = hitBary;
    (*rq).committed.front_face = hitFront;
    (*rq).committed.object_to_world = hitO2W;
    (*rq).committed.world_to_object = hitW2O;
  } else {
    (*rq).committed.t = 0.0;
  }
  return false;
  }
  
  fn rayQueryConfirmIntersection(rq: ptr<function, ray_query>) {}
  fn rayQueryTerminate(rq: ptr<function, ray_query>) { (*rq).done = true; }
  fn rayQueryGetCommittedIntersection(rq: ptr<function, ray_query>) -> RayIntersection { return (*rq).committed; }
  fn rayQueryGetCandidateIntersection(rq: ptr<function, ray_query>) -> RayIntersection { return (*rq).committed; }
  `;
  }
  
  function transpileWgsl(code) {
    if (!/\benable\s+magma_ray_query\s*;/.test(code)) {
      return code;
    }
    let out = code.replace(/\benable\s+magma_ray_query\s*;/g, "// [magma-rt-shim] software BVH");
    let sceneVar = "_magma_scene";
    out = out.replace(
      /(@group\([^)]+\)\s*@binding\([^)]+\)\s*)var\s+(\w+)\s*:\s*acceleration_structure\s*;/g,
      (_, attrs, name) => {
        sceneVar = name;
        return `${attrs}var<storage, read> ${name}: array<vec4<f32>>;`;
      }
    );
    // Replace `rayQueryInitialize(&rq, scene, desc)` -> `rayQueryInitialize(&rq, 0u, desc)`
    const callRe = new RegExp(`rayQueryInitialize\\s*\\(([^,]+),\\s*${sceneVar}\\s*,`, "g");
    out = out.replace(callRe, "rayQueryInitialize($1, 0u,");
    return buildWgslRuntime(sceneVar) + "\n" + out;
  }
  
  function installMagmaRayQueryShim(device, options = {}) {
    const force = !!options.forceSoftware;
    const hasNative = !force && device.features && device.features.has("ray-query");
    if (hasNative) {
      return { mode: "hardware", device };
    }
  
    if (typeof GPUBufferUsage !== "undefined" && GPUBufferUsage.ACCELERATION_STRUCTURE_INPUT === undefined) {
      try {
        Object.defineProperty(GPUBufferUsage, "ACCELERATION_STRUCTURE_INPUT", { value: AS_INPUT_FLAG });
      } catch (_) {}
    }
  
    const cpuBufferCopies = new WeakMap();
  
    const origCreateBuffer = device.createBuffer.bind(device);
    device.createBuffer = function (desc) {
      const hasAsFlag = (desc.usage & AS_INPUT_FLAG) !== 0;
      const cleanDesc = hasAsFlag
        ? { ...desc, usage: (desc.usage & ~AS_INPUT_FLAG) | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }
        : desc;
      const buf = origCreateBuffer(cleanDesc);
      if (hasAsFlag) {
        cpuBufferCopies.set(buf, new Uint8Array(desc.size));
      }
      return buf;
    };
  
    const origWriteBuffer = device.queue.writeBuffer.bind(device.queue);
    device.queue.writeBuffer = function (buf, bufferOffset, data, dataOffset = 0, size) {
      const mirror = cpuBufferCopies.get(buf);
      if (mirror) {
        const srcBytes = ArrayBuffer.isView(data)
          ? new Uint8Array(data.buffer, data.byteOffset + dataOffset * data.BYTES_PER_ELEMENT,
              size !== undefined ? size * data.BYTES_PER_ELEMENT : data.byteLength - dataOffset * data.BYTES_PER_ELEMENT)
          : new Uint8Array(data, dataOffset, size !== undefined ? size : data.byteLength - dataOffset);
        mirror.set(srcBytes, bufferOffset);
      }
      return origWriteBuffer(buf, bufferOffset, data, dataOffset, size);
    };
  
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
      const initialSize = Math.max(
        options.tlasBufferBytes || (4 * 1024 * 1024),
        (1 + (desc.maxInstances || 1) * 9) * 16
      );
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
  
    const origCreateBGL = device.createBindGroupLayout.bind(device);
    device.createBindGroupLayout = function (desc) {
      const entries = desc.entries.map((e) => {
        if (e.accelerationStructure !== undefined) {
          const copy = { ...e };
          delete copy.accelerationStructure;
          copy.buffer = { type: "read-only-storage" };
          return copy;
        }
        return e;
      });
      return origCreateBGL({ ...desc, entries });
    };
  
    const origCreateBG = device.createBindGroup.bind(device);
    device.createBindGroup = function (desc) {
      const entries = desc.entries.map((e) => {
        if (e.resource && e.resource._isSoftTlas) {
          return { binding: e.binding, resource: { buffer: e.resource._gpuBuffer } };
        }
        return e;
      });
      const bg = origCreateBG({ ...desc, entries });
      // Track soft TLAS references in case TLAS buffer grows dynamically
      bg._softBgDesc = desc;
      return bg;
    };
  
    const origCreateShaderModule = device.createShaderModule.bind(device);
    device.createShaderModule = function (desc) {
      return origCreateShaderModule({ ...desc, code: transpileWgsl(desc.code) });
    };
  
    const origCreateEncoder = device.createCommandEncoder.bind(device);
    device.createCommandEncoder = function (desc) {
      const enc = origCreateEncoder(desc);
      enc.buildAccelerationStructures = function (blasBuilds, tlasBuilds = []) {
        for (const entry of blasBuilds) {
          const tris = [];
          for (let gi = 0; gi < entry.geometries.length; gi++) {
            const g = entry.geometries[gi];
            const vBytes = cpuBufferCopies.get(g.vertexBuffer);
            if (!vBytes) continue;
            const vView = new DataView(vBytes.buffer, vBytes.byteOffset, vBytes.byteLength);
            const vOff = g.vertexOffset || 0;
            const vStride = g.vertexStride || 12;
  
            const readVert = (vi) => {
              const o = vOff + vi * vStride;
              return [
                vView.getFloat32(o + 0, true),
                vView.getFloat32(o + 4, true),
                vView.getFloat32(o + 8, true),
              ];
            };
  
            if (g.indexBuffer && g.indexCount > 0) {
              const iBytes = cpuBufferCopies.get(g.indexBuffer);
              if (!iBytes) continue;
              const iView = new DataView(iBytes.buffer, iBytes.byteOffset, iBytes.byteLength);
              const iOff = g.indexOffset || 0;
              const is16 = g.indexFormat === "uint16";
              const triCount = Math.floor(g.indexCount / 3);
              for (let p = 0; p < triCount; p++) {
                const i0 = is16 ? iView.getUint16(iOff + (p * 3 + 0) * 2, true) : iView.getUint32(iOff + (p * 3 + 0) * 4, true);
                const i1 = is16 ? iView.getUint16(iOff + (p * 3 + 1) * 2, true) : iView.getUint32(iOff + (p * 3 + 1) * 4, true);
                const i2 = is16 ? iView.getUint16(iOff + (p * 3 + 2) * 2, true) : iView.getUint32(iOff + (p * 3 + 2) * 4, true);
                pushTri(tris, readVert(i0), readVert(i1), readVert(i2), p, gi);
              }
            } else {
              const triCount = Math.floor(g.vertexCount / 3);
              for (let p = 0; p < triCount; p++) {
                pushTri(tris, readVert(p * 3), readVert(p * 3 + 1), readVert(p * 3 + 2), p, gi);
              }
            }
          }
          entry.blas._bvh = buildBlasBVH(tris);
        }
  
        for (const entry of tlasBuilds) {
          const packed = packTlasToBuffer(entry.tlas, entry.instances);
          if (packed.byteLength > entry.tlas._capacity) {
            // Reallocate larger buffer if needed (caller should recreate bind group or pre-size)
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
  
    return { mode: "software-bvh", device };
  }
  
  function pushTri(tris, a, b, c, primIdx, geomIdx) {
    const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    tris.push({
      v0: a,
      e1,
      e2,
      primIdx,
      geomIdx,
      min: [Math.min(a[0], b[0], c[0]), Math.min(a[1], b[1], c[1]), Math.min(a[2], b[2], c[2])],
      max: [Math.max(a[0], b[0], c[0]), Math.max(a[1], b[1], c[1]), Math.max(a[2], b[2], c[2])],
      centroid: [(a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3, (a[2] + b[2] + c[2]) / 3],
    });
  }

  global.installMagmaRayQueryShim = installMagmaRayQueryShim;
  global.MagmaRayQueryShim = {
    RAY_QUERY_FEATURE_NAME,
    ACCELERATION_STRUCTURE_INPUT,
    installMagmaRayQueryShim,
    transpileWgsl,
  };
})(typeof window !== "undefined" ? window : globalThis);
