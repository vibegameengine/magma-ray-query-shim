const BINS = 8;

function boxArea(min, max) {
  const e0 = max[0] - min[0];
  const e1 = max[1] - min[1];
  const e2 = max[2] - min[2];
  return e0 * e1 + e1 * e2 + e2 * e0;
}

function computeBounds(tris, order, start, count) {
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
  return { bMin, bMax, cMin, cMax };
}

function evaluateSahAxis(state, axis) {
  const { tris, order, start, count, cMin, cMax } = state;
  const span = cMax[axis] - cMin[axis];
  if (span < 1e-6) return { cost: Infinity, split: 0 };

  const binCount = new Int32Array(BINS);
  const binMin = Array.from({ length: BINS }, () => [Infinity, Infinity, Infinity]);
  const binMax = Array.from({ length: BINS }, () => [-Infinity, -Infinity, -Infinity]);
  const scale = BINS / span;

  for (let i = start; i < start + count; i++) {
    const t = tris[order[i]];
    const b = Math.min(BINS - 1, Math.max(0, Math.floor((t.centroid[axis] - cMin[axis]) * scale)));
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
    leftArea[i] = sum > 0 ? boxArea(curMin, curMax) : 0;
  }

  curMin.fill(Infinity);
  curMax.fill(-Infinity);
  sum = 0;
  let bestCost = Infinity;
  let bestSplit = 0;
  for (let i = BINS - 1; i > 0; i--) {
    sum += binCount[i];
    for (let a = 0; a < 3; a++) {
      if (binMin[i][a] < curMin[a]) curMin[a] = binMin[i][a];
      if (binMax[i][a] > curMax[a]) curMax[a] = binMax[i][a];
    }
    const rArea = sum > 0 ? boxArea(curMin, curMax) : 0;
    const cost = leftCount[i - 1] * leftArea[i - 1] + sum * rArea;
    if (leftCount[i - 1] > 0 && sum > 0 && cost < bestCost) {
      bestCost = cost;
      bestSplit = cMin[axis] + (i * span) / BINS;
    }
  }
  return { cost: bestCost, split: bestSplit };
}

function findBestSahSplit(state, leafCost) {
  let bestAxis = -1;
  let bestSplit = 0;
  let bestCost = leafCost;
  for (let axis = 0; axis < 3; axis++) {
    const res = evaluateSahAxis(state, axis);
    if (res.cost < bestCost) {
      bestCost = res.cost;
      bestAxis = axis;
      bestSplit = res.split;
    }
  }
  return { bestAxis, bestSplit };
}

function partitionRange(state, axis, split) {
  const { tris, order, start, count } = state;
  let i = start;
  let j = start + count - 1;
  while (i <= j) {
    if (tris[order[i]].centroid[axis] < split) {
      i++;
    } else {
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
      j--;
    }
  }
  return i;
}

export function buildBlasBVH(tris) {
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

  function buildNode(start, count) {
    const nodeIdx = nodes.length;
    const { bMin, bMax, cMin, cMax } = computeBounds(tris, order, start, count);
    nodes.push({ min: bMin, max: bMax, leftOrFirst: start, count });
    if (count <= 2) return nodeIdx;

    const state = { tris, order, start, count, cMin, cMax };
    const { bestAxis, bestSplit } = findBestSahSplit(state, count * boxArea(bMin, bMax));
    if (bestAxis < 0) return nodeIdx;

    const mid = partitionRange(state, bestAxis, bestSplit);
    const leftN = mid - start;
    if (leftN === 0 || leftN === count) return nodeIdx;

    const leftIdx = buildNode(start, leftN);
    buildNode(mid, count - leftN);
    nodes[nodeIdx].leftOrFirst = leftIdx;
    nodes[nodeIdx].count = 0;
    return nodeIdx;
  }

  buildNode(0, n);
  const orderedTris = new Array(n);
  for (let i = 0; i < n; i++) orderedTris[i] = tris[order[i]];
  return { nodes, tris: orderedTris, rootMin: nodes[0].min, rootMax: nodes[0].max };
}

export function pushTri(tris, tri) {
  const { a, b, c, primIdx, geomIdx } = tri;
  tris.push({
    v0: a,
    e1: [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
    e2: [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
    primIdx,
    geomIdx,
    min: [Math.min(a[0], b[0], c[0]), Math.min(a[1], b[1], c[1]), Math.min(a[2], b[2], c[2])],
    max: [Math.max(a[0], b[0], c[0]), Math.max(a[1], b[1], c[1]), Math.max(a[2], b[2], c[2])],
    centroid: [(a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3, (a[2] + b[2] + c[2]) / 3],
  });
}
