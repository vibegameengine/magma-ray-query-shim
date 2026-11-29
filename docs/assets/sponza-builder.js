// Procedural Crytek Sponza Atrium geometry & instanced TLAS scene builder.
// Uses compact, reusable BLAS meshes + 50+ TLAS instances for instant BVH build
// and rich two-story Romanesque arcade architecture with banners, fountain, and braziers.
window.SponzaBuilder = (function () {
  "use strict";

  function pushQuad(v, n, a, b, c, d, nx, ny, nz) {
    v.push(
      a[0], a[1], a[2],  b[0], b[1], b[2],  c[0], c[1], c[2],
      a[0], a[1], a[2],  c[0], c[1], c[2],  d[0], d[1], d[2]
    );
    for (let i = 0; i < 6; i++) n.push(nx, ny, nz, 0);
  }

  function pushBox(v, n, cx, cy, cz, sx, sy, sz) {
    const x0 = cx - sx * 0.5, x1 = cx + sx * 0.5;
    const y0 = cy - sy * 0.5, y1 = cy + sy * 0.5;
    const z0 = cz - sz * 0.5, z1 = cz + sz * 0.5;
    pushQuad(v, n, [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],  0,  0,  1); // +Z
    pushQuad(v, n, [x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0],  0,  0, -1); // -Z
    pushQuad(v, n, [x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1],  1,  0,  0); // +X
    pushQuad(v, n, [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], -1,  0,  0); // -X
    pushQuad(v, n, [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0],  0,  1,  0); // +Y
    pushQuad(v, n, [x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1],  0, -1,  0); // -Y
  }

  function pushCylinder(v, n, cx, y0, y1, cz, rBot, rTop, segs = 12) {
    for (let i = 0; i < segs; i++) {
      const a0 = (i / segs) * Math.PI * 2;
      const a1 = ((i + 1) / segs) * Math.PI * 2;
      const c0 = Math.cos(a0), s0 = Math.sin(a0);
      const c1 = Math.cos(a1), s1 = Math.sin(a1);
      const p00 = [cx + c0 * rBot, y0, cz + s0 * rBot];
      const p10 = [cx + c1 * rBot, y0, cz + s1 * rBot];
      const p11 = [cx + c1 * rTop, y1, cz + s1 * rTop];
      const p01 = [cx + c0 * rTop, y1, cz + s0 * rTop];
      v.push(...p00, ...p10, ...p11, ...p00, ...p11, ...p01);
      n.push(c0, 0, s0, 0,  c1, 0, s1, 0,  c1, 0, s1, 0);
      n.push(c0, 0, s0, 0,  c1, 0, s1, 0,  c0, 0, s0, 0);
    }
  }

  // 1. Arcade Bay BLAS: width=2.8 along X, height=4.4 along Y, thickness=0.62 along Z
  // Contains left pier/column with base+capital, semicircular stone arch, and spandrel wall above.
  function buildArcadeBay() {
    const v = [], n = [];
    const W = 2.8, H = 4.4, T = 0.62;
    const halfW = W * 0.5, halfT = T * 0.5;
    const colY0 = 0.0, colY1 = 2.85;
    const archR = 1.08; // half-opening radius -> pier width = 2.8 - 2.16 = 0.64

    // Left column (centered at x = -halfW)
    pushBox(v, n, -halfW, 0.22, 0, 0.72, 0.44, 0.72);              // plinth base
    pushBox(v, n, -halfW, 0.49, 0, 0.60, 0.12, 0.60);              // torus molding
    pushCylinder(v, n, -halfW, 0.55, colY1 - 0.30, 0, 0.25, 0.22, 12); // shaft
    pushBox(v, n, -halfW, colY1 - 0.16, 0, 0.64, 0.26, 0.64);      // capital abacus
    pushBox(v, n, -halfW, colY1 - 0.01, 0, 0.74, 0.08, 0.74);      // impost block

    // Semicircular arch + spandrel wall from y = colY1 to y = H
    const segs = 12;
    const topY = H;
    for (let i = 0; i < segs; i++) {
      const a0 = Math.PI - (i / segs) * Math.PI;
      const a1 = Math.PI - ((i + 1) / segs) * Math.PI;
      const x0 = Math.cos(a0) * archR, y0 = colY1 + Math.sin(a0) * archR;
      const x1 = Math.cos(a1) * archR, y1 = colY1 + Math.sin(a1) * archR;
      // Front spandrel (+Z)
      pushQuad(v, n, [x0, y0, halfT], [x1, y1, halfT], [x1, topY, halfT], [x0, topY, halfT], 0, 0, 1);
      // Back spandrel (-Z)
      pushQuad(v, n, [x1, y1, -halfT], [x0, y0, -halfT], [x0, topY, -halfT], [x1, topY, -halfT], 0, 0, -1);
      // Arch soffit (underside curve)
      const mx = (Math.cos(a0) + Math.cos(a1)) * -0.5;
      const my = (Math.sin(a0) + Math.sin(a1)) * -0.5;
      const ml = Math.hypot(mx, my) || 1;
      pushQuad(v, n, [x0, y0, -halfT], [x1, y1, -halfT], [x1, y1, halfT], [x0, y0, halfT], mx / ml, my / ml, 0);
    }
    // Left & right spandrel strips above columns (from -halfW to -archR and +archR to +halfW)
    const stripW = halfW - archR;
    pushBox(v, n, -halfW + stripW * 0.5, (colY1 + topY) * 0.5, 0, stripW, topY - colY1, T);
    pushBox(v, n,  halfW - stripW * 0.5, (colY1 + topY) * 0.5, 0, stripW, topY - colY1, T);
    // Horizontal cornice ledge along top
    pushBox(v, n, 0, topY - 0.14, 0, W, 0.28, T + 0.24);

    return { verts: new Float32Array(v), vNormals: new Float32Array(n) };
  }

  // 2. Stone Balustrade BLAS for 2nd floor gallery (width=2.16 along X, height=0.95)
  function buildBalustrade() {
    const v = [], n = [];
    pushBox(v, n, 0, 0.10, 0, 2.24, 0.20, 0.34); // bottom rail
    pushBox(v, n, 0, 0.88, 0, 2.24, 0.14, 0.38); // top handrail
    for (let i = -2; i <= 2; i++) {
      pushBox(v, n, i * 0.42, 0.50, 0, 0.12, 0.64, 0.14);
    }
    return { verts: new Float32Array(v), vNormals: new Float32Array(n) };
  }

  // 3. Wavy Hanging Fabric Banner BLAS (width=1.15, height=3.8, gentle sinusoidal drape)
  function buildBanner() {
    const v = [], n = [];
    const segX = 6, segY = 10;
    const W = 1.15, H = 3.85;
    const pt = (ix, iy) => {
      const u = ix / segX; // 0..1
      const t = iy / segY; // 0=top..1=bottom
      const x = (u - 0.5) * W;
      const y = -t * H;
      const z = Math.sin(u * Math.PI * 3.0) * 0.065 * (0.3 + 0.7 * t) + Math.sin(t * Math.PI * 2.0) * 0.04;
      // Approximate normal
      const dzdx = Math.cos(u * Math.PI * 3.0) * (Math.PI * 3.0 / W) * 0.065 * (0.3 + 0.7 * t);
      const len = Math.hypot(-dzdx, 1);
      return { p: [x, y, z], n: [-dzdx / len, 0, 1 / len] };
    };
    for (let iy = 0; iy < segY; iy++) {
      for (let ix = 0; ix < segX; ix++) {
        const a = pt(ix, iy), b = pt(ix + 1, iy), c = pt(ix + 1, iy + 1), d = pt(ix, iy + 1);
        for (const q of [a, b, c, a, c, d]) {
          v.push(...q.p);
          n.push(...q.n, 0);
        }
      }
    }
    // Top wooden/bronze hanging rod
    pushBox(v, n, 0, 0.04, 0, W + 0.25, 0.08, 0.08);
    return { verts: new Float32Array(v), vNormals: new Float32Array(n) };
  }

  // 4. Central Courtyard Marble Floor + Gallery Floors + Outer Enclosure Walls + Upper Roof
  function buildShell() {
    const v = [], n = [];
    // Courtyard inner dimensions: X in [-9.8, 9.8] (7 bays * 2.8 = 19.6), Z in [-4.2, 4.2] (3 bays * 2.8 = 8.4)
    // Outer gallery walls: X in [-13.4, 13.4], Z in [-7.8, 7.8], Total height = 9.0
    const ix = 9.8, iz = 4.2;
    const ox = 13.4, oz = 7.8;
    const h1 = 4.4, h2 = 8.8;

    // Ground floor (full footprint)
    pushQuad(v, n, [-ox, 0, -oz], [ox, 0, -oz], [ox, 0, oz], [-ox, 0, oz], 0, 1, 0);

    // 2nd floor gallery walkways (4 strips around central open atrium)
    pushBox(v, n, 0, h1 - 0.14, -(iz + oz) * 0.5, ox * 2, 0.28, oz - iz); // North gallery floor
    pushBox(v, n, 0, h1 - 0.14,  (iz + oz) * 0.5, ox * 2, 0.28, oz - iz); // South gallery floor
    pushBox(v, n, -(ix + ox) * 0.5, h1 - 0.14, 0, ox - ix, 0.28, iz * 2); // West gallery floor
    pushBox(v, n,  (ix + ox) * 0.5, h1 - 0.14, 0, ox - ix, 0.28, iz * 2); // East gallery floor

    // Roof over galleries (leaving open sky rectangle [-ix, ix] x [-iz, iz]!)
    pushBox(v, n, 0, h2 + 0.18, -(iz + oz) * 0.5, ox * 2 + 0.4, 0.36, oz - iz + 0.2);
    pushBox(v, n, 0, h2 + 0.18,  (iz + oz) * 0.5, ox * 2 + 0.4, 0.36, oz - iz + 0.2);
    pushBox(v, n, -(ix + ox) * 0.5, h2 + 0.18, 0, ox - ix + 0.2, 0.36, iz * 2 + 0.2);
    pushBox(v, n,  (ix + ox) * 0.5, h2 + 0.18, 0, ox - ix + 0.2, 0.36, iz * 2 + 0.2);

    // Outer perimeter stone walls
    pushBox(v, n, 0, h2 * 0.5, -oz, ox * 2, h2, 0.4); // North outer wall
    pushBox(v, n, 0, h2 * 0.5,  oz, ox * 2, h2, 0.4); // South outer wall
    pushBox(v, n, -ox, h2 * 0.5, 0, 0.4, h2, oz * 2); // West outer wall
    pushBox(v, n,  ox, h2 * 0.5, 0, 0.4, h2, oz * 2); // East outer wall

    return { verts: new Float32Array(v), vNormals: new Float32Array(n) };
  }

  // 5. Central Fountain Basin (Stone rim + pedestal)
  function buildFountainStone() {
    const v = [], n = [];
    // Rim walls around 3.2 x 2.2 pool
    pushBox(v, n, 0, 0.28, -1.15, 3.4, 0.56, 0.28);
    pushBox(v, n, 0, 0.28,  1.15, 3.4, 0.56, 0.28);
    pushBox(v, n, -1.56, 0.28, 0, 0.28, 0.56, 2.02);
    pushBox(v, n,  1.56, 0.28, 0, 0.28, 0.56, 2.02);
    // Central pedestal
    pushBox(v, n, 0, 0.42, 0, 0.78, 0.84, 0.78);
    pushCylinder(v, n, 0, 0.84, 1.38, 0, 0.24, 0.18, 12);
    return { verts: new Float32Array(v), vNormals: new Float32Array(n) };
  }

  // 6. Reflective Water Plane inside fountain
  function buildWater() {
    const v = [], n = [];
    pushQuad(v, n, [-1.44, 0.44, -1.03], [1.44, 0.44, -1.03], [1.44, 0.44, 1.03], [-1.44, 0.44, 1.03], 0, 1, 0);
    return { verts: new Float32Array(v), vNormals: new Float32Array(n) };
  }

  // 7. Brazier Stand (Bronze/Stone tripod bowl) + Emissive Flame Core
  function buildBrazierStand() {
    const v = [], n = [];
    pushBox(v, n, 0, 0.35, 0, 0.62, 0.70, 0.62);
    pushCylinder(v, n, 0, 0.70, 1.12, 0, 0.18, 0.42, 10);
    pushBox(v, n, 0, 1.15, 0, 0.88, 0.10, 0.88);
    return { verts: new Float32Array(v), vNormals: new Float32Array(n) };
  }

  function buildScene(device) {
    const sphere = RTCommon.buildIcosphere(0.52, 2);
    const flameSphere = RTCommon.buildIcosphere(0.28, 1);

    const meshDefs = [
      { name: "shell",        ...buildShell() },
      { name: "arcadeBay",    ...buildArcadeBay() },
      { name: "balustrade",   ...buildBalustrade() },
      { name: "banner",       ...buildBanner() },
      { name: "fountain",     ...buildFountainStone() },
      { name: "water",        ...buildWater() },
      { name: "goldOrb",      verts: sphere.verts, vNormals: sphere.smoothNormals },
      { name: "brazierStand", ...buildBrazierStand() },
      { name: "brazierFlame", verts: flameSphere.verts, vNormals: flameSphere.smoothNormals },
    ];

    const meshOffsets = [];
    let totalUniqueTris = 0;
    for (const m of meshDefs) {
      meshOffsets.push(totalUniqueTris);
      totalUniqueTris += m.vNormals.length / 12;
    }
    const allVNorms = new Float32Array(totalUniqueTris * 12);
    let cursor = 0;
    for (const m of meshDefs) {
      allVNorms.set(m.vNormals, cursor);
      cursor += m.vNormals.length;
    }
    const vNormBuf = device.createBuffer({
      size: allVNorms.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(vNormBuf, 0, allVNorms);

    const blasList = [];
    const blasBuilds = [];
    const meshTriCounts = [];
    for (const m of meshDefs) {
      const b = RTCommon.createBlasForMesh(device, m.name, m.verts);
      blasList.push(b.blas);
      blasBuilds.push(b.buildEntry);
      meshTriCounts.push(b.triCount);
    }

    // Build static TLAS instances for Sponza Atrium
    // customIndex encoding: low 4 bits = meshId (0..8), high bits = materialId
    // Materials: 0=marbleFloor/shell, 1=travertineStone, 2=crimsonBanner, 3=royalBlueBanner,
    //            4=emeraldBanner, 5=goldBanner, 6=water, 7=polishedGold, 8=darkBronze, 9=emissiveFire
    const M = RTCommon.makeTransform;
    const instances = [];
    const addInst = (meshId, matId, transform) => {
      instances.push({ blas: blasList[meshId], transform, customIndex: (matId << 4) | meshId });
    };

    // Shell (floor, galleries, outer walls, roof)
    addInst(0, 0, M(0, 0, 0));

    // Two floors of arcade bays: 7 bays along North (-Z) and South (+Z), 3 bays along West (-X) and East (+X)
    const bayW = 2.8;
    const iz = 4.2, ix = 9.8;
    for (let floor = 0; floor < 2; floor++) {
      const y = floor * 4.4;
      // North & South rows (7 bays)
      for (let i = 0; i < 7; i++) {
        const x = (i - 3) * bayW;
        addInst(1, 1, M(x, y, -iz, 0, 0, 0, 1));
        addInst(1, 1, M(x, y,  iz, 0, Math.PI, 0, 1));
        if (floor === 1) {
          addInst(2, 1, M(x, y, -iz + 0.12, 0, 0, 0, 1));
          addInst(2, 1, M(x, y,  iz - 0.12, 0, Math.PI, 0, 1));
        }
      }
      // West & East rows (3 bays)
      for (let j = 0; j < 3; j++) {
        const z = (j - 1) * bayW;
        addInst(1, 1, M(-ix, y, z, 0, Math.PI * 0.5, 0, 1));
        addInst(1, 1, M( ix, y, z, 0, -Math.PI * 0.5, 0, 1));
        if (floor === 1) {
          addInst(2, 1, M(-ix + 0.12, y, z, 0, Math.PI * 0.5, 0, 1));
          addInst(2, 1, M( ix - 0.12, y, z, 0, -Math.PI * 0.5, 0, 1));
        }
      }
    }

    // 8 Iconic Hanging Fabric Banners on North & South colonnades (giving vivid GI color bleeding!)
    const bannerXs = [-5.6, -2.8, 2.8, 5.6];
    const northMats = [2, 3, 4, 2]; // crimson, blue, emerald, crimson
    const southMats = [5, 2, 3, 4]; // gold, crimson, blue, emerald
    for (let i = 0; i < bannerXs.length; i++) {
      addInst(3, northMats[i], M(bannerXs[i], 4.25, -iz + 0.48, 0, 0, 0, 1));
      addInst(3, southMats[i], M(bannerXs[i], 4.25,  iz - 0.48, 0, Math.PI, 0, 1));
    }

    // Central Fountain + Mirror Water + Golden Orb Finial
    addInst(4, 1, M(0, 0, 0));
    addInst(5, 6, M(0, 0, 0));
    addInst(6, 7, M(0, 1.88, 0));

    // 4 Corner Bronze Braziers with Warm Emissive Fire Cores
    const brazierCoords = [[-6.8, -2.6], [6.8, -2.6], [-6.8, 2.6], [6.8, 2.6]];
    for (const [bx, bz] of brazierCoords) {
      addInst(7, 8, M(bx, 0, bz));
      addInst(8, 9, M(bx, 1.34, bz));
    }

    let instTris = 0;
    for (const inst of instances) instTris += meshTriCounts[inst.customIndex & 15];

    const tlas = device.createTlas({ label: "sponzaTlas", maxInstances: instances.length + 4 });
    const enc = device.createCommandEncoder();
    enc.buildAccelerationStructures(blasBuilds, [{ tlas, instances }]);
    device.queue.submit([enc.finish()]);

    return { tlas, vNormBuf, meshOffsets, instanceCount: instances.length, instTris, totalUniqueTris };
  }

  return { buildScene };
})();
