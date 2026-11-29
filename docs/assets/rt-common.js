// Shared geometry builders, orbit camera, WebGPU + magma-ray-query-shim init, and blit helper.
window.RTCommon = (function () {
  "use strict";

  function buildPlane(size, y = 0) {
    const s = size;
    return new Float32Array([
      -s, y, -s,   s, y, -s,   s, y,  s,
      -s, y, -s,   s, y,  s,  -s, y,  s,
    ]);
  }

  function buildQuad(a, b, c, d) {
    return [
      a[0], a[1], a[2],  b[0], b[1], b[2],  c[0], c[1], c[2],
      a[0], a[1], a[2],  c[0], c[1], c[2],  d[0], d[1], d[2],
    ];
  }

  function buildBox(sx, sy = sx, sz = sx) {
    const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
    const v = [
      [-hx, -hy, -hz], [ hx, -hy, -hz], [ hx,  hy, -hz], [-hx,  hy, -hz],
      [-hx, -hy,  hz], [ hx, -hy,  hz], [ hx,  hy,  hz], [-hx,  hy,  hz],
    ];
    const faces = [
      [0, 2, 1], [0, 3, 2], // -Z
      [4, 5, 6], [4, 6, 7], // +Z
      [0, 1, 5], [0, 5, 4], // -Y
      [2, 3, 7], [2, 7, 6], // +Y
      [0, 4, 7], [0, 7, 3], // -X
      [1, 2, 6], [1, 6, 5], // +X
    ];
    const out = [];
    for (const [a, b, c] of faces) out.push(...v[a], ...v[b], ...v[c]);
    return new Float32Array(out);
  }

  function buildOctahedron(r) {
    const p = [[0, r, 0], [0, -r, 0], [r, 0, 0], [-r, 0, 0], [0, 0, r], [0, 0, -r]];
    const tris = [
      [0, 4, 2], [0, 2, 5], [0, 5, 3], [0, 3, 4],
      [1, 2, 4], [1, 5, 2], [1, 3, 5], [1, 4, 3],
    ];
    const out = [];
    for (const [a, b, c] of tris) out.push(...p[a], ...p[b], ...p[c]);
    return new Float32Array(out);
  }

  function buildIcosphere(radius, subdiv = 2) {
    const t = (1 + Math.sqrt(5)) / 2;
    const verts = [
      [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
      [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
      [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ].map((p) => {
      const l = Math.hypot(...p);
      return [p[0] / l, p[1] / l, p[2] / l];
    });
    const tris = [
      [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
      [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
      [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
      [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    const mid = (a, b) => {
      const m = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5];
      const l = Math.hypot(...m);
      return [m[0] / l, m[1] / l, m[2] / l];
    };
    let list = tris.map(([a, b, c]) => [verts[a], verts[b], verts[c]]);
    for (let s = 0; s < subdiv; s++) {
      const next = [];
      for (const [a, b, c] of list) {
        const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
        next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
      }
      list = next;
    }
    const out = [];
    const smoothNormals = [];
    for (const [a, b, c] of list) {
      out.push(a[0] * radius, a[1] * radius, a[2] * radius);
      out.push(b[0] * radius, b[1] * radius, b[2] * radius);
      out.push(c[0] * radius, c[1] * radius, c[2] * radius);
      smoothNormals.push(a[0], a[1], a[2], 0, b[0], b[1], b[2], 0, c[0], c[1], c[2], 0);
    }
    return { verts: new Float32Array(out), smoothNormals: new Float32Array(smoothNormals) };
  }

  function buildTorus(majorR = 1.0, minorR = 0.34, segU = 24, segV = 14) {
    const out = [];
    const smoothNormals = [];
    const pt = (u, v) => {
      const cu = Math.cos(u), su = Math.sin(u);
      const cv = Math.cos(v), sv = Math.sin(v);
      const r = majorR + minorR * cv;
      return {
        p: [r * cu, minorR * sv, r * su],
        n: [cv * cu, sv, cv * su],
      };
    };
    for (let i = 0; i < segU; i++) {
      const u0 = (i / segU) * Math.PI * 2;
      const u1 = ((i + 1) / segU) * Math.PI * 2;
      for (let j = 0; j < segV; j++) {
        const v0 = (j / segV) * Math.PI * 2;
        const v1 = ((j + 1) / segV) * Math.PI * 2;
        const a = pt(u0, v0), b = pt(u1, v0), c = pt(u1, v1), d = pt(u0, v1);
        for (const q of [a, b, c, a, c, d]) {
          out.push(q.p[0], q.p[1], q.p[2]);
          smoothNormals.push(q.n[0], q.n[1], q.n[2], 0);
        }
      }
    }
    return { verts: new Float32Array(out), smoothNormals: new Float32Array(smoothNormals) };
  }

  function makeTransform(tx, ty, tz, rx = 0, ry = 0, rz = 0, sc = 1) {
    const cx = Math.cos(rx), sx = Math.sin(rx);
    const cy = Math.cos(ry), sy = Math.sin(ry);
    const cz = Math.cos(rz), sz = Math.sin(rz);
    const m00 = (cy * cz) * sc;
    const m01 = (cz * sx * sy - cx * sz) * sc;
    const m02 = (cx * cz * sy + sx * sz) * sc;
    const m10 = (cy * sz) * sc;
    const m11 = (cx * cz + sx * sy * sz) * sc;
    const m12 = (cx * sy * sz - cz * sx) * sc;
    const m20 = (-sy) * sc;
    const m21 = (cy * sx) * sc;
    const m22 = (cx * cy) * sc;
    return [m00, m01, m02, tx, m10, m11, m12, ty, m20, m21, m22, tz];
  }

  function computeFlatNormals(verts) {
    const triCount = verts.length / 9;
    const norms = new Float32Array(triCount * 4);
    for (let i = 0; i < triCount; i++) {
      const ax = verts[i * 9 + 0], ay = verts[i * 9 + 1], az = verts[i * 9 + 2];
      const bx = verts[i * 9 + 3], by = verts[i * 9 + 4], bz = verts[i * 9 + 5];
      const cx = verts[i * 9 + 6], cy = verts[i * 9 + 7], cz = verts[i * 9 + 8];
      const ux = bx - ax, uy = by - ay, uz = bz - az;
      const vx = cx - ax, vy = cy - ay, vz = cz - az;
      const nx = uy * vz - uz * vy;
      const ny = uz * vx - ux * vz;
      const nz = ux * vy - uy * vx;
      const len = Math.hypot(nx, ny, nz) || 1;
      norms[i * 4 + 0] = nx / len;
      norms[i * 4 + 1] = ny / len;
      norms[i * 4 + 2] = nz / len;
      norms[i * 4 + 3] = 0;
    }
    return norms;
  }

  function computeFlatVertexNormals(verts) {
    const triCount = verts.length / 9;
    const norms = new Float32Array(triCount * 12);
    for (let i = 0; i < triCount; i++) {
      const ax = verts[i * 9 + 0], ay = verts[i * 9 + 1], az = verts[i * 9 + 2];
      const bx = verts[i * 9 + 3], by = verts[i * 9 + 4], bz = verts[i * 9 + 5];
      const cx = verts[i * 9 + 6], cy = verts[i * 9 + 7], cz = verts[i * 9 + 8];
      const ux = bx - ax, uy = by - ay, uz = bz - az;
      const vx = cx - ax, vy = cy - ay, vz = cz - az;
      const nx = uy * vz - uz * vy;
      const ny = uz * vx - ux * vz;
      const nz = ux * vy - uy * vx;
      const len = Math.hypot(nx, ny, nz) || 1;
      for (let v = 0; v < 3; v++) {
        norms[i * 12 + v * 4 + 0] = nx / len;
        norms[i * 12 + v * 4 + 1] = ny / len;
        norms[i * 12 + v * 4 + 2] = nz / len;
        norms[i * 12 + v * 4 + 3] = 0;
      }
    }
    return norms;
  }

  async function initWebGPU(canvas, opts = {}) {
    const params = new URLSearchParams(location.search);
    const forceSoftware = opts.forceSoftware ?? (params.get("software") === "1");
    if (!navigator.gpu) throw new Error("WebGPU is not available in this browser.");
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error("No WebGPU adapter found.");
    const nativeCapable = adapter.features.has("ray-query");
    const useHardware = !forceSoftware && nativeCapable;
    const reqFeatures = [];
    if (useHardware) reqFeatures.push("ray-query");
    if (adapter.features.has("shader-f16")) reqFeatures.push("shader-f16");
    const reqLimits = {};
    if (adapter.limits && adapter.limits.maxStorageTexturesPerShaderStage >= 5) {
      reqLimits.maxStorageTexturesPerShaderStage = Math.min(8, adapter.limits.maxStorageTexturesPerShaderStage);
    }
    const devDesc = {};
    if (reqFeatures.length) devDesc.requiredFeatures = reqFeatures;
    if (Object.keys(reqLimits).length) devDesc.requiredLimits = reqLimits;
    const device = await adapter.requestDevice(devDesc);
    const { mode } = installMagmaRayQueryShim(device, {
      forceSoftware: !useHardware,
      tlasBufferBytes: opts.tlasBufferBytes || 6 * 1024 * 1024,
    });
    const ctx = canvas.getContext("webgpu");
    const format = navigator.gpu.getPreferredCanvasFormat();
    const W = opts.width || 960;
    const H = opts.height || 540;
    canvas.width = W;
    canvas.height = H;
    ctx.configure({ device, format, alphaMode: "opaque" });
    return { adapter, device, ctx, format, mode, nativeCapable, forceSoftware, W, H };
  }

  function createBlasForMesh(device, label, verts) {
    const vb = device.createBuffer({
      size: verts.byteLength,
      usage: GPUBufferUsage.ACCELERATION_STRUCTURE_INPUT | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(vb, 0, verts);
    const vCount = verts.length / 3;
    const blas = device.createBlas({
      label,
      geometries: [{
        vertexFormat: "float32x3",
        maxVertexCount: vCount,
        maxPrimitiveCount: vCount / 3,
        flags: 1,
      }],
    });
    const buildEntry = {
      blas,
      geometries: [{
        vertexBuffer: vb,
        vertexStride: 12,
        vertexCount: vCount,
        vertexFormat: "float32x3",
        flags: 1,
      }],
    };
    return { blas, buildEntry, triCount: vCount / 3 };
  }

  function createBlitPipeline(device, format, outTex) {
    const blitShader = device.createShaderModule({
      code: `
        @group(0) @binding(0) var samp: sampler;
        @group(0) @binding(1) var tex: texture_2d<f32>;
        struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
        @vertex fn vs(@builtin(vertex_index) vid: u32) -> VSOut {
          var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
          var o: VSOut;
          o.pos = vec4<f32>(p[vid], 0.0, 1.0);
          o.uv = vec2<f32>(p[vid].x * 0.5 + 0.5, 0.5 - p[vid].y * 0.5);
          return o;
        }
        @fragment fn fs(in: VSOut) -> @location(0) vec4<f32> {
          return textureSample(tex, samp, in.uv);
        }
      `,
    });
    const pipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: { module: blitShader, entryPoint: "vs" },
      fragment: { module: blitShader, entryPoint: "fs", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
    });
    const sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: sampler },
        { binding: 1, resource: outTex.createView() },
      ],
    });
    return {
      encode(enc, ctx) {
        const rpass = enc.beginRenderPass({
          colorAttachments: [{
            view: ctx.getCurrentTexture().createView(),
            loadOp: "clear",
            storeOp: "store",
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          }],
        });
        rpass.setPipeline(pipeline);
        rpass.setBindGroup(0, bindGroup);
        rpass.draw(3);
        rpass.end();
      },
    };
  }

  function createOrbitCamera(canvas, init = {}) {
    const cam = {
      yaw: init.yaw ?? 0.5,
      pitch: init.pitch ?? 0.3,
      dist: init.dist ?? 7.0,
      minDist: init.minDist ?? 2.2,
      maxDist: init.maxDist ?? 18.0,
      minPitch: init.minPitch ?? -0.2,
      maxPitch: init.maxPitch ?? 1.35,
      target: init.target ?? [0, 1.0, 0],
      autoOrbit: init.autoOrbit ?? 0.0025,
      dragging: false,
      dirty: true,
    };
    let lastX = 0, lastY = 0;
    canvas.addEventListener("pointerdown", (e) => {
      cam.dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
    });
    window.addEventListener("pointerup", () => { cam.dragging = false; });
    window.addEventListener("pointermove", (e) => {
      if (!cam.dragging) return;
      cam.yaw -= (e.clientX - lastX) * 0.006;
      cam.pitch = Math.max(cam.minPitch, Math.min(cam.maxPitch, cam.pitch + (e.clientY - lastY) * 0.006));
      lastX = e.clientX;
      lastY = e.clientY;
      cam.dirty = true;
    });
    canvas.addEventListener("wheel", (e) => {
      cam.dist = Math.max(cam.minDist, Math.min(cam.maxDist, cam.dist + e.deltaY * 0.005));
      cam.dirty = true;
    }, { passive: true });

    cam.getBasis = () => {
      const cx = cam.target[0] + Math.sin(cam.yaw) * Math.cos(cam.pitch) * cam.dist;
      const cy = cam.target[1] + Math.sin(cam.pitch) * cam.dist;
      const cz = cam.target[2] + Math.cos(cam.yaw) * Math.cos(cam.pitch) * cam.dist;
      let fx = cam.target[0] - cx, fy = cam.target[1] - cy, fz = cam.target[2] - cz;
      const fl = Math.hypot(fx, fy, fz) || 1;
      fx /= fl; fy /= fl; fz /= fl;
      let rx = -fz, ry = 0, rz = fx;
      const rl = Math.hypot(rx, ry, rz) || 1;
      rx /= rl; ry /= rl; rz /= rl;
      const ux = ry * fz - rz * fy;
      const uy = rz * fx - rx * fz;
      const uz = rx * fy - ry * fx;
      return { pos: [cx, cy, cz], fwd: [fx, fy, fz], right: [rx, ry, rz], up: [ux, uy, uz] };
    };
    return cam;
  }

  function wireSoftwareToggle(checkboxEl, mode, nativeCapable) {
    if (!checkboxEl) return;
    const params = new URLSearchParams(location.search);
    checkboxEl.checked = params.get("software") === "1" || !nativeCapable;
    if (!nativeCapable) checkboxEl.disabled = true;
    checkboxEl.addEventListener("change", () => {
      const url = new URL(location.href);
      if (checkboxEl.checked) url.searchParams.set("software", "1");
      else url.searchParams.delete("software");
      location.href = url.toString();
    });
  }

  return {
    buildPlane,
    buildQuad,
    buildBox,
    buildOctahedron,
    buildIcosphere,
    buildTorus,
    makeTransform,
    computeFlatNormals,
    computeFlatVertexNormals,
    initWebGPU,
    createBlasForMesh,
    createBlitPipeline,
    createOrbitCamera,
    wireSoftwareToggle,
  };
})();
