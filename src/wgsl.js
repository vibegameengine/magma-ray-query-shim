function wgslHeaderStructs() {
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
}`;
}

function wgslLeafLoop(sceneVarName) {
  return `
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
          if (acceptFirst) { sp = 0; break; }
        }
      }
      if (acceptFirst && hitKind != 0u) { break; }`;
}

function wgslInteriorBranch(sceneVarName) {
  return `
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
          if (tL <= tR) {
            stack[sp] = rightChild; stackT[sp] = tR; sp += 1;
            stack[sp] = leftChild;  stackT[sp] = tL; sp += 1;
          } else {
            stack[sp] = leftChild;  stackT[sp] = tL; sp += 1;
            stack[sp] = rightChild; stackT[sp] = tR; sp += 1;
          }
        }
      } else if (hitL) {
        if (sp < 47) { stack[sp] = leftChild; stackT[sp] = tL; sp += 1; }
      } else if (hitR) {
        if (sp < 47) { stack[sp] = rightChild; stackT[sp] = tR; sp += 1; }
      }`;
}

function wgslCommitTail() {
  return `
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

function wgslProceedFn(sceneVarName) {
  return `
fn rayQueryProceed(rq: ptr<function, ray_query>) -> bool {
if ((*rq).done) { return false; }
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
  if (_magma_aabb_hit(minCustom.xyz, maxMask.xyz, wOrig, wInvDir, tmin, bestT) > bestT) { continue; }

  let w2o0 = ${sceneVarName}[ib + 3u];
  let w2o1 = ${sceneVarName}[ib + 4u];
  let w2o2 = ${sceneVarName}[ib + 5u];
  let lOrig = vec3<f32>(dot(w2o0.xyz, wOrig) + w2o0.w, dot(w2o1.xyz, wOrig) + w2o1.w, dot(w2o2.xyz, wOrig) + w2o2.w);
  let lDir = vec3<f32>(dot(w2o0.xyz, wDir), dot(w2o1.xyz, wDir), dot(w2o2.xyz, wDir));
  let lInvDir = 1.0 / select(lDir, vec3<f32>(1e-12), abs(lDir) < vec3<f32>(1e-12));

  let instMeta = ${sceneVarName}[ib + 8u];
  let bvhBase = bitcast<u32>(instMeta.x);
  let triBase = bitcast<u32>(instMeta.y);

  var stack: array<u32, 48>;
  var stackT: array<f32, 48>;
  var sp: i32 = 0;
  let rootB = nodesOffset + bvhBase * 2u;
  let rootT = _magma_aabb_hit(${sceneVarName}[rootB].xyz, ${sceneVarName}[rootB + 1u].xyz, lOrig, lInvDir, tmin, bestT);
  if (rootT <= bestT) { stack[0] = 0u; stackT[0] = rootT; sp = 1; }

  while (sp > 0) {
    sp -= 1;
    if (stackT[sp] > bestT) { continue; }
    let nIdx = stack[sp];
    let nb = nodesOffset + (bvhBase + nIdx) * 2u;
    let n0 = ${sceneVarName}[nb];
    let n1 = ${sceneVarName}[nb + 1u];
    let triCount = bitcast<u32>(n1.w);
    if (triCount > 0u) {${wgslLeafLoop(sceneVarName)}
    } else {${wgslInteriorBranch(sceneVarName)}
    }
  }
  if (acceptFirst && hitKind != 0u) { break; }
}${wgslCommitTail()}`;
}

export function buildWgslRuntime(sceneVarName) {
  return `${wgslHeaderStructs()}\n${wgslProceedFn(sceneVarName)}`;
}

export function transpileWgsl(code) {
  if (!/\benable\s+magma_ray_query\s*;/.test(code)) {
    return code;
  }
  let out = code.replace(/\benable\s+magma_ray_query\s*;/g, "");
  let sceneVar = "_magma_scene";
  out = out.replace(
    /(@group\([^)]+\)\s*@binding\([^)]+\)\s*)var\s+(\w+)\s*:\s*acceleration_structure\s*;/g,
    (_, attrs, name) => {
      sceneVar = name;
      return `${attrs}var<storage, read> ${name}: array<vec4<f32>>;`;
    }
  );
  const callRe = new RegExp(`rayQueryInitialize\\s*\\(([^,]+),\\s*${sceneVar}\\s*,`, "g");
  out = out.replace(callRe, "rayQueryInitialize($1, 0u,");
  return `${buildWgslRuntime(sceneVar)}\n${out}`;
}
