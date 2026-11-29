import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const distDir = path.join(root, "dist");
const sourceModules = ["bvh.js", "tlas.js", "wgsl.js", "index.js"];

function stripModuleSyntax(code) {
  return code
    .replace(/^import\s+[\s\S]*?from\s+["'][^"']+["'];\s*$/gm, "")
    .replace(/^export\s+(const|function)\s+/gm, "$1 ")
    .replace(/^export\s+\{[\s\S]*?\};\s*$/gm, "")
    .replace(/^export\s+default\s+.*;\s*$/gm, "")
    .trim();
}

const coreBody = sourceModules
  .map((file) => stripModuleSyntax(fs.readFileSync(path.join(root, "src", file), "utf8")))
  .join("\n\n");

fs.mkdirSync(distDir, { recursive: true });

const esmSrc = `${coreBody}

export {
  RAY_QUERY_FEATURE_NAME,
  ACCELERATION_STRUCTURE_INPUT,
  installMagmaRayQueryShim,
  transpileWgsl,
};
export default installMagmaRayQueryShim;
`;
fs.writeFileSync(path.join(distDir, "index.mjs"), esmSrc, "utf8");

const cjsSrc = `"use strict";

${coreBody}

module.exports = {
  RAY_QUERY_FEATURE_NAME,
  ACCELERATION_STRUCTURE_INPUT,
  installMagmaRayQueryShim,
  transpileWgsl,
  default: installMagmaRayQueryShim,
};
`;
fs.writeFileSync(path.join(distDir, "index.cjs"), cjsSrc, "utf8");

const globalSrc = `(function (global) {
  "use strict";

${coreBody
  .split("\n")
  .map((line) => (line.length ? "  " + line : line))
  .join("\n")}

  global.installMagmaRayQueryShim = installMagmaRayQueryShim;
  global.MagmaRayQueryShim = {
    RAY_QUERY_FEATURE_NAME,
    ACCELERATION_STRUCTURE_INPUT,
    installMagmaRayQueryShim,
    transpileWgsl,
  };
})(typeof window !== "undefined" ? window : globalThis);
`;
fs.writeFileSync(path.join(distDir, "magma-rt-shim.global.js"), globalSrc, "utf8");

const docsVendorDir = path.join(root, "docs", "assets", "vendor");
fs.mkdirSync(docsVendorDir, { recursive: true });
fs.writeFileSync(path.join(docsVendorDir, "magma-rt-shim.global.js"), globalSrc, "utf8");

console.log("Built dist/index.mjs, dist/index.cjs, dist/magma-rt-shim.global.js, docs/assets/vendor/magma-rt-shim.global.js");
