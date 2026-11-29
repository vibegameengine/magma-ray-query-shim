import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const srcPath = path.join(root, "src", "index.js");
const distDir = path.join(root, "dist");

fs.mkdirSync(distDir, { recursive: true });

const esmSrc = fs.readFileSync(srcPath, "utf8");

// 1. ESM bundle
fs.writeFileSync(path.join(distDir, "index.mjs"), esmSrc, "utf8");

// Strip ESM export keywords for CJS & IIFE targets
const coreBody = esmSrc
  .replace(/^export const /gm, "const ")
  .replace(/^export \{[\s\S]*?\};\s*$/gm, "")
  .replace(/^export default .*;\s*$/gm, "")
  .trimEnd();

// 2. CommonJS bundle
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

// 3. Browser global IIFE bundle (drop-in <script> tag)
const globalSrc = `(function (global) {
  "use strict";

${coreBody
  .split("\n")
  .map((l) => (l.length ? "  " + l : l))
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

// 4. Copy global browser bundle into docs/assets/ for self-contained GitHub Pages
const docsAssetsDir = path.join(root, "docs", "assets");
fs.mkdirSync(docsAssetsDir, { recursive: true });
fs.writeFileSync(path.join(docsAssetsDir, "magma-rt-shim.global.js"), globalSrc, "utf8");

console.log("Built dist/index.mjs, dist/index.cjs, dist/magma-rt-shim.global.js, docs/assets/magma-rt-shim.global.js");
