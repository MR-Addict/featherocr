import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const webDir = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const repoRoot = path.resolve(webDir, '..');
const manifestPath = path.join(repoRoot, 'model', 'manifest.json');
const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));

const modelSource = process.env.FEATHER_MODEL_DIR
  ? path.resolve(process.env.FEATHER_MODEL_DIR)
  : path.join(repoRoot, 'out', 'models', manifest.version);

const stageDir = path.join(repoRoot, 'out', 'web', 'stage');
const modelDest = path.join(stageDir, 'model');
const ortDest = path.join(stageDir, 'ort');

fs.rmSync(ortDest, { recursive: true, force: true });
fs.mkdirSync(modelDest, { recursive: true });
fs.mkdirSync(ortDest, { recursive: true });

for (const file of ['config.json', 'featherocr.onnx']) {
  const src = path.join(modelSource, file);
  if (!fs.existsSync(src)) {
    throw new Error(
      `Missing ${src}. Run: python3 -B tools/fetch_model.py --version ${manifest.version}`
    );
  }
  fs.copyFileSync(src, path.join(modelDest, file));
}

const ortDist = path.join(webDir, 'node_modules', 'onnxruntime-web', 'dist');
if (!fs.existsSync(ortDist)) {
  throw new Error(`Missing ${ortDist}. Run: pnpm --dir web install`);
}

for (const entry of ['ort-wasm-simd-threaded.wasm', 'ort-wasm-simd-threaded.mjs']) {
  const src = path.join(ortDist, entry);
  if (fs.existsSync(src)) {
    fs.copyFileSync(src, path.join(ortDest, entry));
  }
}

console.log(`Staged FeatherOCR v${manifest.version} assets in ${stageDir}`);
