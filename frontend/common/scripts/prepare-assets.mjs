import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const commonDir = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const frontendDir = path.resolve(commonDir, '..');
const repoRoot = path.resolve(frontendDir, '..');

function parseArgs(argv) {
  let target = 'web';
  let pkgDir = '';
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--target' && argv[i + 1]) {
      target = argv[++i];
    } else if (arg === '--pkg-dir' && argv[i + 1]) {
      pkgDir = path.resolve(argv[++i]);
    }
  }
  if (!['web', 'extension'].includes(target)) {
    throw new Error(`Unsupported target "${target}". Expected "web" or "extension".`);
  }
  return {
    target,
    pkgDir: pkgDir || path.join(frontendDir, target),
  };
}

function majorMinor(version) {
  const parts = String(version).split('.');
  if (parts.length < 2) return null;
  const major = Number(parts[0]);
  const minor = Number(parts[1]);
  if (!Number.isInteger(major) || !Number.isInteger(minor)) return null;
  return `${major}.${minor}`;
}

const { target, pkgDir } = parseArgs(process.argv.slice(2));
const manifestPath = path.join(repoRoot, 'model', 'manifest.json');
const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));

const pkgPath = path.join(pkgDir, 'package.json');
if (fs.existsSync(pkgPath)) {
  const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8'));
  const modelLine = majorMinor(manifest.version);
  const pkgLine = majorMinor(pkg.version);
  const modelMajor = Number(String(manifest.version).split('.')[0]);
  const pkgMajor = Number(String(pkg.version).split('.')[0]);

  if (modelLine && pkgLine && modelLine !== pkgLine) {
    if (modelMajor >= 1) {
      throw new Error(
        `Version line mismatch: ${pkg.name}@${pkg.version} expects model line ${pkgLine}.x, ` +
          `but model/manifest.json is ${manifest.version}`
      );
    }
    if (pkgMajor >= 1) {
      console.warn(
        `[prepare-assets] Transition mode: ${pkg.name}@${pkg.version} staged against ` +
          `model/manifest.json@${manifest.version} (strict major.minor check activates at model >= 1.0.0).`
      );
    } else {
      console.warn(
        `[prepare-assets] Version line mismatch: ${pkg.name}@${pkg.version} vs model@${manifest.version}.`
      );
    }
  }
}

const modelSource = process.env.FEATHER_MODEL_DIR
  ? path.resolve(process.env.FEATHER_MODEL_DIR)
  : path.join(repoRoot, 'out', 'models', manifest.version);

const stageDir = path.join(repoRoot, 'out', target, 'stage');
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

const ortDist = path.dirname(require.resolve('onnxruntime-web'));
if (!fs.existsSync(ortDist)) {
  throw new Error(`Missing ${ortDist}. Run: pnpm --dir frontend install`);
}

for (const entry of ['ort-wasm-simd-threaded.wasm', 'ort-wasm-simd-threaded.mjs']) {
  const src = path.join(ortDist, entry);
  if (!fs.existsSync(src)) {
    throw new Error(`Missing ORT runtime asset: ${src}`);
  }
  fs.copyFileSync(src, path.join(ortDest, entry));
}

console.log(`Staged FeatherOCR model v${manifest.version} assets for ${target} in ${stageDir}`);
