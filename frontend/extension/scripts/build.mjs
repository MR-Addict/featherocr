import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import react from '@vitejs/plugin-react';
import { build } from 'vite';

const extDir = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const frontendDir = path.resolve(extDir, '..');
const repoRoot = path.resolve(frontendDir, '..');
const stageDir = path.join(repoRoot, 'out', 'extension', 'stage');
const distDir = path.join(repoRoot, 'out', 'extension', 'dist');
const prepareScript = path.join(frontendDir, 'common', 'scripts', 'prepare-assets.mjs');
const pkg = JSON.parse(fs.readFileSync(path.join(extDir, 'package.json'), 'utf8'));

// 1. Stage model and ONNX Runtime Web assets under out/extension/stage/
execFileSync(process.execPath, [prepareScript, '--target', 'extension', '--pkg-dir', extDir], {
  stdio: 'inherit',
});

// 2. Clean output directory
fs.rmSync(distDir, { recursive: true, force: true });
fs.mkdirSync(distDir, { recursive: true });

// 3. Build HTML pages (popup, options, offscreen) + Service Worker + OCR Worker (ESM)
await build({
  root: extDir,
  base: './',
  configFile: false,
  publicDir: false,
  plugins: [react()],
  build: {
    outDir: distDir,
    emptyOutDir: false,
    target: 'es2022',
    minify: 'esbuild',
    sourcemap: false,
    rollupOptions: {
      input: {
        popup: path.join(extDir, 'popup.html'),
        options: path.join(extDir, 'options.html'),
        offscreen: path.join(extDir, 'offscreen.html'),
        background: path.join(extDir, 'src/background/index.ts'),
        'ocr.worker': path.join(extDir, 'src/offscreen/ocr.worker.ts'),
      },
      output: {
        entryFileNames: '[name].js',
        chunkFileNames: 'chunks/[name]-[hash].js',
        assetFileNames: 'assets/[name]-[hash][extname]',
      },
    },
  },
});

// 4. Build Content Script as a self-contained classic IIFE script (zero external imports)
await build({
  root: extDir,
  base: './',
  configFile: false,
  publicDir: false,
  build: {
    outDir: distDir,
    emptyOutDir: false,
    target: 'es2022',
    minify: 'esbuild',
    sourcemap: false,
    lib: {
      entry: path.join(extDir, 'src/content/index.ts'),
      formats: ['iife'],
      name: 'FeatherOcrContent',
      fileName: () => 'content.js',
    },
    rollupOptions: {
      output: {
        extend: false,
      },
    },
  },
});

// 5. Copy static public assets and sync version from package.json into manifest.json
const publicDir = path.join(extDir, 'public');
fs.cpSync(publicDir, distDir, { recursive: true });
const manifestOutPath = path.join(distDir, 'manifest.json');
const manifest = JSON.parse(fs.readFileSync(manifestOutPath, 'utf8'));
manifest.version = pkg.version;
fs.writeFileSync(manifestOutPath, JSON.stringify(manifest, null, 2) + '\n');

// 6. Copy staged model/ and ort/ runtime files, and drop Vite's duplicate WASM emission
for (const subdir of ['model', 'ort']) {
  const src = path.join(stageDir, subdir);
  const dst = path.join(distDir, subdir);
  if (!fs.existsSync(src)) {
    throw new Error(`Missing staged directory: ${src}`);
  }
  fs.cpSync(src, dst, { recursive: true });
}
const assetsDir = path.join(distDir, 'assets');
if (fs.existsSync(assetsDir)) {
  for (const name of fs.readdirSync(assetsDir)) {
    if (/^ort-wasm.*\.wasm$/.test(name)) {
      fs.rmSync(path.join(assetsDir, name), { force: true });
    }
  }
}

// 7. Include license and third-party notices in distribution bundle
for (const notice of ['LICENSE', 'THIRD_PARTY.md']) {
  fs.copyFileSync(path.join(repoRoot, notice), path.join(distDir, notice));
}

console.log(`Built FeatherOCR extension v${pkg.version} in ${distDir}`);
