import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(root, '../..');
const stageDir = path.join(repoRoot, 'out/web/stage');
const distDir = path.join(repoRoot, 'out/web/dist');
const commonAssetsDir = path.resolve(root, '../common/assets');

const MIME: Record<string, string> = {
  '.json': 'application/json',
  '.onnx': 'application/octet-stream',
  '.wasm': 'application/wasm',
  '.mjs': 'application/javascript',
};

// Serve staged model/ and ort/ assets from out/web/stage during `vite dev`,
// and copy them into out/web/dist/ during `vite build`, keeping frontend/ clean.
function stagedAssetsPlugin() {
  return {
    name: 'featherocr-staged-assets',
    configureServer(server: { middlewares: { use: (fn: (req: any, res: any, next: any) => void) => void } }) {
      server.middlewares.use((req, res, next) => {
        const rawUrl = (req.url || '').split('?')[0];
        if (!rawUrl.startsWith('/model/') && !rawUrl.startsWith('/ort/')) {
          return next();
        }
        const safePath = path.normalize(rawUrl).replace(/^(\.\.[/\\])+/, '');
        const filePath = path.join(stageDir, safePath);
        if (filePath.startsWith(stageDir) && fs.existsSync(filePath) && fs.statSync(filePath).isFile()) {
          const ext = path.extname(filePath);
          res.setHeader('Content-Type', MIME[ext] || 'application/octet-stream');
          fs.createReadStream(filePath).pipe(res);
          return;
        }
        next();
      });
    },
    closeBundle() {
      for (const subdir of ['model', 'ort']) {
        const src = path.join(stageDir, subdir);
        const dst = path.join(distDir, subdir);
        if (fs.existsSync(src)) {
          fs.cpSync(src, dst, { recursive: true });
        }
      }
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [react(), stagedAssetsPlugin()],
  build: {
    outDir: '../../out/web/dist',
    emptyOutDir: true,
    target: 'es2022',
    rollupOptions: {
      input: {
        main: path.resolve(root, 'index.html'),
        privacy: path.resolve(root, 'privacy.html'),
      },
    },
  },
  server: {
    port: 5173,
    fs: {
      allow: [root, stageDir, commonAssetsDir],
    },
  },
});
