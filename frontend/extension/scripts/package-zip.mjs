import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const extDir = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const repoRoot = path.resolve(extDir, '../..');
const distDir = path.join(repoRoot, 'out', 'extension', 'dist');
const pkg = JSON.parse(fs.readFileSync(path.join(extDir, 'package.json'), 'utf8'));
const zipPath = path.join(repoRoot, 'out', 'extension', `featherocr-extension-${pkg.version}.zip`);

if (!fs.existsSync(path.join(distDir, 'manifest.json'))) {
  throw new Error(`Missing ${distDir}/manifest.json. Run: pnpm --dir frontend run build:ext`);
}

fs.rmSync(zipPath, { force: true });

// Use Python stdlib zipfile to avoid extra JS packaging dependencies.
const py = `
import os, sys, zipfile
src, dst = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    for root, dirs, files in os.walk(src):
        dirs.sort()
        for name in sorted(files):
            full = os.path.join(root, name)
            arc = os.path.relpath(full, src).replace(os.sep, "/")
            zf.write(full, arc)
`;
execFileSync('python3', ['-B', '-c', py, distDir, zipPath], { stdio: 'inherit' });

const hash = crypto.createHash('sha256').update(fs.readFileSync(zipPath)).digest('hex');
const sizeMb = (fs.statSync(zipPath).size / (1024 * 1024)).toFixed(2);
fs.writeFileSync(`${zipPath}.sha256`, `${hash}  ${path.basename(zipPath)}\n`);
console.log(`Packaged ${zipPath} (${sizeMb} MiB)`);
console.log(`SHA-256: ${hash}`);
