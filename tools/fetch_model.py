"""Fetch and verify the versioned release model, or validate an offline copy."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FILES = ('config.json', 'featherocr.bin', 'featherocr.onnx', 'featherocr.param')
ARCHIVE = 'featherocr-model.tar.gz'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive(source, target):
    with target.open('wb') as stream, gzip.GzipFile(filename='', mode='wb', fileobj=stream, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode='w', format=tarfile.USTAR_FORMAT) as tar:
            for name in FILES:
                info = tarfile.TarInfo(name)
                info.size = (source/name).stat().st_size
                with (source/name).open('rb') as file:
                    tar.addfile(info, file)


def verify(folder, manifest):
    for name in FILES:
        path = folder/name
        if path.is_symlink() or not path.is_file() or sha(path) != manifest['files'][name]:
            raise ValueError(f'Missing or corrupt model file: {path}')
    if json.loads((folder/'config.json').read_text())['version'] != manifest['version']:
        raise ValueError('Model version mismatch')


def unpack(path, folder, manifest):
    if sha(path) != manifest['sha256']:
        raise ValueError('Model archive checksum mismatch')
    with tarfile.open(path, 'r:gz') as tar:
        if sorted(tar.getnames()) != sorted(FILES):
            raise ValueError('Unexpected model archive contents')
        for member in tar.getmembers():
            if not member.isfile():
                raise ValueError('Only regular model files are allowed')
            with tar.extractfile(member) as src, (folder/member.name).open('xb') as dst:
                shutil.copyfileobj(src, dst)
    verify(folder, manifest)


def resolve(manifest, local=None):
    if local:
        folder = Path(local).resolve()
    else:
        folder = ROOT/'out/models'/manifest['version']
        if not folder.exists():
            folder.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
                path = Path(tmp)/ARCHIVE
                subprocess.run(['curl', '-fsSL', '--retry', '3', '--proto', '=https',
                                manifest['url'], '-o', path], check=True)
                stage = Path(tmp)/'model'
                stage.mkdir()
                unpack(path, stage, manifest)
                if not folder.exists():
                    stage.rename(folder)
    verify(folder, manifest)
    return folder


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', type=Path)
    parser.add_argument('--version', required=True)
    args = parser.parse_args()
    spec = json.loads((ROOT/'model/manifest.json').read_text())
    if spec['version'] != args.version:
        parser.error('Project version differs from model manifest')
    print(resolve(spec, args.local))
