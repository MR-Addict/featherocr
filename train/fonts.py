"""Additional SIL OFL typefaces, pinned to one Google Fonts revision."""

from concurrent.futures import ThreadPoolExecutor
import subprocess
from pathlib import Path

from PIL import ImageFont

REV = 'ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9'
FAMILIES = ['Lato', 'Cousine', 'FiraMono', 'FiraSans', 'AlegreyaSans', 'Barlow',
            'BarlowCondensed', 'IBMPlexSerif', 'InriaSans', 'InriaSerif',
            'DMMono', 'Anton', 'ArchivoBlack']


def fetch(family):
    root = Path('out/data/fonts') / family.lower()
    root.mkdir(parents=True, exist_ok=True)
    names = ['OFL.txt', f'{family}-Regular.ttf']
    if family in FAMILIES[:7]:
        names.append(f'{family}-Bold.ttf')
    for name in names:
        path = root / name
        url = f'https://raw.githubusercontent.com/google/fonts/{REV}/ofl/{family.lower()}/{name}'
        if not path.exists():
            subprocess.run(['curl', '-fsSL', '--retry', '2', url, '-o', path], check=True)
        if name == 'OFL.txt':
            if 'SIL OPEN FONT LICENSE' not in path.read_text().upper():
                raise ValueError(path)
        else:
            ImageFont.truetype(path, 20)
            print(path)


if __name__ == '__main__':
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, FAMILIES))
