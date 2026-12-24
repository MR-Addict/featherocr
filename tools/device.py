"""Run the paired 100-image benchmark via SSH in an ephemeral OpenWrt directory."""

import argparse
import io
import json
import statistics
import subprocess
import tarfile
from pathlib import Path

from benchmark import ROOT, CLI, checksum, run


REMOTE = '''set -eu
d=$(mktemp -d /tmp/feather.XXXXXX)
trap 'rm -rf "$d"' EXIT
cd "$d"
tar xf -
chmod +x timer featherocr
cat /proc/loadavg >&2
grep MemAvailable /proc/meminfo >&2
grep DISTRIB_RELEASE /etc/openwrt_release >&2
sha256sum featherocr
nice -n 10 ./timer test*.png
cd /
rm -rf "$d"
test ! -e "$d"
trap - EXIT
echo 'temporary directory removed' >&2
'''


def measure(host):
    binary = Path('out/arm64/featherocr')
    expected = {}
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode='w', format=tarfile.USTAR_FORMAT) as tar:
        tar.add(binary, 'featherocr')
        tar.add(ROOT/'timer', 'timer')
        for name in ('samples', 'scenes'):
            with Path(f'out/data/{name}.jsonl').open() as stream:
                rows = [r for r in map(json.loads, stream) if r['split']=='test']
            for row in rows[::len(rows)//50][:50]:
                key = f'test{len(expected):03}.png'
                path = Path('out/data')/row['path']
                tar.add(path, key)
                expected[key] = run(CLI, path)
    proc = subprocess.run(['ssh', '-o', 'BatchMode=yes', host, REMOTE], input=payload.getvalue(),
                          stdout=subprocess.PIPE, check=True)
    lines = proc.stdout.decode().splitlines()
    if len(lines) != 201 or lines[0].split()[0] != checksum(binary):
        raise ValueError('incomplete measurements or wrong binary')
    (ROOT/f'{host}.log').write_bytes(proc.stdout)
    elapsed, rss, differences = [], [], 0
    for output, measurement in zip(lines[1::2], lines[2::2], strict=True):
        name, ms = measurement.split()
        result = json.loads(output)
        ref = expected.pop(name)
        differences += any(result[k] != ref[k] for k in ('text', 'status'))
        elapsed.append(float(ms))
        rss.append(result['rss_kib'])
    stats = dict(host=host, sha256=checksum(binary), samples=len(elapsed), first=elapsed[0],
                 median=statistics.median(elapsed), p95=sorted(elapsed)[94], maximum=max(elapsed),
                 peak_kib=max(rss), differences=differences)
    print(stats)
    (ROOT/f'{host}.json').write_text(json.dumps(stats, indent=2))
    if stats['p95'] > 100 or max(rss) > 12288 or min(rss) <= 0 or differences:
        raise SystemExit('device acceptance check failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('host', choices=['openwrt','be3600'])
    measure(parser.parse_args().host)
