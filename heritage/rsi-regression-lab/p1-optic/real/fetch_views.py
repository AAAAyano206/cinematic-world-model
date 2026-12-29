"""Select a few complementary viewpoints from the official public ZIP by byte range."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import math
import re
import struct
from urllib.request import Request, urlopen
import zlib

URL = ('https://drive.usercontent.google.com/download?export=download&confirm=t'
       '&id=1pRkrOaJTKEZgV_0B47_wDDxdo711kZzJ')
CAPTURE = '600-800/2024_06_04_08_27_51/'
DEST = Path(__file__).parent / 'additional_views'


def read_range(first, length):
    span = f'{first}-{first + length - 1}' if first >= 0 else str(first)
    with urlopen(Request(URL, headers={'Range': 'bytes=' + span}), timeout=15) as response:
        if response.status != 206 or int(response.headers['Content-Length']) != length:
            raise ValueError('unexpected byte-range response')
        if first >= 0 and not response.headers['Content-Range'].startswith(f'bytes {span}/'):
            raise ValueError('unexpected byte-range offsets')
        return response.read()


def catalogue():
    data = read_range(-1_800_000, 1_800_000)
    pos = data.find(b'PK\x01\x02')
    entries = {}
    while data[pos:pos + 4] == b'PK\x01\x02':
        h = struct.unpack_from('<4s6H3L5H2L', data, pos)
        n, x, c = h[10:13]
        name = data[pos+46:pos+46+n].decode(errors='replace')
        offset = h[16]
        extra = data[pos+46+n:pos+46+n+x]
        pos += 46 + n + x + c
        if not name.startswith(CAPTURE) or not re.search(r'frame_\d+\.(json|jpg)$', name):
            continue
        if offset == 0xffffffff:
            while len(extra) >= 4:
                tag, size = struct.unpack_from('<HH', extra)
                if tag == 1:
                    offset = struct.unpack_from('<Q', extra, 4)[0]
                    break
                extra = extra[4+size:]
        entries[Path(name).name] = offset, h[8], h[9], h[4], h[7]
    return entries


def extract(entry):
    offset, size, raw_size, method, crc = entry
    if not 0 < size < 4_000_000:
        raise ValueError('unexpected member size')
    data = read_range(offset, 30 + size + 512)
    name_len, extra_len = struct.unpack_from('<HH', data, 26)
    i = 30 + name_len + extra_len
    payload = data[i:i+size]
    raw = zlib.decompress(payload, -15) if method == 8 else payload
    if len(raw) != raw_size or zlib.crc32(raw) != crc:
        raise ValueError('member CRC or length mismatch')
    return raw


def main():
    entries = catalogue()
    names = sorted(name for name in entries if name.endswith('.json') and Path(name).with_suffix('.jpg').name in entries)
    candidates = names[12::35][:34]
    with ThreadPoolExecutor(max_workers=12) as pool:
        poses = list(pool.map(lambda name: extract(entries[name]), candidates))
    records = []
    for name, raw in zip(candidates, poses):
        pose = json.loads(raw)['cameraPoseARFrame']
        # The vehicle is near the ARKit origin. Azimuth is only for view selection.
        angle = math.degrees(math.atan2(pose[3], pose[11]))
        records.append((angle, name, raw))
    DEST.mkdir(exist_ok=True)
    targets = [-100, -60, 85, 115]
    chosen = list(dict.fromkeys(min(records, key=lambda row: abs(row[0]-angle)) for angle in targets))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for record, jpg in zip(chosen, pool.map(
            lambda row: extract(entries[Path(row[1]).with_suffix('.jpg').name]), chosen
        )):
            angle, name, raw = record
            (DEST/name).write_bytes(raw)
            (DEST/Path(name).with_suffix('.jpg')).write_bytes(jpg)
            print(name, round(angle, 1), len(jpg))


if __name__ == '__main__':
    main()
