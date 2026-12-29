"""Previously unused photographic viewpoints. No image used for camera selection."""
import json,sys
from pathlib import Path
from fetch_views import catalogue,extract
from concurrent.futures import ThreadPoolExecutor
d=Path(sys.argv[1]);d.mkdir(exist_ok=True)
base=Path(__file__).resolve().parent
cfg=json.loads((base/'regions.json').read_text())
used=[int(k) for k in (*cfg['source'],*cfg['holdout'])]+[int(k['name'][6:11]) for k in json.loads((base/'selection.json').read_text())]+[73]
entries=catalogue()
available=[int(n[6:11]) for n in entries if n.endswith('.json') and n.replace('.json','.jpg') in entries]
chosen=[]
for i in range(6):
    k=max(sorted(available),key=lambda p:min(abs(p-q) for q in used))
    chosen.append(k);used.append(k)
print(chosen,flush=True)
def download(name):
    for _ in range(3):
        try:
            (d/name).write_bytes(extract(entries[name]));return
        except Exception:pass
    raise RuntimeError(name)
with ThreadPoolExecutor(max_workers=4) as t:list(t.map(download,[f'frame_{n:05d}.'+ext for n in chosen for ext in ('json','jpg')]))
