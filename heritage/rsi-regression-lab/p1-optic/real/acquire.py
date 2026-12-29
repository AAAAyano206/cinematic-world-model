"""Greedy circular coverage acquisition. Never scores against held-out pixels."""
from fetch_views import catalogue, extract, ThreadPoolExecutor, Path, json, math
import sys,hashlib
dest=Path(sys.argv[2]);dest.mkdir(exist_ok=True)
cfg=json.load(open(Path(__file__).with_name('regions.json')))
def angle(raw):
    m=json.loads(raw)['cameraPoseARFrame']
    return math.degrees(math.atan2(m[3],m[11]))
known=[angle((Path(sys.argv[1])/('frame_'+k+'.json')).read_bytes()) for k in cfg['source']]
avoid=[int(k) for k in (*cfg['source'],*cfg['holdout'])]
index=catalogue()
names=[n for n in sorted(index) if n.endswith('.json') and n.replace('.json','.jpg') in index]
pool=[n for n in names if min(abs(int(n[6:11])-x) for x in avoid)>24]
print("available",len(names),"eligible",len(pool),flush=True)
pool=pool[::max(1,len(pool)//40)][:45]
assert len(pool)>=4
def grab(k):
    for _ in range(3):
        try:return extract(index[k])
        except Exception:pass
    raise RuntimeError(k)
with ThreadPoolExecutor(max_workers=5) as threads:
    entries=dict(zip(pool,threads.map(grab,pool)))
record=[]
for _ in range(4):
    distance=lambda x:min(abs((angle(entries[x])-a+180)%360-180) for a in known)
    name=max(entries,key=distance);gap=distance(name)
    raw=entries.pop(name);a=angle(raw);known.append(a)
    photo=grab(name.replace('.json','.jpg'))
    (dest/name).write_bytes(raw);(dest/name.replace('.json','.jpg')).write_bytes(photo)
    record.append(dict(name=name,angle=a,gap=gap,photo=hashlib.sha256(photo).hexdigest()))
    print(record[-1],flush=True)
(dest/'selection.json').write_text(json.dumps(record,indent=2)+'\n')
