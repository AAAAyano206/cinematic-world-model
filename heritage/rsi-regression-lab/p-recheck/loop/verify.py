"""Validate archives, count actual renders separately from distinct samples."""
from pathlib import Path
import json,hashlib,gzip,subprocess as sp
import concurrent.futures
root=Path(__file__).resolve().parents[1]
def check(path):
    rate=60 if 'display' in path.parts else 120
    frames=144 if path==root/"recovery/take-14/failed/ahead6.mp4" else 4*rate
    hashes=[];items={}
    for f,fps in [(path,rate),(path.with_name(path.stem+'-slow.mp4'),rate//5)]:
        info=json.loads(sp.check_output(['ffprobe','-v','error','-show_entries','stream=codec_type,width,height,nb_frames,avg_frame_rate,duration','-of','json',str(f)]))['streams']
        assert len(info)==1 and info[0]['codec_type']=='video'
        a=info[0]
        assert [a['width'],a['height'],int(a['nb_frames']),a['avg_frame_rate']]==[1280,720,frames,f'{fps}/1'],f
        assert float(a['duration'])==frames/fps
        digest=sp.check_output(['ffmpeg','-loglevel','error','-i',str(f),'-map','0:v','-c','copy','-f','hash','-hash','sha256','-']).decode().strip().split('=')[1]
        hashes.append(digest)
        items[str(f.relative_to(root))]=dict(fps=fps,frames=frames,bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),stream=digest)
    assert hashes[0]==hashes[1],path
    return items
paths=sorted(f for f in root.rglob('*.mp4') if not f.stem.endswith('-slow'))
with concurrent.futures.ThreadPoolExecutor(3) as workers:
    inventory={k:v for group in workers.map(check,paths) for k,v in group.items()}
assert len(inventory)==len(list(root.rglob('*.mp4')))
(root/'media.json').write_text(json.dumps(inventory,indent=2)+'\n')
print(len(paths),'pairs',sum(v['bytes'] for v in inventory.values()),'bytes')
def log(n,name):
    with gzip.open(root/'recovery'/f'take-{n}'/(name+'.json.gz')) as f:return json.load(f)['frames']
for old,name,n in [('loop2','final2',2),('yaw3','final3',3),('yaw6','final6',6),('curb2','finalturn',2),('wake3','finaldrift',3),('wake6','finalrun',6)]:
    a,b,c=log(8,old),log(9,name),log(9,'close/grip'+str(n))
    assert len(a)==len(b)==len(c)==480
    for i,(x,y,z) in enumerate(zip(a,b,c)):
        assert x['time']==i/120
        for k in ('time','X','Y','speed','yaw','roll','pitch','steer','loads','phases','column_rad'):
            assert x[k]==y[k]==z[k],(i,k)
        assert x['wheels']==y['wheels'] and x['far']==y['far']
    print(name,'480/480')
for n in (2,3,6):
    cabin=log(9,'close/grip3') if n==3 else log(10,f'close/pilot{n}')
    for k in (10,11,12,13,14):
        trials=json.loads((root/'recovery'/f'take-{k}'/'trials.json').read_text())
        for take in trials:
            if take['stage']!=n:continue
            a=log(k,take['name'])
            assert len(a)==len(cabin)==480
            for i,(p,q) in enumerate(zip(a,cabin)):
                for name in ('time','X','Y','yaw','roll','pitch','steer','loads','phases','column_rad','speed'):
                    assert p[name]==q[name],(take['name'],i,name,p[name],q[name])
            print(take['name'],'480/480')
