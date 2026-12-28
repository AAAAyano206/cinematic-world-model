"""Capture media pairs and source clocks, without deciding the visual result."""
from pathlib import Path
import sys,subprocess as sp,shutil,json,gzip,hashlib
root=Path(__file__).resolve().parents[1]
folder=Path(sys.argv[1]);batch=sys.argv[2]
dest=root/batch;dest.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inspect(p,fps):
    stream=json.loads(sp.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(p)]))['streams']
    assert len(stream)==1
    d=stream[0]
    assert (d['width'],d['height'],int(d['nb_frames']),d['avg_frame_rate'],float(d['duration']))==(1280,720,480,str(fps)+'/1',480/fps)
    return sp.check_output(['ffmpeg','-v','error','-i',str(p),'-c','copy','-f','hash','-hash','sha256','-']).decode().strip()
rows=[];table=[]
for line in (folder/batch).read_text().splitlines():
    host,gpu,key,n,mode,camera,*args=line.split()
    a,b=[folder/(key+s+'.mp4') for s in ['','-slow']]
    video=inspect(a,120);assert video==inspect(b,24)
    for x in a,b:shutil.copy(x,dest)
    log=folder/(key+'.json');data=json.loads(log.read_text());m=json.loads((folder/(key+'.metrics')).read_text())
    assert m['sha256']==sha(a) and len(data['frames'])==480
    assert all(p['time']==i/120 for i,p in enumerate(data['frames']))
    (dest/(key+'.json.gz')).write_bytes(gzip.compress(log.read_bytes(),mtime=0))
    rows.append(dict(command=['floorcam.py' if batch=='g8' else 'raycam.py' if batch=='g9' else 'railcam.py',n,key,mode,camera,'1','.00168']+args,worker=host,slot=gpu,stream=video,slow_sha=sha(b),metrics=m))
    table.append(f"|{key}|{'定车绕拍' if 'still' in mode else 'P3.'+n}|[原速]({a.name}) · [慢放]({b.name})|{m['max_err']:.3f}°|{m['min_corr']:.3f}|{m['seconds']:.1f}|")
(dest/'takes.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n')
(dest/'README.md').write_text('# '+sys.argv[3]+'\n\n'+sys.argv[4]+'''\n\n|编号|动作|四秒与五倍慢放|最大轮相误差|最低相关|渲染秒数|
|---|---|---|---:|---:|---:|
'''+ '\n'.join(table)+'''\n
[命令、解码测量与文件指纹](takes.json)。每条 1280×720，无声，原速 120 fps、慢放 24 fps，逐条核对 480 个视频包相同。定车时测量误差在零附近波动，行驶用的单调性不适用，保留原始结果。来源与复现见[总报告](../README.md)。跨模板待验证。\n''')
