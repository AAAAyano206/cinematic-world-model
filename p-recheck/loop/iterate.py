"""Closed feedback on the physically qualified tracks. Never writes a visual pass."""
import sys,json,hashlib,subprocess,concurrent.futures as futures
from pathlib import Path
import numpy as np
from gates import evaluate, BASE
R=BASE/'recovery'
def read(p):return json.loads(p.read_text())
def inspect(w,row):
    host,g,name,n,az,q,scale,h=row
    v=read(w/(name+'.metrics'))
    assert v['sha256']==hashlib.sha256((w/(name+'.mp4')).read_bytes()).hexdigest()
    f=read(w/(name+'.json'))['frames']
    axes=np.array([[a['axes']for a in x['wheels']] for x in f])
    width=np.linalg.norm(axes[:,:,0],axis=-1)*2
    diff=width[:,0]-width[:,1]
    cue=np.ptp(diff)
    tr=np.loadtxt(R/f'chart{n}.csv',delimiter=',',skiprows=1)[::10][:480]
    assert np.allclose([[x['speed'],x['steer'],x['yaw']]for x in f],tr[:,[4,7,3]],atol=1e-7)
    overlap=max(0,145-v['border_px'])
    utility=cue*v['min_corr']-.9*overlap
    return dict(name=name,stage=int(n),usable=v['valid'] and v['border_px']>=136,score=float(utility),cue=float(cue),border=v['border_px'],settings=list(map(float,row[4:])))
def iterate(w,runner,limit=2):
    parents={};log=[]
    for j,file in enumerate(['ten','eleven','twelve'][:limit+1]):
        gate=evaluate(read(BASE/'decisions.json'))
        if gate['active']!='P3':raise RuntimeError(gate['active'])
        here=[inspect(w,line.split())for line in (w/file).read_text().splitlines()]
        for item in here:
            n=item['stage']
            if item['usable'] and (n not in parents or parents[n]['score']<item['score']):parents[n]=item
        log.append(dict(batch=10+j,observations=here,retained={n:x['name']for n,x in parents.items()}))
        (w/'history.json').write_text(json.dumps(log,indent=2)+'\n')
        if j==limit or len(parents)!=3 or (j and log[j-1]['retained']==log[j]['retained']):break
        queued=[]
        for n,gpu in [(2,2),(3,3),(6,6)]:
            best=parents[n];az,q,z,h=best['settings']
            step=min(.055,max(-.027,(best['border']-160)/780))
            for host,deg in [('a',1),('b',-1)]:
                label=f'search{j+1}{host}{n}'
                view=min(148 if n!=2 else 149-23*(1-q),az+deg*4/(1+j))
                queued.append([host,str(gpu),label,str(n),str(round(view,3)),str(q),str(round(z+step,4)),str(h)])
        assert not any((w/(x[2]+'.mp4')).exists() for x in queued)
        (w/['eleven','twelve'][j]).write_text(''.join(' '.join(x)+'\n' for x in queued))
        def run(x):
            host,gpu,label,n,*args=x
            subprocess.run(['bash',str(runner),host,gpu,label,'pace.py',n,label,'glovemarks','4','1','.00168',*args],check=True)
        with futures.ThreadPoolExecutor(6) as pool:list(pool.map(run,queued))
if __name__=='__main__':iterate(Path(sys.argv[1]),Path(sys.argv[2]))
