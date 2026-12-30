"""Does changing barrier albedo in 3D have a temporally local effect after sampling?"""
from pathlib import Path
import numpy as np, json,cv2 as cv
d=Path(__file__).resolve().parent
cv.setNumThreads(1)
def obj(p):return json.loads((d/p).read_text())
def delta(paths,n):
    streams=[cv.VideoCapture(str(d/r)) for r in paths]
    out=[]
    for i in range(n):
        a,b=[s.read()[1] for s in streams]
        assert a.shape==b.shape
        out.append(float(cv.absdiff(a,b).mean()))
    for s in streams:s.release()
    return dict(pre=float(np.mean(out[:20])),trip=float(np.mean(out[35:46])),roof=float(np.mean(out[69:86])),peak=int(np.argmax(out)),mae=out)
def check():
    for key in ('trajectory','camera'):
        assert obj('near/render.json')[key]==obj('hazard/render.json')[key]
    assert np.array_equal(np.load(d/'near/surface.npy'),np.load(d/'hazard/surface.npy'))
    a,b=[obj(n+'.json') for n in ('focus','stripe')]
    a.pop('name');b.pop('name')
    assert a==b
    u,v=[obj(n+'/job.json')['steps'] for n in ('focus','stripe')]
    assert u[0]['noise']==v[0]['noise']
    for s in [u,v]:
        assert [i['step'] for i in s[1:-1] if i['changed']]==list(range(6,13))
        assert not any(i.get('other_changed',0) for i in s)
    initial=[i for i,(x,y) in enumerate(zip(obj('near/render.json')['hashes'],obj('hazard/render.json')['hashes'])) if x!=y]
    assert initial==list(range(169,245))
    return dict(raw_first=initial[0],raw_last=initial[-1],guide=delta(['near.mp4','hazard.mp4'],96),output=delta(['focus/source.mp4','stripe/source.mp4'],96),
                samples=[s[6+1]['changed'] for s in [u,v]])
if __name__=='__main__':
    (d/'sensitivity.json').write_text(json.dumps(check(),indent=2)+'\n')
