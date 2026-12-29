import sys,subprocess,time,shutil
from pathlib import Path
from draw import *
cv.setNumThreads(1)
def movie(kind):
    z=np.load("display.npz")
    title={'first':'02   ORIGINAL TRAINING','wide':'03   WIDER TRAINING','split':'04   OUTCOME LATENT','teacher':'01   ENGINE','flat':'02   FLAT GRU','graph':'03   OBJECT ATTENTION',
           'memory':'04   DAMAGE MEMORY','factor':'05   CAUSAL BRANCHES','nearest':'NEAREST TRAINING CASE'}
    specs={'fresh':[('teacher',1),('first',1),('wide',1),('split',1)],
           'edge':[('teacher',2),('first',2),('wide',2),('split',2)],'pair':[('teacher',1),('factor',1),('teacher',0),('factor',0)],
           'compare':[('teacher',1),('flat',1),('graph',1),('memory',1)],
           'stress':[('teacher',2),('factor',2),('graph',2),('nearest',2)]}
    data=[]
    for k,i in specs[kind]:
        x=z[k][i].copy()
        x[:,25:]=x[:,25:]>(np.array([250,1000,500]) if k=='teacher' else .5)
        data.append((x,bool(i),title[k]))
    ff=shutil.which('ffmpeg')
    if not ff:
        import imageio_ffmpeg
        ff=imageio_ffmpeg.get_ffmpeg_exe()
    d=Path(kind);d.mkdir(exist_ok=True)
    f=subprocess.Popen([ff,'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1536x864','-r','120','-i','-','-an','-c:v','libx264','-threads','6','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(d/'normal.mp4')],stdin=subprocess.PIPE)
    t=time.time()
    for i in range(480):
        a,b,c,e=[draw(s,i,u,label) for s,u,label in data]
        frame=np.concatenate([np.concatenate([a,b],axis=1),np.concatenate([c,e],axis=1)],axis=0)
        f.stdin.write(frame.tobytes())
        if i==(479 if kind in ('edge','stress') else 303):cv.imwrite(str(d/'still.jpg'),frame,[1,94])
    f.stdin.close();assert f.wait()==0
    print(kind,time.time()-t)
if __name__=='__main__':movie(sys.argv[1])
