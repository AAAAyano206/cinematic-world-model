"""Verify actual video packet hashes and the timestamp mapping, not filenames."""
import subprocess,json,hashlib,sys
from pathlib import Path
def movie(p):
    j=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_packets','-show_data_hash','sha256','-show_entries',
        'packet=data_hash,pts_time:stream=width,height,avg_frame_rate,duration','-of','json',str(p)]))
    fps=120 if p.name=='normal.mp4' else 24
    s=j['streams'][0]; q=j['packets']
    assert s['avg_frame_rate']==f'{fps}/1' and len(q)==480 and abs(float(s['duration'])-480/fps)<1e-4
    assert max(abs(float(x)-i/fps) for i,x in enumerate(sorted(float(r['pts_time']) for r in q)))<.000002
    return dict(**s,frames=len(q),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            samples=hashlib.sha256(''.join(r['data_hash'] for r in q).encode()).hexdigest())
if __name__=='__main__':
    base=Path(__file__).resolve().parents[1]
    report={}
    for p in sorted(base.glob('**/normal.mp4')):
        a,b=[movie(p.with_name(m+'.mp4')) for m in ['normal','slow']]
        assert a['samples']==b['samples']
        report[str(p.parent.relative_to(base))]=[a,b]
    assert report
    (base/'media.json').write_text(json.dumps(report,indent=2))
    print(len(report),'pairs')
