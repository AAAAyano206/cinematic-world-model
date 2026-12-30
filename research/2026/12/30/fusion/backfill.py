"""Link the exact selected take to earlier evidence. Never infer visual acceptance."""
import json,hashlib
from pathlib import Path
d=Path(__file__).resolve().parent
def read(p): return json.loads((d/p).read_text())
def sha(p): return hashlib.sha256((d/p).read_bytes()).hexdigest()
r=read('review.json')
digest=sha('solver/shear10001/motion.npz')
assert digest==r['1']['motion_sha256']==read('union30/render.json')['trajectory']
src='../2026-12-29-coupled/inputs/'
record={'inputs':{p:sha(p) for p in ['union.mp4']+[src+n for n in ['action.txt','hero.png','landing.png']]},
        'motion':digest,'physical_veto':r['union30']['blocked'],'visual_pass':None}
for n in ['legacy','memory']:
    c=read(n+'.json')
    assert c['trajectory']==digest
    out=record[n]={'config':sha(n+'.json')}
    for part,event in [('door',109),('wheel',182),('roof',339)]:
        rows=[x for x in c['events'] if x['kind']==part]
        frames=[x['sample_frame'] for x in rows]
        out[part]={'count':len(rows),'first_load_P':event,'sample_P':[min(frames),max(frames)],
                   'first_sample_minus_load_ms':round((min(frames)-event)*1000/120,2),
                   'condition_F':[min(x['window'][0] for x in rows),max(x['window'][1] for x in rows)]}
    if (d/n/'job.json').exists():
        out['job']=read(n+'/job.json')['id']
        for file in ['source','normal','slow']:out[file]=sha(n+'/'+file+'.mp4')
        assert out['normal']==read('pairs.json')[n]['normal']
(d/'backfill.json').write_text(json.dumps(record,indent=2)+'\n')
