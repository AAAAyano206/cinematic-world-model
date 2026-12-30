"""Separately veto loss of motion, stale geometry, sampling and appearance."""
import json,numpy as np
from pathlib import Path
d=Path(__file__).resolve().parent
ref=d.parent/'2026-12-29-coupled/cushion'
def load(p):return json.loads(p.read_text())
import cv2 as cv
cv.setNumThreads(1)
def compare(left,right):
    streams=[cv.VideoCapture(str(d/s/'source.mp4')) for s in (left,right)]
    mae=[]
    for i in range(96):
        x,y=[c.read()[1] for c in streams]
        assert x is not None and y is not None and x.shape==y.shape
        mae.append(round(float(cv.absdiff(x,y).mean()),5))
    for c in streams:c.release()
    return {'pair':[left,right],'pre_contact_0_19':float(np.mean(mae[:20])),
            'trip_35_45':float(np.mean(mae[35:46])),'roof_69_85':float(np.mean(mae[69:86])),
            'peak_frame':int(np.argmax(mae)),'absolute_difference_8bit':mae}
report={}
for k,tag in [('skin30',None),('fit33',None),('brake32','new'),('carry','test4'),('plate','test4'),('rigid','contact1'),
              ('steer','steer-1968-x1'),('top', 'top1'),('road', 'road1'),('both', 'both1'),('matched', 'matched1'),('hazard','nearestsoft1'),('near','nearestsoft1'),('hull','hull1'),('dense','dense1'),('bound','anchorbase1'),('exact','anchor1')]:
    p=d/k
    if not p.exists():continue
    sol=d/'solver'/tag if tag else ref
    data=load(sol/'solve.json')
    trajectory=np.load(sol/'motion.npz')
    damage=trajectory['teacher'][:,20]*1000
    inc=np.where(np.diff(damage)>0)[0]
    end=int(inc[-1]+1)
    assert (trajectory['loads'][inc,3]>0).all() and np.ptp(damage[end:])==0
    x=np.load(p/'surface.npy')*1000
    assert x.shape==(480,2,8) and np.isfinite(x).all()
    gaps=x[:,:,6]
    f,c=np.unravel_index(gaps.argmin(),gaps.shape)
    reason=[]
    if data['events']!=[109,182,339]:reason.append('event_time')
    if data['inverted_m']<22.:reason.append('slide_regression')
    if gaps.min() < -.001:reason.append('roof_centers')
    if x[:,:,2:6].max()>.001:reason.append('rubber_centers')
    if not tag or min(a['min_mm'] for a in data['metrics']['geometry'].values())<-.001:reason.append('independent_contact')
    report[k]=dict(peak_mm=x.max((0,1))[:6].tolist(),roof_min_mm=float(gaps.min()),roof_frame=int(f),
      roof_car='AB'[c],roof_negative_frames=int((gaps.min(1)<-.001).sum()),events=data['events'],slide_m=data['inverted_m'],
      final_dent_mm=float(damage[-1]),frozen_from=end,blocked=reason)
for a,b in [('plain','guided')]:
    if not (d/b/'job.json').is_file():continue
    u,v=[load(d/n/'job.json')['steps'] for n in (a,b)]
    assert u[0]['noise']==v[0]['noise']
    assert u[1]['v0']==v[1]['v0'] and all(i['changed']==0 for i in u[1:-1])
    active=[i for i in v[1:-1] if i['changed']]
    assert [i['step'] for i in active]==list(range(6,13)) and all(i['other_changed']==0 for i in active)
    report[b]=dict(rgb=compare(a,b),changed=[i['changed'] for i in active],max_cells=max(i['max_cells'] for i in active),
                   outside_step_changes=0,visual='requires independent image review')
(d/'feedback.json').write_text(json.dumps(report,indent=2)+'\n')
