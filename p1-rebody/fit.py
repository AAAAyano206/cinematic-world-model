"""Fit a bounded appearance prior. A reference photograph is used for chroma only."""
import cv2 as cv, numpy as np,json,sys
from pathlib import Path
w=Path(sys.argv[1]);seed=sys.argv[2];dest=Path(sys.argv[3]);dest.mkdir(exist_ok=True)
def sample(im,rect):
    x,y,u,v=rect
    bgr=np.median(im[y:v,x:u].reshape(-1,3),0)
    rgb=bgr[::-1].astype(float)
    return np.log(rgb/rgb[1])
ref=cv.imread(str(next((w/'camry').glob('*inertia*.jpg'))))
assert ref.shape[:2]==(408,612)
target=sample(ref,(374,170,447,188))
old=np.array([.39,.291,.179])
control=[]
if seed!='step8':
    old=np.array(json.loads((w/seed/'fit.json').read_text())['new'])
source=cv.imread(str(w/seed/'0489.jpg'))
assert source.shape[:2]==(720,1280)
observation=sample(source,(790,372,942,396))
error=target-observation
value=np.clip(old*np.exp(1.75*error),.125,.56)
result=dict(seed=seed,target=target.tolist(),actual=observation.tolist(),old=old.tolist(),new=value.tolist(),loss=float(np.linalg.norm(error)))
(dest/'fit.json').write_text(json.dumps(result,indent=2)+'\n')
(dest/'learned.py').write_text('def apply(paint):\n    paint.inputs["Base Color"].default_value='+repr(tuple(value.tolist())+(1.,))+'\n')
print(result)
