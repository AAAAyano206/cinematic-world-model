"""P6. Two vehicle frames in one calibrated world camera, contact before projection."""
import seal as shatter
import tumble as parts
import os,sys,time,json,math,subprocess as sp
from pathlib import Path
import numpy as np,cv2 as cv,torch as t,torch.nn.functional as F,imageio_ffmpeg
d=Path(__file__).resolve().parent
start=time.monotonic();t.set_grad_enabled(False);t.set_num_threads(1);cv.setNumThreads(1)
stage=int(sys.argv[1]);name=sys.argv[2];mode=sys.argv[3]
def gpu(a):return t.as_tensor(a,device='cuda',dtype=t.float32)
def read(f):return cv.imread(str(d/f),-1)
def img(a):
 if a.ndim==2:a=a[...,None]
 return gpu(np.ascontiguousarray(a)).permute(2,0,1)[None].contiguous()
def tex(a,u,v,border='border'):
 h,w=a.shape[2:];return F.grid_sample(a,t.stack((u*(2/(w-1))-1,v*(2/max(h-1,1))-1),-1)[None],align_corners=True,padding_mode=border)[0]
def sat(x):return x.clamp(0,1)
def smooth(x):
 a=sat(x);return a*a*(3-2*a)
def sq(x):return x*x
def blur(a,n):return F.avg_pool2d(a,(1,n),1,(0,n//2))
def plane(f,n):return blur(img(read(f)),n)
def project(params):
    a,dist,h,f,aim,shift,roll=params
    yaw=np.radians(a);tilt=np.arctan2(h-aim,dist)
    eye=np.array([np.sin(yaw)*dist,h,np.cos(yaw)*dist])
    r=np.array([np.cos(yaw),0,-np.sin(yaw)])
    look=np.array([0,aim,0])-eye;look/=np.linalg.norm(look)
    down=np.cross(look,r);B=np.array([r,down,look])
    c,s=np.cos(np.radians(roll)),np.sin(np.radians(roll))
    R=np.array([[c,-s,0],[s,c,0],[0,0,1]])@B
    K=np.array([[f,0,768+shift],[0,f,512],[0,0,1.]])
    return K@np.column_stack([R,-R@eye])
def xy(P,X):
    y=np.asarray(X)@P[:,:3].T+P[:,3]
    return y[...,:2]/y[...,2:]
view=int(sys.argv[4]);az=float(sys.argv[5]);height=float(sys.argv[6]);fill=float(sys.argv[7]);exposure=.00168
suffix=f'{view:02d}'
base=json.load(open(d/'cams.json'))[str(view)]
P0=project(base)
src=read('car.png');source=img(src)
if view==3:
 car=np.zeros((1024,1536,3),np.uint8);car[440:865,150:1390]=src
 def layer(n):
    a=np.zeros((1024,1536),np.uint8);a[440:865,150:1390]=read(n+'.png');return a
 body,glass,paint=map(layer,['body','glass','paint']);lamp=np.zeros_like(body);tire=lamp.copy()
 cv.fillPoly(lamp,[np.int32([[1307,605],[1341,600],[1346,621],[1322,623]])],255)
 wheels=[dict(hub=[cx,cy],outer=[cx,cy,89,89,0],ground=[cx,837])for cx,cy in ((399,750),(1139,749))]
else:
 car=read('car'+suffix+'.png')
 body,glass,paint,lamp,tire=[cv.imread(str(d/(k+suffix+'.png')),0) for k in ('body','glass','paint','lamp','tire')]
 wheels=json.load(open(d/('wheels'+suffix+'.json')))
cover=img((body.astype('f')/255.)*(1-tire/255.))
yy,xx=np.mgrid[:1024,:1536]
bronze=read('bronze'+suffix+'.png')
for w in wheels:
 cx,cy,rx,ry,deg=w['outer'];ax=np.radians(deg)
 u=xx-cx;v=yy-cy;rad=np.hypot((np.cos(ax)*u+np.sin(ax)*v)/rx,(np.cos(ax)*v-np.sin(ax)*u)/ry)
 cavity=((rad<1.045)|(tire>100))&(yy<cy+.45*ry)&(abs(u)<rx*2)
 car[cavity]=[19,17,16];body[cavity]=255;bronze[cavity]=[19,17,16]
# Reflected light on front glass. Hold dark driver silhouette.
driver=((xx-[0,0,890,789,564][view])**2/46**2+(yy-538)**2/46**2<1)
glass[driver]=glass[driver]//5
chassis=img(np.dstack([car,body/255.,glass/255.,paint/255.,lamp/255.,cv.GaussianBlur(lamp,(0,0),7)/255.]).astype('f'))
coated=img(np.dstack([bronze,body/255.,glass/255.,paint/255.,lamp/255.,cv.GaussianBlur(lamp,(0,0),7)/255.]).astype('f'))
wall=plane('field.jpg',7);probe=plane('probe.jpg',11)
a=read('road.jpg');a=np.clip(a[:,:,0:1].astype('f')*.75+a*.25,0,255)
a[(a[:,:,2]-a[:,:,0])>13]=90
road=img(a);streets=[blur(road,k) for k in (3,13,23,33)]
H,W=720,1280
y,x=t.meshgrid(t.arange(H,device='cuda',dtype=t.float32),t.arange(W,device='cuda',dtype=t.float32),indexing='ij')
xx,yy=x[:240,:240],y[:240,:240]
def rays(P):
 A=np.linalg.inv(P[:,:3]);return -A@P[:,3],[a*x+b*y+c for a,b,c in A.tolist()]
# Each pad and each permanent channel are evaluated in material coordinates.
level=int(sys.argv[8]) if len(sys.argv)>8 else 4
gain=float(sys.argv[9]) if len(sys.argv)>9 else 1.
pulse=np.loadtxt(d/(str(stage)+'pulse.csv' if stage>=11 else 'pulse.csv'),delimiter=',',skiprows=1)[::10]
if stage==4:pulse[:]=0.
side=stage in (15,16,17,20)
structure=None
if stage>=16:structure=np.loadtxt(d/f'{stage}structure.csv',delimiter=',',skiprows=1)[::10]
def damage(i,num):
 row=pulse[i]
 if side:
    stroke=plastic=row[1+num];center=row[3+num]-.168;force=0.
    if structure is not None:
        stroke=structure[i,1+num];plastic=structure[i,5] if not num else row[2];force=structure[i,6]
 elif stage in (11,12,18,19,21,22):
    stroke=row[6+num];plastic=row[8+num];center=0.;force=row[3]
 else:
    stroke=row[2]*(.57 if num else .43);plastic=min(stroke,np.maximum.accumulate(pulse[:,2])[i]*.79*(.57 if num else .43));center=0.;force=row[3]
 if mode.startswith('intact'):stroke=plastic=0.
 if mode.startswith('heal') and i>216:
    stroke*=max(0.,1-(i-216)/60);plastic=min(stroke,plastic)
 if mode.startswith('creep') and i>216:
    stroke*=1+(i-216)/370;plastic=stroke
 return float(stroke),float( plastic ),float(center),float(force)
# Random but fixed material-space microstructure, never regenerated per frame.
def coating(seed):
    rng=np.random.default_rng(seed)
    out=np.zeros((600,900,3),'f')
    # UV spans 1.5 metres x 1 metre. Splits radiate from one point on the lens.
    def px(q,h):return np.int32([(q-1.05)*600,(1-h)*600])
    def line(p,a,b,col,sz=1):cv.line(p,tuple(a),tuple(b),col,sz,cv.LINE_AA)
    start=px(2.09,.61)
    for j in range(13):
        angle=(j+rng.random())*(math.pi*2/13)
        a=start.copy()
        for k in range(int(rng.integers(3,10))):
            angle+=rng.uniform(-.45,.45)
            b=a+np.int32([math.cos(angle)*14,math.sin(angle)*10])
            line(out,a,b,(0.,0.,float(rng.uniform(.54,.95))),1)
            a=b
    for _ in range(77):
        q=rng.uniform(1.85,2.32)
        h=.43+.14*(q-2.1)+rng.normal(0,.035)
        a=px(q,h);b=a+np.int32([rng.uniform(-27,16),rng.uniform(-6,4)])
        line(out,a,b,(float(rng.uniform(.32,.97)),0.,0.),int(rng.integers(1,4)))
    for x0,h0,x1,h1 in [(1.835,.67,2.08,.44),(1.85,.66,2.18,.56),(2.04,.44,2.08,.20),(1.88,.58,1.90,.37)]:
        a=px(x0,h0);b=px(x1,h1)
        prev=a
        for j in range(1,14):
            now=np.int32(a+(b-a)*(j/13)+rng.normal(0,2,2))
            line(out,prev,now,(0.,.94,0.),3);prev=now
    return img(cv.GaussianBlur(out,(3,3),.65))
paintwear=[coating(202),coating(204)]
def material(X,Y,Z,i,num):
 stroke,plastic,center,force=damage(i,num)
 if stroke<=0:return X,Y,Z,None
 if side and not num:
    # Fold the skin at the rail/gusset load paths. Keep arch, beltline and sill registered.
    q=Z-center
    # Contact between the rear wheel and door skin. Short leading ridge,
    # folded return at sill. Recess follows the material after separation.
    belt=smooth((Y-.22)/.19)*smooth((.96-Y)/.22)
    arch=smooth((t.sqrt((Z+1.4)**2+(Y-.33)**2)-.396)/.115)
    gate=arch*belt
    a=min(1.3,(stroke/.040))*gain
    if structure is not None:
        pillar,sill=structure[i,3:5]
        crown=t.exp(-sq((q-.11)/.32)-sq((Y-.73-.19*q)/.145))
        hem=t.exp(-sq(q/.47)-sq((Y-.30+.08*q)/.108))
        X=X+gate*(pillar*crown+sill*hem)
        Y=Y+gate*(.64*pillar*crown-.43*sill*hem)
    groove=Y-.602-.146*q
    pocket=gate*t.exp(-sq((q-.082)/.33)-sq(groove/.227))
    line=t.exp(-sq(groove/.047))*pocket
    X=X+stroke*pocket
    Z=Z+.042*a*pocket*t.sin(q*9.)
    Y=Y+.045*a*line-.041*a*pocket
    return X,Y,Z,(q,groove,gate,pocket,line,a)
 sign=1 if num else -1
 z=sign*Z
 if side:stroke=stroke*.12
 part=plastic/(.075 if num else .055)
 if side:part*=.19
 a=min(1.15,part)*gain
 # Body-local structural weights. Bumper moves first. Rail motion drives lid buckling.
 beam=box=rail=a
 if stage in (11,12,18,19,21,22):
    off=10+num*3
    beam,box,rail=(np.minimum(1.32,pulse[i,off:off+3]/([.0255,.0432,.00765] if num else [.01736,.02689,.00462]))*gain).tolist()
    if not plastic:beam=box=rail=0.
    a=.38*beam+.51*box+.11*rail
 core=smooth((z-1.78)/max(.28,.52-stroke))
 # Shield the arch and tyre. Buckle above the shut line. Do not warp lower lamp.
 skin=Y
 if level>=2:
    span=smooth((z-1.10)/.29)*smooth((2.12-z)/.31)
    lid=smooth((Y-.695)/.189)*smooth((1.17-Y)/.19)
    crease=z-(1.63 if num else 1.92)-.07*(Y-.77)-.055*(X-.88)
    tent=sat(1.-t.sqrt(crease**2+.0008)/.246)
    if stage in (18,19,21,22) and num and 'legacy' not in mode:
        near,far,flex=structure[i,1:4]
        # Approximate a thin sheet folding between a fixed cross brace and the nose.
        # Reduced projected length under axial shortening, symmetric triangular hinge.
        travel=.69*flex+.31*(near-far)
        delta=min(.058,max(0.,travel-.008)**1.45*2.27)
        half=.295
        rise=math.sqrt(max(0.,half**2-(half-delta*.5)**2))
        bow=sat(1-t.sqrt((crease-.034*(X-.72))**2+.00014)/half)
        reverse=sat(1-t.sqrt((crease-.237)**2+.00028)/.109)
        # Short crease and return at a second brace. No wheel tub displacement.
        fold=sat(1.-((crease+.061-.047*(X-.70))**2+.00009).sqrt()/.118)
        lift=rise*(.56*bow+.26*fold-.26*reverse)*span*lid
    else:lift=(.075 if num else .029)*tent*span*lid*(.44*box+.56*rail)
    if side:lift=lift*.45
    pushed=smooth((z-1.815)/.21)*smooth((Y-.28)/.19)*smooth((.84-Y)/.135)
    drop=(.029 if num else .011)*pushed
    if level>=4:drop+=core*smooth((.40-Y)/.19)*(.061 if num else .023)
    Y=Y-lift+beam*drop
    Z=Z-sign*.019*a*tent*lid*span
    if side:
        profile=t.exp(-sq((z-center)/.246)-sq((Y-.54)/.17))
        X=X+plastic*.14*profile;Z+=plastic*.066*profile
 Z=Z+sign*stroke*core*smooth((1.08-Y)/.34)
 # Static arch lip from the original unwarped metric coordinates.
 protect=smooth((t.sqrt((z-1.4)**2+(skin-.337)**2)-.403)/.10)
 Y=skin+protect*(Y-skin)
 Z=sign*z+protect*(Z-sign*z)
 return X,Y,Z,(z,skin,a)
def finish(rgb,key,num):
 if key is None or level<3:return rgb
 if side and not num:
    q,g,gate,pocket,line,a=key
    rep=tex(paintwear[0],(q+.81)*600,(.561-g)*600,'zeros')
    low=t.exp(-sq((g+.071)/.033))*pocket
    color=rgb*(1+min(1.,a)*(.87*low-.73*line-.23*pocket))
    return t.lerp(color,gpu([127,147,172])[:,None,None],sat(a*gate*(1.27*rep[0]+.37*rep[1])))
 z,y,a=key
 region=smooth((z-1.78)/.14)*smooth((.835-y)/.11)*smooth((y-.135)/.12)
 hood=smooth((y-.731)/.09)*smooth((z-1.18)/.29)*smooth((2.04-z)/.25)
 fold=z-(1.63 if num else 1.92)-.07*(y-.77)
 v=z-1.89+.29*(y-.56)
 ridge=t.exp(-sq((v+.044)/.047))*.25-t.exp(-sq(v/.034))*.48
 crease=(.24*t.exp(-sq((fold+.039)/.064))-.25*t.exp(-sq((fold-.038)/.053)))*hood
 seam=t.exp(-sq((y-.545+.123*(z-2.))/.014))*region
 rgb=rgb*(1+a*(ridge*region+crease-.32*seam))
 if level<4:return rgb
 wear,tear,crack=tex(paintwear[num],(z-1.05)*600,(1-y)*600,'zeros')
 lamp=region*smooth((z-1.89)/.10)*smooth((y-.514)/.057)*smooth((.719-y)/.057)
 if not num:crack=0.*crack
 fracture=lamp*sat((z-1.941+.10*(y-.62))*16)
 gap=region*t.exp(-sq((y-.309-.13*(z-2.))/.017))
 rgb=rgb*(1.-sat(a*(.72*fracture+.44*tear+.61*gap)))
 rgb=t.lerp(rgb,gpu([153,154,161])[:,None,None],sat(a*(wear*.86+crack*lamp*.97)))
 if num:
    # A split lip exposes a dark recess with a thin returned edge.
    dx=z-2.025
    split=region*sat((.042-(y-.401-.195*dx).abs()-.15*dx.abs())*126)
    inner=17.+9*t.sin(86*y)+23*t.exp(-sq((y-.39-.19*dx)/.007))
    rgb=t.lerp(rgb,inner[None].expand_as(rgb),sat(a*split))
 return rgb
def chart(B,i,num):
 (cx,cy,cz),(dx,dy,dz)=rays(B)
 # Flank, roof shoulder and longitudinal end cap share a metric shell.
 dep=(.885-cx)/dx.clamp_max(-.06)
 if view!=3:
    sign=1 if view==2 else -1
    end=(2.24-cz*sign)/(dz*sign).clamp_max(-.08)
    dep=t.maximum(dep,end)
 roof=smooth((cy+dep*dy-.9)/.48);dep=dep+roof*.29
 X=cx+dep*dx;Y=cy+dep*dy;Z=cz+dep*dz
 X,Y,Z,key=material(X,Y,Z,i,num)
 # Side photograph and physics use different bumper overhangs. Register only the
 # regions beyond the wheel tubs, independently of time and contact. All shots.
 if view==3:
    Z=Z-(2.30-2.21649)*smooth((Z-1.764)/.536)+(2.31667-2.30)*smooth((-Z-1.764)/.536)
 u,v,z=[a*X+b*Y+c*Z+e for a,b,c,e in P0.tolist()]
 return u/z,v/z,dep,key
def wheel(frame,P,j,p,omega,occlude,alpha):
 w=wheels[j];angle=p['steer'] if not j else 0.
 angle=math.atan2(math.sin(angle),math.cos(angle)-.86/2.8*math.sin(angle))
 phase=p['phases'][j];load=p['loads'][2*j];susp=(4100-load)/245000.
 center=np.array([.8655,.34162+susp,1.4-2.8*j])
 def basis(P,angle):
    mid=xy(P,center)
    end=xy(P,center+np.array([[-math.sin(angle),0,-math.cos(angle)],[0,-1,0],[-math.cos(angle),0,math.sin(angle)]])*.335)
    return mid,(end-mid).T
 mid,M=basis(P,angle);old,N=basis(P0,0.)
 cx,cy,rx,ry,deg=w['outer']
 bias=np.array([cx,cy])-old;ax=np.radians(deg)
 # Convert angular ellipse to a local down and longitudinal basis.
 Q=np.array([[np.cos(ax),-np.sin(ax)],[np.sin(ax),np.cos(ax)]])@np.diag([rx,ry])
 align=np.arctan2(N[1,0],N[0,0])-ax
 Q=Q@np.array([[np.cos(align),-np.sin(align)],[np.sin(align),np.cos(align)]])
 L=M[:,:2]@np.linalg.inv(N[:,:2]);A=L@Q
 wx,wy=mid+L@bias;size=xx.shape[0];ix,iy=max(0,min(W-size,int(wx)-size//2)),max(0,min(H-size,int(wy)-size//2))
 assert 0<=ix<=W-size and 0<=iy<=H-size,(ix,iy)
 u=xx+(ix-wx);v=yy+(iy-wy)
 (a,b),(c,e)=np.linalg.inv(A).tolist();U=u*a+v*b;V=u*c+v*e
 # Bulge at the bottom of a loaded wheel. Swept tread cylinder behind it.
 U=U/(1+.031*(load/4100)*sat((V-.62)*3));R=(U*U+V*V+1e-6).sqrt()
 tx,ty=np.linalg.inv(A)@M[:,2]*.456
 k=sat((tx*U+ty*V)/max(.0001,tx*tx+ty*ty))
 rimdist=t.sqrt(sq(U-k*tx)+sq(V-k*ty)+1e-6)
 radius=1+load/245000/.33*.70
 mask=sat((radius-rimdist)*58+.37)*sat((1.002-(v/np.linalg.norm(A[1])))*55+.6)
 n=11;aperture=min(exposure*omega,.118) if exposure<.003 else exposure*omega
 angles=phase+(t.arange(n,device='cuda')[:,None,None]-(n-1)*.5)*aperture/n
 ca,sa=t.cos(angles),t.sin(angles)
 X=U*87.3;G=V*87.3;uu=ca*X-sa*G;vv=sa*X+ca*G
 cx,cy=[(249.,310.),(989.,309.)][j]
 rot=tex(source,cx+uu.reshape(-1,size),cy+vv.reshape(-1,size)).reshape(3,n,size,size).mean(1)
 side=tex(source,cx+X,cy+G)
 face=smooth((R-.78)/.067)
 rubber=side*.43+rot*.57
 rubber=rubber*(1-sat((R-.937)*24))+sat((R-.937)*24)*18.
 rot=rot*(1-face)+rubber*face
 rot*=1-.46*sat((-V-.61)*2.6)-.38*sat((V-.73)*3.7)+.066*math.cos(p['X']*.36+j)
 # Wet shoulder ribs and rain grooves on the exposed tread cylinder.
 groove=t.exp(-sq(t.sin(k*14.6+.3)/.27))
 tread=31+3*t.sin(k*32)-11*groove-12*sat(V)-9*sat(-V)-3*k
 tread+=1.8*t.sin(44*t.atan2(V,U)+phase*44)*t.cos(k*16)
 tread*=1+.12*math.sin(p['X']*.25)
 m=smooth((radius-R)*31);col=rot*m+tread*(1-m)
 mask*=1-occlude[iy:iy+size,ix:ix+size]*smooth((.55-V)*3)*smooth((R-.83)*8)
 roi=frame[:,iy:iy+size,ix:ix+size];roi.copy_(roi*(1-mask)+col*mask)
 q=alpha[iy:iy+size,ix:ix+size]
 q.copy_(q+mask*(1-q))
 return dict(hub=[wx,wy],axes=A.tolist(),phase=phase,aperture=aperture,steer=angle,foot=(mid+L@bias+A@(A[1]/np.linalg.norm(A[1]))).tolist())
def load_pair():
 result=[]
 for letter in 'ab':
    extra=("-"+mode) if mode in ("off","straight") else ""
    raw=np.loadtxt(d/f'{stage}{letter}{extra}.csv',delimiter=',',skiprows=1)
    assert raw.shape==(4801,19)
    tr=raw[::10].copy();cs=np.cos(tr[:,3]);sn=np.sin(tr[:,3])
    tr[:,1]+=.168*cs;tr[:,2]+=.168*sn
    forces=np.gradient(tr[:,4])*120-tr[:,5]*tr[:,6]
    brakes=np.convolve(np.clip((-forces-1.4)/2.7,0,1),np.ones(13)/13,'same')
    # Airfield scars are emitted by the rear contact patches only after slip.
    trails=[]
    for l in (-.86,.86):
        tx=tr[:,1]-1.4*cs-l*sn;ty=tr[:,2]-1.4*sn+l*cs
        assert mode=='off' or np.all(np.diff(tx)>0)
        strength=np.clip((abs(tr[:,5]/tr[:,4])-.02)*9,0,1)
        if max(strength)>.04 and mode!="off":
            axis=np.arange(20000)/100-16
            samples=np.stack([np.interp(axis,tx,z,left=0,right=0) for z in (ty,strength)],-1)[None]
            trails.append((img(samples),tx.tolist()))
    result.append((tr,brakes,trails))
 return result
pair=load_pair()
pane=shatter.Window(d/('glass.npz' if 'coarse' in mode else 'dense.npz'),view,np.loadtxt(d/f'{stage}structure.csv',delimiter=',',skiprows=1) if side and stage>=16 else None,pair[0][0],mode)
piece,facets=parts.trim(pair[1][0],structure,pulse,mode) if stage in (18,19,21,22) else ([None]*480,[])
events=json.loads((d/'events.json').read_text()).get(str(stage),[]) if (d/'events.json').exists() else []
if stage in (9,11,12,18,19,21,22):
 events=[dict(t=float(pulse[pulse[:,3]>0][0,0]))]
 if structure is not None:events=[dict(t=float(np.loadtxt(d/f'{stage}structure.csv',delimiter=',',skiprows=1)[np.flatnonzero(np.loadtxt(d/f'{stage}structure.csv',delimiter=',',skiprows=1)[:,5]>0)[0],0]))]
if side:events=json.loads((d/('strike.json' if stage==15 else 'lateral.json')).read_text())[str(stage)]
if stage==4:pulse[:]=0.
peak=round(events[0]['t']*120) if events else 220
trails=pair[0][2]+pair[1][2]
def local(row,origin,num):
 T,X,Y,yaw,v,w,rate,steer,fl,fr,rl,rr,pitch,roll,h,*loads=row.tolist()
 for hit in events if side else []:
    if T<hit['t']:continue
    # Linear damped sprung-body response to impulse below the mass centre.
    dt=T-hit['t'];jx,jy=hit['impulse_on_a_world_ns' if not num else 'impulse_on_b_world_ns']
    fx=jx*math.cos(yaw)+jy*math.sin(yaw);fy=jy*math.cos(yaw)-jx*math.sin(yaw)
    pitch+=fx*.121/2150*math.exp(-5.6*dt)*math.sin(10.1*dt)/10.1
    roll+=fy*.121/645*math.exp(-6.3*dt)*math.sin(11*dt)/11
 c,s=math.cos(yaw),math.sin(yaw)
 G=np.array([[c,0,s,Y-origin[1]],[0,1,0,0],[-s,0,c,X-origin[0]],[0,0,0,1.]])
 cr,sr=math.cos(roll),math.sin(roll);cp,sp=math.cos(pitch),math.sin(pitch)
 R=np.array([[cr,-sr,0],[sr,cr,0],[0,0,1]])@np.array([[1,0,0],[0,cp,sp],[0,-sp,cp]])
 M=np.eye(4);M[:3,:3]=R;M[:3,3]=np.array([0,.48+h,0])-R@[0,.48,0]
 return G,M,dict(X=X,Y=Y,yaw=yaw,speed=v,beta=math.atan2(w,v),pitch=pitch,roll=roll,steer=steer,phases=[fl,rl],loads=loads)
# Camera displacement is a causal, damped impulse response. The exposure
# follows wheel angular velocity. No resampling of video time or previous frames.
def inertia():
 f=np.zeros(len(pulse))
 if structure is not None:f=structure[:,5+int(side)]
 elif stage in (11,12):f=pulse[:,3]
 elif side:f[peak]=events[0]['jn']*120.
 t0=np.arange(135)/120.
 return np.convolve(f/(120.*5200.),np.exp(-6.5*t0)*np.sin(29*t0))[:480]
response=inertia()
def rig():
 # Frame both projected footprints. Filter the lens trajectory, never vehicle positions.
 bounds=np.array([[l,u,k] for l in [-.96,.96] for u in [.0,1.45] for k in [-2.36,2.36]])
 cache=[];extr=[]
 for i in range(480):
    T=i/120.
    center=(pair[0][0][i,1:3]+pair[1][0][i,1:3])*.5
    cars=[local(q[0][i],center,num)for num,q in enumerate(pair)]
    heading=az+1.65*math.sin(T*1.18+.3)
    dist=27+.97*math.cos(T*1.24)
    eye=height+.13*math.cos(T*1.66+.4)
    roll=.15*math.sin(1.58*T)+.068*math.sin(T*9)
    cam=project([heading,dist,eye,dist,.72,-768.,roll]);cam[1]-=512*cam[2]
    pts=np.vstack([xy(cam@G@M,bounds)for G,M,_ in cars])
    mid=(pts.max(0)+pts.min(0))*.5
    sc=min(139,1280*fill/(np.ptp(pts[:,0])+.24),530/(np.ptp(pts[:,1])+.16))
    cache.append([cam,cars,center]);extr.append([*mid,sc])
 filt=np.array(extr)
 kernel=np.exp(-sq(np.arange(-78,79)/38.));kernel/=kernel.sum()
 smoothcam=np.stack([np.convolve(np.pad(col,(78,78),'edge'),kernel,'valid') for col in filt.T],1)
 paths=[]
 for i,((cam,cars,center),(u,v,sc)) in enumerate(zip(cache,smoothcam)):
    T=i/120.;lead=-10+14*math.cos(T*1.41)
    if 'close' in mode:
        z=np.clip(min((T-.08)/1.38,(3.98-T)/1.72),0,1)
        sc=69+(221-69)*z*z*(3-2*z) if stage!=13 else sc+(241-sc)*z*z*(3-2*z)
    if 'door' in mode:
        # Track the physical rear-door impact site under the same calibrated camera.
        door=xy(cam@cars[0][0]@cars[0][1],[.84,.77,-.79])
        z=np.clip(min((T-.32)/1.09,(3.18-T)/1.05),0,1);z=z*z*(3.-2*z)
        u+=z*(door[0]-u);v+=z*(door[1]-v)
        sc+=((294. if "detail" in mode else 225.)-sc)*z
    if 'macro' in mode:
        # Track the leading edge. Back out before separation opens the frame.
        corner=xy(cam@cars[1][0]@cars[1][1],[.78,.51,2.115])
        z=np.clip(min((T-.6)/.96,(3.08-T)/.69),0,1);z=z*z*(3.-2*z)
        u+=z*(corner[0]-u);v+=z*(corner[1]-v);sc+=(296.-sc)*z
    if 'road' in mode:
        above=xy(cam@cars[1][0]@cars[1][1],[.78,.52,1.85])
        z=np.clip(min((T-.36)/1.14,(3.39-T)/.77),0,1);z=z*z*(3.-2*z)
        u+=z*(above[0]-u);v+=z*(above[1]-v)
        if piece[i] and piece[i][2]:
            xyz=piece[i][0].mean(0)-[center[1],0.,center[0]]
            s0=xy(cam,xyz)
            wt=min(1.,max(0.,(T-1.78)/.46))*max(0.,min(1.,(2.64-T)/.22))
            u+=z*wt*.29*np.clip(s0[0]-above[0],-1.38,1.38)
        sc+=(230.-sc)*z
    if 'track' in mode:
        target=xy(cam@cars[0][0]@cars[0][1],[.765,.77,-.79])
        z=np.clip(min((T-.28)/1.22,(3.53-T)/1.19),0,1);z=z*z*(3.-2*z)
        u+=z*(target[0]-u);v+=z*(target[1]-v)
        sc+=((172 if 'wide' in mode else 253)-sc)*z
    if 'auto' in mode:
        # Smooth focal approach, with centre computed from BOTH physical silhouettes.
        # A wide field at separation protects the departing car.
        t0=1.73 if side else 1.706
        dz=np.clip(min((T-.31)/(t0-.45),(t0+.94-T)/.77),0,1)
        blend=dz*dz*(3-2*dz)
        limit=min(139.,1280*.935/(np.ptp(np.vstack([xy(cam@G@M,bounds) for G,M,_ in cars])[:,0])+.24))
        sc=min(sc,limit)+blend*(float(level)-min(sc,limit))
        # Smooth minimum keeps both bounding volumes framed as distance opens.
        a1=limit*.982
        sc=.5*(sc+a1-math.sqrt((sc-a1)**2+5.))
    # Response to the real impact time only. Small inertial kick with decay.
    a=T-peak/120;impact=0 if not events or mode=='off' or a<0 else math.exp(-6*a)*math.sin(31*a)
    if 'base' not in mode:
        impact=response[i]*(0 if 'lock' in mode else (5.2 if 'jolt' in mode else 2.8))
    K=np.array([[sc,0,640+lead-sc*u+2.0*impact],[0,sc,390-sc*v+8*math.cos(2.4*T)+3.4*impact],[0,0,1.]])
    P=K@cam
    paths.append((P,[(P@G,P@G@M,p)for G,M,p in cars],center,sc))
 return paths
paths=rig()
def environment(P,X,Y,v,current):
 c=1.;s=0.
 (cx,cy,cz),(dx,dy,dz)=rays(P)
 ux,uy=c*dz-s*dx,s*dz+c*dx
 mx,my=X+c*cz-s*cx,Y+s*cz+c*cx
 D=((-28-my)/uy.clamp_max(-.02)).clamp(9,240)
 dep=(cy/(-dy).clamp_min(.002)).minimum(D)
 gx=mx+dep*ux;gy=my+dep*uy
 localZ=cz+dep*dz;localX=cx+dep*dx
 # Hangars in world space. Extend the airfield beyond either end of the source plate.
 fu=(45-(mx+D*ux)+176)*42;fv=896-(cy+D*dy)*56
 slab=tex(wall,fu,fv.clamp(0,895),'border')
 sky=tex(probe,1600+ux*370,77+dy*220)
 slab=t.lerp(slab,sky,smooth((D-65)/130)*.64)
 ground=smooth((-(cy+D*dy)+.08)/.36)
 tx=4200-gx*140;ty=630-gy*50
 q=min(2.999,max(0,(v*.005*140-3)/10));j=int(q)
 street=t.lerp(tex(streets[j],tx,ty,'reflection'),tex(streets[j+1],tx,ty,'reflection'),q-j)
 grain=tex(road,tx,ty,'reflection').mean(0)-90
 street=street+grain*.18
 fade=sat((dep-11)/38.)
 street=street*(1-.21*fade)+slab*.21*fade
 # A weathered white runway stripe and twin taxi markings, fixed in metres.
 # A fixed lane boundary is required for the merge and the avoidance shot.
 if stage in (2,3,4,8,15,16,17,20):
    wear=sat(.69+.019*grain)
    hashes=smooth((2.6-((gx+4.4)%8.8-4.4).abs())/.24)
    street+=smooth((.135-(gy-1.70).abs())*20)*(.29+.71*hashes)*wear*119
    street+=smooth((.114-((gy-1.7).abs()-3.50).abs())*22)*wear*gpu([9.,76.,106.])[:,None,None]
 line=gy+3.4-.021*gx
 dash=smooth((2.25-((gx+6)%12-6).abs())/.24)
 dash*=smooth((.16-line.abs())*23)
 taxi=smooth((.092-(((gy-3.22+.027*gx)%14-7).abs()-.15).abs())*28)
 sep=smooth((.14-((gx+.26*gy+4)%8-4).abs())*7)
 street*=1-.155*sep
 if trails:
    for a0,end in trails:
        off,burn=tex(a0,1600+gx*100,gy*0)
        lane=t.exp(-sq((gy-off)/.142))
        street*=1-lane*burn*smooth((end[current]-gx)*7)*.51
    # Nominal scrub rubber streaks are attached to measured slip, never drawn ahead.
 stripe=smooth((.077-((gy-1.5+gx*.031)%6-3).abs())*29)
 street+=stripe*26*sat((30-dep)*.13)
 street+=((dash*83)[None]+taxi*gpu([4,61,84])[:,None,None])*(.77+.018*grain).clamp(.4,1.)*(1-fade)
 # Distant reflections and damp contact shadow cast by the same car.
 street+=(tex(wall,(176+45-gx)*42,802-gy*4,'reflection')-105)*.084
 for tr,_,_ in pair:
    _,px,py,th=tr[current,:4].tolist()
    a=math.cos(th);b=math.sin(th);l=(gx-px)*a+(gy-py)*b;w=-(gx-px)*b+(gy-py)*a
    shade=t.exp(-sq(sq(l/2.32))-sq(w/1.57))
    # Long wet penumbra, attenuate toward camera. Ellipses follow the four contacts.
    street*=1-.24*t.exp(-sq((l.abs()-1.4)/.41)-sq((w.abs()-.99)/.645))
    street*=1-.71*shade-.40*t.exp(-sq((l.abs()-1.4)/.33)-sq((w.abs()-.86)/.34))
 back=t.lerp(slab,street,ground)
 return back,slab,grain
def vehicle(i,num,P,B,p,back,slab,grain):
 trace,brakes,_=pair[num]
 p['brake']=float(brakes[i])
 p['pad_shortening_m'],p['plastic_m'],p['station_m'],p['normal_force_n']=damage(i,num)
 if stage in (9,11,12,18,19,21,22):
    # Brake application, not the collision-induced derivative, controls lamp current.
    p['brake']=0. if not num else float(np.clip((i/120-1.81)/.12,0,1)*np.clip((2.75-i/120)/.17,0,1))
 X=p['X'];yaw=p['yaw'];beta=p['beta'];v=p['speed']
 U,V,depth,key=chart(B,i,num);obj=tex([chassis,coated][num],U,V,'zeros')
 rgb,a,gl,paint,lamp,bloom=obj[:3],*obj[3:]
 env=tex(wall,(176+45-X)*42+(U-770)*1.28+92*t.sin(V*.034),720+82*t.sin(V*.046)+.04*(U-770),'reflection')
 shine=tex(probe,1450+(U-768)*.54-X*22+700*yaw,114+29*t.sin((V-605)*.068),'reflection')
 rgb=rgb+paint*((env-97)*.166+(shine-122)*.092)+gl*((slab-90)*.19+(env-95)*.14)
 rgb*=1+.043*math.sin(X*.29)
 if view!=2:rgb=rgb+gpu([14,22,192])[:,None,None]*p['brake']*(lamp+bloom*.74)
 else:rgb+=lamp*53
 rgb=finish(rgb,key,num)
 if piece[i] is not None and num and key is not None:
    z,y1,_=key
    # Remove the original bright lip. Expose the return, never duplicate the released part.
    slot=smooth((z-1.773)/.026)*smooth((2.266-z)/.042)*smooth((.265-y1)/.039)*smooth((y1-.138)/.033)
    rgb=rgb*(1-.88*slot)+slot*6
    ridge=z-1.635-.08*(y1-.78)
    bonnet=smooth((y1-.708)/.109)*smooth((1.07-y1)/.10)
    crush=min(1.,structure[i,3]/.035)
    rgb*=1+crush*bonnet*(.21*t.exp(-sq((ridge+.042)/.025))-.25*t.exp(-sq((ridge-.013)/.019))-.20*t.exp(-sq((ridge-.222)/.027)))
    a=a*(1-.99*slot*smooth((.199-y1)/.028))
 if not num and pane.start is not None:rgb=pane.skin(i,gpu,img,tex,rgb,U,V,obj[:3])
 rgb=rgb.clamp(5,255)
 a=a*.76+.24*F.avg_pool2d(a[None,None],3,1,1)[0,0]
 # Transfer the lower trim to the damp plane at rough, low specular weight.
 # Reflect in the world ground, including pitch and heave.
 mirrored=P@np.diag([1.,-1.,1.,1.])@np.linalg.solve(np.vstack([P,[0,0,0,1]]),np.vstack([B,[0,0,0,1]]))
 mu,mv,_,_=chart(mirrored,i,num)
 floorchart=tex([chassis,coated][num],mu+grain*.35,mv+grain*.16,'zeros')
 tarmac=smooth((mv-570)/205)*floorchart[3]
 back=t.lerp(back,floorchart[:3],.15*tarmac)
 out=rgb.clone()
 occlude=tex(cover,U,V,'zeros')[0]
 p['wheels']=[]
 for j in range(2):
    k=8+j*2;omega=(trace[i+1,k]-trace[i,k])*120
    wh=wheel(out,P,j,p,float(omega),occlude,a);p['wheels'].append(wh)
    fx,fy=wh['foot'];rr=wh['axes'][1][1]
    u=(x-fx)/rr;g=(y-fy)/rr
    wet=t.exp(-sq((g-.24)/.29)-sq(u/.58))*smooth(g*20)
    back*=1-.44*wet
    back+=wet*(.16*grain+1.4)
    shadow=t.exp(-sq(u/.58)-sq(g/.104))*.5+t.exp(-sq(u/1.03)-sq((g-.24)/.56))*.23
    back*=1-shadow*smooth((g+.046)*25)
    aft=sat(u*1.25)*t.exp(-u.clamp_min(0)*.57-sq((g+.105*u)/(.115+.13*u.clamp_min(0))))
    # Mist leaves the ground along the projected relative air velocity.
    if j or (num and events):
        if events and mode!='off':
            # A short pulse of water from surface scrub. No new contact outside the solver.
            dt=i/120-events[0]['t']
            burst=0. if dt<=0 else (1.-math.exp(-46*dt))*math.exp(-5.8*dt)
            if (num==0 and j==1) or (num==1 and j==0):
                h1=g+.12*u
                wetwake=t.exp(-sq(h1/(.16+.12*sat(u*.6))))*sat(u*2)*t.exp(-.65*u.clamp_min(0))
                back+=(163-back)*wetwake*burst*.44*(1-a)*(.94+.024*grain)
        anchor=np.array([.86,0,1.40-2.8*j])
        tail=xy(P,anchor+[-math.sin(beta)*2,.25,-math.cos(beta)*2])-xy(P,anchor)
        scale=tail[0]/rr;rise=tail[1]/rr
        zeta=sat(u/max(.1,scale))
        haze=t.exp(-sq((g-rise*zeta)/(.11+zeta*.48)))*sat(u*1.55)*t.exp(-.47*u.clamp_min(0))
        back+=(143-back)*haze*min(.47,abs(beta)*1.4+.04)*min(1.,v/13.)*(1-a)*(.95+.018*grain).clamp(.45,1.35)
    back+=aft*(1-a*.91)*(.65+abs(beta)*9*j)*(v/26)**1.3*29*(.94+.011*grain)
 # Wet darkening under the sill; contact patches stay in local perspective.
 return out,a,depth
def visible(alpha,p):
 p['witness']=[]
 for w in p['wheels']:
    u,v=w['hub'];v=int(v);u=int(u)
    p['witness'].append(alpha.new_zeros(()) if min(u,v,W-u,H-v)<12 else alpha[max(0,v-11):v+12,max(0,u-11):u+12].mean())
# Small pieces leave a moving attachment. They move independently in the world,
# with linear drag, gravity and inelastic road bounce. No 2D motion tracks.
def fragments():
 if stage not in (11,15,16,17,18,19,20,21,22):return None
 rng=np.random.default_rng(891)
 hit=events[0]['t'];count=23 if side else 38
 tr=pair[1][0]
 idx=math.ceil((hit+(.004 if side else .015))*120)
 buf=np.zeros((480,count,10))
 for j in range(count):
    first=idx+int(rng.integers(0,6))
    _,x0,y0,a,v,w=tr[first,:6]
    lateral=-.905 if side else rng.uniform(.28,.88)
    forward=2.095 if side else 2.183
    X=x0+forward*math.cos(a)-lateral*math.sin(a)
    Y=y0+forward*math.sin(a)+lateral*math.cos(a)
    H=rng.uniform(.34,.61)
    vel=np.array([v*math.cos(a)-w*math.sin(a)+rng.uniform(-5.,1.),rng.uniform(-3.4,4.9),rng.uniform(-2.6,3.5)])
    pos=np.array([X,Y,H]);bounces=0
    col=np.array([[24,22,21],[34,34,37],[118,138,162],[130,144,155],[48,51,56]])[rng.choice(5,p=[.22,.28,.12,.21,.17])]
    size=.063 if j<3 else rng.uniform(.009,.033);omega=rng.uniform(-40,40)
    for i in range(first,480):
        buf[i,j]=[*pos,size,omega*(i-first)/120,*col,bounces,1]
        for _ in range(4):
            vel*=1-.57/480;vel[2]-=9.81/480;pos+=vel/480
            if pos[2]<.008:
                pos[2]=.008;vel[2]=abs(vel[2])*.39;vel[:2]*=.76;bounces+=1
                if bounces>6:vel[:]=0
 return buf
bits=fragments()
def scatter(i,P,X,Y,out,a0,a1,z0,z1):
 if bits is None:return []
 b=bits[i];b=b[b[:,9]>0]
 if not len(b):return []
 R=np.stack([b[:,1]-Y,b[:,2],b[:,0]-X,np.ones(len(b))],1)@P.T
 uv=R[:,:2]/R[:,2:]
 use=(uv[:,0]>-22)&(uv[:,0]<W+22)&(uv[:,1]>-22)&(uv[:,1]<H+22)
 if not use.any():return []
 uv=uv[use];b=b[use];R=R[use]
 g=gpu(b);u,v=gpu(uv).T;u=u[:,None,None];v=v[:,None,None]
 gx=t.arange(-19,20,device='cuda')
 xx=(u.long()+gx[None,None,:]).clamp(0,W-1)
 yy=(v.long()+gx[None,:,None]).clamp(0,H-1)
 theta=g[:,4,None,None];sn,co=t.sin(theta),t.cos(theta)
 U=(xx-u)*co+(yy-v)*sn;V=-(xx-u)*sn+(yy-v)*co
 radius=(g[:,3,None,None]*paths[i][-1]).clamp(.9,15)
 opacity=sat(radius+.48-U.abs()-V.abs()*1.9)*.92
 dep=gpu(R[:,2])[:,None,None]
 opacity=opacity*(1.-a0[yy,xx]*(z0[yy,xx]<dep))*(1.-a1[yy,xx]*(z1[yy,xx]<dep))
 # Accumulate projected fragments with soft subpixel coverage.
 mask=t.zeros((H,W),device='cuda')
 mask.index_put_((yy,xx),opacity,accumulate=True)
 ink=t.zeros_like(out)
 for j in range(3):
    ink[j].index_put_((yy,xx),opacity*(g[:,5+j,None,None]*(1+.21*co)),accumulate=True)
 out.mul_(1-sat(mask)).add_(ink/mask.clamp_min(1))
 return b[:,:3].round(4).tolist()

def render(i):
 P,cars,(X,Y),sc=paths[i]
 v=(cars[0][2]['speed']+cars[1][2]['speed'])/2
 back,slab,grain=environment(P,float(X),float(Y),v,i)
 if piece[i] is not None and piece[i][2]:
    partxyz=piece[i][0]
    # A ground receiver in world coordinates. Shadow widens with separation.
    groundpts=partxyz[::5].copy()
    hh=groundpts[:,1].copy();groundpts[:,0]-=Y+.24*hh
    groundpts[:,2]-=X+.13*hh;groundpts[:,1]=0.
    depth=groundpts@P[2,:3]+P[2,3]
    if depth.min()>4:
        pts=xy(P,groundpts)
        if np.isfinite(pts).all() and pts[:,0].max()>-60 and pts[:,0].min()<1340:
            mask=np.zeros((720,1280),'f')
            for j,k in enumerate(pts):
                q=np.int32(k);radius=min(39,max(2,int(sc*(.033+hh[j]*.46))))
                cv.ellipse(mask,q,(radius,max(2,radius//4)),0.,0.,360.,float(.53*math.exp(-hh[j]*8)),-1)
            back*=1-gpu(cv.GaussianBlur(mask,(9,9),2.))
 col0,a0,z0=vehicle(i,0,*cars[0],back,slab,grain)
 col1,a1,z1=vehicle(i,1,*cars[1],back,slab,grain)
 # Z-buffer visibility. No temporal opacity, mesh switching or screen-space translation.
 front=z0<z1
 m0=a0*t.where(front,1.,1-a1);m1=a1*t.where(front,1-a0,1.)
 out=back*(1-m0-m1)+col0*m0+col1*m1
 fragments_now=scatter(i,P,X,Y,out,a0,a1,z0,z1)
 p0=cars[0][2];p1=cars[1][2]
 if piece[i] is not None:
    xyz,ratio,free=piece[i]
    p1['lip']={'tips':xyz[[0,45]].round(6).tolist(),'free':bool(free),'open':float(ratio),'center':xyz.mean(0).tolist(),'min_y':float(xyz[:,1].min())}
    region=parts.raster(piece[i],facets,P,[X,Y])
    if region is not None:
        u,v,c=region;sy=slice(v,v+c.shape[0]);sx=slice(u,u+c.shape[1])
        co=img(c)[0]
        mask=co[3]*(1-a0[sy,sx]*(z0[sy,sx]<co[4]))*(1-a1[sy,sx]*(z1[sy,sx]<co[4]-.014))
        # Keep the free edge shaded by the shell while the mounts are loaded.
        out[:,sy,sx]=t.lerp(out[:,sy,sx],co[:3]*(1. if free else .87),mask)
        p1['lip']['pixels']=float(mask.sum())
 p0['window']=pane.draw(i,P,[X,Y],out,a0,a1,z0,z1,gpu,t)
 if side:
    # Measure how much of the projected door contact corridor remains visible.
    pt=xy(cars[0][1],[.89,.575,p0['station_m']])
    px,py=np.rint(pt).astype(int);rad=max(6,round(sc*.127))
    region=(slice(max(0,py-rad),min(720,py+rad)),slice(max(0,px-rad),min(1280,px+rad)))
    p0['touch']=[float(pt[0]),float(pt[1]),float(m0[region].sum())/(4*rad*rad)]
 visible(m0,p0);visible(m1,p1)
 stat=t.stack([m0.sum(),m1.sum(),a0.sum(),a1.sum(),*(p0.pop('witness')),*(p1.pop('witness')),m0[:,0:3].sum()+m0[:,-3:].sum()+m1[:,0:3].sum()+m1[:,-3:].sum()]).tolist()
 # Nearest boundary along each row for the trailing witness shot.
 collision=None
 if view in (3,4):
    edge0=t.where(a0>.55,x,-5000.).amax(1)
    edge1=t.where(a1>.55,x,5000.).amin(1)
    collision=float((edge1-edge0).min().item())
 p=dict(camera_response=float(response[i]),fragment_xyz=fragments_now,edge=collision,time=i/120,scale=sc,a=p0,b=p1,coverage=stat,origin=[X,Y],camera=P.tolist())
 out=out*(1-.05*(sq((x-640)/640)+sq((y-360)/360)))+1.4+t.randn_like(x)*1.09
 return out.clamp_(0,255).round().byte().permute(1,2,0).contiguous().cpu().numpy(),p
def run():
 t.manual_seed(117)
 if mode=='test':
    for i in sorted(set([0,120,peak,240,360,479])):
        a,p=render(i);cv.imwrite(str(d/f'{name}-{i}.jpg'),a,[1,95])
    return
 cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-f','rawvideo','-pixel_format','bgr24','-video_size','1280x720','-framerate','120','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-threads','3','-movflags','faststart','-y',str(d/f'{name}.mp4')]
 proc=sp.Popen(cmd,stdin=sp.PIPE)
 log=[]
 try:
    for i in range(480):
        a,p=render(i);proc.stdin.write(a.tobytes());log.append(p)
 finally:proc.stdin.close()
 assert proc.wait()==0
 meta=dict(level=level,gain=gain,mode=mode,stage=stage,driver=t.cuda.get_device_name(),torch=t.__version__,seconds=time.monotonic()-start,view=view,az=az,height=height,fill=fill,exposure=exposure,frames=log)
 (d/f'{name}.json').write_text(json.dumps(meta))
if __name__=='__main__':run()
