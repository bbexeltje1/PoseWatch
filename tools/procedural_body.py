"""Original procedural humanoid loft mesh and reusable linear-blend skinning rig.
Metres, +Y up, -Z forward. Geometry is built once in bind pose; animation only skins it.
"""
from dataclasses import dataclass
import numpy as np

@dataclass
class SkinnedHumanoid:
    bind_vertices: np.ndarray
    faces: np.ndarray
    bone_names: tuple
    weights: np.ndarray
    bind_matrices: np.ndarray

def _frame(a,b):
    y=np.asarray(b,float)-np.asarray(a,float); y/=max(np.linalg.norm(y),1e-9)
    h=np.array([0.,0.,-1.])
    if abs(y@h)>.94: h=np.array([1.,0.,0.])
    x=np.cross(y,h); x/=max(np.linalg.norm(x),1e-9)
    z=np.cross(x,y); z/=max(np.linalg.norm(z),1e-9)
    return np.column_stack((x,y,z))

def _loft(v,f,points,radii,n=20,cap_start=True,cap_end=True):
    p=np.asarray(points,float); rings=[]
    for i,c in enumerate(p):
        t=p[min(i+1,len(p)-1)]-p[max(0,i-1)]; t/=max(np.linalg.norm(t),1e-9)
        h=np.array([0.,0.,-1.])
        if abs(t@h)>.94: h=np.array([1.,0.,0.])
        u=np.cross(t,h); u/=max(np.linalg.norm(u),1e-9); w=np.cross(t,u)
        ring=[]
        for j in range(n):
            q=2*np.pi*j/n; ring.append(len(v))
            v.append(c+u*radii[i][0]*np.cos(q)+w*radii[i][1]*np.sin(q))
        rings.append(ring)
    for k in range(len(rings)-1):
        a,b=rings[k],rings[k+1]
        for j in range(n):
            q=(j+1)%n; f.extend(((a[j],a[q],b[q]),(a[j],b[q],b[j])))
    caps=[]
    if cap_start: caps.append((rings[0],p[0],True))
    if cap_end: caps.append((rings[-1],p[-1],False))
    for ring,c,rev in caps:
        ci=len(v); v.append(c.copy())
        for j in range(n):
            q=(j+1)%n; f.append((ci,ring[q],ring[j]) if rev else (ci,ring[j],ring[q]))

def _bones(p):
    b=[("root",p["pelvis"],p["spine_01"],.19),("spine",p["spine_01"],p["chest"],.18),
       ("neck",p["neck"],p["head"],.07),("head",p["neck"],p["head"],.12)]
    for s,k in enumerate(("L","R")):
        b.extend([(k+"_upperarm",p["shoulders"][s],p["elbows"][s],.075),
        (k+"_forearm",p["elbows"][s],p["wrists"][s],.055),(k+"_hand",p["wrists"][s],p["hand_tips"][s],.05),
        (k+"_thigh",p["hips"][s],p["knees"][s],.115),(k+"_calf",p["knees"][s],p["ankles"][s],.078),
        (k+"_foot",p["ankles"][s],p["toes"][s],.07)])
    return b

def build_humanoid(p):
    v=[]; f=[]
    # Connected-looking anatomical lofts with deliberate taper and overlapping sockets.
    ys=[.76,.84,.94,1.05,1.18,1.32,1.46,1.57,1.63]
    rx=[.16,.19,.17,.145,.15,.17,.205,.23,.18]
    rz=[.12,.135,.12,.105,.11,.12,.14,.145,.12]
    _loft(v,f,[(0,y,0) for y in ys],list(zip(rx,rz)),28)
    _loft(v,f,[(0,1.56,0),(0,1.65,0),(0,1.75,0),(0,1.85,0),(0,1.94,0)],
          [(.075,.07),(.07,.068),(.095,.10),(.125,.12),(.085,.09)],24)
    for s in range(2):
        sh,el,wr,hand=[np.asarray(p[k][s],float) for k in ("shoulders","elbows","wrists","hand_tips")]
        hip,kn,an,toe=[np.asarray(p[k][s],float) for k in ("hips","knees","ankles","toes")]
        # One continuous tube per arm, with the shoulder socket buried into the
        # ribcage and no elbow/wrist caps or intersecting segment boundaries.
        inward=sh.copy(); inward[0] += (-1 if s==0 else 1)*.115
        arm_pts=[inward,sh,(sh+el)*.5,el,(el+wr)*.5,wr,(wr+hand)*.5,hand]
        arm_rs=[(.065,.065),(.083,.078),(.078,.073),(.062,.060),(.055,.053),(.049,.047),(.048,.046),(.040,.040)]
        _loft(v,f,arm_pts,arm_rs,24,cap_start=False,cap_end=True)
        # One continuous hip-to-toe surface. The upper end is extended into the
        # pelvis; knee and ankle are profile transitions, not separate capped parts.
        inner=hip.copy(); inner[0] += (-1 if s==0 else 1)*.075; inner[1]+=.035
        leg_pts=[inner,hip,(hip+kn)*.5,kn,(kn+an)*.5,an,(an+toe)*.5,toe]
        leg_rs=[(.085,.085),(.125,.118),(.116,.108),(.084,.082),(.075,.073),(.060,.060),(.074,.115),(.055,.105)]
        _loft(v,f,leg_pts,leg_rs,24,cap_start=False,cap_end=True)
    v=np.asarray(v,float); f=np.asarray(f,np.int32); bones=_bones(p)
    names=tuple(x[0] for x in bones); bind=[]
    for _,a,b,_ in bones:
        m=np.eye(4); m[:3,:3]=_frame(a,b); m[:3,3]=a; bind.append(m)
    # Smooth four-way weights, normalized per vertex.
    ds=[]
    for _,a,b,r in bones:
        a=np.asarray(a,float); b=np.asarray(b,float); ab=b-a
        h=np.clip(((v-a)@ab)/max(ab@ab,1e-9),0,1)
        ds.append(np.linalg.norm(v-(a+h[:,None]*ab),axis=1)/max(r,.035))
    d=np.stack(ds,axis=1); ids=np.argpartition(d,4,axis=1)[:,:4]
    nd=np.take_along_axis(d,ids,axis=1); raw=1/np.maximum(nd+.04,1e-5)**3
    w=raw/raw.sum(axis=1,keepdims=True); weights=np.zeros((len(v),len(bones)),np.float32)
    np.put_along_axis(weights,ids,w.astype(np.float32),axis=1)
    return SkinnedHumanoid(v.astype(np.float32),f,names,weights,np.asarray(bind,np.float32))

def _normals(v,f):
    n=np.zeros_like(v); tri=v[f]; fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    for i in range(3): np.add.at(n,f[:,i],fn)
    n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9)
    return n.astype(np.float32)

def skin_humanoid(mesh,p):
    current={x[0]:(x[1],x[2]) for x in _bones(p)}; mats=[]
    for name,bind in zip(mesh.bone_names,mesh.bind_matrices):
        a,b=current[name]
        # Minimal-rotation swing from bind bone axis to animated bone axis.
        # This preserves each bone's bind twist and prevents sudden frame flips.
        old_axis=bind[:3,1]
        new_axis=np.asarray(b,float)-np.asarray(a,float); new_axis/=max(np.linalg.norm(new_axis),1e-9)
        cross=np.cross(old_axis,new_axis); sn=np.linalg.norm(cross); cs=float(np.clip(old_axis@new_axis,-1.,1.))
        if sn<1e-8:
            rot=np.eye(3) if cs>0 else _frame(a,b)@bind[:3,:3].T
        else:
            k=cross/sn
            K=np.array([[0.,-k[2],k[1]],[k[2],0.,-k[0]],[-k[1],k[0],0.]])
            rot=np.eye(3)+K*sn+(K@K)*(1.-cs)
        cur=np.eye(4); cur[:3,:3]=rot@bind[:3,:3]; cur[:3,3]=a
        mats.append(cur@np.linalg.inv(bind))
    hp=np.column_stack((mesh.bind_vertices,np.ones(len(mesh.bind_vertices))))
    out=np.zeros((len(hp),3),float)
    for i,m in enumerate(mats): out+=(mesh.weights[:,i,None]*(hp@m.T)[:,:3])
    return out.astype(np.float32),_normals(out,mesh.faces)
