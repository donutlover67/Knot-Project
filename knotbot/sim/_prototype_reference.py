import mujoco, numpy as np, time
r=0.005; Lrope=0.8
def knot_curve(n=2000, scale=0.025, tail=0.2):
    t=np.linspace(0.3, 2*np.pi-0.3+0, n)  # open trefoil
    x=np.sin(t)+2*np.sin(2*t); y=np.cos(t)-2*np.cos(2*t); z=-np.sin(3*t)
    P=np.stack([x*scale,y*scale,z],1)
    return P
def resample(P, N):
    seg=np.linalg.norm(np.diff(P,axis=0),axis=1); s=np.r_[0,np.cumsum(seg)]
    u=np.linspace(0,s[-1],N+1)
    return np.stack([np.interp(u,s,P[:,k]) for k in range(3)],1)
P=knot_curve()
# compute xy length, add tails in direction of end tangents
seg=np.linalg.norm(np.diff(P[:,:2],axis=0),axis=1); Lk=seg.sum()
tl=(Lrope-Lk)/2
d0=P[0,:2]-P[5,:2]; d0/=np.linalg.norm(d0); d1=P[-1,:2]-P[-6,:2]; d1/=np.linalg.norm(d1)
tA=np.array([P[0,:2]+d0*s for s in np.linspace(tl,0,200,endpoint=False)]); tB=np.array([P[-1,:2]+d1*s for s in np.linspace(0,tl,200)[1:]])
zk=P[:,2]
xy=np.r_[tA,P[:,:2],tB]; z=np.r_[np.full(len(tA),zk[0]),zk,np.full(len(tB),zk[-1])]
z = r + (z - z.min())/(z.max()-z.min())*3.2*r
Q=resample(np.c_[xy,z], 40)
print("seg len", np.linalg.norm(np.diff(Q,axis=0),axis=1).mean())
def build(Q, ts=0.002, nseg=40):
    verts=" ".join(f"{a:.5f} {b:.5f} {c:.5f}" for a,b,c in Q)
    xml=f"""<mujoco><extension><plugin plugin="mujoco.elasticity.cable"/></extension>
<option timestep="{ts}" solver="CG" cone="elliptic" impratio="1"/>
<worldbody><geom name="table" type="plane" size="1 1 .01" friction="0.5" rgba=".9 .9 .9 1"/>
<light pos="0 0 2" dir="0 0 -1"/>
<camera name="top" pos="0 0 1.0" xyaxes="1 0 0 0 1 0" fovy="50"/>
<composite prefix="R" type="cable" vertex="{verts}" initial="none">
<plugin plugin="mujoco.elasticity.cable"><config key="twist" value="1e5"/><config key="bend" value="3e4"/><config key="vmax" value="0"/><config key="flat" value="true"/></plugin>
<joint kind="main" damping="0.0005"/>
<geom type="capsule" size="{r}" condim="3" mass="{0.05/nseg}" friction="0.5" rgba=".1 .2 .8 1"/>
</composite>
<body name="g0" mocap="true" pos="0 0 0.3"><geom type="sphere" size=".006" contype="0" conaffinity="0" rgba="0 1 0 .5"/></body>
<body name="g1" mocap="true" pos="0 0 0.3"><geom type="sphere" size=".006" contype="0" conaffinity="0" rgba="1 1 0 .5"/></body>
</worldbody></mujoco>"""
    spec=mujoco.MjSpec.from_string(xml)
    names=[b.name for b in spec.bodies if b.name.startswith("RB")]
    for i in range(len(names)-2):
        e=spec.add_exclude(); e.bodyname1=names[i]; e.bodyname2=names[i+2]
    for g in ["g0","g1"]:
        for nm in names:
            eq=spec.add_equality(); eq.type=mujoco.mjtEq.mjEQ_WELD; eq.name1=g; eq.name2=nm; eq.objtype=mujoco.mjtObj.mjOBJ_BODY; eq.active=False
            eq.solref=[0.01,1]
    return spec.compile(), names
m,names=build(Q)
d=mujoco.MjData(m)
print("nbody",m.nbody,"neq",m.neq)
t=time.time()
for _ in range(1000): mujoco.mj_step(m,d)
print("settle 2s sim:", round(time.time()-t,2),"s wall; ncon",d.ncon)
def centerline(m,d):
    ids=[m.body(n).id for n in names]
    return d.xpos[ids]
def min_nonadj(C):
    best=9
    for i in range(len(C)):
        for j in range(i+3,len(C)):
            best=min(best,np.linalg.norm(C[i]-C[j]))
    return best
print("min nonadjacent body dist", min_nonadj(centerline(m,d)))
# grasp: attach g0 to tail body near end, g1 anchor somewhere
def grasp(g, bi):
    bid=m.body(names[bi]).id
    mid=m.body(g).mocapid[0]
    d.mocap_pos[mid]=d.xpos[bid]; d.mocap_quat[mid]=d.xquat[bid]
    eqid=[k for k in range(m.neq) if m.eq_obj1id[k]==m.body(g).id and m.eq_obj2id[k]==bid][0]
    # relpose zero: set eq_data anchor and relpose to identity
    m.eq_data[eqid,:]=0; m.eq_data[eqid,6]=1; m.eq_data[eqid,10]=1  # anchor(3) relpos(3) relquat(4) torquescale
    d.eq_active[eqid]=1
    return eqid
def eq_force(eqid):
    rows=[i for i in range(d.nefc) if d.efc_type[i]==mujoco.mjtConstraint.mjCNSTR_EQUALITY and d.efc_id[i]==eqid]
    return d.efc_force[rows[:3]] if rows else np.zeros(3)
e0=grasp("g0",len(names)-3)
mid=m.body("g0").mocapid[0]
start=d.mocap_pos[mid].copy()
direction=np.r_[start[:2]/np.linalg.norm(start[:2]),0]
t=time.time(); F=[]
for k in range(2500):
    d.mocap_pos[mid]=start+direction*min(k*0.002*0.1,0.3)+np.r_[0,0,min(k*0.002*0.1,0.03)]
    mujoco.mj_step(m,d)
    if k%250==0: F.append(np.linalg.norm(eq_force(e0)))
print("pull 5s sim:",round(time.time()-t,2),"s wall; forces",np.round(F,3))
print("min nonadjacent dist after", min_nonadj(centerline(m,d)), "ncon", d.ncon)
r_=mujoco.Renderer(m,480,640); r_.update_scene(d,camera="top"); img=r_.render()
r_.enable_depth_rendering(); r_.update_scene(d,camera="top"); dep=r_.render()
import imageio; imageio.imwrite("top.png", img); print("depth range", dep.min(), dep.max())
