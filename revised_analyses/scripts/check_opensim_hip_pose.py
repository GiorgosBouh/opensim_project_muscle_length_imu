import numpy as np
import opensim as osim
import os
from pathlib import Path

model_path=Path(os.environ.get('GAIT2392_MODEL',Path(__file__).resolve().parents[2]/'models/gait2392_simbody.osim'))
model=osim.Model(str(model_path))
state=model.initSystem()
coordset=model.getCoordinateSet()
pelvis=model.getBodySet().get('pelvis')
femur=model.getBodySet().get('femur_r')

def hip_angles():
    Rp=pelvis.getTransformInGround(state).R()
    Rf=femur.getTransformInGround(state).R()
    p=np.array([[Rp.asMat33().get(i,j) for j in range(3)] for i in range(3)])
    f=np.array([[Rf.asMat33().get(i,j) for j in range(3)] for i in range(3)])
    m=p.T@f
    # Extrinsic Z-X-Y decomposition: R = Ry(c) Rx(b) Rz(a).
    b=np.arcsin(np.clip(-m[1,2],-1,1))
    a=np.arctan2(m[1,0],m[1,1])
    c=np.arctan2(m[0,2],m[2,2])
    e=np.rad2deg([a,b,c])
    return np.array([e[2],-e[1],e[0]])

base=hip_angles()
print('zero model pose => Noraxon channel convention (F, Abd, ExtRot):',np.round(base,5))
for name in ('hip_flexion_r','hip_adduction_r','hip_rotation_r'):
    c=coordset.get(name)
    for val in (-10,10):
        c.setValue(state,np.deg2rad(val))
        model.realizePosition(state)
        changed=hip_angles()
        diff=(changed-base+180)%360-180
        print(name, f'{val:+d} deg ->',np.round(diff,5))
        c.setValue(state,0)
        model.realizePosition(state)
