import numpy as np
from scipy.spatial.transform import Rotation

from scargs import observed_faces


def test_no_training_depth_keeps_original(monkeypatch):
    monkeypatch.setattr(observed_faces,'depth_support',lambda *_: [np.empty((0,6)),np.empty((0,6))])
    cloud=np.ones((64,3));r=np.eye(3);t=np.array([0.,.2,0.]);empty=np.empty((0,3))
    new_r,new_t,info=observed_faces.select_observed_motion(None,cloud,cloud,r,t,empty,empty,refine=True)
    assert new_r is r and new_t is t and info['selected']=='warmup'


def test_color_depth_registration_improves_planted_rigid_pose():
    rng=np.random.default_rng(15)
    x=rng.uniform([-.4,0.,-.025],[.4,.7,.025],size=(1750,3))
    colors=rng.uniform(0.,1.,size=x.shape)
    true_r=Rotation.from_rotvec([.9,0.,0.]).as_matrix()
    initial_r=Rotation.from_rotvec([.95,0.,0.]).as_matrix()
    initial_t=np.array([0.,.018,-.012]); y=x@true_r.T
    r,t,audit=observed_faces.registration(np.column_stack((x,colors)),np.column_stack((y,colors)),initial_r,initial_t)
    assert audit['cost_after']<audit['cost_before']
    assert np.linalg.norm(x@r.T+t-y,axis=1).mean()<.005
    assert abs(t[0])<1e-8


def test_disagreeing_raw_and_eroded_regions_retain_base(monkeypatch):
    def incompatible(pair,x,y,r,t,source,target,erosion,refine):
        return r,np.array([float(erosion),0.,0.]),{'selected':'observed_depth_edge'}
    monkeypatch.setattr(observed_faces,'select_observed_motion',incompatible)
    cloud=np.ones((64,3));empty=np.empty((0,3))
    report=observed_faces.compare_depth_support(None,cloud,cloud,np.eye(3),np.zeros(3),empty,empty)
    assert report['decision']=='keep_base'
