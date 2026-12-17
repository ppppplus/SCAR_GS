import numpy as np
from scipy.spatial.transform import Rotation
from scargs.global_proposals import rigid_fit, score_registration, propose


def test_rigid_fit_recovers_pose_without_reflections():
    x=np.random.default_rng(4).normal(size=(40,3))+[5,10,2]
    r=Rotation.from_rotvec([.3,-.8,.4]).as_matrix()
    t=np.array([.5,-.1,.3])
    rr,tt=rigid_fit(x,x@r.T+t)
    assert np.allclose(rr,r,atol=1e-10) and np.allclose(tt,t,atol=1e-10)
    assert np.linalg.det(rr)>.99999


def test_color_distinguishes_geometrically_symmetric_rotation():
    x=np.array([[-1,-1,0],[-1,1,0],[1,-1,0],[1,1,0]],float)
    c=np.array([[1,0,0],[0,1,0],[0,0,1],[.5,.5,.5]])
    r=Rotation.from_rotvec([0,0,np.pi]).as_matrix()
    assert score_registration(x,c,x,c,r,np.zeros(3))<1e-20
    assert score_registration(x,c,x,c,r,np.zeros(3),.3)>.01
    assert score_registration(x,c,x,c,np.eye(3),np.zeros(3),.3)==0


def test_multistart_recovers_large_rotation_and_includes_translation():
    rng=np.random.default_rng(8)
    x=rng.normal(size=(70,3))*[.5,.2,.1]+[5,10,2]
    c=rng.random((70,3))
    r=Rotation.from_rotvec([0,0,2.1]).as_matrix()
    y=x@r.T+[.2,.3,.1]
    rows=propose(x,c,y,c,np.eye(3),y.mean(0)-x.mean(0))
    best=min(rows,key=lambda a:a['colored_score'])
    assert np.mean(np.linalg.norm(x@np.array(best['R']).T+best['t']-y,axis=1))<1e-5
    assert any(row['proposal'].startswith('translation') for row in rows)
