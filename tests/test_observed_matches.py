import numpy as np
from scipy.spatial.transform import Rotation
from scargs.observed_matches import fit_correspondences


def test_ransac_recovers_rigid_motion_with_majority_outliers():
    rng=np.random.default_rng(2)
    x=rng.random((100,3))
    r=Rotation.from_rotvec([.2,-.4,.8]).as_matrix()
    t=np.array([.1,.2,.3])
    y=x@r.T+t+rng.normal(0,.001,x.shape)
    y[25:]=rng.random((75,3))*3
    result=fit_correspondences(x,y)
    assert result is not None and result['model']=='rigid'
    assert np.mean(np.linalg.norm(x@np.array(result['R']).T+result['t']-(x@r.T+t),axis=1))<.003


def test_translation_selected_from_observations_and_insufficient_support_rejected():
    rng=np.random.default_rng(3)
    x=rng.random((50,3))
    y=x+[.1,.3,-.2]+rng.normal(0,.001,x.shape)
    result=fit_correspondences(x,y,trials=500)
    assert result['model']=='translation' and result['inliers']==50
    assert np.allclose(result['t'],[.1,.3,-.2],atol=.001)
    assert fit_correspondences(x[:4],y[:4]) is None
