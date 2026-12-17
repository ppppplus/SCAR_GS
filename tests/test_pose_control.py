from types import SimpleNamespace
import numpy as np
import torch
import pytest
from scargs.gt_dynamic import GTConfig,GTSystem
from scargs.pose_control import reference_dq,numpy_motion,initialize_gt_pose,configure_control
from scargs.geometry import dq_apply


def example_model():
    cfg=GTConfig(gt_objects=('part',),device='cpu').validate()
    x=np.random.default_rng(9).random((12,3)).astype(np.float32)+[4,8,1]
    cloud={'xyz':x,'rgb':np.full((12,3),.5,np.float32),'features':np.zeros((12,6),np.float32),'source_ids':np.zeros(12)}
    m=GTSystem(cfg,SimpleNamespace(data_fingerprint='pose-control'),[cloud,cloud])
    for b in m.banks:
        b.parts.fill_(0)
        with torch.no_grad():
            b.params['mobility'].fill_(-20)
            b.params['mobility'][:5]=20
    return m


@pytest.mark.parametrize('kind,delta',[('RevoluteJoint',-1.2),('PrismaticJoint',-.36)])
def test_reference_dq_matches_independent_world_transform(kind,delta):
    start={'type':kind,'position':.3,'axis':[.2,.9,.1],'pivot':[4.,8.,1.]}
    end={**start,'position':.3+delta}
    x=torch.randn(20,3)+torch.tensor([4.,8.,1.])
    q,d,_=reference_dq(start,end)
    expected=torch.tensor(numpy_motion(x.numpy(),start,end),dtype=torch.float32)
    assert torch.allclose(dq_apply(q,d,x),expected,atol=3e-6)


def test_initialization_changes_only_joints_and_modes_freeze_expected_parameters():
    m=example_model()
    old=[{k:v.detach().clone() for k,v in b.params.items()} for b in m.banks]
    start={'part':{'type':'RevoluteJoint','position':0.,'axis':[0.,0.,1.],'pivot':[4.,8.,1.]}}
    end={'part':{**start['part'],'position':1.}}
    refs=initialize_gt_pose(m,start,end)
    assert refs[0]['initial_max_error_m']<2e-5
    assert all(torch.equal(v,old[i][k]) for i,b in enumerate(m.banks) for k,v in b.params.items())
    configure_control(m,'joints_only')
    assert not any(p.requires_grad for b in m.banks for p in b.parameters())
    assert all(p.requires_grad for p in m.joints.parameters())
    configure_control(m,'joint_gaussians')
    assert m.banks[0].xyz.requires_grad and not m.banks[1].xyz.requires_grad
    assert not m.banks[0].params['mobility'].requires_grad
    with pytest.raises(ValueError):
        configure_control(m,'unknown')
