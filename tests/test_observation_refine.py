import torch
from test_pose_control import example_model
from scargs.observation_refine import configure,match_loss
from scargs.paper_joints import PaperDQJoints
from scargs.stable_refine import CenteredPose


def test_appearance_variant_freezes_geometry_and_opacity():
    m=example_model()
    configure(m,'appearance_only')
    assert {k for k,p in m.banks[0].params.items() if p.requires_grad}=={'colors','sh_rest'}
    assert not any(p.requires_grad for p in m.banks[1].parameters())
    configure(m,'two_state')
    assert m.banks[0].xyz.requires_grad and m.banks[0].params['quats'].requires_grad
    assert not m.banks[0].params['mobility'].requires_grad


def test_observed_correspondence_loss_has_restoring_gradient():
    joints=PaperDQJoints(1)
    joints.active.fill_(True)
    x=torch.tensor([[0.,0.,0.],[.1,0.,0.],[0.,.1,0.],[0.,0.,.1]])
    pose=CenteredPose(joints,{0:x})
    with torch.no_grad():
        pose.translation[0,0]=.005
    loss=match_loss(pose,{0:(x,x)})
    loss.backward()
    assert pose.translation.grad[0,0]>0
    assert torch.isfinite(pose.rotation.grad).all()
    assert match_loss(pose,{})==0


def test_observed_translation_constraint_prevents_world_translation_axis_artifact():
    from scargs.observation_refine import ObservationTypedPose
    from scargs.geometry import dq_translation
    joints=PaperDQJoints(1)
    joints.active.fill_(True)
    x=torch.tensor([[5.,10.,1.],[5.1,10.,1.],[5.,10.1,1.]])
    pose=ObservationTypedPose(joints,{0:x},[0])
    with torch.no_grad():
        pose.rotation[0].fill_(.01)
        pose.translation[0].copy_(torch.tensor([.3,0.,0.]))
    q,d=pose.transform(0)
    assert torch.equal(q,torch.tensor([1.,0.,0.,0.]))
    assert torch.allclose(dq_translation(q,d),torch.tensor([.3,0.,0.]))
    loss=match_loss(pose,{0:(x,x)})
    loss.backward()
    assert pose.rotation.grad is None
    assert pose.translation.grad[0,0]>0
