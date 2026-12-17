import torch
import pytest
from scargs.paper_joints import PaperDQJoints
from scargs.geometry import make_dq, axis_quaternion, qapply, dq_apply
from scargs.stable_refine import CenteredPose, cauchy_depth, limit_motion_step


def example(offset):
    dtype=torch.float64
    shift=torch.tensor(offset,dtype=dtype)
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],dtype=dtype)+shift
    q=axis_quaternion(torch.tensor([0.,0.,1.],dtype=dtype),torch.tensor(.7,dtype=dtype))
    t=torch.tensor([.1,.2,.3],dtype=dtype)+shift-qapply(q,shift)
    joints=PaperDQJoints(1).double()
    with torch.no_grad():
        a,b=make_dq(q,t)
        joints.real[0].copy_(a)
        joints.dual[0].copy_(b)
        joints.active.fill_(True)
    return joints,x


def test_centered_pose_preserves_start_and_world_origin_invariance():
    poses=[]
    grads=[]
    for offset in ([0,0,0],[100,-50,25]):
        joint,x=example(offset)
        pose=CenteredPose(joint,{0:x})
        assert torch.allclose(dq_apply(*pose.transform(0),x),dq_apply(*joint.transform(0),x),atol=1e-12)
        with torch.no_grad():
            pose.rotation[0].copy_(torch.tensor([.02,-.01,.03]))
            pose.translation[0].copy_(torch.tensor([.003,.001,-.002]))
        y=dq_apply(*pose.transform(0),x)-torch.tensor(offset,dtype=x.dtype)
        y.square().sum().backward()
        poses.append(y.detach())
        grads.append(torch.cat([p.grad.flatten() for p in pose.parameters()]))
        pose.bake(joint)
        assert torch.allclose(dq_apply(*joint.transform(0),x),y+torch.tensor(offset),atol=1e-12)
    assert torch.allclose(poses[0],poses[1],atol=1e-11)
    assert torch.allclose(grads[0],grads[1],atol=1e-10)


def test_motion_step_bound_all_points_and_gradients_at_zero():
    joint,x=example([10,20,30])
    pose=CenteredPose(joint,{0:x})
    before=dq_apply(*pose.transform(0),x).detach()
    before_loss=dq_apply(*pose.transform(0),x).square().sum()
    before_loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in pose.parameters())
    saved=[p.detach().clone() for p in pose.parameters()]
    with torch.no_grad():
        pose.translation.fill_(.5)
        pose.rotation.fill_(.3)
    info=limit_motion_step(pose,{0:x},saved)
    assert 0 < info['scale'] < 1
    assert (dq_apply(*pose.transform(0),x)-before).norm(dim=-1).max() <= .001


def test_robust_depth_reduces_large_outlier_gradient():
    x=torch.tensor([0.,.05,5.],requires_grad=True)
    cauchy_depth(x).sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad[0] == 0
    assert x.grad[2].abs() < x.grad[1].abs()/20
    with pytest.raises(ValueError):
        cauchy_depth(x,0)
