import torch
from scargs.paper_joints import PaperDQJoints
from scargs.physical_joints import PhysicalJoints
from scargs.geometry import axis_quaternion, make_dq, qapply, dq_apply, dq_translation


def fixture():
    learned = PaperDQJoints(2).double()
    axis = torch.tensor([.2,.3,1.],dtype=torch.float64)
    axis /= axis.norm()
    pivot = torch.tensor([4.,9.,1.],dtype=torch.float64)
    points = {0:torch.tensor([[5.,9.,1.],[5.,9.,1.5],[4.5,9.,1.]],dtype=torch.float64),
              1:torch.tensor([[6.,8.,1.],[6.1,8.,1.],[6.,8.,1.1]],dtype=torch.float64)}
    q = axis_quaternion(axis,axis.new_tensor(.7))
    with torch.no_grad():
        learned.real[0],learned.dual[0] = make_dq(q,pivot-qapply(q,pivot)+axis*.02)
        learned.real[1],learned.dual[1] = make_dq(axis.new_tensor([1.,0.,0.,0.]),axis.new_tensor([0.,.36,0.]))
        learned.active[:] = True
    return learned,points


def test_projection_removes_pitch_and_keeps_rotation():
    learned,points = fixture()
    model = PhysicalJoints(learned,points)
    assert model.revolute.tolist()==[True,False]
    assert abs(float(model.initial_removed_axial_translation[0])-.02)<1e-9
    q,d = model.transform(0)
    q0,_ = learned.transform(0)
    assert torch.allclose(q,q0,atol=1e-9)
    assert abs(float(model.axis(0).dot(dq_translation(q,d))))<1e-9


def test_entire_axis_is_fixed_and_reference_point_is_near_part():
    learned,points = fixture()
    model = PhysicalJoints(learned,points)
    with torch.no_grad():
        model.axis_delta[0] += torch.tensor([.1,-.2,.05])
        model.offset[0] += torch.tensor([.2,.1,-.1])
    axis,pivot = model.axis(0),model.pivot(0)
    line = pivot[None]+torch.tensor([-2.,0.,3.],dtype=torch.float64)[:,None]*axis
    for progress in [0.,.5,1.]:
        assert torch.allclose(dq_apply(*model.transform(0,progress),line),line,atol=1e-9)
    assert abs(float(axis.dot(pivot-points[0].mean(0))))<1e-9


def test_translation_and_trajectory_start():
    learned,points = fixture()
    model = PhysicalJoints(learned,points)
    for j in (0,1):
        assert torch.allclose(dq_apply(*model.transform(j,0.),points[j]),points[j],atol=1e-9)
    x = dq_apply(*model.transform(1),points[1])
    assert torch.allclose(x-points[1],torch.tensor([0.,.36,0.],dtype=torch.float64),atol=1e-9)


def test_physical_parameters_receive_finite_gradients_and_bake_matches():
    learned,points = fixture()
    model = PhysicalJoints(learned,points)
    loss = sum((dq_apply(*model.transform(j),x)-x-.1).square().mean() for j,x in points.items())
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.bake(learned)
    for j,x in points.items():
        assert torch.allclose(dq_apply(*model.transform(j),x),dq_apply(*learned.transform(j),x),atol=1e-9)
