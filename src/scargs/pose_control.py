"""GT-pose initialization controls. Joint truth is explicitly authorized for initialization."""
import math
import numpy as np
import torch
from .geometry import axis_quaternion, make_dq, qapply, dq_apply, qmul, qconj
from .evaluation import joint_reference, joint_error
from .rendering import render, photometric_loss


def numpy_motion(points, start, end):
    """Independent Rodrigues reference, without using the DQ transformation implementation."""
    axis=np.asarray(start['axis'],dtype=np.float64)
    axis=axis/np.linalg.norm(axis)
    delta=end['position']-start['position']
    if start['type']=='RevoluteJoint':
        a,b,c=axis
        cross=np.array([[0,-c,b],[c,0,-a],[-b,a,0]])
        R=np.eye(3)+math.sin(delta)*cross+(1-math.cos(delta))*(cross@cross)
        pivot=np.asarray(start['pivot'])
        return (np.asarray(points)-pivot)@R.T+pivot
    return np.asarray(points)+axis*delta


def reference_dq(start, end, device='cpu'):
    truth=joint_reference(start,end)
    axis=torch.tensor(truth['axis'],dtype=torch.float32,device=device)
    axis=axis/axis.norm()
    if truth['type']=='revolute':
        q=axis_quaternion(axis,axis.new_tensor(truth['angle_rad']))
        pivot=axis.new_tensor(truth['pivot'])
        q,d=make_dq(q,pivot-qapply(q,pivot))
    else:
        q,d=make_dq(axis.new_tensor([1.,0.,0.,0.]),axis*truth['signed_distance_m'])
    return q,d,truth


@torch.no_grad()
def initialize_gt_pose(model, start, end):
    references=[]
    model.joints.active.fill_(False)
    for part,name in enumerate(model.cfg.gt_objects):
        q,d,truth=reference_dq(start[name],end[name],model.device)
        model.joints.real[part].copy_(q)
        model.joints.dual[part].copy_(d)
        model.joints.types[part]=int(truth['type']=='revolute')
        model.joints.active[part]=True
        bank=model.banks[0]
        x=bank.xyz[(bank.parts==part)&(bank.mobile>.1)].detach().clone()
        target=torch.tensor(numpy_motion(x.cpu().numpy(),start[name],end[name]),dtype=x.dtype,device=x.device)
        error=float((dq_apply(q,d,x)-target).norm(dim=-1).max())
        if error>2e-5:
            raise RuntimeError(f'GT DQ and independent Rodrigues transform disagree: {error}')
        references.append({'part_id':part,'object':name,'x':x,'target':target,'q':q,'d':d,
                           'start':start[name],'end':end[name],'truth':truth,'initial_max_error_m':error})
    model.joints_ready.fill_(True)
    model.sh_degree=3
    return references


def configure_control(model, mode):
    if mode not in {'joints_only','joint_gaussians'}:
        raise ValueError('Unknown refinement control')
    for bank_id,bank in enumerate(model.banks):
        for name,p in bank.params.items():
            p.requires_grad_(mode=='joint_gaussians' and bank_id==0 and name not in {'features','mobility'})
    for p in model.joints.parameters():
        p.requires_grad_(True)


def control_loss(model,pair,frame):
    attrs=model.banks[0].render_attributes(model.joints,1.0,.1)
    pred=render(attrs,frame,semantic=False,sh_degree=3)
    return photometric_loss(pred,pair.tensor_batch(frame,model.device),model.cfg)


@torch.no_grad()
def pose_metrics(model,refs,details=False):
    exported={p['part_id']:p for p in model.joints.export()} if details else {}
    rows=[]
    for ref in refs:
        j=ref['part_id']
        q,d=model.joints.transform(j)
        errors=(dq_apply(q,d,ref['x'])-ref['target']).norm(dim=-1)
        relative=qmul(q,qconj(ref['q']))
        row={'object':ref['object'],'part_id':j,'motion_action_mean_error_m':float(errors.mean()),
             'motion_action_p95_error_m':float(torch.quantile(errors,.95)),
             'rotation_matrix_error_deg':float(torch.rad2deg(2*torch.atan2(relative[1:].norm(),relative[0].abs()))),
             'raw_real_norm':float(model.joints.real[j].norm()),'raw_dual_norm':float(model.joints.dual[j].norm())}
        if details:
            row.update(prediction=exported[j],ground_truth=ref['truth'],**joint_error(exported[j],ref['start'],ref['end']))
        rows.append(row)
    return rows


@torch.no_grad()
def mean_render_loss(model,pair,frames):
    rows=[{k:float(v) for k,v in control_loss(model,pair,f).items()} for f in frames]
    mean={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    mean['total']=sum(mean.values())
    return mean


def initial_gradient_probe(model,pair,frames,refs):
    """Check actual full-training-set loss around GT; restore parameters exactly afterwards."""
    configure_control(model,'joints_only')
    params=[model.joints.real,model.joints.dual]
    saved=[p.detach().clone() for p in params]
    for p in params:
        p.grad=None
    baseline=0.
    for frame in frames:
        loss=sum(control_loss(model,pair,frame).values())/len(frames)
        baseline+=float(loss.detach())
        loss.backward()
    norm=torch.sqrt(sum(p.grad.square().sum() for p in params))
    if not torch.isfinite(norm) or norm<=0:
        raise RuntimeError('Invalid or zero gradient at the GT starting pose')
    directions=[-p.grad.detach()/norm for p in params]
    trials=[]
    try:
        for eps in (1e-5,1e-4,1e-3):
            losses={}
            for sign in (1,-1):
                with torch.no_grad():
                    for p,value,direction in zip(params,saved,directions):
                        p.copy_(value+sign*eps*direction)
                losses[sign]=mean_render_loss(model,pair,frames)['total']
                if sign==1:
                    action=pose_metrics(model,refs)
            trials.append({'parameter_step_l2':eps,'descent_loss':losses[1], 'opposite_loss':losses[-1],
                           'central_directional_derivative':(losses[1]-losses[-1])/(2*eps),
                           'autograd_directional_derivative':-float(norm),'descent_pose_errors':action})
    finally:
        with torch.no_grad():
            for p,value in zip(params,saved):
                p.copy_(value)
                p.grad=None
    return {'baseline_full_train_loss':baseline,'gradient_norm':float(norm),'trials':trials,
            'parameters_restored_exactly':all(torch.equal(p,v) for p,v in zip(params,saved)),
            'note':'Directional checks are local finite differences of a piecewise differentiable rasterizer; no GT regularizer is added.'}
