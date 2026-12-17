"""Experimental two-state GS training and observed-match constraints, without joint GT."""
import torch
from .geometry import dq_apply
from .rendering import render,photometric_loss
from .stable_refine import cauchy_depth,refinement_loss,CenteredPose


VARIANTS=('joint_gaussians','appearance_only','two_state','two_state_matches')


def configure(model,variant):
    if variant not in VARIANTS:
        raise ValueError('Unknown observation refinement variant')
    for i,bank in enumerate(model.banks):
        for name,p in bank.params.items():
            p.requires_grad_(i==0 and (name in {'colors','sh_rest'} if variant=='appearance_only' else name not in {'features','mobility'}))
    for p in model.joints.parameters():
        p.requires_grad_(False)


def source_loss(model,cache,frame):
    # Canonical state uses no joint transform, so it constrains GS geometry, not joint pose directly.
    attrs=model.banks[0].render_attributes(None)
    pred=render(attrs,frame,semantic=False,sh_degree=3)
    batch=cache.tensor_batch(frame,model.device)
    losses=photometric_loss(pred,batch,model.cfg)
    valid=batch['valid']&torch.isfinite(pred['depth'])
    residual=pred['depth'][valid]-batch['depth'][valid]
    losses['depth']=(cauchy_depth(residual).mean() if len(residual) else pred['depth'].sum()*0)*model.cfg.depth_weight
    return {f'source_{k}':v for k,v in losses.items()}


def match_loss(joints,correspondences):
    if not correspondences:
        return next(joints.parameters()).sum()*0
    values=[]
    for j,(x,y) in correspondences.items():
        residual=(dq_apply(*joints.transform(j),x)-y).norm(dim=-1)
        values.append(cauchy_depth(residual,.02).mean())
    return torch.stack(values).mean()


def losses(model,cache,target_frame,source_frame,joints,variant,correspondences):
    result=refinement_loss(model,cache,target_frame,joints,robust=True)[0]
    if variant in {'two_state','two_state_matches'}:
        result.update(source_loss(model,cache,source_frame))
    if variant=='two_state_matches':
        result['observed_matches']=match_loss(joints,correspondences)
    return result


class ObservationTypedPose(CenteredPose):
    """Keep an accepted observed translation hypothesis exactly translation-only."""
    def __init__(self,joints,points,translation_parts):
        super().__init__(joints,points)
        mask=torch.zeros_like(self.active)
        for j in translation_parts:
            if self.base_q[j,1:].norm()>1e-7:
                raise ValueError('Pure translation refinement requires a translation initializer')
            mask[j]=True
        self.register_buffer('translation_only',mask)

    def transform(self,j,progress=1.0):
        if self.translation_only[j]:
            if progress!=1.0:
                raise ValueError('Bake to standard DQ before trajectory rendering')
            from .geometry import make_dq
            return make_dq(self.base_q[j],self.base_t[j]+self.translation[j])
        return super().transform(j,progress)
