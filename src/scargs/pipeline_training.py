"""Resumable training blocks used by the unified main pipeline."""
from dataclasses import asdict, replace
import json
import random
import numpy as np
import torch

from .pipeline import write_json, maybe_pause
from .config import SCARConfig
from .cli import model_from_state
from .system import SCARSystem, restore_checkpoint
from .rendering import render, photometric_loss
from .observation_refine import configure, losses, ObservationTypedPose
from .physical_joints import PhysicalJoints
from .background_completion import merge_static_background, frozen_static_mask
from .stable_refine import limit_motion_step, refinement_loss
from .geometry import rotation_matrix, dq_translation
from .alternating_motion import ObservedSurface, update_membership


def rng_state():
    return {'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
            'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(blob):
    random.setstate(blob['python_rng'])
    np.random.set_state(blob['numpy_rng'])
    torch.set_rng_state(blob['torch_rng'].cpu())
    if blob['cuda_rng'] is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in blob['cuda_rng']])


def save_bundle(path, model, optimizers, metadata):
    path.parent.mkdir(parents=True,exist_ok=True)
    blob = {'system':model.state_dict(),'config':asdict(model.cfg),
            'optimizers':{k:o.state_dict() for k,o in optimizers.items()},
            'pipeline':metadata,**rng_state()}
    temp = path.with_suffix('.tmp')
    torch.save(blob,temp)
    temp.replace(path)


def load_saved(path, pair, device):
    raw = torch.load(path,map_location='cpu',weights_only=False)
    cfg = replace(SCARConfig(**raw['config']), device=device)
    state = raw['system']
    if cfg.cache != pair.cfg.cache:
        # A verified prefix can be copied into an isolated run at a new cache path.
        extra = state['_extra_state']
        if extra['config_fingerprint'] != cfg.fingerprint():
            raise ValueError('Checkpoint config differs from its stored fingerprint')
        cfg = replace(cfg, cache=pair.cfg.cache)
        state['_extra_state'] = {**extra, 'config_fingerprint':cfg.fingerprint()}
    return model_from_state(cfg, pair, state)


class CachedObservations:
    def __init__(self,pair,device):
        self.batches={f.key:pair.tensor_batch(f,device) for f in pair.selected()}

    def tensor_batch(self,frame,device):
        return self.batches[frame.key]


@torch.no_grad()
def score(model, cache, frames):
    return float(np.mean([float(sum(refinement_loss(model,cache,f,model.joints,robust=True)[0].values()))
                          for f in frames]))


def reconstruct(root,cfg,pair,state):
    stage = 'reference' if state else 'reconstruct'
    folder = root/stage
    folder.mkdir(exist_ok=True)
    latest = folder/'latest.pt'
    count = cfg.stages[stage]
    offset = cfg.stages['reconstruct'] if state else 0
    if latest.exists():
        model=load_saved(latest,pair,cfg.device)
        opts=restore_checkpoint(latest,model)
        start=int(model.completed_step)+1-offset
    else:
        model=(load_saved(root/'reconstruct/latest.pt',pair,cfg.device) if state else SCARSystem(cfg,pair))
        model.cfg=replace(cfg,output=str(folder))
        opts=model.make_optimizers()
        if state:
            restore_rng(torch.load(root/'reconstruct/latest.pt',map_location=cfg.device,weights_only=False))
        start=0
    for i,bank in enumerate(model.banks):
        for name,p in bank.params.items():
            p.requires_grad_(i==state and name!='mobility')
    for p in model.joints.parameters():
        p.requires_grad_(False)
    frames=pair.selected(state=state)
    for local in range(start,count):
        for opt in opts.values():
            opt.zero_grad(set_to_none=True)
        frame=frames[random.randrange(len(frames))]
        model.sh_degree=min(3,local//1000)
        bank=model.banks[state]
        prediction=render(bank.render_attributes(),frame,semantic=True,sh_degree=model.sh_degree)
        batch=pair.tensor_batch(frame,model.device)
        features,mask=model.target_features(frame)
        components=photometric_loss(prediction,batch,cfg,features,mask)
        total=sum(components.values())
        if not torch.isfinite(total):
            raise RuntimeError('Nonfinite semantic reconstruction loss')
        total.backward()
        for opt in opts.values():
            opt.step()
        model.last_render=(bank,prediction['info'])
        model.after_step(offset+local,opts)
        if (local+1)%cfg.checkpoint_every==0 or local+1==count:
            save_bundle(latest,model,opts,{'step':local+1,'stage':stage,'GT_inputs':False})
            print(f'{stage}: {local+1}/{count}, loss={float(total.detach()):.6f}',flush=True)
            maybe_pause(stage,local+1)
    write_json(folder/'result.json',{'completed':True,'state':state,'steps':count,
               'gaussians':[len(b.xyz) for b in model.banks],
               'semantic_GS':True,'VLM_calls':0,
               'method':'Independent RGB-depth-semantic GS loss; motion localization follows reconstruction',
               'resumed_from_update':start,'GT_inputs':False})


def correspondence_data(root,device):
    record=json.loads((root/'joint_init/initialization.json').read_text())
    data=np.load(root/'regions/segmentation.npz')
    matches={}
    tracks={}
    for row in record['proposals']:
        if row['initialization']=='features':
            tracks[row['part_id']]=tuple(data[k][row['inlier_indices']] for k in ['source','target'])
            matches[row['part_id']]=tuple(torch.tensor(x,dtype=torch.float32,device=device) for x in tracks[row['part_id']])
    return record,matches,tracks


def refine_block(root,cfg,pair,folder,source,steps,stage,seeds,step_offset=0,prepare=None,physical=False):
    """Checkpoint model, pose parameterization, Adam moments and RNG together."""
    folder.mkdir(parents=True,exist_ok=True)
    initial_path,latest=folder/'initial.pt',folder/'latest.pt'
    record,matches,_=correspondence_data(root,cfg.device)
    if not initial_path.exists():
        model=load_saved(source,pair,cfg.device)
        model.cfg=replace(model.cfg,output=str(folder),joint_lr=.0001)
        model.sh_degree=3
        extra={} if prepare is None else prepare(model)
        n=len(model.banks[0].xyz)
        if physical:
            completion=merge_static_background(model,cfg.static_threshold)
            write_json(folder/'background_completion.json',completion)
            extra.update(canonical_count_before=n,background_added=completion['added_gaussians'])
        points={j:model.banks[0].xyz[model.banks[0].parts==j].detach().clone()
                for j in torch.where(model.joints.active)[0].tolist()}
        if not points:
            raise RuntimeError('No active joint to refine; no ground-truth fallback')
        joints=PhysicalJoints(model.joints,points) if physical else ObservationTypedPose(model.joints,points,record['typed_parts'])
        joints.bake(model.joints)
        meta={'step':0,'stage':stage,'points':points,'joint_state':joints.state_dict(),
              'history':[],'max_point_step_m':0.,'source':str(source),'extra':extra,
              'global_offset':int(model.completed_step)+1}
        save_bundle(initial_path,model,{},meta)
        del model,joints
    initial=torch.load(initial_path,map_location=cfg.device,weights_only=False)
    raw=torch.load(latest if latest.exists() else initial_path,map_location=cfg.device,weights_only=False)
    model=load_saved(latest if latest.exists() else initial_path,pair,cfg.device)
    configure(model,'two_state_matches')
    meta=raw['pipeline']
    points=meta['points']
    joints=PhysicalJoints(model.joints,points) if physical else ObservationTypedPose(model.joints,points,record['typed_parts'])
    joints.load_state_dict(meta['joint_state'])
    opts={'joint':torch.optim.Adam(joints.parameters(),lr=.0001,eps=1e-15),
          'gaussians':torch.optim.Adam([p for b in model.banks for p in b.parameters() if p.requires_grad],
                                      lr=cfg.geometry_lr,eps=1e-15)}
    if raw['optimizers']:
        for k,opt in opts.items():
            opt.load_state_dict(raw['optimizers'][k])
    restore_rng(raw)
    start=meta['step']
    frozen=(frozen_static_mask(model.banks[0],meta['extra']['canonical_count_before'],True)
            if physical else model.banks[0].parts<0)
    cache=CachedObservations(pair,cfg.device)
    sources=random.Random(seeds[0]).choices(pair.selected(state=0),k=steps+step_offset)[step_offset:]
    targets=random.Random(seeds[1]).choices(pair.selected(state=1),k=steps+step_offset)[step_offset:]
    for index in range(start,steps):
        for opt in opts.values():
            opt.zero_grad(set_to_none=True)
        total=sum(losses(model,cache,targets[index],sources[index],joints,'two_state_matches',matches).values())
        if not torch.isfinite(total):
            raise RuntimeError('Nonfinite joint training objective')
        total.backward()
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in joints.parameters()):
            raise RuntimeError('Nonfinite joint gradients')
        previous=[p.detach().clone() for p in joints.parameters()]
        opts['joint'].step()
        meta['max_point_step_m']=max(meta['max_point_step_m'],limit_motion_step(joints,points,previous)['max_point_step_m'])
        for p in model.banks[0].params.values():
            if p.grad is not None:
                p.grad[frozen]=0
        opts['gaussians'].step()
        if (index+1)%100==0 or index+1==steps:
            joints.bake(model.joints)
            meta.update(step=index+1,joint_state=joints.state_dict())
            model.completed_step.fill_(meta['global_offset']+index)
            if (index+1)%500==0 or index+1==steps:
                meta['history'].append({'step':index+1,
                    'target_loss':score(model,cache,pair.selected(state=1)),
                    'joints':joints.export() if physical else model.joints.export()})
            save_bundle(latest,model,opts,meta)
            print(f'{stage}: {step_offset+index+1}, sampled loss {float(total.detach()):.6f}',flush=True)
            maybe_pause(stage,step_offset+index+1)
    if physical and 'axis_check' not in meta['extra']:
        from .axis_observations import check_physical_axes
        init_system=torch.load(root/'joint_init/latest.pt',map_location='cpu',weights_only=False,mmap=True)['system']
        checks=check_physical_axes(init_system,pair,joints,matches)
        meta['extra']['axis_check']=checks
        if any(row['selected']!='physical' for row in checks):
            joints.bake(model.joints)
            meta['joint_state']=joints.state_dict()
            meta['extra']['before_axis_check']=meta['history'][-1]
            meta['history'][-1]={'step':steps,'target_loss':score(model,cache,pair.selected(state=1)),
                                 'joints':joints.export()}
        save_bundle(latest,model,opts,meta)
    for k,v in model.banks[0].params.items():
        assert torch.equal(v[frozen],initial['system']['banks.0.params.'+k][frozen])
        assert torch.equal(model.banks[1].params[k],initial['system']['banks.1.params.'+k])
    assert all(torch.equal(b.parts,initial['system'][f'banks.{s}.parts']) for s,b in enumerate(model.banks))
    for key in ['features','mobility']:
        assert torch.equal(model.banks[0].params[key],initial['system']['banks.0.params.'+key])
    write_json(folder/'result.json',{'completed':True,'steps':steps,'resumed_from_update':start,
               'max_point_step_m':meta['max_point_step_m'],'static_frozen':not physical,
               'original_static_frozen':True,'new_background_trainable':physical,
               'reference_frozen':True,'membership_frozen':True,'GT_inputs':False,
               'physical':physical,'history':meta['history'],'extra':meta['extra']})
    return model,meta


def alternating(root,cfg,pair):
    folder=root/'alternating'
    folder.mkdir(exist_ok=True)
    source=root/'joint_train/latest.pt'
    original=load_saved(source,pair,cfg.device)
    original_clouds=[b.xyz.detach().cpu().numpy().copy() for b in original.banks]
    original_labels=[b.parts.cpu().numpy().copy() for b in original.banks]
    del original
    _,_,tracks=correspondence_data(root,cfg.device)
    surfaces=[ObservedSurface(pair,s) for s in [0,1]]
    cache=CachedObservations(pair,cfg.device)
    settings=json.loads((root/'pipeline.json').read_text())['settings']
    history=[]
    for r in range(settings['alternating_rounds']):
        round_folder=folder/f'round_{r+1}'
        finished=round_folder/'accepted.pt'
        if finished.exists():
            model=load_saved(finished,pair,cfg.device)
            row=json.loads((round_folder/'decision.json').read_text())
        else:
            def prepare(model):
                before=score(model,cache,pair.selected(state=1))
                transforms={}
                for j in torch.where(model.joints.active)[0].tolist():
                    q,d=model.joints.transform(j)
                    transforms[j]=(rotation_matrix(q).detach().cpu().numpy(),dq_translation(q,d).detach().cpu().numpy())
                changes=[]
                with torch.no_grad():
                    for state,bank in enumerate(model.banks):
                        labels,probability,change=update_membership(bank.xyz.detach().cpu().numpy(),bank.parts.cpu().numpy(),
                            original_clouds,original_labels,surfaces,transforms,state,tracks)
                        changes.append(change)
                        bank.parts.copy_(torch.tensor(labels,device=cfg.device))
                        bank.params['mobility'].copy_(torch.logit(torch.tensor(probability,dtype=torch.float32,device=cfg.device).clamp(.001,.999)))
                support=all(int((model.banks[0].parts==j).sum())>=30 for j in transforms)
                if not support:
                    raise RuntimeError('Membership update removed required joint support')
                return {'before_target_loss':before,'changes':changes}
            model,meta=refine_block(root,cfg,pair,round_folder,source,settings['steps_per_round'],
                                    'alternating',(157,142),r*settings['steps_per_round'],prepare=prepare)
            after=score(model,cache,pair.selected(state=1))
            accepted=after<=meta['extra']['before_target_loss']+1e-8
            if not accepted:
                end_step=int(model.completed_step)
                model=load_saved(source,pair,cfg.device)
                model.completed_step.fill_(end_step)
            row={'round':r+1,'accepted':accepted,'trial_target_loss':after,**meta['extra']}
            write_json(round_folder/'decision.json',row)
            save_bundle(finished,model,{},row)
        history.append(row)
        source=finished
        print(f'alternating round {r+1}: accepted={row["accepted"]}',flush=True)
    save_bundle(folder/'latest.pt',model,{}, {'complete':True,'rounds':len(history)})
    np.savez_compressed(folder/'segmentation.npz',**{f'labels_{s}':b.parts.cpu().numpy() for s,b in enumerate(model.banks)})
    write_json(folder/'result.json',{'completed':True,'history':history,'GT_inputs':False})
