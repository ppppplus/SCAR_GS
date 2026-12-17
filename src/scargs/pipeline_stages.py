"""Pipeline stage implementations; training consumes observations, never simulator truth."""
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import torch

from .pipeline import write_json, sha256
from .pipeline_training import reconstruct, load_saved, save_bundle, refine_block, alternating
from .semantics import prepare
from .automatic_motion import Visibility, features, discover, segment, complete_regions
from .paper_joints import fit_paper_joint
from .geometry import rotation_matrix, dq_translation, make_dq, dq_apply
from .export import export_model
from .physical_joints import PhysicalJoints


def atomic_npz(path, **values):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream,**values)
    temporary.replace(path)


def semantics(root,cfg,pair):
    folder=root/'semantics'
    folder.mkdir(exist_ok=True)
    # Recover only damaged files in this run's unfinished preparation stage.
    for p in sorted((folder/'raw').glob('*.npz')):
        try:
            with np.load(p) as data:
                for key in ['mask_ids','raw_features']:
                    _=data[key]
        except (ValueError, OSError, EOFError):
            p.rename(p.with_suffix('.interrupted'))
    signature=folder/'raw_signature.json'
    if signature.exists():
        try:
            json.loads(signature.read_text())
        except json.JSONDecodeError:
            signature.rename(signature.with_suffix('.interrupted'))
    reused=len(list((folder/'raw').glob('*.npz')))
    prepare(cfg,pair)
    weights=[Path(cfg.sam_checkpoint) if cfg.sam_checkpoint else Path(__file__).resolve().parents[2]/'.cache/models/sam2.1_hiera_small.pt']
    model_root=Path(__file__).resolve().parents[2]
    weights=[p if p.is_absolute() else model_root/p for p in weights]
    siglip=Path(cfg.siglip_model)
    if not siglip.is_absolute():
        siglip=model_root/siglip
    if siglip.is_dir():
        weights.extend(sorted(siglip.glob('*.safetensors')))
    write_json(folder/'provenance.json',{'pretrained_weights':{str(p):sha256(p) for p in weights},
        'raw_features_created_from_observations':len(pair.selected())-reused,
        'own_run_images_reused_after_interruption':reused,'external_feature_cache_reused':False,
        'frames':[f.key for f in pair.selected()],'GT_inputs':False})


def discover_stage(root,cfg,pair):
    import cv2
    cv2.setNumThreads(4)
    folder=root/'discovery'
    folder.mkdir(exist_ok=True)
    vis=[Visibility(pair,s) for s in (0,1)]
    feats=[[features(f,cfg,vis[1-s]) for f in pair.selected(state=s)] for s in (0,1)]
    x,y,proposals=discover(*feats,max_parts=cfg.max_joints)
    raw=torch.load(root/'reference/latest.pt',map_location='cpu',weights_only=False)['system']
    clouds=[raw[f'banks.{s}.params.means'].numpy() for s in (0,1)]
    values=dict(source=x,target=y)
    for s in (0,1):
        labels,free,surface=segment(clouds[s],clouds[1-s],vis[1-s],proposals,x,y,s)
        values.update({f'labels_{s}':labels,f'free_{s}':free,f'surface_{s}':surface})
    atomic_npz(folder/'segmentation.npz',**values)
    write_json(folder/'discovery.json',{'proposals':proposals,'matches':len(x),
        'source_checkpoint':str(root/'reference/latest.pt'),'GT_inputs':False,
        'method':'Observed depth visibility and RGB-D feature correspondences; not VLM candidate retrieval'})


def region_stage(root,cfg,pair):
    folder=root/'regions'
    folder.mkdir(exist_ok=True)
    record=json.loads((root/'discovery/discovery.json').read_text())
    data=dict(np.load(root/'discovery/segmentation.npz'))
    raw=torch.load(record['source_checkpoint'],map_location='cpu',weights_only=False)['system']
    clouds=[raw[f'banks.{s}.params.means'].numpy() for s in (0,1)]
    labels,proposals=complete_regions(clouds,[(data[f'free_{s}'],data[f'surface_{s}']) for s in (0,1)],
                                       record['proposals'],data['source'],data['target'],pair=pair,audit=record)
    if not proposals:
        raise RuntimeError('No dynamic component supported in both observations; no GT fallback')
    if max(r['part_id'] for r in proposals)>=cfg.max_joints:
        raise RuntimeError('Discovered parts exceed configured joint capacity')
    for s in (0,1):
        data[f'labels_{s}']=labels[s]
    atomic_npz(folder/'segmentation.npz',**data)
    record.update(proposals=proposals,dynamic_counts=[[int((labels[s]==r['part_id']).sum()) for r in proposals] for s in (0,1)])
    write_json(folder/'discovery.json',record)


def initialize_stage(root,cfg,pair):
    if (root/'experiment.json').exists():
        from .semantic_frontend import apply
        apply(root,cfg,pair)
    from scipy.spatial.transform import Rotation
    from .planar_motion import select_planar_motion
    folder=root/'joint_init'
    folder.mkdir(exist_ok=True)
    model=load_saved(root/'reference/latest.pt',pair,cfg.device)
    model.cfg=replace(model.cfg,output=str(folder))
    model.sh_degree=3
    region_folder=root/'semantic_frontend' if (root/'experiment.json').exists() else root/'regions'
    record=json.loads((region_folder/'discovery.json').read_text())
    data=np.load(region_folder/'segmentation.npz')
    with torch.no_grad():
        model.joints.active.fill_(False)
        for s,bank in enumerate(model.banks):
            bank.parts.copy_(torch.tensor(data[f'labels_{s}'],device=cfg.device))
            bank.params['mobility'].fill_(-20)
            bank.params['mobility'][bank.parts>=0]=20
        model.candidates=[{'id':r['part_id'],'description':r.get('semantic_description',f'automatic motion {r["part_id"]}')} for r in record['proposals']]
        model.candidates_ready.fill_(True)
        model.reference_matched.fill_(True)
        model.joints_ready.fill_(True)
    typed=[]
    for row in record['proposals']:
        j=row['part_id']
        if row['initialization']=='features':
            xyzw=Rotation.from_matrix(row['R']).as_quat()
            q=torch.tensor(xyzw[[3,0,1,2]],dtype=torch.float32,device=cfg.device)
            q,d=make_dq(q,q.new_tensor(row['t']))
            with torch.no_grad():
                model.joints.real[j].copy_(q)
                model.joints.dual[j].copy_(d)
                model.joints.active[j]=True
            if row['model']=='translation':
                typed.append(j)
        else:
            values=[]
            for bank in model.banks:
                x=bank.xyz[bank.parts==j].detach()
                values.extend([x,torch.ones(len(x),device=cfg.device)])
            best,candidates=fit_paper_joint(*values,replace(cfg,axis_steps=1000,joint_lr=.005))
            q,d=best[2:]
            r,t,audit=select_planar_motion(values[0].cpu().numpy(),values[2].cpu().numpy(),
                rotation_matrix(q).cpu().numpy(),dq_translation(q,d).cpu().numpy(),data['source'],data['target'])
            if audit['reason']=='no_dominant_faces':
                from .observed_faces import compare_depth_support
                depth=compare_depth_support(pair,values[0].cpu().numpy(),values[2].cpu().numpy(),
                                            r,t,data['source'],data['target'])
                audit['observed_faces']=depth
                if depth['decision']!='keep_base':
                    accepted=depth[depth['decision']]
                    r,t=np.asarray(accepted['R']),np.asarray(accepted['t'])
                    audit.update(selected='observed_depth_edge',reason=accepted['reason'])
            row['planar_motion']=audit
            if audit['selected']!='warmup':
                xyzw=Rotation.from_matrix(r).as_quat()
                q,d=make_dq(q.new_tensor(xyzw[[3,0,1,2]]),q.new_tensor(t))
            with torch.no_grad():
                model.joints.real[j].copy_(q)
                model.joints.dual[j].copy_(d)
                model.joints.active[j]=True
            write_json(folder/f'warmup_{j}.json',candidates)
            q,d=model.joints.transform(j)
            row.update(R=rotation_matrix(q).detach().cpu().tolist(),t=dq_translation(q,d).detach().cpu().tolist())
        print(f'initialized joint {j}: {row["initialization"]}',flush=True)
    write_json(folder/'initialization.json',{'proposals':record['proposals'],'typed_parts':typed,'GT_inputs':False})
    save_bundle(folder/'latest.pt',model,{}, {'complete':True,'stage':'joint_init'})


def physical_stage(root,cfg,pair):
    model,meta=refine_block(root,cfg,pair,root/'physical',root/'alternating/latest.pt',2000,
                            'physical',(257,242),physical=True)
    joints=PhysicalJoints(model.joints,meta['points'])
    joints.load_state_dict(meta['joint_state'])
    joints.bake(model.joints)
    export_model(model,root/'physical/export')
    write_json(root/'physical/export/estimated_joints.json',{'GT_inputs':False,
        'coordinate_frame':'original dataset world','joints':joints.export(),
        'joint_limits':'unknown; two states only constrain the observed movement'})
    trajectories=[]
    for j,x in meta['points'].items():
        point=x[(x-x.mean(0)).norm(dim=-1).argmax()]
        trajectories.append({'part_id':j,'canonical_point':point.cpu().tolist(),
            'progress':np.linspace(0,1,41).tolist(),
            'points_world_m':[dq_apply(*joints.transform(j,float(a)),point).detach().cpu().tolist() for a in np.linspace(0,1,41)]})
    write_json(root/'physical/export/trajectories.json',trajectories)


def dispatch(root,cfg,pair,stage):
    if stage=='semantics':
        semantics(root,cfg,pair)
    elif stage in {'reconstruct','reference'}:
        reconstruct(root,cfg,pair,int(stage=='reference'))
    elif stage=='discovery':
        discover_stage(root,cfg,pair)
    elif stage=='regions':
        region_stage(root,cfg,pair)
    elif stage=='joint_init':
        initialize_stage(root,cfg,pair)
    elif stage=='joint_train':
        refine_block(root,cfg,pair,root/'joint_train',root/'joint_init/latest.pt',3000,'joint_train',(57,42))
    elif stage=='alternating':
        alternating(root,cfg,pair)
    elif stage=='physical':
        physical_stage(root,cfg,pair)
    else:
        from .pipeline_acceptance import evaluate, validate
        (evaluate if stage=='evaluate' else validate)(root,cfg,pair)
