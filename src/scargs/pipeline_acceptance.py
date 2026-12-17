"""Independent GT assessment and held-out rendering acceptance for cold-start runs."""
import json
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from .pipeline import write_json, STAGES, sha256
from .pipeline_training import load_saved
from .physical_joints import PhysicalJoints
from .geometry import dq_apply
from .rendering import render
from .evaluation import chamfer_m, changed_joint_names, joint_error, joint_reference, match_joint_regions
from .pose_control import numpy_motion
from .semantic_part_visuals import generate as generate_semantic_parts


QUALITY = {'max_axis_angle_deg':5.,'max_mean_action_error_cm':5.,'min_mean_target_psnr_db':20.}


def evaluate(root,cfg,pair):
    folder=root/'evaluate'
    folder.mkdir(exist_ok=True)
    files=[d/'gt/hinges.json' for d in pair.state_dirs]
    if not all(p.exists() for p in files):
        write_json(folder/'result.json',{'available':False,'reason':'Dataset has no joint ground truth'})
        return
    start,end=[json.loads(p.read_text()) for p in files]
    names=changed_joint_names(start,end)
    predictions=json.loads((root/'physical/export/estimated_joints.json').read_text())['joints']
    raw=torch.load(root/'reference/latest.pt',map_location='cpu',weights_only=False)['system']
    xyz=raw['banks.0.params.means'].numpy()
    labels=np.load(root/'alternating/segmentation.npz')['labels_0']
    gt=np.load(pair.state_dirs[0]/'gt/points.npy')
    masks=np.array([np.load(pair.state_dirs[0]/'gt/part_masks'/f'{n}_dynamic.npy').astype(bool) for n in names])
    distance,indices=cKDTree(gt).query(xyz)
    valid=distance<.04
    ious=np.zeros((len(predictions),len(names)))
    for i,pred in enumerate(predictions):
        p=(labels==pred['part_id'])[valid]
        for j in range(len(names)):
            t=masks[j,indices][valid]
            ious[i,j]=(p&t).sum()/max(1,(p|t).sum())
    matches=match_joint_regions(ious)
    final=torch.load(root/'physical/latest.pt',map_location='cpu',weights_only=False)['system']
    final_xyz=final['banks.0.params.means'].numpy()
    final_parts=final['banks.0.parts'].numpy()
    moving=(final_parts>=0)&(final['banks.0.params.mobility'].sigmoid().numpy()>.1)
    static_distance,static_nearest=cKDTree(gt).query(final_xyz[~moving])
    target_folder=pair.state_dirs[1]/'gt'
    target_xyz=np.load(target_folder/'points.npy')
    rows=[]
    for i,j in matches.items():
        pred=predictions[i]
        name=names[j]
        points=gt[masks[j]].astype(np.float32)
        moved=dq_apply(torch.tensor(pred['dq_real']),torch.tensor(pred['dq_dual']),torch.from_numpy(points)).numpy()
        errors=np.linalg.norm(moved-numpy_motion(points,start[name],end[name]),axis=1)
        row={'part_id':pred['part_id'],'object':name,'prediction':pred,
             'ground_truth':joint_reference(start[name],end[name]),
             'source_region_iou':float(ious[i,j]),'action_error_cm':float(errors.mean()*100),
             'action_p95_error_cm':float(np.quantile(errors,.95)*100),**joint_error(pred,start[name],end[name])}
        final_part=torch.from_numpy(final_xyz[moving&(final_parts==pred['part_id'])])
        target_part=dq_apply(torch.tensor(pred['dq_real']),torch.tensor(pred['dq_dual']),final_part).numpy()
        target_mask=np.load(target_folder/'part_masks'/f'{name}_dynamic.npy').astype(bool)
        source_folder=pair.state_dirs[0]/'gt/part_masks'
        static_mask=np.load(source_folder/f'{name}_static.npy').astype(bool)
        belong=np.load(source_folder/f'{name}_belong.npy').astype(bool)
        static_part=final_xyz[~moving][(static_distance<=.04)&belong[static_nearest]]
        row['static_chamfer_m']=chamfer_m(static_part,gt[static_mask])
        row['moving_chamfer_m']=chamfer_m(target_part,target_xyz[target_mask])
        if pred['type']=='revolute' and start[name]['type']=='RevoluteJoint':
            a=np.array(start[name]['axis'])
            a/=np.linalg.norm(a)
            p=np.array(start[name]['pivot'])
            reference=p+a*np.dot(points.mean(0)-p,a)
            b=np.array(pred['axis'])
            row['axis_distance_at_part_center_cm']=float(np.linalg.norm(np.cross(reference-np.array(pred['pivot']),b/np.linalg.norm(b)))*100)
        rows.append(row)
    missed=[n for j,n in enumerate(names) if j not in matches.values()]
    quality=(len(matches)==len(names)==len(predictions) and
             all(r['type_correct'] and r['axis_angle_deg']<=QUALITY['max_axis_angle_deg'] and
                 r['action_error_cm']<=QUALITY['max_mean_action_error_cm'] for r in rows))
    write_json(folder/'result.json',{'available':True,'GT_only_for_evaluation':True,
        'expected_joints':len(names),'predicted_joints':len(predictions),'matched_joints':len(matches),
        'ground_truth_joints':{name:joint_reference(start[name],end[name]) for name in names},
        'missed_objects':missed,'false_positive_count':len(predictions)-len(matches),
        'unmatched_predictions':[pred for i,pred in enumerate(predictions) if i not in matches],
        'source_region_ious':{'part_ids':[pred['part_id'] for pred in predictions],
                              'objects':names,'ious':ious.tolist(),'match_min_iou':.1},
        'chamfer_protocol':{'distance':'mean bidirectional Euclidean nearest-neighbor distance in meters',
                            'sampling_cap_per_cloud':10000,
                            'static':'Stationary final Gaussians whose closest GT initial point belongs to this object within 4 cm',
                            'moving':'Final assigned mobile Gaussians moved to the target and compared with the target GT dynamic mask'},
        'joint_quality_pass':quality,'quality_thresholds':QUALITY,'joints':rows})


def panel(rgb,title):
    im=Image.fromarray(np.uint8(np.clip(rgb,0,1)*255)).resize((640,360))
    draw=ImageDraw.Draw(im)
    draw.rectangle((0,0,640,24),fill='black')
    draw.text((8,7),title,fill='white')
    return im


def project(xyz,frame):
    camera=(xyz-frame.cv_c2w[:3,3])@frame.cv_c2w[:3,:3]
    uv=camera@frame.K.T
    return uv[:,:2]/np.maximum(uv[:,2:],1e-6),camera[:,2]


@torch.no_grad()
def validate(root,cfg,pair):
    folder=root/'validate'
    folder.mkdir(exist_ok=True)
    manifest=json.loads((root/'pipeline.json').read_text())
    assert all(sha256(p)==digest for p,digest in manifest['raw_inputs'].items()), 'Raw inputs changed during training'
    assert all(manifest['stages'].get(s,{}).get('status')=='complete' for s in STAGES if s!='validate')
    model=load_saved(root/'physical/latest.pt',pair,cfg.device)
    saved=torch.load(root/'physical/latest.pt',map_location=cfg.device,weights_only=False)
    meta=saved['pipeline']
    assert meta['step']==2000
    physical=PhysicalJoints(model.joints,meta['points'])
    physical.load_state_dict(meta['joint_state'])
    restore_error=max(float((dq_apply(*physical.transform(j),x)-dq_apply(*model.joints.transform(j),x)).norm(dim=-1).max())
                      for j,x in meta['points'].items())
    assert restore_error<2e-5
    assert bool(model.background_completed)
    n=meta['extra']['canonical_count_before']
    assert (model.banks[0].parts[n:]==-1).all()
    moved=model.banks[0].render_attributes(model.joints,1.,.1)['means']
    assert torch.equal(moved[n:],model.banks[0].xyz[n:])
    for row in physical.export():
        assert np.isfinite(row['axis']).all()
        if row['type']=='revolute':
            assert abs(row['axial_translation_m'])<1e-5
            pivot=torch.tensor(row['pivot'],device=cfg.device)
            assert float((dq_apply(*physical.transform(row['part_id']),pivot)-pivot).norm())<2e-5
        else:
            assert float(physical.transform(row['part_id'])[0][1:].norm())<1e-7
    audits=[json.loads(p.read_text()) for p in (root/'audits').glob('*.json')]
    assert audits and not any(a['forbidden_reads'] for a in audits)
    heldout=[]
    for state in (0,1):
        for frame in pair.selected('eval',state):
            prediction=render(model.banks[0].render_attributes(model.joints,float(state),.1),
                              frame,semantic=False,sh_degree=3)
            assert all(torch.isfinite(prediction[k]).all() for k in ['rgb','depth','alpha'])
            batch=pair.tensor_batch(frame,cfg.device)
            mse=(prediction['rgb']-batch['rgb']).square().mean()
            mae=(prediction['depth']-batch['depth']).abs()[batch['valid']].mean()
            heldout.append({'frame':frame.key,'state':state,'psnr':float(-10*torch.log10(mse)),
                            'depth_mae_cm':float(mae*100)})
            comparison=Image.new('RGB',(1280,360))
            comparison.paste(panel(batch['rgb'].cpu().numpy(),f'Observed {frame.key}'),(0,0))
            comparison.paste(panel(prediction['rgb'].cpu().numpy(),f'Cold-start result {frame.key}'),(640,0))
            comparison.save(folder/f'view_{frame.key}.png')
    # Animated estimates use actual GS rendering. Frames selected by visible predicted
    # motion support; GT masks and GT axes are not used for selecting or rendering.
    animations=[]
    for row in physical.export():
        j=row['part_id']
        points=model.banks[0].xyz[model.banks[0].parts==j]
        target=dq_apply(*physical.transform(j),points).cpu().numpy()
        scores=[]
        for frame in pair.selected('eval',1):
            uv,z=project(target,frame)
            inside=(z>.1)&(uv[:,0]>=0)&(uv[:,0]<frame.width)&(uv[:,1]>=0)&(uv[:,1]<frame.height)
            ids=np.flatnonzero(inside)
            pixels=np.rint(uv[ids]).astype(int)
            pixels[:,0]=pixels[:,0].clip(0,frame.width-1)
            pixels[:,1]=pixels[:,1].clip(0,frame.height-1)
            depth=pair.read(frame.key)['depth'][pixels[:,1],pixels[:,0]]
            scores.append((int((np.abs(depth-z[ids])<.1).sum()),frame))
        frame=max(scores,key=lambda v:v[0])[1]
        images=[]
        for progress in np.linspace(0,1,25):
            amounts={int(k):float(progress) if int(k)==j else 0. for k in torch.where(model.joints.active)[0].tolist()}
            prediction=render(model.banks[0].render_attributes(model.joints,amounts,.1),frame,semantic=False,sh_degree=3)
            quantity=(f'{row["angle_deg"]*progress:.1f} deg' if row['type']=='revolute' else f'{row["distance_m"]*progress*100:.1f} cm')
            images.append(panel(prediction['rgb'].cpu().numpy(),f'Cold start | part {j} | {quantity}'))
        gif=folder/f'part_{j}_motion.gif'
        images[0].save(gif,save_all=True,append_images=images[1:]+images[-2:0:-1],duration=80,loop=0)
        check=Image.open(gif)
        assert check.n_frames==48
        animations.append({'part_id':j,'frame':frame.key,'gif':str(gif),'frames':check.n_frames})
    averages={str(s):{k:float(np.mean([v[k] for v in heldout if v['state']==s])) for k in ['psnr','depth_mae_cm']} for s in (0,1)}
    evaluated=json.loads((root/'evaluate/result.json').read_text())
    quality=(evaluated.get('joint_quality_pass',False) and averages['1']['psnr']>=QUALITY['min_mean_target_psnr_db'])
    visualizations=generate_semantic_parts(root,cfg,pair,model)
    combined=None
    if manifest['settings']['scene'] in {'set2_all','set3_all'} and (root/'experiment.json').exists():
        from .combined_motion import generate
        combined=generate(folder,pair,model.banks[0],physical,project)
    report={'semantic_part_visualizations':str(folder/'semantic_parts/manifest.json'),
            'semantic_part_views':len(visualizations['frames']),
            'functional_pass':True,'quality_pass':quality,'quality_thresholds':QUALITY,
            'cold_start':manifest['cold_start'],'prior_scene_checkpoints':False,
            'prior_semantic_features':False,'raw_input_files_hashed':len(manifest['raw_inputs']),
            'checkpoint_and_physical_transform_max_error_m':restore_error,
            'background_added':meta['extra']['background_added'],'background_stationary':True,
            'forbidden_training_reads':0,'semantic_training_frames':len(pair.selected()),
            'stage_attempts':{s:v['attempts'] for s,v in manifest['stages'].items()},
            'heldout':heldout,'heldout_average':averages,'joint_evaluation':evaluated,'animations':animations,
            'estimated_joints':str(root/'physical/export/estimated_joints.json'),
            'scene_ply':str(root/'physical/export/scene.ply')}
    if combined is not None:
        report['combined_motion']=combined
    write_json(folder/'acceptance.json',report)
    print(json.dumps({'functional_pass':True,'quality_pass':quality,'heldout_average':averages,
                      'joints':[(r['object'],r['action_error_cm'],r['axis_angle_deg']) for r in evaluated.get('joints',[])]}),flush=True)
