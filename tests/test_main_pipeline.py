import json
import random
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from scargs.pipeline import (InputAudit, PipelinePaused, artifacts, check_resume,
                             maybe_pause, sha256, verify_artifacts,
                             verify_resume_inputs, write_json)
from scargs.pipeline_training import save_bundle
from scargs.system import SCARSystem, restore_checkpoint
from scargs.cli import load_model
from scargs.config import ROOT, SCARConfig


def test_completed_artifact_tampering_and_missing_file_are_rejected(tmp_path):
    path=tmp_path/'result.json'
    write_json(path,{'value':1})
    recorded=artifacts(tmp_path)
    verify_artifacts(tmp_path,recorded)
    write_json(path,{'value':2})
    with pytest.raises(RuntimeError,match='changed'):
        verify_artifacts(tmp_path,recorded)
    path.unlink()
    with pytest.raises(RuntimeError,match='missing'):
        verify_artifacts(tmp_path,recorded)


def test_resume_rejects_changed_data_or_budget():
    settings={'steps':2000}
    manifest={'settings':settings,'data_fingerprint':'a'}
    check_resume(manifest,settings,'a')
    with pytest.raises(ValueError,match='settings'):
        check_resume(manifest,{'steps':2001},'a')
    with pytest.raises(ValueError,match='Dataset'):
        check_resume(manifest,settings,'b')


def test_resume_reconciles_metadata_only_after_verifying_content_and_stage(tmp_path):
    image=tmp_path/'image.png';image.write_bytes(b'image')
    depth=tmp_path/'depth.png';depth.write_bytes(b'depth')
    poses=tmp_path/'transforms_train.json';poses.write_text('{}')
    pair=SimpleNamespace(frames=[SimpleNamespace(rgb_path=image,depth_path=depth)],
                         state_dirs=[tmp_path],data_fingerprint='from-stage')
    cache=tmp_path/'semantics/manifest.json'
    write_json(cache,{'data':pair.data_fingerprint})
    manifest={'settings':{},'data_fingerprint':'from-controller',
              'stages':{'semantics':{'status':'complete','artifacts':artifacts(cache.parent)}},
              'raw_inputs':{str(path):sha256(path) for path in [image,depth,poses]}}
    verify_resume_inputs(tmp_path,manifest,{},pair)
    assert manifest['data_fingerprint']==pair.data_fingerprint
    assert manifest['data_fingerprint_reconciled']['verified_raw_files']==3
    image.write_bytes(b'tampered')
    with pytest.raises(ValueError,match='Raw observation changed'):
        verify_resume_inputs(tmp_path,manifest,{},pair)


def test_input_audit_blocks_gt_old_checkpoints_and_symlink_escape(tmp_path):
    root=ROOT/'outputs/unit_pipeline_isolation'
    audit=InputAudit(root,ROOT.parent/'dataset')
    for path in [ROOT.parent/'dataset/init/gt/points.npy',
                 ROOT.parent/'dataset/init/id_masks/0000.png',
                 ROOT/'outputs/old_scene/latest.pt',
                 ROOT/'cache/old_scene/compressor.pt']:
        with pytest.raises(RuntimeError,match='Forbidden'):
            audit('open',(str(path),'r',0))
    audit('open',(str(root/'reference/latest.pt'),'r',0))
    link=tmp_path/'escape'
    link.symlink_to(ROOT/'outputs/old_scene')
    with pytest.raises(RuntimeError,match='Forbidden'):
        audit('open',(str(link/'latest.pt'),'r',0))
    assert len(audit.report()['forbidden_reads'])==5


def test_pause_targets_only_requested_committed_stage(monkeypatch):
    monkeypatch.setenv('SCARGS_PIPELINE_PAUSE','physical:500')
    maybe_pause('joint_train',1000)
    maybe_pause('physical',499)
    with pytest.raises(PipelinePaused):
        maybe_pause('physical',500)


def test_audit_isolates_sibling_worktrees_and_allows_only_pinned_weights():
    audit = InputAudit(ROOT/'outputs/new_run', ROOT.parent/'dataset')
    other = ROOT.parent/'previous_experiment'
    for path in (other/'outputs/run/physical/latest.pt', other/'cache/openclip_model.pt'):
        with pytest.raises(RuntimeError, match='Forbidden'):
            audit('open', (str(path), 'rb', 0))
    pretrained = ROOT/'checkpoints/open_clip_model.safetensors'
    audit('open', (str(pretrained), 'rb', 0))


def fixture():
    cfg=SCARConfig(mode='diagnostic',device='cpu',densify_every=0)
    pair=SimpleNamespace(data_fingerprint='unit-pair')
    rng=np.random.default_rng(9)
    cloud={'xyz':rng.random((6,3)).astype(np.float32),
           'rgb':np.full((6,3),.4,np.float32),'features':np.zeros((6,6),np.float32),
           'source_ids':np.arange(6)}
    return cfg,pair,[cloud,cloud]


def update(model,opts):
    for opt in opts.values():
        opt.zero_grad()
    noise=torch.randn_like(model.banks[0].xyz)+random.random()+np.random.random()
    loss=(model.banks[0].xyz-noise).square().sum()
    loss.backward()
    for opt in opts.values():
        opt.step()


def test_checkpoint_resume_matches_uninterrupted_parameters_and_adam(tmp_path):
    cfg,pair,clouds=fixture()
    model=SCARSystem(cfg,pair,clouds)
    opts=model.make_optimizers()
    for _ in range(2):
        update(model,opts)
    checkpoint=tmp_path/'latest.pt'
    save_bundle(checkpoint,model,opts,{'step':2,'joint_state':{'offset':torch.zeros(3)}})
    for _ in range(2):
        update(model,opts)
    expected=model.banks[0].xyz.detach().clone()
    expected_moment=opts['gaussians'].state[model.banks[0].xyz]['exp_avg'].clone()
    restored=load_model(cfg,pair,checkpoint)
    resumed_opts=restore_checkpoint(checkpoint,restored)
    for _ in range(2):
        update(restored,resumed_opts)
    assert torch.equal(restored.banks[0].xyz,expected)
    assert torch.equal(resumed_opts['gaussians'].state[restored.banks[0].xyz]['exp_avg'],expected_moment)
    raw=torch.load(checkpoint,weights_only=False)
    assert raw['pipeline']['step']==2
    assert torch.equal(raw['pipeline']['joint_state']['offset'],torch.zeros(3))


def test_atomic_manifest_is_complete_json(tmp_path):
    path=tmp_path/'pipeline.json'
    write_json(path,{'status':'running'})
    write_json(path,{'status':'complete','stages':{'physical':{'step':2000}}})
    assert json.loads(path.read_text())['stages']['physical']['step']==2000
    assert not list(tmp_path.glob('*.tmp'))


def test_resume_settings_survive_json_tuple_list_roundtrip():
    from dataclasses import asdict
    settings={'config':asdict(SCARConfig()),'steps':2000}
    manifest=json.loads(json.dumps({'settings':settings,'data_fingerprint':'data'}))
    check_resume(manifest,settings,'data')


def test_existing_cli_dispatches_pipeline_options(monkeypatch):
    import sys
    import scargs.cli as cli
    import scargs.pipeline as pipeline
    received=[]
    monkeypatch.setattr(sys,'argv',['scargs','pipeline','--run-dir','outputs/test','--resume'])
    monkeypatch.setattr(pipeline,'main',lambda: received.extend(sys.argv[1:]))
    cli.main()
    assert received==['--run-dir','outputs/test','--resume']


def test_physical_pose_buffers_and_optimizer_resume_exactly(tmp_path):
    from scargs.geometry import axis_quaternion, make_dq, qapply, dq_apply
    from scargs.physical_joints import PhysicalJoints
    from scargs.pipeline_training import restore_rng
    cfg,pair,clouds=fixture()
    model=SCARSystem(cfg,pair,clouds)
    points={0:model.banks[0].xyz.detach().clone()}
    with torch.no_grad():
        axis=torch.tensor([0.,0.,1.])
        q=axis_quaternion(axis,torch.tensor(.7))
        pivot=torch.tensor([.2,.3,.1])
        model.joints.real[0],model.joints.dual[0]=make_dq(q,pivot-qapply(q,pivot))
        model.joints.active[0]=True
    joints=PhysicalJoints(model.joints,points)
    opt=torch.optim.Adam(joints.parameters(),lr=.001)
    def step(pose,optimizer):
        optimizer.zero_grad()
        target=points[0]+torch.randn_like(points[0])*.01
        loss=(dq_apply(*pose.transform(0),points[0])-target).square().sum()
        loss.backward()
        optimizer.step()
    for _ in range(2):
        step(joints,opt)
    joints.bake(model.joints)
    checkpoint=tmp_path/'physical.pt'
    save_bundle(checkpoint,model,{'joint':opt},{'step':2,'points':points,'joint_state':joints.state_dict()})
    for _ in range(2):
        step(joints,opt)
    expected={k:v.detach().clone() for k,v in joints.state_dict().items()}
    raw=torch.load(checkpoint,weights_only=False)
    restored=load_model(cfg,pair,checkpoint)
    pose=PhysicalJoints(restored.joints,raw['pipeline']['points'])
    pose.load_state_dict(raw['pipeline']['joint_state'])
    optimizer=torch.optim.Adam(pose.parameters(),lr=.001)
    optimizer.load_state_dict(raw['optimizers']['joint'])
    restore_rng(raw)
    for _ in range(2):
        step(pose,optimizer)
    assert all(torch.equal(v,expected[k]) for k,v in pose.state_dict().items())
