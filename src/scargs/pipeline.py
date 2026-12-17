"""One-command main pipeline, with isolated artifacts and resumable stages."""
import argparse
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .config import ROOT, SCARConfig, SCENES

STAGES = ('semantics', 'reconstruct', 'reference', 'discovery', 'regions',
          'joint_init', 'joint_train', 'alternating', 'physical', 'evaluate', 'validate')


class PipelinePaused(Exception):
    pass


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_digests():
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted((ROOT / 'src/scargs').rglob('*.py'))}


def artifacts(folder):
    return {str(p.relative_to(folder)):sha256(p) for p in sorted(folder.rglob('*'))
            if p.is_file() and p.suffix != '.tmp'}


def verify_artifacts(folder, recorded):
    if not recorded:
        raise RuntimeError('Completed stage has no recorded artifacts')
    for name, digest in recorded.items():
        p = folder/name
        if not p.is_file() or sha256(p) != digest:
            raise RuntimeError(f'Completed artifact missing or changed: {p}')


def validated_root(value):
    root = Path(value).expanduser()
    root = (ROOT/root).resolve() if not root.is_absolute() else root.resolve()
    if not root.is_relative_to(ROOT/'outputs') or root == ROOT/'outputs':
        raise ValueError('A pipeline run must have its own directory under scargs/outputs/')
    return root


def check_resume(manifest, settings, data_fingerprint):
    if fingerprint(manifest['settings']) != fingerprint(settings):
        raise ValueError('Resume settings differ; use the original options or a new run directory')
    if manifest['data_fingerprint'] != data_fingerprint:
        raise ValueError('Dataset changed since this run began')


def observation_paths(pair):
    paths = {str(p.resolve()) for f in pair.frames for p in (f.rgb_path, f.depth_path)}
    return paths | {str((d/'transforms_train.json').resolve()) for d in pair.state_dirs}


def verify_resume_inputs(root, manifest, settings, pair):
    if manifest['raw_inputs'].keys() != observation_paths(pair):
        raise ValueError('Dataset observation paths changed since this run began')
    for name, digest in manifest['raw_inputs'].items():
        if sha256(name) != digest:
            raise ValueError(f'Raw observation changed: {name}')
    if manifest['data_fingerprint'] != pair.data_fingerprint:
        # A new run can see stale mount timestamps before feature preparation starts.
        # Reconcile only if both the byte hashes and the completed stage's identity agree.
        completed = manifest['stages'].get('semantics', {})
        cache_manifest = root/'semantics/manifest.json'
        if (completed.get('status') == 'complete' and cache_manifest.is_file() and
                sha256(cache_manifest) == completed['artifacts'].get('manifest.json') and
                json.loads(cache_manifest.read_text())['data'] == pair.data_fingerprint):
            manifest['data_fingerprint_reconciled'] = {
                'previous':manifest['data_fingerprint'], 'verified':pair.data_fingerprint,
                'verified_raw_files':len(manifest['raw_inputs']),
            }
            manifest['data_fingerprint'] = pair.data_fingerprint
    check_resume(manifest, settings, pair.data_fingerprint)


class InputAudit:
    """Python file audit; native-library I/O is not an OS sandbox."""
    def __init__(self, root, dataset):
        self.root, self.dataset = root.resolve(), dataset.resolve()
        self.observations, self.blocked = set(), []

    def __call__(self, event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode = args[1] if len(args)>1 else None
        if isinstance(mode, str) and not any(c in mode for c in 'r+'):
            return
        bad = ('gt' in path.parts or 'id_masks' in path.parts or 'prim_id_masks' in path.parts
               or path.name in {'id2obj.json', 'id2prim.json', 'obj_states.json'})
        bad |= ((path.is_relative_to(ROOT/'outputs') or path.is_relative_to(ROOT/'cache'))
                and not path.is_relative_to(self.root))
        # A fresh worktree must not train on scene artifacts from the checkout it forked.
        if path.is_relative_to(ROOT.parent) and not path.is_relative_to(ROOT):
            parts = path.relative_to(ROOT.parent).parts
            if len(parts) >= 2 and parts[1] in {'outputs', 'cache'}:
                bad = True
        if bad:
            self.blocked.append(str(path))
            raise RuntimeError(f'Forbidden training input: {path}')
        if path.is_relative_to(self.dataset) and path.suffix in {'.png','.jpg','.jpeg'}:
            self.observations.add(str(path))

    def report(self):
        return {'forbidden_reads':self.blocked,'observations_opened_in_python':sorted(self.observations),
                'boundary':'Python audit hooks, not OS isolation; OpenCV native reads follow declared frame paths'}


def maybe_pause(stage, step):
    value = os.environ.get('SCARGS_PIPELINE_PAUSE')
    if value:
        selected, number = value.split(':')
        if selected==stage and step>=int(number):
            raise PipelinePaused(f'Paused {stage} at committed update {step}')


def worker(root, stage):
    import torch
    from .data import ScenePair
    cfg = SCARConfig.load(root/'config.json')
    torch.set_num_threads(4)
    pair = ScenePair(cfg)
    audit = None
    if stage not in {'evaluate','validate'}:
        audit = InputAudit(root, cfg.path('dataset'))
        sys.addaudithook(audit)
    try:
        from .pipeline_stages import dispatch
        dispatch(root, cfg, pair, stage)
    finally:
        if audit is not None:
            write_json(root/'audits'/f'{stage}_{time.time_ns()}.json',audit.report())
        if torch.cuda.is_initialized():
            mib = 1024**2
            print(f'CUDA peak allocated {torch.cuda.max_memory_allocated() / mib:.1f} MiB, '
                  f'peak PyTorch reserved {torch.cuda.max_memory_reserved() / mib:.1f} MiB', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', choices=SCENES)
    parser.add_argument('--config', help='Optional SCARConfig YAML for custom input paths')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--semantic-frontend', action='store_true', help='Enable the shared semantic motion frontend for this run')
    parser.add_argument('--stop-after', choices=STAGES)
    parser.add_argument('--pause-at', help='Acceptance/debug pause after a saved update, e.g. physical:500')
    parser.add_argument('--worker', choices=STAGES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = validated_root(args.run_dir)
    if args.worker:
        try:
            worker(root,args.worker)
        except PipelinePaused as exc:
            print(str(exc),flush=True)
            raise SystemExit(75) from exc
        return
    if args.pause_at:
        stage, number = args.pause_at.split(':')
        if stage not in {'reconstruct','reference','joint_train','alternating','physical'} or int(number)<1:
            parser.error('pause-at requires a training stage and a positive update count')
    prior = json.loads((root/'pipeline.json').read_text()) if args.resume and (root/'pipeline.json').exists() else None
    args.scene = args.scene or (prior['settings']['scene'] if prior else 'fridge')
    config_path = args.config or (root/'config.json' if prior else ROOT/f'configs/paper_strict_{args.scene}.yaml')
    cfg0 = SCARConfig.load(config_path)
    if cfg0.implementation != 'paper_strict' or cfg0.mode != 'paper':
        parser.error('Main pipeline requires paper_strict semantic reconstruction configuration')
    cfg = replace(cfg0,output=str(root/'reference'),cache=str(root/'semantics'))
    settings = {'scene':args.scene,'config':asdict(cfg),'joint_train_steps':3000,
                'alternating_rounds':3,'steps_per_round':500,'physical_steps':2000,
                'method':'main geometric motion discovery + alternating memberships + background + physical joints'}
    if args.semantic_frontend or (prior and prior['settings'].get('semantic_frontend')):
        settings['semantic_frontend'] = True
    from .data import ScenePair
    pair = ScenePair(cfg)
    # Reading input metadata precedes creating or modifying the run.
    manifest_path = root/'pipeline.json'
    if root.exists() and any(root.iterdir()) and not args.resume:
        raise ValueError('Existing run: --resume is required; no output will be overwritten')
    if args.resume and not manifest_path.exists():
        raise ValueError('No pipeline manifest to resume')
    root.mkdir(parents=True,exist_ok=True)
    with (root/'pipeline.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another process owns this run') from exc
        if args.resume:
            manifest = json.loads(manifest_path.read_text())
            original_fingerprint = manifest['data_fingerprint']
            verify_resume_inputs(root,manifest,settings,pair)
            if manifest['data_fingerprint'] != original_fingerprint:
                write_json(manifest_path,manifest)
                print(f'{args.scene}: reconciled metadata fingerprint after verifying raw inputs',flush=True)
        else:
            inputs = {path:sha256(path) for path in sorted(observation_paths(pair))}
            manifest = {'version':1,'settings':settings,'data_fingerprint':pair.data_fingerprint,
                        'raw_inputs':inputs,'created_at':time.time(),'stages':{},'status':'created',
                        'cold_start':True,'prior_scene_checkpoints':False,'prior_semantic_features':False,
                        'pretrained_weights_reused':True,'GT_only_in_evaluation':True}
            write_json(root/'config.json',asdict(cfg))
            write_json(manifest_path,manifest)
        if settings.get('semantic_frontend'):
            write_json(root/'experiment.json', {'variant':'semantic_frontend'})
        env = os.environ.copy()
        if args.pause_at:
            env['SCARGS_PIPELINE_PAUSE'] = args.pause_at
        else:
            env.pop('SCARGS_PIPELINE_PAUSE',None)
        for stage in STAGES:
            previous = manifest['stages'].get(stage,{})
            if previous.get('status')=='complete':
                verify_artifacts(root/stage,previous['artifacts'])
                print(f'{args.scene}: verified completed {stage}; skipped',flush=True)
            else:
                attempt = previous.get('attempts',0)+1
                manifest['stages'][stage] = {'status':'running','attempts':attempt,'started_at':time.time(),
                    'source_sha256':source_digests()}
                manifest['status'] = 'running'
                write_json(manifest_path,manifest)
                logs = root/'logs'
                logs.mkdir(exist_ok=True)
                print(f'{args.scene}: starting {stage} (attempt {attempt})',flush=True)
                command = [sys.executable,str(ROOT/'scripts/run_main_pipeline.py'),
                           '--run-dir',str(root),'--worker',stage]
                with (logs/f'{stage}_{attempt}.log').open('w') as stream:
                    child = subprocess.Popen(command,env=env,stdout=stream,stderr=subprocess.STDOUT)
                    try:
                        code = child.wait()
                    except KeyboardInterrupt:
                        child.send_signal(signal.SIGINT)
                        child.wait()
                        code = 130
                entry = manifest['stages'][stage]
                entry.update(finished_at=time.time(),exit_code=code)
                if code:
                    entry['status'] = 'paused' if code==75 else 'failed'
                    manifest['status'] = entry['status']
                    write_json(manifest_path,manifest)
                    if code==75:
                        print(f'Checkpoint saved; resume with --resume: {root}',flush=True)
                        return
                    raise RuntimeError(f'{stage} failed ({code}); see {logs/f"{stage}_{attempt}.log"}')
                entry.update(status='complete',artifacts=artifacts(root/stage))
                if not entry['artifacts']:
                    raise RuntimeError(f'{stage} emitted no artifacts')
                write_json(manifest_path,manifest)
                print(f'{args.scene}: completed {stage}',flush=True)
            if args.stop_after==stage:
                manifest['status']='paused_after_stage'
                write_json(manifest_path,manifest)
                return
        manifest['status']='complete'
        manifest['completed_at']=time.time()
        write_json(manifest_path,manifest)
        print(f'Pipeline complete: {root/"validate/acceptance.json"}',flush=True)
