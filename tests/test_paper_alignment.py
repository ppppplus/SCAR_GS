from types import SimpleNamespace
import json
import math
import numpy as np
import pytest
import torch
from scargs.config import SCARConfig
from scargs.geometry import make_dq, axis_quaternion, dq_apply
from scargs.dq_warmup import fit_dq_joint
from scargs.system import SCARSystem
from scargs.vlm import GeminiVerifier


def cloud(n=40):
    rng = np.random.default_rng(12)
    return {'xyz':rng.random((n, 3)).astype(np.float32), 'rgb':rng.random((n, 3)).astype(np.float32),
            'features':np.zeros((n, 6), np.float32), 'source_ids':np.full(n, -1)}


@pytest.mark.parametrize('rotate', [False, True])
def test_general_dq_discovers_motion_without_type_input(rotate):
    torch.manual_seed(12)
    torch.set_num_threads(2)
    x = torch.rand(40, 3) * torch.tensor([.7, .4, .1])
    q = axis_quaternion(torch.tensor([0., 0., 1.]), torch.tensor(math.radians(70) if rotate else 0.))
    q, d = make_dq(q, torch.zeros(3) if rotate else torch.tensor([0., .35, 0.]))
    y = dq_apply(q, d, x)
    a = torch.ones(len(x))
    cfg = SCARConfig(axis_steps=500, joint_lr=.015, chamfer_chunk=128)
    best, rows = fit_dq_joint(x, a, a, y, a, a, cfg)
    assert len(rows) == 3 and all(not row['vlm_type_used'] for row in rows)
    assert best[1] == int(rotate)
    assert (dq_apply(best[2], best[3], x)-y).norm(dim=-1).mean() < .02


def test_motion_training_samples_reach_all_candidate_points():
    cfg = SCARConfig(mode='diagnostic', device='cpu', geometry_points=8, min_part_points=4)
    model = SCARSystem(cfg, SimpleNamespace(data_fingerprint='sample'), [cloud(), cloud()])
    for bank in model.banks:
        bank.parts.fill_(0)
    for _ in range(100):
        model.samples(0, stochastic=True)
    assert all(v.all() for v in model.mobility_coverage)


def test_completion_precedes_dq_warmup(tmp_path, monkeypatch):
    import scargs.system as system
    import scargs.dq_warmup as warmup
    cfg = SCARConfig(mode='diagnostic', implementation='paper_v2', candidate_mode='object_semantic', device='cpu')
    monkeypatch.setattr(cfg, 'output_path', lambda:tmp_path)
    model = SCARSystem(cfg, SimpleNamespace(data_fingerprint='stage'), [cloud(), cloud()])
    model.candidates = [{'id':0}]
    model.candidates_ready.fill_(True)
    for b in model.banks:
        b.parts.fill_(0)
    events = []
    monkeypatch.setattr(system, 'complete_background', lambda *a:events.append('completion') or 0)
    def fit(*args):
        assert model.background_completed
        events.append('warmup')
        return (0., 0, torch.tensor([1.,0.,0.,0.]), torch.zeros(4)), []
    monkeypatch.setattr(warmup, 'fit_dq_joint', fit)
    model.prepare_stage(sum(list(cfg.stages.values())[:3]), None, model.make_optimizers())
    assert events == ['completion', 'warmup']


def test_object_vlm_returns_no_motion_parameters(monkeypatch):
    import scargs.vlm as vlm
    monkeypatch.setenv('GOOGLE_API_KEY', 'synthetic-object-key')
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self):
            return json.dumps({'candidates':[{'content':{'parts':[{'text':json.dumps({'changes':[
                {'description':'refrigerator', 'confidence':1., 'motion':'rotate', 'angle':70}]})}]}}]}).encode()
    def request(req, timeout):
        payload = json.loads(req.data)
        assert len(payload['contents'][0]['parts']) == 3
        assert 'Do not segment moving surfaces' in payload['contents'][0]['parts'][0]['text']
        return Response()
    monkeypatch.setattr(vlm.urllib.request, 'urlopen', request)
    rgb = np.zeros((10,10,3))
    assert GeminiVerifier().verify_objects(rgb, rgb) == {'changes':[{'description':'refrigerator','confidence':1.}]}


def test_semantic_selection_uses_global_ranking_without_uncalibrated_cutoff():
    from scargs.object_proposals import select_semantic_masks
    # The correct match is below 0.15 but clearly wins; unrelated geometry is rejected.
    scores = np.array([.11, .105, .05, .04])
    assert select_semantic_masks(scores, np.array([0, 1, 2])).tolist() == [0, 1]
    assert select_semantic_masks(scores, np.array([2, 3])).tolist() == []
