from types import SimpleNamespace
import json
import hashlib
from dataclasses import asdict
import numpy as np
import pytest
from scargs.config import SCARConfig
from scargs.grounding import projected_membership, fuse_regions, consensus_mask, supported_component
from scargs.vlm import GeminiVerifier


def test_projection_rejects_occluded_and_offscreen_points():
    frame = SimpleNamespace(cv_c2w=np.eye(4), K=np.diag([2, 2, 1]), width=3, height=3)
    xyz = np.array([[1, 1, 2], [1.5, 1.5, 3], [10, 10, 2], [0, 0, -1]])
    mask = np.zeros((3, 3), bool)
    mask[1, 1] = True
    selected, visible = projected_membership(xyz, frame, np.full((3, 3), 2), mask)
    assert selected.tolist() == [0]
    assert visible.tolist() == [0]


def proposal(view, points):
    ids = np.asarray(points)
    return {'view': view, 'selected': [ids, ids], 'visible': [np.arange(8), np.arange(8)]}


def test_fusion_preserves_two_instances_and_merges_partial_views():
    proposals = [proposal('a', [0, 1, 2]), proposal('a', [4, 5, 6]),
                 proposal('b', [1, 2, 3]), proposal('b', [5, 6, 7])]
    groups = fuse_regions(proposals)
    assert sorted(map(len, groups)) == [2, 2]
    assert all(len({p['view'] for p in group}) == 2 for group in groups)
    assert all(len(set(p['selected'][0][0] < 4 for p in group)) == 1 for group in groups)


def test_consensus_requires_repeated_visible_support():
    group = [proposal('a', [0, 1]), proposal('b', [0, 2]), proposal('c', [0, 1])]
    mask = consensus_mask(group, 0, 8, threshold=0.6, min_votes=2)
    assert np.flatnonzero(mask).tolist() == [0, 1]


def test_optional_grounding_preserves_old_checkpoint_fingerprint():
    cfg = SCARConfig()
    original = asdict(cfg)
    for field in ('output', 'device', 'checkpoint_every', 'candidate_mode', 'grounding_vote_fraction', 'grounding_component_filter', 'implementation', 'dq_rotation_threshold_deg'):
        original.pop(field)
    assert cfg.fingerprint() == hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
    assert SCARConfig(candidate_mode='grounded').fingerprint() != cfg.fingerprint()


@pytest.mark.parametrize('region_id, accepted', [(0, True), (999, False)])
def test_vlm_region_ids_must_exist(tmp_path, monkeypatch, region_id, accepted):
    import scargs.vlm as vlm
    monkeypatch.setenv('GOOGLE_API_KEY', 'synthetic-region-test-key')
    result = {'changes': [{'description': 'moving door', 'motion': 'rotate', 'confidence': 0.9,
                           'before_ids': [region_id], 'after_ids': [0]}]}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return json.dumps({'candidates': [{'content': {'parts': [{'text': json.dumps(result)}]}}]}).encode()

    monkeypatch.setattr(vlm.urllib.request, 'urlopen', lambda *a, **k: Response())
    rgb, ids = np.zeros((10, 10, 3)), np.zeros((10, 10), np.int32)
    verifier = GeminiVerifier(cache_dir=tmp_path)
    if accepted:
        assert verifier.verify_regions(rgb, rgb, ids, ids) == result
    else:
        rejected = verifier.verify_regions(rgb, rgb, ids, ids)
        assert rejected['changes'] == []
        assert rejected['rejected_changes'][0]['reason'] == 'before_ids: IDs absent from provided regions'
        assert verifier.verify_regions(rgb, rgb, ids, ids) == rejected


def test_component_filter_prefers_repeated_support_over_large_background():
    points = np.array([[0, 0, 0], [0.01, 0, 0], [1, 0, 0], [1.01, 0, 0], [1.02, 0, 0]])
    group = [proposal(str(i), [0, 1]) for i in range(4)] + [proposal('noise', [2, 3, 4])]
    mask = supported_component(points, np.ones(5, bool), group, 0, radius=0.03)
    assert np.flatnonzero(mask).tolist() == [0, 1]


def test_invalid_region_does_not_discard_other_valid_instances(tmp_path, monkeypatch):
    import scargs.vlm as vlm
    monkeypatch.setenv('GOOGLE_API_KEY', 'synthetic-multi-region-key')
    good = {'description': 'door', 'motion': 'rotate', 'confidence': .9,
            'before_ids': [0], 'after_ids': [0]}
    bad = dict(good, description='unlocalized drawer', before_ids=[])

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return json.dumps({'candidates': [{'content': {'parts': [
                {'text': json.dumps({'changes': [bad, good]})}]}}]}).encode()

    monkeypatch.setattr(vlm.urllib.request, 'urlopen', lambda *a, **k: Response())
    result = GeminiVerifier(cache_dir=tmp_path).verify_regions(
        np.zeros((10, 10, 3)), np.zeros((10, 10, 3)),
        np.zeros((10, 10), np.int32), np.zeros((10, 10), np.int32))
    assert result['changes'] == [good]
    assert result['rejected_changes'] == [{'description': 'unlocalized drawer',
                                          'reason': 'before_ids: missing or empty ID list'}]
