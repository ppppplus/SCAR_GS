"""Paper object proposals: normals -> semantic masks -> VLM description -> 3D semantic query."""
import math
import json
from collections import Counter
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from .data import depth_normals, backproject
from .rendering import render
from .semantics import SemanticEncoder, load_compressor
from .grounding import projected_membership, support_overlap
from .vlm import GeminiVerifier


def select_semantic_masks(scores, eligible, margin=.01):
    """Keep geometric proposals near the global semantic optimum in this image.

    Raw SigLIP cosine is not a calibrated confidence: fixed 0.15 rejected
    correctly ranked refrigerator/oven matches. Cross-view support still gates proposals.
    """
    if not len(eligible):
        return np.asarray(eligible, dtype=int)
    return eligible[scores[eligible] >= scores.max() - margin]


def fuse_object_proposals(proposals):
    groups = []
    for proposal in proposals:
        matches = [g for g in groups if proposal['view'] not in {p['view'] for p in g}
                   and max(support_overlap(proposal['support'], p['support']) for p in g) > .2]
        if matches:
            max(matches, key=lambda g:max(support_overlap(proposal['support'], p['support']) for p in g)).append(proposal)
        else:
            groups.append([proposal])
    return groups


@torch.no_grad()
def detect_object_proposals(system, pair, cfg):
    encoder = SemanticEncoder(cfg, sam=True)
    compressor = load_compressor(cfg)
    verifier = GeminiVerifier(cfg.vlm_model, cfg.cache_path()/'vlm_objects') if cfg.use_vlm else None
    output = cfg.output_path()/'object_proposals'
    output.mkdir(parents=True, exist_ok=True)
    target_points = system.banks[1].xyz.cpu().numpy()
    proposals, decisions = [], []
    for frame in pair.selected(state=1):
        pred = render(system.banks[0].render_attributes(), frame, sh_degree=system.sh_degree)
        before = pred['rgb'].clamp(0, 1).cpu().numpy()
        data = pair.read(frame.key)
        n0, v0 = depth_normals(pred['depth'].cpu().numpy(), frame.K)
        n1, v1 = depth_normals(data['depth'], frame.K)
        valid = v0 & v1 & (pred['alpha'].cpu().numpy() > .7)
        changed = valid & (np.clip((n0*n1).sum(-1), -1, 1) < math.cos(math.radians(cfg.normal_angle_deg)))
        raw_path = cfg.cache_path()/'raw'/f'{frame.key}.npz'
        with np.load(raw_path) as raw:
            features = raw['raw_features'].copy()
            masks = raw['full_masks'].copy() if 'full_masks' in raw else None
        if masks is None:
            # Older semantic caches did not preserve overlapping object-level masks.
            ids, features = encoder.extract(Image.fromarray(np.uint8(data['rgb']*255)))
            masks = encoder.last_masks
            np.savez_compressed(output/f'{frame.key}_full_masks.npz', masks=masks, features=features)
        eligible = np.array([i for i, mask in enumerate(masks)
                             if (mask & valid).sum() >= cfg.min_candidate_pixels
                             and (mask & changed).sum()/max(1, (mask & valid).sum()) >= cfg.change_fraction], int)
        Image.fromarray(np.uint8(changed)*255).save(output/f'{frame.key}_normal_change.png')
        if not len(eligible):
            continue
        verification = verifier.verify_objects(before, data['rgb']) if verifier else {'changes':[]}
        descriptions = [c['description'] for c in verification['changes'] if c['confidence'] >= .5]
        decisions.append({'frame':frame.key, 'normal_candidate_masks':eligible.tolist(),
                          'verification':verification, 'retained_masks':[]})
        if not verifier:
            selections = [('unverified object', eligible)]
        elif descriptions:
            scores = encoder.text_features(descriptions) @ torch.as_tensor(features, device=cfg.device).T
            scores = scores.cpu().numpy()
            selections = []
            for description, row in zip(descriptions, scores):
                chosen = (eligible[row[eligible] >= cfg.vlm_similarity]
                          if cfg.implementation == "paper_strict" else select_semantic_masks(row, eligible))
                decisions[-1].setdefault('semantic_ranking', []).append({
                    'description':description, 'global_best':float(row.max()),
                    'eligible_best':float(row[eligible].max()),
                    'criterion':'absolute_cosine' if cfg.implementation == 'paper_strict' else 'global_rank_margin',
                    'threshold':cfg.vlm_similarity if cfg.implementation == 'paper_strict' else None,
                    'margin':None if cfg.implementation == 'paper_strict' else .01})
                if len(chosen):
                    selections.append((description, chosen))
        else:
            selections = []
        xyz, depth_valid = backproject(data['depth'], frame.K, frame.cv_c2w)
        for description, chosen in selections:
            region = masks[chosen].any(0) & depth_valid
            support, _ = projected_membership(target_points, frame, data['depth'], region)
            if len(support) < cfg.min_part_points:
                continue
            points = xyz[region]
            proposals.append({'view':frame.key, 'description':description, 'support':support,
                              'features':features[chosen], 'lo':np.quantile(points, .01, axis=0),
                              'hi':np.quantile(points, .99, axis=0)})
            decisions[-1]['retained_masks'].append({'description':description,'ids':chosen.tolist()})
        (output/'decisions.json').write_text(json.dumps(decisions, indent=2))
        print(f"Object proposal {frame.key}: {len(selections)} semantically retained descriptions", flush=True)
    groups = fuse_object_proposals(proposals)
    candidates = []
    for group in sorted(groups, key=len, reverse=True):
        if len(group) < cfg.min_candidate_views:
            continue
        reference = F.normalize(torch.as_tensor(np.concatenate([p['features'] for p in group]), device=cfg.device), dim=-1)
        if cfg.implementation == "paper_strict":
            reference = F.normalize(compressor.encode(reference), dim=-1)
        lo = torch.as_tensor(np.min([p['lo'] for p in group], axis=0)-cfg.spatial_link, device=cfg.device)
        hi = torch.as_tensor(np.max([p['hi'] for p in group], axis=0)+cfg.spatial_link, device=cfg.device)
        assigned = []
        for bank in system.banks:
            # Query the semantic field in the original feature space, not arbitrary latent cosine.
            similarities = []
            for low in bank.params['features'].split(4096):
                decoded = low if cfg.compression == 'none' or cfg.implementation == "paper_strict" else compressor.decoder(low)
                similarities.append((F.normalize(decoded, dim=-1) @ reference.T).amax(-1))
            similarity = torch.cat(similarities)
            assigned.append((similarity >= cfg.semantic_similarity) & (bank.xyz >= lo).all(-1)
                            & (bank.xyz <= hi).all(-1) & (bank.parts < 0))
        if min(int(m.sum()) for m in assigned) < cfg.min_part_points:
            continue
        if len(candidates) >= cfg.max_joints:
            raise RuntimeError('Object proposals exceed max_joints')
        j = len(candidates)
        for bank, mask in zip(system.banks, assigned):
            bank.parts[mask] = j
            bank.params['mobility'][mask] = 0
        candidates.append({'id':j, 'mode':'paper', 'proposal_level':'object',
                           'description':Counter(p['description'] for p in group).most_common(1)[0][0],
                           'views':sorted(p['view'] for p in group),
                           'center':system.banks[0].xyz[assigned[0]].mean(0).cpu().tolist(),
                           'point_counts':[int(m.sum()) for m in assigned],
                           'feature':system.banks[0].params['features'][assigned[0]].mean(0).cpu().tolist(),
                           **({'query_features':reference.cpu().tolist(), 'query_bounds':[lo.cpu().tolist(),hi.cpu().tolist()]}
                              if cfg.implementation == "paper_strict" else {})})
    (output/'summary.json').write_text(json.dumps({'proposals':len(proposals), 'groups':len(groups),
                                                 'object_candidates':len(candidates), 'vlm_motion_used':False}, indent=2))
    del encoder, compressor
    torch.cuda.empty_cache()
    if not candidates:
        raise RuntimeError('No verified object candidates; inspect normal/semantic proposals. No GT fallback.')
    return candidates
