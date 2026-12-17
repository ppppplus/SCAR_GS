"""Pre-joint semantics: independent same-state fields, no articulated correspondence."""
import json
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial import cKDTree
from .pipeline import write_json,sha256
from .pipeline_training import load_saved
from .semantics import SemanticEncoder
from .automatic_motion import moving_evidence
from .pipeline_stages import atomic_npz

# The two drawer instances use the same family. Geometry distinguishes the instances.
PART_NAMES=['a refrigerator door','an oven door','a kitchen drawer','a microwave door','a dishwasher door']
PARTS=[f'a photo of {name}' for name in PART_NAMES]
OBJECTS=['a refrigerator','a stove with an oven','a kitchen cabinet','a microwave','a dishwasher']
NEGATIVES=['a wall','a floor','a ceiling','a countertop','a table','a chair','a kitchen sink']


def visible_pixels(xyz,frame,depth):
 camera=(xyz-frame.cv_c2w[:3,3])@frame.cv_c2w[:3,:3]
 projected=camera@frame.K.T;uv=projected[:,:2]/np.maximum(projected[:,2:],1e-6)
 inside=(camera[:,2]>.1)&(uv[:,0]>=0)&(uv[:,0]<frame.width-.5)&(uv[:,1]>=0)&(uv[:,1]<frame.height-.5)
 ids=np.flatnonzero(inside);pixels=np.rint(uv[ids]).astype(int)
 ok=(depth[pixels[:,1],pixels[:,0]]>0)&(np.abs(depth[pixels[:,1],pixels[:,0]]-camera[ids,2])<=.04)
 return ids[ok],pixels[ok]


@torch.no_grad()
def build_fields(root,cfg,pair):
 from pathlib import Path
 import official_clip
 from official_clip import encoder,count_renderer,count_frame
 out=root/'semantic_frontend';out.mkdir(exist_ok=True)
 model=load_saved(root/'reference/latest.pt',pair,cfg.device)
 assert not bool(model.joints.active.any()), 'Front-end must run before joint initialization'
 attrs=[b.render_attributes() for b in model.banks]
 sig=SemanticEncoder(cfg,sam=False)
 text=sig.text_features(PARTS);neg=sig.text_features(NEGATIVES+OBJECTS+PART_NAMES)
 sig_text=text.detach().clone();sig_neg=neg.detach().clone();del sig
 clip,crop=encoder();count=count_renderer()
 clip_text=F.normalize(clip.model.encode_text(clip.tokenizer(OBJECTS).cuda()).float(),dim=-1)
 neutral=F.normalize(clip.neg_embeds.float(),dim=-1)
 for state in [0,1]:
  path=out/f'field_{state}.pt'
  if path.exists():continue
  n=len(attrs[state]['means']);xyz=attrs[state]['means'].cpu().numpy()
  sig_sum=torch.zeros(n,768,device=cfg.device);sig_count=torch.zeros(n,device=cfg.device)
  clip_sum=torch.zeros(n,512,device=cfg.device);clip_count=torch.zeros(n,device=cfg.device)
  for number,frame in enumerate(pair.selected(state=state)):
   with np.load(cfg.cache_path()/'raw'/f'{frame.key}.npz') as raw:
    ids=raw['mask_ids'];full=raw['full_masks'];features=F.normalize(torch.tensor(raw['raw_features'],device=cfg.device),dim=-1)
   data=pair.read(frame.key);indices,pixels=visible_pixels(xyz,frame,data['depth'])
   region=ids[pixels[:,1],pixels[:,0]];valid=region>=0;indices=torch.tensor(indices[valid],device=cfg.device)
   sig_sum.index_add_(0,indices,features[region[valid]]);sig_count[indices]+=1
   rgb=np.uint8(np.clip(data['rgb'],0,1)*255);tiles=[]
   for mask in full:
    y,x=np.where(mask);bbox=[int(x.min()),int(y.min()),int(x.max()-x.min()+1),int(y.max()-y.min()+1)]
    tile=crop[0]({'segmentation':mask,'bbox':bbox},rgb);tiles.append(cv2.resize(crop[1](tile),(224,224)))
   regional=[]
   for start in range(0,len(tiles),32):
    batch=torch.tensor(np.stack(tiles[start:start+32]),device=cfg.device).permute(0,3,1,2).float()/255
    regional.append(F.normalize(clip.encode_image(batch).float(),dim=-1))
   regional=torch.cat(regional)
   pred=count_frame(count,attrs[state],frame)
   valid=torch.tensor(ids>=0,device=cfg.device)
   weights,selection=pred['per_pixel_gaussian_contributions'][valid].topk(45,dim=-1)
   rays=pred['per_pixel_gaussian_ids'][valid].long().gather(1,selection)
   regions=torch.tensor(ids,device=cfg.device)[valid][:,None].expand_as(rays)
   keep=(rays>=0)&(weights>0);rays,weights,regions=rays[keep],weights[keep],regions[keep]
   allocation=torch.zeros(n,len(regional),device=cfg.device)
   allocation.index_put_((rays,regions),weights,accumulate=True)
   clip_sum+=allocation@regional;clip_count[rays.unique()]+=1
   if (number+1)%10==0:print('pre-joint semantic field',state,number+1,flush=True)
  sig_field=F.normalize(sig_sum,dim=-1);positive=sig_field@sig_text.T;negative=sig_field@sig_neg.T
  # Only competing families' object and part names are negative for this query.
  margins=[]
  for i in range(len(PARTS)):
   own={len(NEGATIVES)+i,len(NEGATIVES)+len(OBJECTS)+i}
   competitors=[j for j in range(negative.shape[1]) if j not in own]
   margins.append(positive[:,i]-negative[:,competitors].max(-1).values)
  margins=torch.stack(margins,-1)
  margins=torch.where(((sig_count>=2)&(attrs[state]['opacities']>=.1))[:,None]&(positive>=.1),margins,-1.)
  clip_field=F.normalize(clip_sum,dim=-1)
  relevance=torch.sigmoid(10*(clip_field@clip_text.T-(clip_field@neutral.T).max(-1).values[:,None]))
  relevance=torch.where(((clip_count>=2)&(attrs[state]['opacities']>=.1))[:,None],relevance,-1.)
  temporary=path.with_suffix('.tmp')
  torch.save({'siglip_features':sig_field.cpu(),'siglip_count':sig_count.cpu(),'part_margin':margins.cpu(),'part_absolute':positive.cpu(),'clip_features':clip_field.cpu(),'clip_count':clip_count.cpu(),'object_relevance':relevance.cpu()},temporary)
  temporary.replace(path)
 clip_inputs = [Path(official_clip.__file__), official_clip.WEIGHTS,
                official_clip.OFFICIAL/'preprocessing.py', official_clip.OFFICIAL/'gaussian_renderer/__init__.py']
 write_json(out/'fields.json',{'queries':PARTS,'objects':OBJECTS,'part_names':PART_NAMES,'background_negatives':NEGATIVES,'independent_states':True,'uses_joint_transforms':False,'source_checkpoint':str(root/'reference/latest.pt'),'source_sha256':sha256(root/'reference/latest.pt'),'siglip_support_views':2,'clip_topk':45,'GT_inputs':False,
                              'clip_inputs_sha256':{str(path):sha256(path) for path in clip_inputs}})


def _semantic_support(field):
    margins = np.asarray(field['part_margin'])
    if margins.shape[1] > 1:
        runner_up = np.partition(margins, -2, axis=1)[:, -2:-1]
    else:
        runner_up = -np.inf
    distinct = (margins >= .02) & (margins >= runner_up + .005)
    # Field construction already requires two views. Demand an additional view
    # for local or unilateral repair. Older score-only callers cannot verify it.
    views = np.asarray(field.get('siglip_count', np.zeros(len(margins))))
    return distinct, distinct & (views[:, None] >= 3)


def _classify_region(part, labels, margins, objects, confirmed, moving):
    sizes, counts, scores, strong_counts, winners = [], [], [], [], []
    moving_counts = []
    ambiguous = False
    for s in (0, 1):
        region = labels[s] == part
        size = int(region.sum())
        votes = (margins[s][region] >= .02).sum(axis=0)
        score = (votes + .1 * (objects[s][region] >= .5).sum(axis=0)) / max(1, size)
        eligible = (votes >= 30) & (score >= .05)
        winner = -1
        if eligible.any():
            winner = int(np.where(eligible, votes, -1).argmax())
            competitors = np.delete(votes, winner)
            ambiguous |= votes[winner] < 2 * competitors.max(initial=0)
        sizes.append(size)
        counts.append(votes)
        scores.append(score)
        strong_counts.append(confirmed[s][region].sum(axis=0))
        moving_counts.append(confirmed[s][region & moving[s]].sum(axis=0))
        winners.append(winner)

    supported = [s for s in (0, 1) if winners[s] >= 0]
    strong_states = [s for s in supported if strong_counts[s][winners[s]] >= max(30, .05 * sizes[s])]
    family, mode, reason = -1, 'none', None
    if ambiguous:
        reason = 'competing_families_within_state'
    elif len(supported) == 2 and winners[0] != winners[1]:
        reason = 'conflicting_state_families'
    elif len(supported) == 2:
        family, mode = winners[0], 'both_states'
    elif supported:
        s = supported[0]
        winner = winners[s]
        weak_counts = strong_counts[1-s]
        contrary = np.delete(weak_counts, winner).max(initial=0)
        if contrary >= 3 and contrary > 2 * weak_counts[winner]:
            reason = 'conflicting_state_families'
        elif not sizes[1-s]:
            reason = 'no_observed_counterpart'
        elif s not in strong_states:
            reason = 'insufficient_multiview_part_support'
        elif moving_counts[s][winner] >= 3:
            family, mode = winner, 'single_state'
        else:
            reason = 'no_reliable_local_seeds'
    else:
        reason = 'insufficient_part_support'

    combined = np.minimum(*scores)
    combined[np.minimum(*counts) < 30] = -1  # Original two-state score for audit consumers.
    return {'part_id': part, 'semantic_family': family, 'part_query': PARTS[family] if family >= 0 else None,
            'support_mode': mode, 'fallback_reason': reason, 'supported_states': supported,
            'both_state_support_counts': np.asarray(counts).tolist(), 'scores': combined.tolist(),
            'region_sizes': sizes, 'state_scores': np.asarray(scores).tolist(),
            'strong_states': strong_states, 'multiview_distinct_counts': np.asarray(strong_counts).tolist(),
            'moving_multiview_counts': np.asarray(moving_counts).tolist(), 'assignment': []}


def _region_claims(state, row, identity, clouds, labels, evidence, margins, distinct, confirmed, static_distance):
    """Return point IDs, costs and the last evidence gate reached for this proposal."""
    empty = np.empty(0, dtype=int), np.empty(0)
    family, part = identity['semantic_family'], row['part_id']
    if family < 0:
        return *empty, identity['fallback_reason']
    if state not in identity['supported_states']:
        return *empty, 'unsupported_state'
    xyz, original = clouds[state], labels[state]
    free, surface = evidence[state]
    moving = moving_evidence(free, surface)
    geometry = row['initialization'] == 'geometry'
    local = geometry or identity['support_mode'] == 'single_state'
    if row['initialization'] not in ('geometry', 'features'):
        return *empty, 'unknown_initialization'

    seeds = original == part
    if local:
        # In the absence of two-state text or a feature pose, only expand an
        # observed moving patch. Never transfer the label into the weak state.
        if state not in identity['strong_states']:
            return *empty, 'insufficient_multiview_part_support'
        seeds &= confirmed[state][:, family] & moving
        candidates = confirmed[state][:, family] & (original < 0)
    else:
        candidates = distinct[state][:, family]
    if not seeds.any():
        return *empty, 'no_reliable_local_seeds'
    ids = np.flatnonzero(candidates)
    if not len(ids):
        return *empty, 'no_semantic_candidates'
    # For local growth, one isolated seed should not be sufficient. The third
    # neighbor distance is infinite when fewer than three seeds are available.
    neighbors = 3 if local else 1
    proximity = cKDTree(xyz[seeds]).query(xyz[ids], k=[neighbors])[0][:, 0]
    eligible = proximity < (.055 if local else .25)
    if local:
        competitors = (original >= 0) & (original != part)
        if competitors.any():
            separation = cKDTree(xyz[competitors]).query(xyz[ids])[0]
            eligible &= proximity + .005 < separation
        if not eligible.any():
            return *empty, 'no_unambiguous_neighborhood'

    other = 1 - state
    if geometry:
        # A centroid offset for textureless components is not a measured pose.
        # One free ray alone is insufficient unless the other cloud also clears
        # the static position; unseen/occluded points provide no free evidence.
        eligible &= moving[ids] | ((free[ids] >= 1) & (surface[ids] == 0) & (static_distance[ids] > .04))
        cost = proximity
    else:
        r, t = np.asarray(row['R']), np.asarray(row['t'])
        shifted = xyz[ids] @ r.T + t if state == 0 else (xyz[ids] - t) @ r
        # Without two-state text, the transformed point must reach this same
        # proposal's observed region, not just an arbitrary nearby surface.
        counterpart = labels[other] == part if local else margins[other][:, family] >= .02
        if not counterpart.any():
            return *empty, 'no_observed_counterpart'
        match = cKDTree(clouds[other][counterpart]).query(shifted)[0]
        destination = cKDTree(clouds[other]).query(shifted)[0]
        eligible &= (match < .055) & (np.linalg.norm(shifted - xyz[ids], axis=1) > .005)
        eligible &= moving[ids] | ((static_distance[ids] - destination > .008) & (surface[ids] <= free[ids]))
        if local:
            eligible &= moving_evidence(free[ids], surface[ids], minimum=1)
        cost = destination + .03 * proximity - .1 * margins[state][ids, family]
    return ids[eligible], cost[eligible], 'eligible' if eligible.any() else 'insufficient_motion_support'


def assign_regions(clouds,labels,fields,evidence,proposals,source,target):
    """Refine existing IDs with independently observed semantics and RGB-D motion evidence."""
    margins = [np.asarray(f['part_margin']) for f in fields]
    objects = [np.asarray(f['object_relevance']) for f in fields]
    distinct, confirmed = zip(*(_semantic_support(f) for f in fields))
    moving = [moving_evidence(*state_evidence) for state_evidence in evidence]
    rows = [_classify_region(row['part_id'], labels, margins, objects, confirmed, moving) for row in proposals]
    result, changes = [], []
    for state, xyz in enumerate(clouds):
        original = labels[state]
        new = original.copy()
        best = np.full(len(xyz), np.inf)
        second = best.copy()
        geometry_claim = np.zeros(len(xyz), dtype=bool)
        feature_claim = np.zeros(len(xyz), dtype=bool)
        static_distance = cKDTree(clouds[1-state]).query(xyz)[0]
        protected = np.zeros(len(xyz), dtype=bool)
        protected_seeds = 0
        for row, identity in zip(proposals, rows):
            ids, cost, reason = _region_claims(state, row, identity, clouds, labels, evidence, margins,
                                               distinct, confirmed, static_distance)
            identity['assignment'].append({'state': state, 'reason': reason, 'eligible_points': len(ids)})
            if row['initialization'] == 'geometry':
                geometry_claim[ids] = True
            else:
                feature_claim[ids] = True
            wins = cost < best[ids]
            second[ids] = np.minimum(second[ids], np.maximum(best[ids], cost))
            new[ids[wins]] = row['part_id']
            best[ids[wins]] = cost[wins]
            seed_counts = row.get('region_support', {}).get('protected_seed_counts')
            if seed_counts is not None and seed_counts[state] > 0:
                # Region completion retains seed counts but not the individual
                # seed indices. Freeze its whole track to preserve every seed.
                protected |= original == row['part_id']
                protected_seeds += int(seed_counts[state])
            elif len(row['inlier_indices']):
                anchors = (source if state == 0 else target)[row['inlier_indices']]
                owned = np.flatnonzero(original == row['part_id'])
                protected[owned] = cKDTree(anchors).query(xyz[owned])[0] < .025
                protected_seeds += int(protected[owned].sum())
        # Within 5 mm of a competing assignment's cost, keep the geometric ID.
        ambiguous = (geometry_claim & feature_claim) | (np.isfinite(second) & (second <= best + .005))
        new[ambiguous | protected] = original[ambiguous | protected]
        for identity in rows:
            gained = (new == identity['part_id']) & (original != new)
            identity['assignment'][state]['added_dynamic'] = int((gained & (original < 0)).sum())
            identity['assignment'][state]['switched_in'] = int((gained & (original >= 0)).sum())
        changes.append({'state': state, 'added_dynamic': int(((original < 0) & (new >= 0)).sum()),
                        'switched_part': int(((original >= 0) & (new >= 0) & (new != original)).sum()),
                        'removed_dynamic': int(((original >= 0) & (new < 0)).sum()),
                        'protected_seeds': protected_seeds, 'protected_region_points': int(protected.sum()),
                        'ambiguous_claims': int(ambiguous.sum())})
        result.append(new)
    return result, {'classified_proposals': rows, 'changes': changes}


def apply(root,cfg,pair):
 out=root/'semantic_frontend';out.mkdir(exist_ok=True)
 if (out/'applied.json').exists():return
 build_fields(root,cfg,pair)
 path=root/'regions/segmentation.npz';data=dict(np.load(path))
 record=json.loads((root/'regions/discovery.json').read_text())
 raw=torch.load(root/'reference/latest.pt',map_location='cpu',weights_only=False)['system']
 clouds=[raw[f'banks.{s}.params.means'].numpy() for s in [0,1]]
 fields=[torch.load(out/f'field_{s}.pt',map_location='cpu',weights_only=True) for s in [0,1]]
 labels=[data[f'labels_{s}'] for s in [0,1]]
 changed,audit=assign_regions(clouds,labels,fields,[(data[f'free_{s}'],data[f'surface_{s}']) for s in [0,1]],record['proposals'],data['source'],data['target'])
 atomic_npz(out/'baseline_regions.npz',**data)
 for s in [0,1]:data[f'labels_{s}']=changed[s]
 atomic_npz(out/'segmentation.npz',**data)
 record['semantic_frontend']=audit
 for row,identity in zip(record['proposals'],audit['classified_proposals']):
  row['semantic_family']=identity['semantic_family']
  if identity['part_query'] is not None:row['semantic_description']=identity['part_query']
 write_json(out/'discovery.json',record)
 write_json(out/'applied.json',{'GT_inputs':False,'no_final_joint_inputs':True,**audit})
 print('semantic frontend applied',audit,flush=True)
