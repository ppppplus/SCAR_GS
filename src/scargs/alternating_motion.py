"""Alternating observation-based static/part assignment and joint refinement.

These probabilities express assignment confidence, not a calibrated motion posterior.
Occluded and unsupported hypotheses do not supply negative evidence.
"""
import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit
from .automatic_motion import Visibility
from .data import backproject


class ObservedSurface(Visibility):
    def __init__(self, pair, state):
        super().__init__(pair, state)
        self.colors = [cv2.cvtColor(cv2.imread(str(f.rgb_path)), cv2.COLOR_BGR2RGB).astype(np.float32)/255
                       for f in pair.selected(state=state)]
        points = []
        for frame in pair.selected(state=state):
            batch = pair.read(frame.key)
            xyz, valid = backproject(batch['depth'], frame.K, frame.cv_c2w)
            points.append(xyz[valid])
        xyz = np.concatenate(points)
        _, ids = np.unique(np.floor(xyz/.015).astype(np.int32), axis=0, return_index=True)
        self.tree = cKDTree(xyz[ids])

    def measure(self, xyz, reference_color=None):
        free = np.zeros(len(xyz), np.int32)
        surface = np.zeros(len(xyz), np.int32)
        color = np.zeros((len(xyz), 3))
        color_error = np.zeros(len(xyz))
        for (c2w, k, depth, safe), rgb in zip(self.views, self.colors):
            cam = (xyz-c2w[:3, 3])@c2w[:3, :3]
            uv = cam@k.T
            uv = np.rint(uv[:, :2]/np.maximum(uv[:, 2:], 1e-6)).astype(int)
            h, w = depth.shape
            ids = np.flatnonzero((cam[:, 2]>.1)&(uv[:, 0]>=0)&(uv[:, 0]<w)&(uv[:, 1]>=0)&(uv[:, 1]<h))
            u, v = uv[ids].T
            z = cam[ids, 2]
            free[ids] += ((safe[v, u]>0)&(z<safe[v, u]-.035)).astype(int)
            hit = (depth[v, u]>0)&(np.abs(z-depth[v, u])<.04)
            ids, u, v = ids[hit], u[hit], v[hit]
            surface[ids] += 1
            color[ids] += rgb[v, u]
            if reference_color is not None:
                color_error[ids] += np.abs(rgb[v, u]-reference_color[ids]).mean(1)
        denom = np.maximum(surface, 1)
        distance = self.tree.query(xyz)[0]
        cost = np.minimum(distance, .12)+.04*free/np.maximum(surface+free, 1)
        if reference_color is not None:
            cost += .04*color_error/denom
        return {'cost':cost, 'surface':surface, 'free':free, 'distance':distance, 'color':color/denom[:, None]}


def choose_assignments(old, costs, supports, allowed, part_ids, locked=None):
    """Conservative reassignment: require visible motion support and an 8-mm cost gain.

A 4-mm hysteresis margin retains existing labels; unseen hypotheses preserve uncertainty.
"""
    n = len(old)
    result = old.copy()
    probability = np.where(old>=0, .95, .01)
    eligible = allowed & (supports[1:]>=1)
    motion = np.where(eligible, costs[1:], np.inf)
    winner = motion.argmin(0) if len(part_ids) else np.zeros(n, int)
    best = motion[winner, np.arange(n)] if len(part_ids) else np.full(n, np.inf)
    gain = costs[0]-best
    accept = np.isfinite(best)&(gain>.008)
    if len(part_ids):
        result[accept] = np.asarray(part_ids)[winner[accept]]
        probability[accept] = expit((gain[accept]-.008)/.01)
    # Remove only with positive visible static evidence; occlusion alone cannot remove a part.
    remove = (old>=0)&(supports[0]>=2)&np.isfinite(best)&(costs[0]+.012<best)
    result[remove] = -1
    probability[remove] = .01
    # Strongly supported current assignment stays stable around near-equal costs.
    for k, j in enumerate(part_ids):
        retain = (old==j)&eligible[k]&(costs[k+1]<=costs[0]+.004)&~accept
        result[retain] = j
        probability[retain] = np.clip(expit((costs[0, retain]-costs[k+1, retain])/.01), .11, .99)
    if locked is not None:
        keep = locked>=0
        result[keep] = locked[keep]
        probability[keep] = .99
    return result, probability


def update_membership(xyz, old, original_clouds, original_labels, surfaces, transforms, state, tracks):
    part_ids = sorted(transforms)
    own = surfaces[state]
    other = surfaces[1-state]
    roi_distance = cKDTree(original_clouds[state][original_labels[state]>=0]).query(xyz)[0]
    roi = np.flatnonzero((roi_distance<.25)|(old>=0))
    points = xyz[roi]
    own_evidence = own.measure(points)
    colors = own_evidence['color']
    base = other.measure(points, colors)
    costs = [base['cost']]
    supports = [base['surface']]
    allowed = []
    locked = np.full(len(roi), -1, int)
    for j in part_ids:
        r, t = transforms[j]
        moved = points@r.T+t if state==0 else (points-t)@r
        evidence = other.measure(moved, colors)
        source_region = original_clouds[state][original_labels[state]==j]
        target_region = original_clouds[1-state][original_labels[1-state]==j]
        close = ((cKDTree(source_region).query(points)[0]<.25)&
                 (cKDTree(target_region).query(moved)[0]<.25))
        close &= own_evidence['surface']>=1
        # Reject free-space-inconsistent movement even if an accidental single view agrees.
        close &= evidence['free']<=evidence['surface']
        costs.append(evidence['cost'])
        supports.append(evidence['surface'])
        allowed.append(close)
        if j in tracks:
            anchors = tracks[j][state]
            stable_seed = cKDTree(anchors).query(points)[0]<.025
            stable_seed &= close&(evidence['distance']<.04)
            locked[stable_seed] = j
    labels, probabilities = choose_assignments(old[roi], np.array(costs), np.array(supports), np.array(allowed), part_ids, locked)
    result = old.copy()
    probability = np.where(old>=0, .95, .01)
    result[roi], probability[roi] = labels, probabilities
    return result, probability, {'considered':len(roi), 'added':int(((old<0)&(result>=0)).sum()),
                                'removed':int(((old>=0)&(result<0)).sum()),
                                'switched':int(((old>=0)&(result>=0)&(old!=result)).sum()),
                                'locked_track_points':int((locked>=0).sum())}
