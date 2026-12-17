"""Use independent training depth views when Gaussian centers lack a dominant face."""
import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize

from .planar_motion import select_planar_motion


def depth_support(pair, state, seeds, erode_pixels=0, *, view_keys=None):
    """Keep observed depth hits near region seeds; collect disjoint camera subsets."""
    tree = cKDTree(seeds)
    folds = [[], []]
    for i, frame in enumerate(pair.selected('train', state)):
        pose = frame.cv_c2w
        camera = (seeds - pose[:3, 3]) @ pose[:3, :3]
        camera = camera[camera[:, 2] > .1]
        if len(camera) < 8:
            continue
        projected = camera @ frame.K.T
        uv = projected[:, :2] / projected[:, 2:3]
        lo = np.maximum(np.floor(uv.min(0)).astype(int)-4, 0)
        hi = np.minimum(np.ceil(uv.max(0)).astype(int)+5, [frame.width, frame.height])
        if np.any(hi <= lo):
            continue
        u, v = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]))
        obs = pair.read(frame.key)
        z = obs['depth'][v, u]
        ok = z > 0
        ray = np.column_stack((u[ok], v[ok], np.ones(ok.sum()))) @ np.linalg.inv(frame.K).T
        xyz = (ray*z[ok, None]) @ pose[:3, :3].T + pose[:3, 3]
        distance = tree.query(xyz, distance_upper_bound=.04)[0]
        keep = np.isfinite(distance)
        if erode_pixels:
            mask = np.zeros(ok.shape, np.uint8)
            mask[ok] = keep
            core = cv2.erode(mask, np.ones((erode_pixels, erode_pixels), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)
            keep = core[ok].astype(bool)
        hits = np.column_stack((xyz[keep], obs['rgb'][v[ok][keep], u[ok][keep]]))
        if len(hits) >= 12:
            folds[i % 2].append(hits)
            if view_keys is not None:
                view_keys[i % 2].append(frame.key)
    result = []
    for views in folds:
        if len(views) < 2:
            result.append(np.empty((0, 6)))
            continue
        cloud = np.concatenate(views)
        cells, inverse = np.unique(np.floor(cloud[:, :3] / .008), axis=0, return_inverse=True)
        centers = np.zeros((len(cells),6))
        np.add.at(centers, inverse, cloud)
        result.append(centers/np.bincount(inverse)[:, None])
    return result


def registration(x, y, r, t):
    """Refine the signed angle and pivot offset perpendicular to a measured edge.

    Use bidirectional, capped distances in joint position/color space. Keeping
    the edge direction fixed and shifts perpendicular to it preserves zero pitch.
    """
    rng = np.random.default_rng(23)
    x, y = [p[rng.choice(len(p),min(2400,len(p)),replace=False)].copy() for p in (x,y)]
    x[:,3:] *= .10
    y[:,3:] *= .10
    tx, ty = cKDTree(x), cKDTree(y)
    axis = Rotation.from_matrix(r).as_rotvec()
    axis /= np.linalg.norm(axis)
    tangent = np.eye(3)[np.argmin(np.abs(axis))]
    tangent = np.cross(tangent,axis)
    tangent /= np.linalg.norm(tangent)
    normal = np.cross(axis,tangent)
    center = x[:,:3].mean(0)

    def transform(params):
        rot = Rotation.from_rotvec(axis*params[0]).as_matrix() @ r
        shift = t + (r-rot)@center + params[1]*tangent + params[2]*normal
        return rot,shift

    def cost(params):
        rot,shift = transform(params)
        forward = np.column_stack((x[:,:3]@rot.T+shift,x[:,3:]))
        reverse = np.column_stack(((y[:,:3]-shift)@rot,y[:,3:]))
        # Fixed per-point cap so hiding a hard-to-match surface cannot improve the loss.
        return sum(np.minimum(tree.query(p, distance_upper_bound=.075)[0],.075).mean()
                   for tree,p in ((ty,forward),(tx,reverse))) / 2

    zero = np.zeros(3)
    opt = minimize(cost,zero,method='Powell',bounds=[(-.25,.25),(-.12,.12),(-.12,.12)],
                   options={'maxiter':12,'xtol':.0005,'ftol':.00025})
    before = cost(zero)
    return (*transform(opt.x if opt.fun<before else zero),
            {'cost_before':float(before),'cost_after':float(min(before,opt.fun))})


def select_observed_motion(pair, x, y, r, t, source, target, erode_pixels=0, refine=False):
    splits = [depth_support(pair, s, pts, erode_pixels) for s, pts in enumerate((x, y))]
    def fit(left,right):
        nr, nt, report = select_planar_motion(left[:,:3],right[:,:3],r,t,source,target)
        if refine and report['selected'] != 'warmup':
            nr,nt,report['registration'] = registration(left,right,nr,nt)
        return nr,nt,report
    poses = [fit(splits[0][i],splits[1][i]) for i in (0,1)]
    audit = {'train_fold_sizes':[[len(z) for z in side] for side in splits],
             'folds':[p[2] for p in poses], 'selected':'warmup'}
    if any(p[2]['selected'] == 'warmup' for p in poses):
        audit['reason'] = 'insufficient_independent_depth_evidence'
        return r, t, audit
    angle = Rotation.from_matrix(poses[0][0].T @ poses[1][0]).magnitude()
    d = np.linalg.norm((x @ poses[0][0].T + poses[0][1]) - (x @ poses[1][0].T + poses[1][1]),axis=1)
    audit.update(fold_rotation_difference_deg=float(np.rad2deg(angle)), fold_action_difference_m=float(np.median(d)))
    if angle > np.deg2rad(5) or np.median(d) > .04:
        audit['reason'] = 'disagreeing_depth_hypotheses'
        return r, t, audit
    full = [np.concatenate(side) for side in splits]
    new_r, new_t, result = fit(*full)
    audit['pooled'] = result
    if result['selected'] == 'warmup' or any(
        Rotation.from_matrix(p[0].T @ new_r).magnitude() > np.deg2rad(5) or
        np.median(np.linalg.norm((x @ new_r.T + new_t) - (x @ p[0].T + p[1]),axis=1)) > .04
        for p in poses):
        audit['reason'] = 'pooled_pose_unconfirmed'
        return r, t, audit
    audit.update(selected='observed_depth_edge', reason='replicated_train_view_edge')
    return new_r, new_t, audit


def compare_depth_support(pair,x,y,r,t,source,target,refine=True):
    records = {}
    for name, erosion in [('raw',0), ('core',5)]:
        rot, trans, info = select_observed_motion(pair,x,y,r,t,source,target,erosion,refine)
        records[name] = dict(info,R=rot.tolist(),t=trans.tolist())
    supported = [k for k in ('raw','core') if records[k]['selected']!='warmup']
    decision = supported[0] if supported else 'keep_base'
    if len(supported)==2:
        a,b = (records[k] for k in supported)
        delta = x@(np.array(a['R'])-np.array(b['R'])).T + np.array(a['t'])-np.array(b['t'])
        if np.median(np.linalg.norm(delta,axis=1))>.04:
            decision = 'keep_base'
    return dict(records,decision=decision)
