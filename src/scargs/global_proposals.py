"""Observation-only multistart rigid registration proposals for diagnostic GS refinement.

No joint type, axis, angle, correspondence GT or image label is consumed here.
"""
import itertools
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def rigid_fit(x, y):
    a, b = x.mean(0), y.mean(0)
    u, _, vt = np.linalg.svd((x-a).T@(y-b))
    fix = np.eye(3)
    fix[-1, -1] = np.linalg.det(vt.T@u.T)
    r = vt.T@fix@u.T
    return r, b-r@a


def pca_frame(x):
    _, v = np.linalg.eigh(np.cov(x.T))
    if np.linalg.det(v)<0:
        v[:, 0]*=-1
    return v


def seeds(x, y):
    a, b = pca_frame(x), pca_frame(y)
    rotations = [np.eye(3)]
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            h = np.eye(3)[:, perm]*np.array(signs)[None, :]
            if np.linalg.det(h)>0:
                rotations.append(b@h@a.T)
    for axis in a.T:
        for angle in [-90, -45, 45, 90, 180]:
            rotations.append(Rotation.from_rotvec(axis*np.deg2rad(angle)).as_matrix())
    return [(r, y.mean(0)-r@x.mean(0)) for r in rotations]


def fit_icp(x, c, y, d, r, t, color_weight=.3, translation_only=False, steps=80):
    tree = cKDTree(np.c_[y, color_weight*d])
    r, t = r.copy(), t.copy()
    for _ in range(steps):
        distance, ids = tree.query(np.c_[x@r.T+t, color_weight*c])
        keep = np.argsort(distance)[:max(4, int(.85*len(x))) ]
        if translation_only:
            nr, nt = np.eye(3), np.median(y[ids[keep]]-x[keep], axis=0)
        else:
            nr, nt = rigid_fit(x[keep], y[ids[keep]])
        change = np.max(np.linalg.norm(x@nr.T+nt-(x@r.T+t), axis=-1))
        r, t = nr, nt
        if change<1e-6:
            break
    return r, t


def score_registration(x, c, y, d, r, t, color_weight=0.):
    a, b = np.c_[x@r.T+t, color_weight*c], np.c_[y, color_weight*d]
    da = cKDTree(b).query(a)[0]
    db = cKDTree(a).query(b)[0]
    # Partial surfaces differ across states. Keep 85% of source and 40% of target support.
    sa = np.sort(da)[:max(1, int(.85*len(da)))]
    sb = np.sort(db)[:max(1, int(.40*len(db)))]
    return float(np.mean(sa**2)+np.mean(sb**2))


def propose(x, c, y, d, old_r, old_t, max_points=1500):
    rng = np.random.default_rng(42)
    if len(x)>max_points:
        take = rng.choice(len(x), max_points, replace=False)
        x, c = x[take], c[take]
    if len(y)>max_points:
        take = rng.choice(len(y), max_points, replace=False)
        y, d = y[take], d[take]
    x, c, y, d = [np.asarray(a, np.float64) for a in [x,c,y,d]]
    raw = [('original_warmup', old_r, old_t)]
    for weight in [0., .3]:
        for k, (r, t) in enumerate(seeds(x, y)):
            nr, nt = fit_icp(x,c,y,d,r,t,weight)
            raw.append((f'rigid_c{weight}_seed{k}',nr,nt))
        for k, t in enumerate([np.zeros(3),y.mean(0)-x.mean(0),np.median(y,0)-np.median(x,0)]):
            nr, nt = fit_icp(x,c,y,d,np.eye(3),t,weight,translation_only=True,steps=160)
            raw.append((f'translation_c{weight}_seed{k}',nr,nt))
    rows, transformed = [], []
    for name, r, t in raw:
        z = x@r.T+t
        if any(np.mean(np.linalg.norm(z-p,axis=1))<.001 for p in transformed):
            continue
        transformed.append(z)
        rows.append({'proposal':name,'R':r.tolist(),'t':t.tolist(),
                     'geometric_score':score_registration(x,c,y,d,r,t),
                     'colored_score':score_registration(x,c,y,d,r,t,.3),
                     'rotation_deg':float(np.rad2deg(Rotation.from_matrix(r).magnitude()))})
    return rows
