"""RGB-D feature correspondences, gated by the provided dynamic point cloud."""
import numpy as np
import cv2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from .global_proposals import rigid_fit


def image_features(frame, cfg, cloud, parts, moving):
    rgb=cv2.imread(str(frame.rgb_path))
    gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
    kps,desc=cv2.SIFT_create(nfeatures=4000,contrastThreshold=.02).detectAndCompute(gray,None)
    if desc is None:
        return {'xyz':np.empty((0,3)),'desc':np.empty((0,128),np.float32),'parts':np.empty(0,int)}
    uv=np.array([p.pt for p in kps])
    h,w=gray.shape
    K=frame.K.copy()
    K[0]*=w/frame.width
    K[1]*=h/frame.height
    ij=np.rint(uv).astype(int)
    ij[:,0]=ij[:,0].clip(0,w-1)
    ij[:,1]=ij[:,1].clip(0,h-1)
    depth=cv2.imread(str(frame.depth_path),cv2.IMREAD_UNCHANGED).astype(float)*cfg.depth_scale
    if depth.shape!=(h,w):
        raise ValueError('Feature RGB and depth resolutions differ')
    z=depth[ij[:,1],ij[:,0]]
    rays=np.c_[(uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(uv))]
    if cfg.depth_kind=='range':
        z=z/np.linalg.norm(rays,axis=1)
    xyz=(rays*z[:,None])@frame.cv_c2w[:3,:3].T+frame.cv_c2w[:3,3]
    valid=np.isfinite(xyz).all(1)&(z>cfg.near)&(z<cfg.far)
    dist=np.full(len(xyz),np.inf)
    ids=np.zeros(len(xyz),int)
    dist[valid],ids[valid]=cKDTree(cloud['xyz']).query(xyz[valid])
    keep=valid&(dist<.04)&moving[ids]&(parts[ids]>=0)
    return {'xyz':xyz[keep],'desc':desc[keep],'parts':parts[ids[keep]]}


def match_views(features0,features1,part):
    xs,ys,quality=[],[],[]
    bf=cv2.BFMatcher(cv2.NORM_L2)
    for a in features0:
        ia=np.flatnonzero(a['parts']==part)
        if len(ia)<2:
            continue
        for b in features1:
            ib=np.flatnonzero(b['parts']==part)
            if len(ib)<2:
                continue
            forward=bf.knnMatch(a['desc'][ia],b['desc'][ib],k=2)
            back=bf.match(b['desc'][ib],a['desc'][ia])
            reverse={m.queryIdx:m.trainIdx for m in back}
            for first,second in forward:
                if first.distance<.7*second.distance and reverse.get(first.trainIdx)==first.queryIdx:
                    xs.append(a['xyz'][ia[first.queryIdx]])
                    ys.append(b['xyz'][ib[first.trainIdx]])
                    quality.append(first.distance/max(second.distance,1e-8))
    if not xs:
        return np.empty((0,3)),np.empty((0,3))
    x,y=np.array(xs),np.array(ys)
    # Avoid counting repeated views/scales of the same 3-D correspondence as independent evidence.
    order=np.argsort(quality)
    _,take=np.unique(np.round(np.c_[x[order],y[order]]/.008).astype(int),axis=0,return_index=True)
    return x[order[take]],y[order[take]]


def _identifiability(x, y, model, r, t, threshold):
    """Audit the final inliers in each observed state."""
    audit = dict(kappa=None, kappa_states=None, perp_q90_m=None, perp_rms_m=None,
                 gauge_angles_deg=None, rigid_identifiable=True, degenerate_rigid=False,
                 grey_zone=False, roll90_retention=None, roll90_median_residual_m=None,
                 flip180_retention=None, flip180_median_residual_m=None)
    if model == 'translation':
        return audit

    q90, rms, angles = [], [], []
    roll90, flip180 = [], []
    # State 0 checks the inverse fitted motion and state 1 the forward motion.
    for observed, predicted in ((x, (y-t)@r), (y, x@r.T+t)):
        center = observed.mean(axis=0)
        centered = observed-center
        axes = np.linalg.svd(centered, full_matrices=False)[2]
        perpendicular = centered[:, None, :]-(centered@axes.T)[:, :, None]*axes
        radii = np.linalg.norm(perpendicular, axis=2)
        lever = np.quantile(radii, .9, axis=0)
        q90.append(float(lever[0]))
        rms.append(float(np.sqrt(np.mean(radii[:, 0]**2))))
        # A zero lever gives a fully unconstrained (180 degree) gauge.
        ratio = threshold/np.maximum(2*lever, threshold)
        angles.append(np.degrees(2*np.arcsin(ratio)).tolist())

        for angle, scores in ((np.pi/2, roll90), (np.pi, flip180)):
            roll = Rotation.from_rotvec(angle*axes[0])
            residual = np.linalg.norm(roll.apply(predicted-center)-centered, axis=1)
            scores.append((float(np.mean(residual<threshold)), float(np.median(residual))))

    kappa_states = [np.sqrt(2)*lever/threshold for lever in q90]
    kappa = float(min(kappa_states))
    identifiable = kappa>=1.0
    audit.update(kappa=kappa, kappa_states=kappa_states, perp_q90_m=q90, perp_rms_m=rms,
                 gauge_angles_deg=angles, rigid_identifiable=identifiable,
                 degenerate_rigid=not identifiable, grey_zone=.8<kappa<1.3,
                 roll90_retention=[retention for retention, _ in roll90],
                 roll90_median_residual_m=[median for _, median in roll90],
                 flip180_retention=[retention for retention, _ in flip180],
                 flip180_median_residual_m=[median for _, median in flip180])
    return audit


def fit_correspondences(x,y,threshold=.02,trials=3000):
    if len(x)<8:
        return None
    rng=np.random.default_rng(42)
    best_mask=np.zeros(len(x),bool)
    best=None
    for _ in range(trials):
        ids=rng.choice(len(x),3,replace=False)
        sv=np.linalg.svd(x[ids]-x[ids].mean(0),compute_uv=False)
        if sv[1]<.002:
            continue
        r,t=rigid_fit(x[ids],y[ids])
        mask=np.linalg.norm(x@r.T+t-y,axis=1)<threshold
        if mask.sum()>best_mask.sum():
            best_mask,best=mask,(r,t)
    if best is None or best_mask.sum()<8:
        return None
    for _ in range(3):
        r,t=rigid_fit(x[best_mask],y[best_mask])
        mask=np.linalg.norm(x@r.T+t-y,axis=1)<threshold
        if mask.sum()<8:
            break
        best_mask,best=mask,(r,t)
    delta=y-x
    tree=cKDTree(delta)
    counts=tree.query_ball_point(delta,threshold,return_length=True)
    cluster=tree.query_ball_point(delta[np.argmax(counts)],threshold)
    translation=np.median(delta[cluster],axis=0)
    p_mask=np.linalg.norm(delta-translation,axis=1)<threshold
    use_p=p_mask.sum()>=max(8,.95*best_mask.sum())
    if use_p:
        r,t=np.eye(3),translation
        mask=p_mask
    else:
        r,t=best
        mask=best_mask
    model = 'translation' if use_p else 'rigid'
    return {'R':r.tolist(),'t':t.tolist(),'model':model,
            'inliers':int(mask.sum()),'matches':len(x),'inlier_fraction':float(mask.mean()),
            'inlier_rmse_m':float(np.sqrt(np.mean(np.sum((x[mask]@r.T+t-y[mask])**2,axis=1)))),
            'rigid_inliers':int(best_mask.sum()),'translation_inliers':int(p_mask.sum()),
            'inlier_indices':np.flatnonzero(mask).tolist(),
            **_identifiability(x[mask], y[mask], model, r, t, threshold)}
