"""Independent, fixed-protocol text-to-3D semantic segmentation assessment."""
import numpy as np

# Fixed before reading evaluation scores. Cabinet category includes both instances.
QUERIES = [
    ('fridge', 'a refrigerator', ['fridge_dszchb_0'], 'belong'),
    ('fridge_door', 'a refrigerator door', ['fridge_dszchb_0'], 'dynamic'),
    ('stove', 'a stove with an oven', ['stove_igwqpj_0'], 'belong'),
    ('oven_door', 'an oven door', ['stove_igwqpj_0'], 'dynamic'),
    ('cabinet', 'a kitchen cabinet', ['bottom_cabinet_bamfsz_0', 'bottom_cabinet_no_top_qohxjq_1'], 'belong'),
    ('drawer', 'a kitchen drawer', ['bottom_cabinet_bamfsz_0', 'bottom_cabinet_no_top_qohxjq_1'], 'dynamic'),
]
FRONTEND_QUERY_TARGETS = {
    text: objects for _, text, objects, _ in QUERIES
}
FRONTEND_QUERY_TARGETS.update({
    'a microwave': ['microwave_ihxrvr_0'],
    'a microwave door': ['microwave_ihxrvr_0'],
    'a dishwasher': ['dishwasher_dngvvi_0'],
    'a dishwasher door': ['dishwasher_dngvvi_0'],
})
PROTOCOL = {
    'queries': [dict(id=q, text=t, objects=o, mask=m) for q, t, o, m in QUERIES],
    'methods': {'current_compressed': {'threshold': .8, 'description': 'Existing strict export.query cosine in encoded text / GS latent space; .8 borrowed from region propagation, not an existing text segmentation API'},
                'decoded_diagnostic': {'threshold': .1, 'description': 'Stored VQ decoder -> normalized SigLIP space; .1 fixed diagnostic threshold, no retraining'}},
    'voxel_m': .025, 'max_correspondence_m': .04, 'minimum_gaussian_opacity': .1,
    'surface_sampling': 'One original GT point per 2.5 cm voxel, same samples for both methods',
    'surface_scoring': 'Nearest eligible final GS within 4 cm; all-GT metrics count uncovered positives as missed; covered-only metrics isolate semantic quality',
    'AP': 'Average precision on covered GT samples; equal-score ties processed as groups',
    'pass_criteria': {'covered_precision_min': .8, 'covered_recall_min': .8, 'covered_IoU_min': .5, 'positive_surface_coverage_min': .8},
    'GT_used_for_prediction_or_tuning': False,
    'missing_GT_target_policy': 'No positive GT samples means not assessable for target quality; exclude from macro means and pass denominator',
    'scope': 'Fixed English queries on four existing observation pairs; engineering gate, not paper benchmark',
}


def binary_metrics(prediction, truth):
    p, t = np.asarray(prediction, bool), np.asarray(truth, bool)
    tp, fp, fn = int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': tp / max(tp + fp, 1),
            'recall': tp / max(tp + fn, 1), 'iou': tp / max(tp + fp + fn, 1)}


def average_precision(scores, truth):
    s, t = np.asarray(scores), np.asarray(truth, bool)
    if not len(s) or not t.any():
        return None
    order = np.argsort(-s, kind='stable')
    s, t = s[order], t[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    tp = np.cumsum(t)[ends]
    return float(np.sum(np.diff(np.r_[0, tp]) / t.sum() * tp / (ends + 1)))


def surface_metrics(scores, truth, covered, threshold):
    prediction = (scores >= threshold) & covered
    c = binary_metrics(prediction[covered], truth[covered])
    coverage = int((truth & covered).sum()) / max(int(truth.sum()), 1)
    passed = (c['precision'] >= .8 and c['recall'] >= .8 and c['iou'] >= .5 and coverage >= .8)
    return {'all_GT_surface': binary_metrics(prediction, truth), 'covered_surface': c,
            'covered_AP': average_precision(scores[covered], truth[covered]),
            'positive_surface_coverage': coverage, 'positive_samples': int(truth.sum()),
            'covered_positive_samples': int((truth & covered).sum()),
            'assessable': bool(truth.any()), 'pass': passed if truth.any() else None}
