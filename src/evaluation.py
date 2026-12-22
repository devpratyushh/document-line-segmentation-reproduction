import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def overlap_table(truth, prediction):
    if truth.shape != prediction.shape or truth.min() < 0 or prediction.min() < 0:
        raise ValueError("Expected same-sized, nonnegative label images")
    # Keep label zero in the marginals so missed ink and extra ink affect IoU.
    occupied = (truth > 0) | (prediction > 0)
    g, p = truth[occupied], prediction[occupied]
    grow, gi, gc = np.unique(np.r_[0, g], return_inverse=True, return_counts=True)
    prow, pi, pc = np.unique(np.r_[0, p], return_inverse=True, return_counts=True)
    intersections = np.bincount(gi[1:] * len(prow) + pi[1:],
                                 minlength=len(grow) * len(prow)).reshape(len(grow), len(prow))
    inter = intersections[1:, 1:]
    union = gc[1:, None] + pc[None, 1:] - inter
    return inter, inter / union, gc[1:], pc[1:]


def evaluate(truth, prediction, thresholds=(.75, .9, .95)):
    inter, iou, gt_areas, pred_areas = overlap_table(truth, prediction)
    n, m = iou.shape
    substantial = (inter >= .1 * gt_areas[:, None]) & (inter >= .1 * pred_areas[None, :])
    result = {
        "reference": n, "predicted": m,
        "fragmented": int((substantial.sum(axis=1) > 1).sum()),
        "merged": int((substantial.sum(axis=0) > 1).sum()),
        "mean_best_iou": float(iou.max(axis=1, initial=0).mean()) if n else None,
    }
    for threshold in thresholds:
        match = maximum_bipartite_matching(csr_matrix(iou >= threshold), perm_type="column")
        result[f"matches_{round(threshold * 100)}"] = int((match >= 0).sum())
    return result
