
import numpy as np


def evaluate(pred: np.ndarray, gt: np.ndarray, thr: float = 0.5) -> dict:
    
    p_ids, g_ids = np.unique(pred)[1:], np.unique(gt)[1:]
    tp, used, ious = 0, set(), []
    for g in g_ids:
        gm = gt == g
        cand = np.unique(pred[gm])
        cand = cand[cand > 0]
        best, best_iou = None, 0.0
        for p in cand:
            if p in used:
                continue
            pm = pred == p
            iou = (gm & pm).sum() / (gm | pm).sum()
            if iou > best_iou:
                best, best_iou = p, iou
        if best is not None and best_iou >= thr:
            tp += 1
            used.add(best)
            ious.append(best_iou)
    fp, fn = len(p_ids) - tp, len(g_ids) - tp
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {"n_gt": len(g_ids), "n_pred": len(p_ids), "TP": tp, "FP": fp, "FN": fn,
            "precision": prec, "recall": rec, "F1": f1,
            "mean_IoU_matched": float(np.mean(ious)) if ious else 0.0}
