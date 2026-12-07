"""Standard saliency metrics via PySODMetrics; raw MAE is reported separately."""
import numpy as np


class SaliencyMetrics:
    def __init__(self, normalize=True):
        from py_sod_metrics import MAE, Emeasure, FmeasureV2, FmeasureHandler, PrecisionHandler, RecallHandler, Smeasure
        self.mae, self.em, self.sm = MAE(), Emeasure(), Smeasure()
        self.fm = FmeasureV2({"fm": FmeasureHandler(with_dynamic=True, with_adaptive=True, beta=.3),
                              "precision": PrecisionHandler(with_dynamic=True, with_adaptive=False),
                              "recall": RecallHandler(with_dynamic=True, with_adaptive=False)})
        self.normalize = normalize
        self.raw_mae = []

    def update(self, probability, target):
        probability = np.asarray(probability, dtype=np.float32)
        target = np.asarray(target, dtype=bool)
        if probability.ndim != 2 or probability.shape != target.shape or min(probability.shape) < 2:
            raise ValueError("Metrics require matching 2-D maps with both dimensions >= 2")
        if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
            raise ValueError("Prediction probabilities must be finite and in [0,1]")
        self.raw_mae.append(float(np.abs(probability-target).mean()))
        pred = np.rint(probability*255).astype(np.uint8) if self.normalize else probability
        gt = target.astype(np.uint8)*255 if self.normalize else target
        for metric in (self.mae, self.em, self.sm, self.fm):
            metric.step(pred=pred, gt=gt, normalize=self.normalize)

    def results(self):
        if not self.raw_mae:
            raise ValueError("No evaluation samples were supplied")
        fm, em = self.fm.get_results(), self.em.get_results()["em"]
        summary = {"MAE": float(self.mae.get_results()["mae"]), "MAE_raw": float(np.mean(self.raw_mae)),
                   "Smeasure": float(self.sm.get_results()["sm"]), "Fmax": float(fm["fm"]["dynamic"].max()),
                   "Fmean": float(fm["fm"]["dynamic"].mean()), "Fadaptive": float(fm["fm"]["adaptive"]),
                   "Emax": float(em["curve"].max()), "Emean": float(em["curve"].mean()), "Eadaptive": float(em["adp"])}
        curves = {"thresholds": np.arange(255, -1, -1).tolist(), "precision": fm["precision"]["dynamic"].tolist(),
                  "recall": fm["recall"]["dynamic"].tolist(), "fmeasure": fm["fm"]["dynamic"].tolist(), "emeasure": em["curve"].tolist()}
        return summary, curves
