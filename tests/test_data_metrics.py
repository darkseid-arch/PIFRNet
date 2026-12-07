from argparse import Namespace
import json

import numpy as np
from PIL import Image
import pytest

from pifrnet.data import SaliencyDataset, augment_view, read_mask, validate_disjoint
from pifrnet.metrics import SaliencyMetrics
from pifrnet.synthetic import write_demo_data
from prepare_data import split


def test_four_independent_augmentation_views_and_mask_integrity(tmp_path):
    root = write_demo_data(tmp_path, count=6, size=64)
    dataset = SaliencyDataset(root/"train.json", size=64, augment=True)
    assert len(dataset) == 4*3
    assert [dataset[i*3][2]["view"] for i in range(4)] == [0, 1, 2, 3]
    original = dataset[0][1]
    for view in (2, 3):
        image, mask, meta = dataset[view*3]
        assert np.array_equal(mask, original)
    for image, mask, meta in dataset:
        assert set(mask.unique().tolist()) <= {0., 1.}
    with pytest.raises(IndexError):
        dataset[len(dataset)]
    validate_disjoint(dataset, SaliencyDataset(root/"val.json", size=64))
    with pytest.raises(ValueError, match="shared"):
        validate_disjoint(dataset, dataset)


def test_split_rebases_paths_without_source_group_leakage(tmp_path):
    root = write_demo_data(tmp_path/"data", count=8, size=64)
    output = tmp_path/"elsewhere/splits"
    split(Namespace(manifest=root/"train.json", output=output, val_fraction=.25, seed=42))
    training, validation = SaliencyDataset(output/"train.json"), SaliencyDataset(output/"val.json")
    validate_disjoint(training, validation)
    assert len(training) == 3 and len(validation) == 1
    assert training[0][0].shape == (3, 256, 256)


def test_nonbinary_mask_is_rejected(tmp_path):
    Image.fromarray(np.full((16, 16), 127, np.uint8)).save(tmp_path/"invalid.png")
    with pytest.raises(ValueError, match="0/1 or 0/255"):
        read_mask(tmp_path/"invalid.png")


def test_standard_saliency_metrics_and_curve_order():
    gt = np.zeros((24, 30), bool)
    gt[5:19, 7:23] = True
    metrics = SaliencyMetrics()
    metrics.update(gt.astype(np.float32), gt)
    result, curves = metrics.results()
    assert result["MAE"] == 0 and result["MAE_raw"] == 0
    assert result["Smeasure"] == pytest.approx(1.) and result["Fmax"] == pytest.approx(1.)
    # Reference E-measure uses N-1 normalization; do not clamp away its small overshoot.
    assert 1 <= result["Emax"] < 1.01
    assert len(curves["precision"]) == 256 and curves["thresholds"] == list(range(255, -1, -1))


@pytest.mark.parametrize("value", [False, True])
def test_empty_and_full_ground_truth_metrics(value):
    gt = np.full((16, 16), value, bool)
    metrics = SaliencyMetrics(normalize=False)
    metrics.update(gt.astype(np.float32), gt)
    result, _ = metrics.results()
    assert result["MAE_raw"] == 0 and all(np.isfinite(x) for x in result.values())
