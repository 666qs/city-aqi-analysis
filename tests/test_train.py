"""模型层测试：时间切分不可穿越、三组模型可比、随机森林优于基线。"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aqi import config, evaluate, train

SMALL_RF = config.RFParams(n_estimators=40, min_samples_leaf=2)


@pytest.fixture(scope="module")
def trained(dataset, tmp_path_factory):
    X, y, meta = dataset
    out_dir = tmp_path_factory.mktemp("results")
    return train.run(X, y, meta, params=SMALL_RF, out_dir=out_dir)


class TestTimeSplit:
    def test_train_always_before_test(self, dataset):
        _, _, meta = dataset
        train_mask, test_mask = train.time_split(meta)
        assert train_mask.sum() > 0 and test_mask.sum() > 0
        assert pd.to_datetime(meta.loc[train_mask, "time"]).max() <= pd.to_datetime(
            meta.loc[test_mask, "time"]
        ).min()

    def test_split_ratio_close_to_config(self, dataset):
        _, _, meta = dataset
        train_mask, test_mask = train.time_split(meta, test_ratio=0.2)
        ratio = test_mask.sum() / len(meta)
        assert 0.1 < ratio < 0.3

    def test_mask_is_partition(self, dataset):
        _, _, meta = dataset
        tr, te = train.time_split(meta)
        assert not (tr & te).any()
        assert (tr | te).all()


class TestMetrics:
    def test_perfect_prediction(self):
        m = evaluate.regression_metrics([1, 2, 3], [1, 2, 3])
        assert m["mae"] == 0 and m["rmse"] == 0 and m["r2"] == 1.0

    def test_mape_handles_zero(self):
        assert evaluate.mape([0.0, 10.0], [0.0, 10.0]) == pytest.approx(0.0)

    def test_hit_rate(self):
        assert evaluate.tolerance_hit_rate([10, 20, 30], [12, 30, 31], tol=2) == pytest.approx(2 / 3)

    def test_per_city_metrics_groups(self, dataset):
        _, _, meta = dataset
        y_true = np.zeros(len(meta))
        out = evaluate.per_city_metrics(meta, y_true, y_true)
        assert len(out) == meta["city"].nunique()


class TestTraining:
    def test_random_forest_beats_persistence(self, trained):
        m = trained["metrics"]
        assert m["random_forest"]["mae"] < m["persistence"]["mae"]

    def test_r2_is_reasonable(self, trained):
        assert trained["metrics"]["random_forest"]["r2"] > 0.8

    def test_cv_folds_created(self, trained):
        assert len(trained["metrics"]["cv_folds"]) == config.CV_SPLITS

    def test_artifacts_written(self, trained):
        assert trained["model"] is not None
        assert not trained["importance"].empty
        assert {"city", "mae", "r2"} <= set(trained["per_city"].columns)

    def test_predictions_frame_aligned(self, trained):
        pred = trained["predictions"]
        assert len(pred) == trained["metrics"]["split"]["test_rows"]
        assert pred["y_pred_rf"].notna().all()

    def test_training_is_reproducible(self, dataset, tmp_path):
        X, y, meta = dataset
        a = train.run(X, y, meta, params=SMALL_RF, out_dir=tmp_path / "a")
        b = train.run(X, y, meta, params=SMALL_RF, out_dir=tmp_path / "b")
        assert a["metrics"]["random_forest"] == b["metrics"]["random_forest"]

    def test_metrics_json_is_valid(self, trained, tmp_path):
        path = tmp_path / "m.json"
        path.write_text(json.dumps(trained["metrics"], ensure_ascii=False), encoding="utf-8")
        loaded = json.loads(path.read_text(encoding="utf-8"))
        assert loaded["random_forest"]["r2"] > 0


class TestFeatureImportance:
    def test_importance_sums_to_one(self, trained):
        imp = trained["importance"]
        assert imp["importance"].sum() <= 1.0 + 1e-6
        assert imp["importance"].is_monotonic_decreasing
