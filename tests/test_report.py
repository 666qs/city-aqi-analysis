"""报告层测试：HTML 结构完整、图片内嵌、指标数值不被吞掉。"""

from __future__ import annotations

import base64

import pandas as pd
import pytest

from aqi import report

TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBAH+2n0nAAAAAElFTkSuQmCC"
)

METRICS = {
    "random_forest": {"mae": 5.12, "rmse": 8.4, "r2": 0.93, "mape_pct": 11.1, "n": 100},
    "linear_regression": {"mae": 9.9, "rmse": 13.2, "r2": 0.81, "mape_pct": 20.0, "n": 100},
    "persistence": {"mae": 7.7, "rmse": 11.5, "r2": 0.86, "mape_pct": 16.0, "n": 100},
    "cv_mean": {"mae": 5.3, "rmse": 8.6, "r2": 0.92},
    "split": {"train_rows": 800, "test_rows": 200, "train_end": "2024-01-20", "test_start": "2024-01-21"},
    "n_features": 97,
}

QUALITY = {
    "rows_in": 1000,
    "rows_out": 960,
    "dup_removed": 4,
    "clipped": {"pm25": 3},
    "interpolated": {"pm25": 7},
    "dropped_rows": 40,
}


@pytest.fixture()
def report_path(tmp_path):
    fig = tmp_path / "fig1.png"
    fig.write_bytes(TINY_PNG)
    out = report.build_html(
        metrics=METRICS,
        quality=QUALITY,
        per_city=pd.DataFrame(
            [{"city": "北京", "n": 100, "mae": 6.1, "rmse": 9.0, "r2": 0.9, "mape_pct": 12.0}]
        ),
        importance=pd.DataFrame(
            [{"feature": "pm25_lag1", "importance": 0.42, "cum_importance": 0.42}]
        ),
        figures=[fig],
        out_path=tmp_path / "report.html",
    )
    return out


def test_file_created(report_path):
    assert report_path.exists()
    html = report_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html
    assert "城市空气质量数据分析" in html


def test_metrics_present(report_path):
    html = report_path.read_text(encoding="utf-8")
    assert "0.93" in html and "5.12" in html
    assert "随机森林（本方案）" in html


def test_image_embedded_as_base64(report_path):
    html = report_path.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html


def test_quality_numbers_rendered(report_path):
    html = report_path.read_text(encoding="utf-8")
    assert "960" in html.replace(",", "")
    assert "北京" in html


def test_missing_optional_tables_do_not_crash(tmp_path):
    out = report.build_html(
        metrics=METRICS, quality=QUALITY, per_city=None, importance=None, figures=[],
        out_path=tmp_path / "r2.html",
    )
    assert out.exists()


def test_summary_json(tmp_path):
    path = report.save_metrics_json(METRICS, QUALITY, tmp_path / "summary.json")
    text = path.read_text(encoding="utf-8")
    assert '"random_forest"' in text and '"quality"' in text
