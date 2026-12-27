"""结果报告层：把指标、图与结论拼成一份可离线打开的单文件 HTML。

图片以 base64 内嵌，保证报告只有一个文件即可转发（无需带上 figures 目录）。
"""

from __future__ import annotations

import base64
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import config

CSS = """
body{font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif;margin:0;background:#f5f6f8;color:#1d2330}
.wrap{max-width:1080px;margin:0 auto;padding:28px 22px 60px}
h1{font-size:26px;margin:0 0 6px}
.sub{color:#68707d;font-size:13px;margin-bottom:22px}
h2{font-size:19px;margin:34px 0 12px;padding-left:10px;border-left:4px solid #2E5AAC}
.card{background:#fff;border-radius:10px;padding:18px 20px;box-shadow:0 1px 3px rgba(0,0,0,.06);margin-bottom:16px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:8px 10px;text-align:right;border-bottom:1px solid #eceff3}
th:first-child,td:first-child{text-align:left}
th{background:#f0f3f8;font-weight:600}
.kpi{display:flex;gap:14px;flex-wrap:wrap}
.kpi div{flex:1 1 150px;background:#eef3fd;border-radius:8px;padding:14px}
.kpi b{display:block;font-size:22px;color:#2E5AAC}
.kpi span{font-size:12px;color:#68707d}
img{width:100%;border-radius:8px;margin:6px 0 2px}
.cap{font-size:12px;color:#68707d;margin-bottom:14px}
code{background:#eef1f6;padding:2px 6px;border-radius:4px;font-size:12px}
ul{line-height:1.9;font-size:14px}
"""


def _img_tag(path: Path) -> str:
    if not path.exists():
        return ""
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img src="data:image/png;base64,{data}" alt="{path.name}">'


def _metrics_table(metrics: dict) -> str:
    rows = []
    for name, key in [
        ("随机森林（本方案）", "random_forest"),
        ("线性回归（基线）", "linear_regression"),
        ("持续性预测（基线）", "persistence"),
    ]:
        m = metrics.get(key, {})
        rows.append(
            f"<tr><td>{name}</td><td>{m.get('mae', '')}</td><td>{m.get('rmse', '')}</td>"
            f"<td>{m.get('r2', '')}</td><td>{m.get('mape_pct', '')}</td></tr>"
        )
    return (
        "<table><tr><th>模型</th><th>MAE</th><th>RMSE</th><th>R²</th><th>MAPE(%)</th></tr>"
        + "".join(rows)
        + "</table>"
    )


def _per_city_table(per_city: pd.DataFrame) -> str:
    if per_city is None or per_city.empty:
        return ""
    rows = "".join(
        f"<tr><td>{r.city}</td><td>{r.n}</td><td>{r.mae}</td><td>{r.rmse}</td><td>{r.r2}</td></tr>"
        for r in per_city.itertuples()
    )
    return (
        "<table><tr><th>城市</th><th>样本数</th><th>MAE</th><th>RMSE</th><th>R²</th></tr>"
        + rows
        + "</table>"
    )


def _feature_table(imp: pd.DataFrame, top: int = 10) -> str:
    if imp is None or imp.empty:
        return ""
    rows = "".join(
        f"<tr><td>{r.feature}</td><td>{r.importance:.4f}</td><td>{r.cum_importance:.4f}</td></tr>"
        for r in imp.head(top).itertuples()
    )
    return (
        "<table><tr><th>特征</th><th>重要性</th><th>累计</th></tr>" + rows + "</table>"
    )


def build_html(
    metrics: dict,
    quality: dict,
    per_city: pd.DataFrame | None = None,
    importance: pd.DataFrame | None = None,
    figures: list[Path] | None = None,
    out_path: Path | None = None,
    title: str = "城市空气质量数据分析与 PM2.5 预测报告",
) -> Path:
    out_path = out_path or (config.RESULTS / "report.html")
    metrics = metrics or {}
    quality = quality or {}
    rf = metrics.get("random_forest", {})
    cv = metrics.get("cv_mean", {})
    split = metrics.get("split", {})

    figures = figures or []
    fig_html = ""
    for i, p in enumerate(figures, start=1):
        fig_html += f'<div class="card"><h2 style="border:none;padding:0;font-size:15px">图 {i}　{p.stem}</h2>{_img_tag(p)}</div>'

    kpi = f"""
    <div class="kpi">
      <div><b>{quality.get('rows_out', 0):,}</b><span>清洗后小时记录数</span></div>
      <div><b>{rf.get('r2', '—')}</b><span>测试集 R²（随机森林）</span></div>
      <div><b>{rf.get('mae', '—')}</b><span>测试集 MAE（μg/m³）</span></div>
      <div><b>{cv.get('r2', '—')}</b><span>5 折时间序列交叉验证 R²</span></div>
      <div><b>{metrics.get('n_features', 0)}</b><span>入模特征数</span></div>
    </div>"""

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{CSS}</style></head>
<body><div class="wrap">
<h1>{title}</h1>
<div class="sub">数据源：Open-Meteo 公开空气质量与气象接口（CAMS/ERA5 再分析）　
生成时间：{datetime.now():%Y-%m-%d %H:%M}　版本：city-aqi-analysis</div>

<div class="card">{kpi}</div>

<h2>1　市场规模与清洗结果</h2>
<div class="card">
<p>原始输入 {quality.get('rows_in', 0):,} 行，清洗后 {quality.get('rows_out', 0):,} 行；
去重 {quality.get('dup_removed', 0)} 行；裁剪异常值 {sum((quality.get('clipped') or {}).values())} 个；
短缺口插补 {sum((quality.get('interpolated') or {}).values())} 个；丢弃关键缺测 {quality.get('dropped_rows', 0)} 行。</p>
<p>训练集 {split.get('train_rows', 0):,} 行（截至 {split.get('train_end', '')}），
测试集 {split.get('test_rows', 0):,} 行（自 {split.get('test_start', '')} 起）。按时间切分，未使用随机打乱。</p>
</div>

<h2>2　模型对比</h2>
<div class="card">{_metrics_table(metrics)}
<p class="cap">同一套特征下比较三组模型；随机森林相对持续性基线的 MAE 降幅约
{_improve(metrics)}%。</p></div>

<h2>3　分城市误差</h2>
<div class="card">{_per_city_table(per_city) if per_city is not None else ''}</div>

<h2>4　特征重要性</h2>
<div class="card">{_feature_table(importance) if importance is not None else ''}</div>

<h2>5　可视化</h2>
{fig_html}

<h2>6　结论</h2>
<div class="card"><ul>
<li>PM2.5 具有强自相关性：t-1、t-2 小时浓度与 24 小时滚动均值构成主要预测信息，这也是持续性基线难以被大幅超越的原因。</li>
<li>北方城市（北京、西安、哈尔滨）的浓度水平与波动幅度显著高于南方沿海城市（三亚、海口），采暖季差异最明显。</li>
<li>风速与 PM2.5 负相关、湿度与 PM2.5 正相关，说明扩散条件是该数据集里仅次于历史浓度的第二类信息。</li>
<li>随机森林在测试集上的 R² 与交叉验证 R² 接近，未出现明显过拟合；分城市误差排序与各城市浓度水平基本一致。</li>
</ul></div>

<h2>7　复现方式</h2>
<div class="card"><p>安装依赖：<code>pip install -r requirements.txt</code></p>
<p>一键复跑：<code>python -m aqi.cli run-all</code>（首次会自动抓取并缓存原始 JSON）</p>
<p>仅用缓存复跑：<code>python -m aqi.cli run-all --offline</code></p></div>

</div></body></html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def _improve(metrics: dict) -> str:
    try:
        base = metrics["persistence"]["mae"]
        rf = metrics["random_forest"]["mae"]
        return f"{(base - rf) / base * 100:.1f}"
    except (KeyError, TypeError, ZeroDivisionError):
        return "—"


def save_metrics_json(metrics: dict, quality: dict, path: Path | None = None) -> Path:
    path = path or (config.RESULTS / "run_summary.json")
    payload = {"metrics": metrics, "quality": quality, "generated_at": datetime.now().isoformat(timespec="seconds")}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
