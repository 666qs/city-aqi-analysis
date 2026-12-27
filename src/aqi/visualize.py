"""可视化层：输出 7 张图，覆盖趋势、分布、周期、相关性、模型解释与误差。

中文字体按 Windows/Linux 依次回退；CI 环境无中文字体时不会报错，只是不显示汉字。
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402

FONT_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
    "DejaVu Sans",
]

PALETTE = ["#2E5AAC", "#E4572E", "#17BEBB", "#76B041", "#8E6C8A", "#F3A712", "#4A4E69", "#9C6644"]


def setup_style() -> None:
    plt.rcParams["font.sans-serif"] = FONT_CANDIDATES
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    warnings.filterwarnings("ignore", message=".*Glyph.*missing.*")


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_monthly_trend(df: pd.DataFrame, out: Path) -> Path:
    pivot = (
        df.assign(month=df["time"].dt.to_period("M").dt.to_timestamp())
        .groupby(["city", "month"])["pm25"]
        .mean()
        .unstack(0)
    )
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for i, city in enumerate(pivot.columns):
        ax.plot(pivot.index, pivot[city], label=city, color=PALETTE[i % len(PALETTE)], lw=1.4)
    ax.set_title("各城市 PM2.5 月均浓度趋势（2023—2025）", fontsize=13)
    ax.set_ylabel("PM2.5（μg/m³）")
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper right")
    return _save(fig, out)


def plot_city_distribution(df: pd.DataFrame, out: Path) -> Path:
    order = df.groupby("city")["pm25"].median().sort_values().index.tolist()
    data = [df.loc[df["city"] == c, "pm25"].dropna().to_numpy() for c in order]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bp = ax.boxplot(data, tick_labels=order, patch_artist=True, showfliers=False, widths=0.6)
    for patch, color in zip(bp["boxes"], PALETTE, strict=False):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    ax.set_title("城市间 PM2.5 分布对比（箱线图，已隐藏离群点）", fontsize=13)
    ax.set_ylabel("PM2.5（μg/m³）")
    return _save(fig, out)


def plot_hour_month_heatmap(df: pd.DataFrame, out: Path) -> Path:
    tmp = df[["time", "pm25"]].copy()
    tmp["month"] = tmp["time"].dt.month
    tmp["hour"] = tmp["time"].dt.hour
    grid = tmp.pivot_table(index="month", columns="hour", values="pm25", aggfunc="mean")
    grid = grid.reindex(index=range(1, 13), columns=range(24))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    im = ax.imshow(grid.to_numpy(), aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h}" for h in range(24)], fontsize=7)
    ax.set_yticks(range(12))
    ax.set_yticklabels([f"{m}月" for m in range(1, 13)], fontsize=8)
    ax.set_xlabel("一天中的小时")
    ax.set_title("PM2.5 的“月份 × 小时”平均浓度热力图", fontsize=13)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.85, label="μg/m³")
    return _save(fig, out)


def plot_correlation(df: pd.DataFrame, out: Path) -> Path:
    cols = ["pm25", "pm10", "no2", "so2", "o3", "co", "temp", "rh", "wind_speed", "pressure", "precip"]
    corr = df[[c for c in cols if c in df.columns]].corr(numeric_only=True)
    labels = ["PM2.5", "PM10", "NO2", "SO2", "O3", "CO", "气温", "湿度", "风速", "气压", "降水"]
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(labels[: len(corr)], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(labels[: len(corr)], fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(corr.iloc[i, j]) > 0.6 else "black")
    ax.set_title("污染物与气象要素相关系数矩阵", fontsize=13)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    return _save(fig, out)


def plot_feature_importance(imp: pd.DataFrame, out: Path, top: int = 15) -> Path:
    part = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    ax.barh(part["feature"], part["importance"], color="#2E5AAC", alpha=0.85)
    ax.set_xlabel("不纯度下降贡献（Mean Decrease in Impurity）")
    ax.set_title(f"随机森林特征重要性 Top{top}", fontsize=13)
    ax.tick_params(axis="y", labelsize=8)
    return _save(fig, out)


def plot_pred_vs_true(pred: pd.DataFrame, out: Path, sample: int = 4000, r2: float | None = None) -> Path:
    part = pred.sample(min(sample, len(pred)), random_state=42)
    fig, ax = plt.subplots(figsize=(6.2, 6))
    ax.scatter(part["y_true"], part["y_pred_rf"], s=6, alpha=0.35, color="#E4572E", label="随机森林")
    lim = [0, float(np.nanpercentile(pred[["y_true", "y_pred_rf"]].to_numpy(), 99.5))]
    ax.plot(lim, lim, "k--", lw=1, label="y = x")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("实测 PM2.5（μg/m³）")
    ax.set_ylabel("预测 PM2.5（μg/m³）")
    title = "测试集预测值与实测值对照"
    if r2 is not None:
        title += f"（R² = {r2:.3f}）"
    ax.set_title(title, fontsize=12)
    ax.legend(frameon=False, fontsize=9)
    return _save(fig, out)


def plot_aqi_level_share(df: pd.DataFrame, out: Path) -> Path:
    levels = [name for _, name in config.AQI_LEVELS]
    share = (
        df.groupby(["city", "aqi_level"]).size().unstack(fill_value=0)
        .reindex(columns=levels, fill_value=0)
    )
    share = share.div(share.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bottom = np.zeros(len(share))
    colors = ["#4CAF50", "#FFEB3B", "#FF9800", "#FF5722", "#B71C1C", "#5D4037"]
    for level, color in zip(levels, colors, strict=False):
        if level not in share.columns:
            continue
        vals = share[level].to_numpy()
        ax.bar(share.index, vals, bottom=bottom, label=level, color=color, alpha=0.9)
        bottom += vals
    ax.set_ylabel("占比（%）")
    ax.set_title("各城市 AQI 等级小时占比", fontsize=13)
    ax.legend(ncol=6, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.22))
    return _save(fig, out)


def render_all(
    df: pd.DataFrame,
    pred: pd.DataFrame | None = None,
    importance: pd.DataFrame | None = None,
    r2: float | None = None,
    out_dir: Path | None = None,
) -> list[Path]:
    setup_style()
    out_dir = out_dir or config.FIGURES
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_monthly_trend(df, out_dir / "fig1_monthly_trend.png"),
        plot_city_distribution(df, out_dir / "fig2_city_distribution.png"),
        plot_hour_month_heatmap(df, out_dir / "fig3_hour_month_heatmap.png"),
        plot_correlation(df, out_dir / "fig4_correlation.png"),
        plot_aqi_level_share(df, out_dir / "fig5_aqi_level_share.png"),
    ]
    if importance is not None:
        paths.append(plot_feature_importance(importance, out_dir / "fig6_feature_importance.png"))
    if pred is not None:
        paths.append(plot_pred_vs_true(pred, out_dir / "fig7_pred_vs_true.png", r2=r2))
    return paths
