"""命令行入口：分步执行 + 一键复跑。

示例
----
python -m aqi.cli run-all
python -m aqi.cli run-all --cities 三亚,北京 --start 2024-01-01 --end 2024-12-31
python -m aqi.cli run-all --offline
python -m aqi.cli serve --port 8000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from . import clean, config, evaluate, features, ingest, report, train, visualize

PROCESSED_CSV = config.DATA_PROCESSED / "hourly_clean.csv"
QUALITY_JSON = config.RESULTS / "quality_report.json"


def log(msg: str, t0: float | None = None) -> None:
    stamp = time.strftime("%H:%M:%S")
    tail = f"   [{time.perf_counter() - t0:.1f}s]" if t0 else ""
    print(f"[{stamp}] {msg}{tail}", flush=True)


def _cities_from_arg(value: str | None) -> dict[str, tuple[float, float]]:
    if not value:
        return dict(config.CITIES)
    picked = {}
    for name in [c.strip() for c in value.split(",") if c.strip()]:
        if name not in config.CITIES:
            raise SystemExit(f"未知城市：{name}，可选：{', '.join(config.CITIES)}")
        picked[name] = config.CITIES[name]
    return picked


def stage_ingest(args) -> pd.DataFrame:
    t0 = time.perf_counter()
    cities = _cities_from_arg(args.cities)
    df = ingest.load_all(
        cities=cities,
        start=args.start,
        end=args.end,
        offline=getattr(args, "offline", False),
    )
    path = ingest.save_raw(df)
    log(f"采集完成：{len(df):,} 行 / {len(cities)} 城市 -> {path.name}", t0)
    return df


def stage_clean(df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    t0 = time.perf_counter()
    if df is None:
        df = pd.read_csv(config.DATA_RAW / "raw_hourly.csv", parse_dates=["time"])
    cleaned, qr = clean.clean(df)
    cleaned.to_csv(PROCESSED_CSV, index=False, encoding="utf-8-sig")
    QUALITY_JSON.write_text(json.dumps(qr.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"清洗完成：{qr.summary()} -> {PROCESSED_CSV.name}", t0)
    return cleaned, qr.as_dict()


def stage_train(cleaned: pd.DataFrame, qr: dict, horizon: int = 1, out_dir: Path | None = None) -> dict:
    t0 = time.perf_counter()
    X, y, meta = features.build_dataset(cleaned, horizon=horizon)
    log(f"特征构造：{X.shape[0]:,} 行 × {X.shape[1]} 特征（预测步长 h={horizon}）", t0)
    t1 = time.perf_counter()
    out = train.run(X, y, meta, out_dir=out_dir)
    m = out["metrics"]["random_forest"]
    log(
        f"建模完成：R²={m['r2']} MAE={m['mae']} RMSE={m['rmse']} "
        f"(训练/测试 {out['metrics']['split']['train_rows']:,}/{out['metrics']['split']['test_rows']:,})",
        t1,
    )
    return out


def stage_viz(cleaned: pd.DataFrame, out: dict, out_dir: Path | None = None) -> list[Path]:
    t0 = time.perf_counter()
    fig_dir = (out_dir / "figures") if out_dir else config.FIGURES
    paths = visualize.render_all(
        cleaned,
        pred=out["predictions"],
        importance=out["importance"],
        r2=out["metrics"]["random_forest"]["r2"],
        out_dir=fig_dir,
    )
    log(f"图表输出 {len(paths)} 张 -> {fig_dir}", t0)
    return paths


def stage_report(out: dict, qr: dict, figures: list[Path], out_dir: Path | None = None) -> Path:
    t0 = time.perf_counter()
    path = report.build_html(
        metrics=out["metrics"],
        quality=qr,
        per_city=out["per_city"],
        importance=out["importance"],
        figures=figures,
        out_path=(out_dir / "report.html") if out_dir else None,
    )
    report.save_metrics_json(out["metrics"], qr, (out_dir / "run_summary.json") if out_dir else None)
    log(f"报告生成 -> {path}", t0)
    return path


def cmd_run_all(args) -> None:
    total = time.perf_counter()
    out_dir = Path(args.out).resolve() if getattr(args, "out", None) else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    log(f"=== 开始一键流水线（h={args.horizon}）===")
    raw = stage_ingest(args)
    cleaned, qr = stage_clean(raw)
    out = stage_train(cleaned, qr, horizon=args.horizon, out_dir=out_dir)
    figs = stage_viz(cleaned, out, out_dir=out_dir)
    stage_report(out, qr, figs, out_dir=out_dir)
    log(f"=== 全部完成，总耗时 {time.perf_counter() - total:.1f}s ===")


def cmd_serve(args) -> None:
    import functools
    import http.server
    import socketserver

    target = config.RESULTS / "report.html"
    if not target.exists():
        raise SystemExit("results/report.html 不存在，请先执行 run-all")
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(config.RESULTS)
    )
    with socketserver.TCPServer(("127.0.0.1", args.port), handler) as httpd:
        log(f"报告服务已启动：http://127.0.0.1:{args.port}/report.html （Ctrl+C 结束）")
        httpd.serve_forever()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aqi", description="城市空气质量数据分析与 PM2.5 预测")
    sub = p.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--cities", help="逗号分隔的城市名，默认使用 config 中的 8 个城市")
    common.add_argument("--start", default=config.START_DATE)
    common.add_argument("--end", default=config.END_DATE)

    for name, help_text in [
        ("ingest", "仅采集数据"),
        ("clean", "仅清洗数据"),
        ("run-all", "采集-清洗-建模-可视化-报告 全流程"),
    ]:
        sp = sub.add_parser(name, parents=[common], help=help_text)
        sp.add_argument("--offline", action="store_true", help="只用本地缓存，不联网")

    run_all = sub.choices["run-all"]
    run_all.add_argument("--horizon", type=int, default=1, help="预测步长（小时），默认 1")
    run_all.add_argument("--out", help="结果输出目录，默认 results/（用于变更条件复测）")

    serve = sub.add_parser("serve", help="本地预览 HTML 报告")
    serve.add_argument("--port", type=int, default=8000)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run-all":
        cmd_run_all(args)
    elif args.command == "ingest":
        stage_ingest(args)
    elif args.command == "clean":
        stage_clean()
    elif args.command == "serve":
        cmd_serve(args)
    else:  # pragma: no cover
        raise SystemExit(f"未知命令：{args.command}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
