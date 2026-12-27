"""全局配置：路径、城市清单、数据字段、模型超参数。

所有"魔法数字"集中在本模块，便于在答辩现场只改一处即可复跑不同条件。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------- 路径
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
MODELS = ROOT / "models"

for _p in (DATA_RAW, DATA_PROCESSED, RESULTS, FIGURES, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 数据范围
# 取 2023-01-01 至 2025-12-31 共 3 个完整年，避免跨年不完整带来的季节偏差。
START_DATE = "2023-01-01"
END_DATE = "2025-12-31"

# 城市：覆盖热带、亚热带、温带、西北干旱与东北严寒五类气候区，
# 使"气候背景 -> 污染物浓度"的差异可以在同一张图里被观察到。
CITIES: dict[str, tuple[float, float]] = {
    "三亚": (18.2528, 109.5119),
    "海口": (20.0440, 110.1999),
    "广州": (23.1291, 113.2644),
    "上海": (31.2304, 121.4737),
    "成都": (30.5728, 104.0668),
    "北京": (39.9042, 116.4074),
    "西安": (34.3416, 108.9398),
    "哈尔滨": (45.8038, 126.5350),
}

# Open-Meteo 的变量名 -> 本项目列名
AIR_VARS = {
    "pm2_5": "pm25",
    "pm10": "pm10",
    "carbon_monoxide": "co",
    "nitrogen_dioxide": "no2",
    "sulphur_dioxide": "so2",
    "ozone": "o3",
}
WEATHER_VARS = {
    "temperature_2m": "temp",
    "relative_humidity_2m": "rh",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_dir",
    "precipitation": "precip",
    "surface_pressure": "pressure",
}

AIR_API = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_API = "https://archive-api.open-meteo.com/v1/archive"

# 物理合理区间：超出即判为异常值（传感器漂移或单位错误）
VALUE_BOUNDS = {
    "pm25": (0.0, 1000.0),
    "pm10": (0.0, 1500.0),
    "co": (0.0, 20000.0),      # μg/m³
    "no2": (0.0, 800.0),
    "so2": (0.0, 1500.0),
    "o3": (0.0, 800.0),
    "temp": (-50.0, 55.0),
    "rh": (0.0, 100.0),
    "wind_speed": (0.0, 80.0),
    "precip": (0.0, 200.0),
    "pressure": (800.0, 1100.0),
}

# 缺失值最多连续插补的小时数，超过则丢弃，避免长段落"编造"数据
MAX_INTERPOLATE_GAP = 3

# ---------------------------------------------------------------- 模型
TEST_RATIO = 0.2          # 按时间末段 20% 作为测试集
CV_SPLITS = 5             # TimeSeriesSplit 折数


@dataclass(slots=True)
class RFParams:
    """随机森林超参数。取值理由见 docs/02-详细设计文档.md 第 5 节。

    n_estimators=150 / min_samples_leaf=3 是在 16GB 内存笔记本上实测的折中：
    再往上增加树数边际收益 < 0.002 R²，而训练时间线性增长。
    """

    n_estimators: int = 150
    max_depth: int | None = None
    min_samples_leaf: int = 3
    max_features: str = "sqrt"
    n_jobs: int = -1
    random_state: int = 42


@dataclass(slots=True)
class RunConfig:
    """一次实验的完整参数快照，写入 results/metrics.json 以便追溯。"""

    cities: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(CITIES))
    start_date: str = START_DATE
    end_date: str = END_DATE
    test_ratio: float = TEST_RATIO
    cv_splits: int = CV_SPLITS
    rf: RFParams = field(default_factory=RFParams)


# 国标 AQI 分级（HJ 633-2012）：(IAQI 上限, 等级名)
AQI_LEVELS = [
    (50, "优"),
    (100, "良"),
    (150, "轻度污染"),
    (200, "中度污染"),
    (300, "重度污染"),
    (500, "严重污染"),
]
