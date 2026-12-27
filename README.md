# 城市空气质量数据分析与 PM2.5 预测平台

一个从数据采集到结果报告完整闭环的大数据实训项目：抓取 8 个城市 3 年的逐小时空气质量与气象数据，
完成清洗、特征工程、随机森林建模与可视化，最终产出可离线打开的单文件 HTML 报告。

- **题目**：基于 Python 的城市空气质量数据分析与 PM2.5 预测
- **课程**：大数据综合实训（江西水利电力大学 信息工程学院）
- **数据源**：Open-Meteo 公开接口（CAMS 空气质量再分析 + ERA5 气象再分析），无需申请密钥
- **技术栈**：Python 3.11+ / pandas / scikit-learn / matplotlib / pytest / GitHub Actions

## 快速开始

```bash
pip install -r requirements.txt
pip install -e .

# 一键复跑（首次会联网抓取并缓存原始 JSON，之后可离线）
python -m aqi.cli run-all

# 完全离线复跑
python -m aqi.cli run-all --offline

# 换条件复测（例如只跑 2 个城市、1 年）
python -m aqi.cli run-all --cities 三亚,北京 --start 2024-01-01 --end 2024-12-31

# 本地预览报告
python -m aqi.cli serve --port 8000
```

跑完在 `results/` 下得到：

| 产物 | 说明 |
| --- | --- |
| `results/report.html` | 单文件 HTML 报告（图片以 base64 内嵌） |
| `results/metrics.json` | 三组模型指标 + 交叉验证结果 + 参数快照 |
| `results/quality_report.json` | 清洗各阶段计数与缺失率 |
| `results/figures/*.png` | 7 张图 |
| `results/per_city_metrics.csv` | 分城市误差 |
| `results/feature_importance.csv` | 特征重要性 |

## 项目结构

```
city-aqi-analysis/
├── src/aqi/
│   ├── config.py       # 路径、城市清单、字段映射、超参数（唯一配置入口）
│   ├── ingest.py       # 采集：Open-Meteo 调用 + JSON 缓存 + 失败重试
│   ├── clean.py        # 清洗：异常值、缺口插补、AQI 计算（HJ 633-2012）
│   ├── features.py     # 特征：时间/滞后/滚动/差分/气象/城市哑变量
│   ├── train.py        # 建模：时间切分、持续性与线性基线、随机森林、CV
│   ├── evaluate.py     # 指标：MAE/RMSE/R²/MAPE/命中率、分城市评估
│   ├── visualize.py    # 可视化：7 张图
│   ├── report.py       # 报告：单文件 HTML
│   └── cli.py          # 命令行入口
├── tests/              # 58 个单元测试，全部离线可跑
├── docs/               # 总体设计、详细设计、测试计划、AI 协作记录
├── data/               # raw（缓存原始 JSON）/ processed（清洗结果）
├── results/            # 指标、图、报告
├── models/             # joblib 模型
└── .github/workflows/ci.yml
```

## 设计文档

- [总体设计文档](docs/01-总体设计文档.md)
- [详细设计文档](docs/02-详细设计文档.md)
- [测试计划与记录](docs/03-测试计划与记录.md)
- [AI 协作与决策记录](docs/04-AI协作与决策记录.md)

## 复现要点

1. **不依赖随机打乱**：测试集取时间末段 20%，避免"用未来预测过去"。
2. **原始数据可追溯**：`data/raw/*.json` 是接口原始响应，删掉即重新抓取。
3. **参数快照**：每次运行把超参数、切分边界、样本数写入 `results/metrics.json`。
4. **测试不联网**：单测全部用合成夹具，CI 里也能跑。
