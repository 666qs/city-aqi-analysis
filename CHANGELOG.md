# 变更记录

本项目按 4 个里程碑推进，每个里程碑对应一个 Pull Request，CI 全绿后合并到 `main`。

## v1.0.0（里程碑 M4：报告交付）

- 新增 `visualize.py`：7 张图（月趋势、城市分布、时段热力图、相关矩阵、AQI 等级占比、特征重要性、预测对照）
- 新增 `report.py`：单文件 HTML 报告，图片 base64 内嵌
- 新增 `cli.py`：`ingest / clean / run-all / serve` 子命令，支持 `--cities/--start/--end/--horizon/--out/--offline`
- 新增 `tests/test_report.py`：6 个用例
- 补齐 `docs/` 五份文档与 `CHANGELOG.md`

## v0.9.0（里程碑 M3：建模与评估）

- 新增 `train.py`：时间序列切分、持续性/线性/随机森林三组模型、TimeSeriesSplit 5 折、产物落盘
- 新增 `evaluate.py`：MAE/RMSE/R²/MAPE/±10 命中率、分城市评估
- 新增 `tests/test_train.py`：15 个用例，含"训练集最大时间 ≤ 测试集最小时间"断言

## v0.5.0（里程碑 M2：清洗与特征）

- 新增 `clean.py`：去重、物理区间裁剪、≤3 小时缺口插值、长缺口丢弃、HJ 633-2012 IAQI/AQI
- 新增 `features.py`：109 维特征（滞后 54 + 滚动 18 + 差分 6 + 时间 9 + 气象 3 + 城市 8 + 当期 11）
- 新增 `tests/test_clean.py`、`tests/test_features.py`：25 个用例，含防泄漏用例

## v0.2.0（里程碑 M1：数据采集）

- 新增 `ingest.py`：Open-Meteo 空气质量与气象接口、JSON 缓存、3 次退避重试、6 线程并发
- 新增 `tests/conftest.py`、`tests/test_ingest.py`：7 个用例
- 首次采集 8 城市 × 3 年 = 210,432 行

## v0.1.0（项目立项）

- 建立仓库骨架：`src/aqi/config.py`、`pyproject.toml`、`requirements.txt`、`.gitignore`
- 配置 GitHub Actions：lint（ruff 语法检查）、test（3.11/3.12 矩阵 + 覆盖率）、smoke（CLI 冒烟）
