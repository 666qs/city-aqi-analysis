"""城市空气质量数据分析与预测平台。

模块划分：
    ingest     数据采集（Open-Meteo 公开接口 + 本地缓存）
    clean      清洗、缺失插补、AQI 计算
    features   特征工程（时间/滞后/滚动/气象/城市）
    train      时间序列切分、基线对比、随机森林建模
    evaluate   统一误差指标
    visualize  图表输出
    report     HTML 结果报告
"""

__version__ = "1.0.0"
