"""时间序列数据质量检测模块

该模块提供完整的时间序列数据质量检测功能，包括：
- 时间格式规范性检测
- 时间戳唯一性检测
- 数据完整性检测

主要组件：
- DataQualityChecker: 数据质量检测主控制器
- timeformat_check: 时间格式检测模块
- time_uniqueness_check: 时间唯一性检测模块
- Integrity_check: 数据完整性检测模块
"""

# 版本信息
__version__ = '0.2.0'
__author__ = 'ts_dataflow team'
__description__ = '时间序列数据质量检测模块'

# 从主控制器导入主要类和函数
from .quality_check import DataQualityChecker

# 导入各个检测模块
from . import timeformat_check
from . import time_uniqueness_check
from . import Integrity_check

# 从各模块导入关键类和方法

__all__ = [
    'DataQualityChecker',
    'timeformat_check',
    'time_uniqueness_check',
    'Integrity_check'
]