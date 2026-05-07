"""
数据预处理工具包
包含数据聚合器、JSON转换器和表转换器
"""
from .data_deal_concat import CSVAggregator
from .jsondata_converter_new import JsonToCsvConverter
from .longtable_converter1 import LongToWideConverterPro
from .longtable_converter2 import LongToWideConverter

__version__ = "1.0.0"
__all__ = [
    'CSVAggregator',
    'JsonToCsvConverter',
    'LongToWideConverterPro',
    'LongToWideConverter'
]