from pyod.models.pca import PCA
from pyod.models.suod import SUOD
from pyod.models.inne import INNE
from pyod.models.knn import KNN
from pyod.models.iforest import IForest
from pyod.models.alad import ALAD
from pyod.models.ocsvm import OCSVM
from pyod.models.ecod import ECOD
from pyod.models.hbos import HBOS



# 定义所有可用的异常检测模型
__all__ = [
    "PCA", "IForest", "SUOD", "INNE", "KNN", "ALAD", "OCSVM", "ECOD", "HBOS"
]

# 可选：添加模型描述信息
MODEL_DESCRIPTIONS = {
    "PCA": "主成分分析异常检测",
    "IForest": "孤立森林异常检测",
    "SUOD": "可扩展无监督离群点检测",
    "INNE": "孤立最近邻异常检测",
    "KNN": "K近邻异常检测",
    "ALAD": "对抗性自动编码器异常检测",
    "OCSVM": "一类支持向量机异常检测",
    "ECOD": "经验累积分布异常检测",
    "HBOS": "基于直方图的异常检测"
}