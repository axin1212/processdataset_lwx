from setuptools import setup, find_packages

setup(
    name="ts_dataflow",  # 包名称，可自定义
    version="1.0.7",       # 版本号
    author="v1",
    packages=find_packages(),  # 自动发现所有包含__init__.py的包
    python_requires=">=3.6",  # Python版本要求
    # author_email="xiatianhao@email.com",
    description="Data workflow for data check, process and visualization",
    install_requires=[
        "pandas",
        "psutil",
        "pyarrow",
        "openpyxl",
        "numpy",
        'plotly',
        'scikit-learn',
        'chardet',
        'matplotlib',
        'pyod',
        'joblib',
        'scipy',
        'tqdm',
        'torch',
        'suod',
        'numba',
    ],
)