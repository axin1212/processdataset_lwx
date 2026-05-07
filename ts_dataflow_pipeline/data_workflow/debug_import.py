import sys
import os

print("Python版本:", sys.version)
print("\nPython路径:")
for path in sys.path:
    print(f"  {path}")

print("\n检查site-packages:")
site_packages = None
for path in sys.path:
    if 'site-packages' in path:
        site_packages = path
        break

if site_packages:
    print(f"找到site-packages: {site_packages}")
    # 列出site-packages中的ts相关文件
    print("\nSite-packages中的ts相关文件:")
    for item in os.listdir(site_packages):
        if 'ts' in item:
            print(f"  {item}")

print("\n检查当前目录结构:")
current_dir = os.path.dirname(os.path.abspath(__file__))
print(f"当前目录: {current_dir}")
print("当前目录内容:")
for item in os.listdir(current_dir):
    print(f"  {item} - {'目录' if os.path.isdir(os.path.join(current_dir, item)) else '文件'}")

print("\n尝试直接导入ts_dp和ts_dqd:")
try:
    import ts_dp
    print("成功导入ts_dp")
except ImportError as e:
    print(f"无法导入ts_dp: {e}")

try:
    import ts_dqd
    print("成功导入ts_dqd")
except ImportError as e:
    print(f"无法导入ts_dqd: {e}")

print("\n尝试从当前目录导入:")
try:
    sys.path.insert(0, current_dir)
    import ts_dataflow
    print("成功从当前目录导入ts_dataflow")
    print("ts_dataflow属性:", dir(ts_dataflow))
except ImportError as e:
    print(f"无法从当前目录导入ts_dataflow: {e}")