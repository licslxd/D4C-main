import config as project_config
import pandas as pd
import numpy as np

# 1. 安全读取：分块处理大文件（每块10,000行）
chunk_size = 10000
int_samples = []  # 存储整数类型样本
str_samples = []  # 存储字符串类型样本

# 2. 逐块读取并过滤
for chunk in pd.read_csv(
    os.path.join(project_config.MERGED_DATA_DIR, "7", "aug_train.csv"), 
    chunksize=chunk_size,
    low_memory=False,  # 消除警告
    usecols=['item']   # 只读取需要的列
):
    # 分离不同类型
    int_mask = chunk['item'].apply(lambda x: isinstance(x, (int, np.integer)))
    str_mask = chunk['item'].apply(lambda x: isinstance(x, str))
    
    # 收集样本（每种类型最多10个）
    if len(int_samples) < 10:
        int_samples.extend(chunk.loc[int_mask, 'item'].head(10 - len(int_samples)).tolist())
    if len(str_samples) < 10:
        str_samples.extend(chunk.loc[str_mask, 'item'].head(10 - len(str_samples)).tolist())
    
    # 提前终止条件
    if len(int_samples) >= 10 and len(str_samples) >= 10:
        break

# 3. 打印结果
print("=== 整数类型样本 (应为字符串!) ===")
for i, val in enumerate(int_samples[:10], 1):
    print(f"{i}. {val} (type: {type(val).__name__})")

print("\n=== 字符串类型样本 (正常) ===")
for i, val in enumerate(str_samples[:10], 1):
    print("=== 整数类型样本 (应为字符串!) ===")
for i, val in enumerate(int_samples[:10], 1):
    print(f"{i}. {val} (type: {type(val).__name__})")

print("=== 整数类型样本 (应为字符串!) ===")
for i, val in enumerate(int_samples[:10], 1):
    print(f"{i}. {val} (type: {type(val).__name__})")

print("\n=== 字符串类型样本 (正常) ===")
for i, val in enumerate(str_samples[:10], 1):
    print(f"{i}. {val} (type: {type(val).__name__})")