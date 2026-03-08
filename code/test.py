import config as project_config
# import pandas as pd
# df = pd.read_csv("../../Merged_data/7/aug_train.csv")
# # df = pd.read_csv("./data/AM_Electronics/train.csv")
# print(df.iloc[:, 1].apply(type).value_counts())
# print(df.iloc[1, :])
# print(df.iloc[1, :].apply(type).value_counts())
# # print(df.iloc[:, 1])  # 查看第1列的唯一值



import pandas as pd

# 读取两个CSV文件
df1 = pd.read_csv('./1/factuals_counterfactuals.csv')
df2 = pd.read_csv(os.path.join(project_config.MERGED_DATA_DIR, "1", "aug_train.csv"))

# 确保列名一致（如果列名不同，请调整）
# 假设两表都有 'user' 和 'item' 列
# 合并两个表，基于 user 和 item 匹配
merged = df1.merge(df2, on=['user', 'item'], suffixes=('_fact', '_aug'), how='inner')

# 只取前5条
result = merged.head(5)

# 打印结果
# print("匹配的前5条数据 (user, item 相同):")
# print(result[['user', 'item']].to_string(index=False))

# 如果你想看完整信息，取消下面注释
print("\n完整匹配数据:")
print(result)