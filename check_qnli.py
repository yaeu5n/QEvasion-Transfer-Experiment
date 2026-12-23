import pandas as pd

train_data = pd.read_csv("data/QNLI/train.csv")
valid_data = pd.read_csv("data/QNLI/validation.csv")

print("========== QNLI 数据检查 ==========")

print("训练集数量：", len(train_data))
print("验证集数量：", len(valid_data))

print("\n训练集字段：")
print(train_data.columns.tolist())

print("\n训练集前五条数据：")
print(train_data.head())

print("\n训练集标签分布：")
print(train_data["label"].value_counts())

print("\n验证集标签分布：")
print(valid_data["label"].value_counts())

print("\n检查完成！")