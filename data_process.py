
from datasets import load_dataset
import os
print("========== 开始下载 QEvasion 数据集 ==========")

qevasion = load_dataset("ailsntua/QEvasion")

print("\nQEvasion 数据集下载成功！")
print("数据划分：", list(qevasion.keys()))

for split in qevasion.keys():
    print("\n当前划分：", split)
    print("数据量：", len(qevasion[split]))
    print("字段名称：", qevasion[split].column_names)

    if len(qevasion[split]) > 0:
        print("第一条数据：")
        print(qevasion[split][0])

print("\n========== 开始下载 QNLI 数据集 ==========")

qnli = load_dataset("nyu-mll/glue", "qnli")

print("\nQNLI 数据集下载成功！")
print("数据划分：", list(qnli.keys()))

for split in qnli.keys():
    print("\n当前划分：", split)
    print("数据量：", len(qnli[split]))
    print("字段名称：", qnli[split].column_names)

    if len(qnli[split]) > 0:
        print("第一条数据：")
        print(qnli[split][0])

print("\n========== 两个数据集检查完成 ==========")




from collections import Counter

print("\n========== QEvasion 标签统计 ==========")

for split in qevasion.keys():
    print("\n数据划分：", split)

    for column in ["clarity_label", "evasion_label"]:
        labels = qevasion[split][column]
        counts = Counter(
            str(label).strip() if label is not None else "空值"
            for label in labels
        )

        print("\n标签字段：", column)
        print("各类别数量：")

        for label, count in counts.items():
            print(label, ":", count)

print("\n========== QNLI 标签统计 ==========")

for split in ["train", "validation", "test"]:
    labels = qnli[split]["label"]
    counts = Counter(labels)

    print("\n数据划分：", split)
    print("各类别数量：")

    for label, count in counts.items():
        print(label, ":", count)

print("\n========== 标签检查完成 ==========")


print("\n========== 开始整理 QEvasion 数据 ==========")

import pandas as pd
from sklearn.model_selection import train_test_split

qevasion_data = []

for item in qevasion["train"]:
    question = item["question"]
    answer = item["interview_answer"]
    label = item["evasion_label"]

    if question and answer and label:
        qevasion_data.append({
            "text_a": question,
            "text_b": answer,
            "label": label
        })

qevasion_df = pd.DataFrame(qevasion_data)

qevasion_train, qevasion_test = train_test_split(
    qevasion_df,
    test_size=0.2,
    random_state=42,
    stratify=qevasion_df["label"]
)
os.makedirs("data/QEvasion", exist_ok=True)
os.makedirs("data/QNLI", exist_ok=True)
qevasion_train.to_csv(
    "data/QEvasion/train.csv",
    index=False,
    encoding="utf-8-sig"
)

qevasion_test.to_csv(
    "data/QEvasion/test.csv",
    index=False,
    encoding="utf-8-sig"
)

print("QEvasion 数据整理完成！")
print("训练集数量：", len(qevasion_train))
print("测试集数量：", len(qevasion_test))
print("类别数量：", qevasion_df["label"].nunique())


print("\n========== 开始整理 QNLI 数据 ==========")

qnli_train_data = pd.DataFrame({
    "text_a": qnli["train"]["question"],
    "text_b": qnli["train"]["sentence"],
    "label": qnli["train"]["label"]
})

qnli_test_data = pd.DataFrame({
    "text_a": qnli["validation"]["question"],
    "text_b": qnli["validation"]["sentence"],
    "label": qnli["validation"]["label"]
})

qnli_train_data.to_csv(
    "data/QNLI/train.csv",
    index=False,
    encoding="utf-8-sig"
)

qnli_test_data.to_csv(
    "data/QNLI/validation.csv",
    index=False,
    encoding="utf-8-sig"
)

print("QNLI 数据整理完成！")
print("训练集数量：", len(qnli_train_data))
print("验证集数量：", len(qnli_test_data))


print("\n========== 数据整理完成 ==========")
