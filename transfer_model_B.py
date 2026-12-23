
import pandas as pd
import os

from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import matplotlib.pyplot as plt
import seaborn as sns

print("========== 开始 Sentence Transformer 模型实验 ==========")

# 读取数据
train_data = pd.read_csv("data/QEvasion/train.csv")
test_data = pd.read_csv("data/QEvasion/test.csv")

print("训练集数量：", len(train_data))
print("测试集数量：", len(test_data))

# 合并问题和回答
X_train = (
    train_data["text_a"].fillna("").astype(str) + " " +
    train_data["text_b"].fillna("").astype(str)
).tolist()

X_test = (
    test_data["text_a"].fillna("").astype(str) + " " +
    test_data["text_b"].fillna("").astype(str)
).tolist()

y_train = train_data["label"]
y_test = test_data["label"]

# 加载预训练模型
print("\n正在加载 Sentence Transformer 模型...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("预训练模型加载完成！")

# 提取文本向量
print("\n正在提取训练集文本向量...")

X_train_vector = model.encode(
    X_train,
    batch_size=32,
    show_progress_bar=True
)

print("\n正在提取测试集文本向量...")

X_test_vector = model.encode(
    X_test,
    batch_size=32,
    show_progress_bar=True
)

print("\n文本向量提取完成！")

# 建立逻辑回归分类器
classifier = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

classifier.fit(X_train_vector, y_train)

print("逻辑回归模型训练完成！")

# 预测
y_pred = classifier.predict(X_test_vector)

# 计算评价指标
accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")

print("\n========== 模型评价结果 ==========")
print("Accuracy：", accuracy)
print("Macro-F1：", macro_f1)

# 分类报告
report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print("\n========== 分类报告 ==========")
print(report)

# 保存结果
os.makedirs("results", exist_ok=True)

with open("results/transformer_report.txt", "w", encoding="utf-8") as f:
    f.write("Accuracy：" + str(accuracy) + "\n")
    f.write("Macro-F1：" + str(macro_f1) + "\n\n")
    f.write(report)

# 绘制混淆矩阵
labels = sorted(y_test.unique())

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

plt.figure(figsize=(12, 9))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Sentence Transformer Confusion Matrix")
plt.tight_layout()

plt.savefig("results/transformer_confusion_matrix.png", dpi=300)
plt.show()

print("当前工作目录：", os.getcwd())
print("结果文件夹绝对路径：", os.path.abspath("results"))
print("报告文件是否存在：", os.path.exists("results/transformer_report.txt"))
print("混淆矩阵是否存在：", os.path.exists("results/transformer_confusion_matrix.png"))
print("\n实验结果已经保存到 results 文件夹！")
print("========== Sentence Transformer 实验结束 ==========")
