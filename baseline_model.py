
import pandas as pd
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import matplotlib.pyplot as plt
import seaborn as sns

print("========== 开始 TF-IDF 基线模型实验 ==========")

# 读取整理后的数据
train_data = pd.read_csv("data/QEvasion/train.csv")
test_data = pd.read_csv("data/QEvasion/test.csv")

# 检查数据
print("训练集数量：", len(train_data))
print("测试集数量：", len(test_data))

# 合并问题和回答
X_train = (
    train_data["text_a"].fillna("").astype(str) + " " +
    train_data["text_b"].fillna("").astype(str)
)

X_test = (
    test_data["text_a"].fillna("").astype(str) + " " +
    test_data["text_b"].fillna("").astype(str)
)

# 提取标签
y_train = train_data["label"]
y_test = test_data["label"]

# TF-IDF 特征提取
vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF 特征提取完成！")

# 建立逻辑回归模型
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train_tfidf, y_train)

print("模型训练完成！")

# 预测
y_pred = model.predict(X_test_tfidf)

# 计算指标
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

with open("results/tfidf_report.txt", "w", encoding="utf-8") as f:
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
plt.title("TF-IDF Confusion Matrix")
plt.tight_layout()

plt.savefig("results/tfidf_confusion_matrix.png", dpi=300)
plt.show()

print("\n实验结果已经保存到 results 文件夹！")
print("========== TF-IDF 实验结束 ==========")
