
import pandas as pd
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

print("========== 开始误判样本分析 ==========")

# 读取数据
train_data = pd.read_csv("data/QEvasion/train.csv")
test_data = pd.read_csv("data/QEvasion/test.csv")

X_train = (
    train_data["text_a"].fillna("").astype(str) + " " +
    train_data["text_b"].fillna("").astype(str)
)

X_test = (
    test_data["text_a"].fillna("").astype(str) + " " +
    test_data["text_b"].fillna("").astype(str)
)

y_train = train_data["label"]
y_test = test_data["label"]

# 提取 TF-IDF 特征
vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 训练模型
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train_tfidf, y_train)

# 预测
y_pred = model.predict(X_test_tfidf)

print("模型预测完成！")
print("Accuracy：", accuracy_score(y_test, y_pred))
print("Macro-F1：", f1_score(y_test, y_pred, average="macro"))

# 整理预测结果
result = test_data.copy()
result["true_label"] = y_test
result["predicted_label"] = y_pred
result["is_wrong"] = result["true_label"] != result["predicted_label"]

# 找出所有预测错误的样本
wrong_data = result[result["is_wrong"]].copy()

print("\n预测错误样本数量：", len(wrong_data))

# 随机选取五条错误样本
five_samples = wrong_data.sample(
    n=min(5, len(wrong_data)),
    random_state=42
)

# 保存五条错误样本
os.makedirs("results", exist_ok=True)

five_samples[
    ["text_a", "text_b", "true_label", "predicted_label"]
].to_csv(
    "results/five_error_samples.csv",
    index=False,
    encoding="utf-8-sig"
)

# 输出五条错误样本
print("\n========== 五条误判样本 ==========")

for i, row in enumerate(five_samples.itertuples(), 1):
    print("\n第", i, "条误判样本")
    print("问题：", row.text_a)
    print("回答：", row.text_b)
    print("真实标签：", row.true_label)
    print("预测标签：", row.predicted_label)

print("\n五条误判样本已经保存！")
print("文件位置：results/five_error_samples.csv")
print("========== 误判样本分析结束 ==========")
