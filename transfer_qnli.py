
import pandas as pd
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from sentence_transformers import SentenceTransformer

import matplotlib.pyplot as plt
import seaborn as sns

print("========== 开始 QNLI 跨场景实验 ==========")

# 读取数据
train_data = pd.read_csv("data/QNLI/train.csv")
valid_data = pd.read_csv("data/QNLI/validation.csv")

print("训练集数量：", len(train_data))
print("验证集数量：", len(valid_data))

X_train = (
    train_data["text_a"].fillna("").astype(str) + " " +
    train_data["text_b"].fillna("").astype(str)
)

X_valid = (
    valid_data["text_a"].fillna("").astype(str) + " " +
    valid_data["text_b"].fillna("").astype(str)
)

y_train = train_data["label"]
y_valid = valid_data["label"]

os.makedirs("results", exist_ok=True)

# 模型 A：TF-IDF
print("\n========== QNLI TF-IDF 模型 ==========")

vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_valid_tfidf = vectorizer.transform(X_valid)

model_a = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model_a.fit(X_train_tfidf, y_train)
pred_a = model_a.predict(X_valid_tfidf)

acc_a = accuracy_score(y_valid, pred_a)
f1_a = f1_score(y_valid, pred_a, average="macro")

report_a = classification_report(
    y_valid, pred_a, zero_division=0
)

print("TF-IDF Accuracy：", acc_a)
print("TF-IDF Macro-F1：", f1_a)
print(report_a)

with open("results/qnli_tfidf_report.txt", "w", encoding="utf-8") as f:
    f.write("Accuracy：" + str(acc_a) + "\n")
    f.write("Macro-F1：" + str(f1_a) + "\n\n")
    f.write(report_a)

cm_a = confusion_matrix(y_valid, pred_a)

plt.figure(figsize=(7, 6))
sns.heatmap(cm_a, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("QNLI TF-IDF Confusion Matrix")
plt.tight_layout()
plt.savefig("results/qnli_tfidf_matrix.png", dpi=300)
plt.close()

# 模型 B：Sentence Transformer
print("\n========== QNLI Sentence Transformer 模型 ==========")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("正在提取训练集向量...")
X_train_vector = model.encode(
    X_train.tolist(),
    batch_size=64,
    show_progress_bar=True
)

print("正在提取验证集向量...")
X_valid_vector = model.encode(
    X_valid.tolist(),
    batch_size=64,
    show_progress_bar=True
)

model_b = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model_b.fit(X_train_vector, y_train)
pred_b = model_b.predict(X_valid_vector)

acc_b = accuracy_score(y_valid, pred_b)
f1_b = f1_score(y_valid, pred_b, average="macro")

report_b = classification_report(
    y_valid, pred_b, zero_division=0
)

print("Sentence Transformer Accuracy：", acc_b)
print("Sentence Transformer Macro-F1：", f1_b)
print(report_b)

with open("results/qnli_transformer_report.txt", "w", encoding="utf-8") as f:
    f.write("Accuracy：" + str(acc_b) + "\n")
    f.write("Macro-F1：" + str(f1_b) + "\n\n")
    f.write(report_b)

cm_b = confusion_matrix(y_valid, pred_b)

plt.figure(figsize=(7, 6))
sns.heatmap(cm_b, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("QNLI Sentence Transformer Confusion Matrix")
plt.tight_layout()
plt.savefig("results/qnli_transformer_matrix.png", dpi=300)
plt.close()

# 保存模型对比结果
comparison = pd.DataFrame({
    "Model": ["TF-IDF", "Sentence Transformer"],
    "Accuracy": [acc_a, acc_b],
    "Macro-F1": [f1_a, f1_b]
})

comparison.to_csv(
    "results/qnli_model_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n========== QNLI 模型对比 ==========")
print(comparison)

print("\n结果已经保存到 results 文件夹！")
print("========== QNLI 实验结束 ==========")
