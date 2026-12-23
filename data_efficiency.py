
import pandas as pd
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from sentence_transformers import SentenceTransformer

print("========== 开始数据效率实验 ==========")

train_data = pd.read_csv("data/QNLI/train.csv")
valid_data = pd.read_csv("data/QNLI/validation.csv")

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

# 加载预训练模型
print("\n正在加载 Sentence Transformer...")
sentence_model = SentenceTransformer("all-MiniLM-L6-v2")

# 提取固定验证集向量
print("\n正在提取验证集向量...")
valid_vectors = sentence_model.encode(
    X_valid.tolist(),
    batch_size=64,
    show_progress_bar=True
)

results = []

# 依次使用不同训练数据比例
for ratio in [0.1, 0.3, 1.0]:

    print("\n========== 训练数据比例：", int(ratio * 100), "% ==========")

    if ratio == 1.0:
        sample_data = train_data.copy()
    else:
        sample_data, _ = train_test_split(
            train_data,
            train_size=ratio,
            stratify=y_train,
            random_state=42
        )

    sample_text = (
        sample_data["text_a"].fillna("").astype(str) + " " +
        sample_data["text_b"].fillna("").astype(str)
    )

    sample_label = sample_data["label"]

    print("当前训练数据数量：", len(sample_data))

    # 模型 A：TF-IDF
    print("\n开始训练 TF-IDF 模型...")

    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        stop_words="english"
    )

    train_tfidf = vectorizer.fit_transform(sample_text)
    valid_tfidf = vectorizer.transform(X_valid)

    model_a = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    model_a.fit(train_tfidf, sample_label)

    pred_a = model_a.predict(valid_tfidf)

    acc_a = accuracy_score(y_valid, pred_a)
    f1_a = f1_score(y_valid, pred_a, average="macro")

    print("TF-IDF Accuracy：", acc_a)
    print("TF-IDF Macro-F1：", f1_a)

    results.append({
        "Training Ratio": str(int(ratio * 100)) + "%",
        "Training Size": len(sample_data),
        "Model": "TF-IDF",
        "Accuracy": acc_a,
        "Macro-F1": f1_a
    })

    # 模型 B：Sentence Transformer
    print("\n开始提取训练集向量...")

    train_vectors = sentence_model.encode(
        sample_text.tolist(),
        batch_size=64,
        show_progress_bar=True
    )

    model_b = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    model_b.fit(train_vectors, sample_label)

    pred_b = model_b.predict(valid_vectors)

    acc_b = accuracy_score(y_valid, pred_b)
    f1_b = f1_score(y_valid, pred_b, average="macro")

    print("Sentence Transformer Accuracy：", acc_b)
    print("Sentence Transformer Macro-F1：", f1_b)

    results.append({
        "Training Ratio": str(int(ratio * 100)) + "%",
        "Training Size": len(sample_data),
        "Model": "Sentence Transformer",
        "Accuracy": acc_b,
        "Macro-F1": f1_b
    })

# 保存实验结果
result_data = pd.DataFrame(results)

result_data.to_csv(
    "results/data_efficiency_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n========== 数据效率 实验最终结果 ==========")
print(result_data)

print("\n实验结果已保存到 results/data_efficiency_results.csv")
print("========== 数据效率实验结束 ==========")

