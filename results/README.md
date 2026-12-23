# 对话问答回避检测与跨场景迁移分析

## 一、项目简介

本项目主要研究对话问答中的回答回避现象，使用自然语言处理方法识别回答是否清晰、直接，以及回答中可能存在的回避策略。

实验使用 QEvasion 数据集进行回答回避分类，并使用 QNLI 数据集开展跨任务场景对比实验。同时，通过改变训练数据比例，研究训练数据数量对模型效果的影响，并分析模型的误判样本。

## 二、实验方法

本项目主要使用以下两种模型：

1. **TF-IDF + Logistic Regression**：使用 TF-IDF 提取文本特征，再通过逻辑回归进行分类。
2. **Sentence Transformer + Logistic Regression**：使用 `all-MiniLM-L6-v2` 提取句向量，再通过逻辑回归进行分类。

主要评价指标包括 Accuracy、Macro-F1、Precision、Recall 和 F1-score。

## 三、数据集

- QEvasion：用于回答回避类型分类实验。
- QNLI：用于不同任务场景下的模型对比实验。

## 四、实验内容

1. QEvasion 数据预处理与模型训练。
2. 两种文本表示方法的分类效果对比。
3. QNLI 数据集上的模型实验。
4. 不同训练数据比例下的模型效果对比。
5. 五条误判样本分析。

## 五、项目文件

- `data_process.py`：下载和整理实验数据。
- `baseline_model.py`：TF-IDF 模型实验。
- `transfer_model_A.py`：模型 A 实验。
- `transfer_model_B.py`：Sentence Transformer 模型实验。
- `transfer_qnli.py`：QNLI 数据集实验。
- `data_efficiency.py`：训练数据比例实验。
- `error_analysis.py`：误判样本分析。
- `data/`：数据文件。
- `results/`：实验结果和图表。
- `models/`：模型相关文件。

## 六、环境配置

建议使用 Python 3.10 或更高版本。

安装所需依赖：

```bash
python -m pip install datasets pandas numpy scikit-learn sentence-transformers matplotlib
```

## 七、运行说明

建议按照以下顺序运行：

1. `data_process.py`
2. `baseline_model.py`
3. `transfer_model_A.py`
4. `transfer_model_B.py`
5. `transfer_qnli.py`
6. `data_efficiency.py`
7. `error_analysis.py`

运行前请确保 Python 环境已经安装所需依赖。

## 八、说明

本项目为自然语言处理课程实验项目，实验结果仅用于课程研究和模型对比分析。