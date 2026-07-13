"""
NLP 情感分析模型可视化脚本
生成：损失曲线、准确率曲线、指标雷达图、混淆矩阵、概率分布、ROC曲线、PR曲线
"""

import json
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "WenQuanYi Micro Hei", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False
plt.style.use("seaborn-v0_8-whitegrid")

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "plots"
OUTPUT_DIR.mkdir(exist_ok=True)


def load_trainer_state(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_predictions(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def load_metrics(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_train_logs(log_history: list) -> dict:
    """从 log_history 中分离训练和评估数据"""
    train_logs = []
    eval_logs = []

    for log in log_history:
        if "loss" in log and "eval_loss" not in log:
            train_logs.append(log)
        elif "eval_loss" in log:
            eval_logs.append(log)

    return {"train": train_logs, "eval": eval_logs}


def plot_loss_accuracy_curves(axs, logs_v3, logs_v2, name_v3="v3 (4 epochs)", name_v2="v2 (5 epochs)"):
    """绘制损失曲线和准确率曲线"""
    ax1, ax2 = axs

    # 提取 v3 数据
    train_v3, eval_v3 = logs_v3["train"], logs_v3["eval"]
    steps_v3 = [l["step"] for l in eval_v3]
    eval_loss_v3 = [l["eval_loss"] for l in eval_v3]
    eval_acc_v3 = [l["eval_accuracy"] for l in eval_v3]
    train_loss_v3 = []
    train_steps_v3 = []
    for l in train_v3:
        if l["step"] % 10 == 0:
            train_steps_v3.append(l["step"])
            train_loss_v3.append(l["loss"])

    # 提取 v2 数据
    train_v2, eval_v2 = logs_v2["train"], logs_v2["eval"]
    steps_v2 = [l["step"] for l in eval_v2]
    eval_loss_v2 = [l["eval_loss"] for l in eval_v2]
    eval_acc_v2 = [l["eval_accuracy"] for l in eval_v2]

    # 损失曲线
    ax1.plot(steps_v3, eval_loss_v3, "b-o", label=f"{name_v3} val_loss", markersize=4, linewidth=1.5)
    ax1.plot(steps_v2, eval_loss_v2, "r-s", label=f"{name_v2} val_loss", markersize=5, linewidth=1.5)
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Loss")
    ax1.set_title("Validation Loss Curve", fontweight="bold")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    # 准确率曲线
    ax2.plot(steps_v3, eval_acc_v3, "b-o", label=f"{name_v3} val_acc", markersize=4, linewidth=1.5)
    ax2.plot(steps_v2, eval_acc_v2, "r-s", label=f"{name_v2} val_acc", markersize=5, linewidth=1.5)
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Validation Accuracy Curve", fontweight="bold")
    ax2.legend(loc="lower right")
    ax2.grid(True, alpha=0.3)


def plot_metrics_radar(ax, metrics_v3, metrics_v2, labels=None):
    """绘制雷达图对比两个模型的各项指标"""
    if labels is None:
        labels = ["Accuracy", "Precision", "Recall", "F1", "Specificity"]

    # v3 指标
    v3_values = [
        metrics_v3["accuracy"],
        metrics_v3["precision"],
        metrics_v3["recall"],
        metrics_v3["f1"],
        metrics_v3["specificity"],
    ]

    # v2 指标
    v2_values = [
        metrics_v2["accuracy"],
        metrics_v2["precision"],
        metrics_v2["recall"],
        metrics_v2["f1"],
        metrics_v2["specificity"],
    ]

    # 雷达图参数
    num_vars = len(labels)
    angles = np.linspace(0, 2 * math.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]  # 闭合

    v3_values += v3_values[:1]
    v2_values += v2_values[:1]

    ax.set_theta_offset(math.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_rlabel_position(0)

    ax.plot(angles, v3_values, "b-o", linewidth=2, label="v3 (4 epochs)", markersize=6)
    ax.fill(angles, v3_values, alpha=0.25, color="blue")
    ax.plot(angles, v2_values, "r-s", linewidth=2, label="v2 (5 epochs)", markersize=6)
    ax.fill(angles, v2_values, alpha=0.25, color="red")

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0.5, 0.85)
    ax.set_title("Model Performance Comparison\n(Radar Chart)", fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))


def plot_confusion_matrix(ax, y_true, y_pred):
    """绘制混淆矩阵"""
    labels = ["Negative", "Positive"]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)

    ax.set_title("Confusion Matrix\n(v3 checkpoint-108)", fontweight="bold")

    total = cm.sum()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            pct = count / total * 100
            ax.texts[i * cm.shape[1] + j].set_text(f"{count}\n({pct:.1f}%)")


def plot_probability_distribution(ax, df):
    """绘制预测概率分布直方图"""
    pos_probs = df[df["label_true"] == 1]["positive_probability"].values
    neg_probs = df[df["label_true"] == 0]["positive_probability"].values

    bins = np.linspace(0, 1, 21)

    ax.hist(neg_probs, bins=bins, alpha=0.6, label="Negative", color="#e74c3c", edgecolor="white")
    ax.hist(pos_probs, bins=bins, alpha=0.6, label="Positive", color="#2ecc71", edgecolor="white")

    ax.axvline(x=0.5, color="black", linestyle="--", linewidth=1.5, label="Threshold (0.5)")
    ax.set_xlabel("Positive Probability", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Prediction Probability Distribution", fontweight="bold")
    ax.legend(loc="upper center")
    ax.set_xlim(0, 1)


def plot_roc_curve(ax, y_true, y_scores):
    """绘制 ROC 曲线"""
    fpr, tpr, _ = roc_curve(y_true, y_scores)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Random (AUC = 0.5)")
    ax.plot(fpr, tpr, "b-", linewidth=2, label=f"BERT (AUC = {np.trapz(tpr, fpr):.3f})", color="#3498db")
    ax.fill_between(fpr, tpr, alpha=0.2, color="#3498db")

    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curve", fontweight="bold")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)


def plot_pr_curve(ax, y_true, y_scores):
    """绘制 Precision-Recall 曲线"""
    precision, recall, _ = precision_recall_curve(y_true, y_scores)

    baseline = y_true.sum() / len(y_true)

    ax.plot([0, 1], [baseline, baseline], "k--", linewidth=1.5, label=f"Baseline ({baseline:.2f})")
    ax.plot(recall, precision, "b-", linewidth=2, label="BERT", color="#e67e22")
    ax.fill_between(recall, precision, alpha=0.2, color="#e67e22")

    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_title("Precision-Recall Curve", fontweight="bold")
    ax.legend(loc="upper right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)


def main():
    # ==================== 加载数据 ====================
    # 训练日志
    state_v3 = load_trainer_state(BASE_DIR / "v3_outputs/checkpoints/checkpoint-108/trainer_state.json")
    state_v2 = load_trainer_state(BASE_DIR / "v2_output/checkpoints/checkpoint-135/trainer_state.json")
    logs_v3 = extract_train_logs(state_v3["log_history"])
    logs_v2 = extract_train_logs(state_v2["log_history"])

    # 测试集预测结果
    pred_v3 = load_predictions(BASE_DIR / "v3_outputs/evaluations/checkpoint-108/predictions.csv")
    pred_v2 = load_predictions(BASE_DIR / "v2_output/evaluations/checkpoint-135/predictions.csv")

    # 测试指标
    metrics_v3 = load_metrics(BASE_DIR / "v3_outputs/evaluations/checkpoint-108/metrics.json")["metrics"]["test"]
    metrics_v2 = load_metrics(BASE_DIR / "v2_output/evaluations/checkpoint-135/metrics.json")["metrics"]["test"]

    y_true = pred_v3["label_true"].values
    y_pred = pred_v3["label_pred"].values
    y_scores = pred_v3["positive_probability"].values

    # ==================== 图1: 损失与准确率曲线 ====================
    fig1, axs1 = plt.subplots(1, 2, figsize=(14, 5))
    plot_loss_accuracy_curves(axs1, logs_v3, logs_v2)
    fig1.suptitle("Training Progress: Loss & Accuracy", fontsize=14, fontweight="bold", y=1.02)
    fig1.tight_layout()
    fig1.savefig(OUTPUT_DIR / "loss_accuracy_curves.png", dpi=150, bbox_inches="tight")
    print(f"[OK] 损失与准确率曲线已保存: {OUTPUT_DIR / 'loss_accuracy_curves.png'}")
    plt.close(fig1)

    # ==================== 图2: 指标雷达图 ====================
    fig2 = plt.figure(figsize=(8, 7))
    ax2 = fig2.add_subplot(111, projection="polar")
    plot_metrics_radar(ax2, metrics_v3, metrics_v2)
    fig2.tight_layout()
    fig2.savefig(OUTPUT_DIR / "metrics_radar.png", dpi=150, bbox_inches="tight")
    print(f"[OK] 指标雷达图已保存: {OUTPUT_DIR / 'metrics_radar.png'}")
    plt.close(fig2)

    # ==================== 图3: 混淆矩阵 ====================
    fig3, ax3 = plt.subplots(figsize=(6, 5))
    plot_confusion_matrix(ax3, y_true, y_pred)
    fig3.tight_layout()
    fig3.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    print(f"[OK] 混淆矩阵已保存: {OUTPUT_DIR / 'confusion_matrix.png'}")
    plt.close(fig3)

    # ==================== 图4: 预测概率分布 ====================
    fig4, ax4 = plt.subplots(figsize=(8, 5))
    plot_probability_distribution(ax4, pred_v3)
    fig4.tight_layout()
    fig4.savefig(OUTPUT_DIR / "probability_distribution.png", dpi=150, bbox_inches="tight")
    print(f"[OK] 概率分布直方图已保存: {OUTPUT_DIR / 'probability_distribution.png'}")
    plt.close(fig4)

    # ==================== 图5: ROC 曲线 ====================
    fig5, ax5 = plt.subplots(figsize=(6, 5))
    plot_roc_curve(ax5, y_true, y_scores)
    fig5.tight_layout()
    fig5.savefig(OUTPUT_DIR / "roc_curve.png", dpi=150, bbox_inches="tight")
    print(f"[OK] ROC曲线已保存: {OUTPUT_DIR / 'roc_curve.png'}")
    plt.close(fig5)

    # ==================== 图6: PR 曲线 ====================
    fig6, ax6 = plt.subplots(figsize=(6, 5))
    plot_pr_curve(ax6, y_true, y_scores)
    fig6.tight_layout()
    fig6.savefig(OUTPUT_DIR / "pr_curve.png", dpi=150, bbox_inches="tight")
    print(f"[OK] PR曲线已保存: {OUTPUT_DIR / 'pr_curve.png'}")
    plt.close(fig6)

    # ==================== 图7: 综合仪表盘 ====================
    fig7 = plt.figure(figsize=(18, 12))

    # 子图1: 损失曲线
    ax1 = fig7.add_subplot(2, 3, 1)
    eval_logs = logs_v3["eval"]
    steps = [l["step"] for l in eval_logs]
    ax1.plot(steps, [l["eval_loss"] for l in eval_logs], "b-o", markersize=4, linewidth=1.5)
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Loss")
    ax1.set_title("Validation Loss (v3)", fontweight="bold")
    ax1.grid(True, alpha=0.3)

    # 子图2: 准确率曲线
    ax2 = fig7.add_subplot(2, 3, 2)
    ax2.plot(steps, [l["eval_accuracy"] for l in eval_logs], "g-o", markersize=4, linewidth=1.5)
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Validation Accuracy (v3)", fontweight="bold")
    ax2.grid(True, alpha=0.3)

    # 子图3: 雷达图
    ax3 = fig7.add_subplot(2, 3, 3, projection="polar")
    plot_metrics_radar(ax3, metrics_v3, metrics_v2)

    # 子图4: 混淆矩阵
    ax4 = fig7.add_subplot(2, 3, 4)
    plot_confusion_matrix(ax4, y_true, y_pred)

    # 子图5: 概率分布
    ax5 = fig7.add_subplot(2, 3, 5)
    pos_probs = pred_v3[pred_v3["label_true"] == 1]["positive_probability"].values
    neg_probs = pred_v3[pred_v3["label_true"] == 0]["positive_probability"].values
    bins = np.linspace(0, 1, 21)
    ax5.hist(neg_probs, bins=bins, alpha=0.6, label="Negative", color="#e74c3c", edgecolor="white")
    ax5.hist(pos_probs, bins=bins, alpha=0.6, label="Positive", color="#2ecc71", edgecolor="white")
    ax5.axvline(x=0.5, color="black", linestyle="--", linewidth=1.5)
    ax5.set_xlabel("Positive Probability")
    ax5.set_ylabel("Count")
    ax5.set_title("Probability Distribution", fontweight="bold")
    ax5.legend(loc="upper center")
    ax5.set_xlim(0, 1)

    # 子图6: ROC + PR
    ax6_1 = fig7.add_subplot(2, 3, 6)
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    auc_val = np.trapz(tpr, fpr)

    ax6_1.plot(fpr, tpr, "b-", linewidth=2, label=f"ROC (AUC={auc_val:.3f})")
    ax6_1.fill_between(fpr, tpr, alpha=0.2, color="blue")
    ax6_1.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax6_1.set_xlabel("FPR")
    ax6_1.set_ylabel("TPR")
    ax6_1.set_title("ROC Curve", fontweight="bold")
    ax6_1.legend(loc="lower right")
    ax6_1.set_xlim(0, 1)
    ax6_1.set_ylim(0, 1.05)
    ax6_1.grid(True, alpha=0.3)

    fig7.suptitle("BERT Sentiment Analysis - Training & Evaluation Dashboard", fontsize=16, fontweight="bold", y=0.98)
    fig7.tight_layout()
    fig7.savefig(OUTPUT_DIR / "dashboard.png", dpi=150, bbox_inches="tight")
    print(f"[OK] 综合仪表盘已保存: {OUTPUT_DIR / 'dashboard.png'}")
    plt.close(fig7)

    print(f"\n所有图表已保存到: {OUTPUT_DIR}")
    print("生成文件:")
    for f in sorted(OUTPUT_DIR.glob("*.png")):
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
