"""
绘制 v1_output checkpoint-81 测试集预测结果的混淆矩阵
"""

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "WenQuanYi Micro Hei", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent
PREDICTIONS_PATH = BASE_DIR / "v1_output/evaluations/checkpoint-81/predictions.csv"
OUTPUT_PATH = BASE_DIR / "confusion_matrix.png"


def main():
    df = pd.read_csv(PREDICTIONS_PATH)
    y_true = df["label_true"].values
    y_pred = df["label_pred"].values

    labels = [0, 1]
    label_names = ["negative", "positive"]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
    disp.plot(ax=ax, cmap="Blues", values_format="d")

    ax.set_title("BERT 微调模型混淆矩阵\n(v1_output/checkpoint-81, test set n=61)", fontsize=13)

    total = cm.sum()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            pct = count / total * 100
            ax.texts[i * cm.shape[1] + j].set_text(f"{count}\n({pct:.1f}%)")

    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
    print(f"混淆矩阵已保存: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
