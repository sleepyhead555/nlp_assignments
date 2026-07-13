"""
绘制词典法情感得分分布直方图
数据来源：lexicon_analysis_results.json（480 条影评的逐条分析结果）
"""

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "WenQuanYi Micro Hei", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent
INPUT_PATH = BASE_DIR / "lexicon_analysis_results.json"
OUTPUT_PATH = BASE_DIR / "lexicon_score_histogram.png"


def main():
    with open(INPUT_PATH, encoding="utf-8") as f:
        data = json.load(f)

    # 提取全部逐条结果（results 列表）
    results = data.get("results", [])
    if not results:
        print("未找到 results 字段，请检查 JSON 结构")
        return

    scores = [item["sentence_score"] for item in results]
    labels = [item["label"] for item in results]

    pos_scores = [s for s, l in zip(scores, labels) if l == "positive"]
    neg_scores = [s for s, l in zip(scores, labels) if l == "negative"]
    neu_scores = [s for s, l in zip(scores, labels) if l == "neutral"]

    summary = data.get("score_summary", {})
    mean_score = summary.get("mean", np.mean(scores))

    # 合并所有得分用于确定 bins 范围
    all_scores = pos_scores + neg_scores + neu_scores
    bin_min = min(all_scores) - 1
    bin_max = max(all_scores) + 1
    bins = np.linspace(bin_min, bin_max, 40)

    fig, ax = plt.subplots(figsize=(11, 5))

    if neg_scores:
        ax.hist(neg_scores, bins=bins, color="#E74C3C", alpha=0.65, label=f"negative (n={len(neg_scores)})", edgecolor="white")
    if neu_scores:
        ax.hist(neu_scores, bins=bins, color="#95A5A6", alpha=0.65, label=f"neutral (n={len(neu_scores)})", edgecolor="white")
    if pos_scores:
        ax.hist(pos_scores, bins=bins, color="#2ECC71", alpha=0.65, label=f"positive (n={len(pos_scores)})", edgecolor="white")

    ax.axvline(x=0, color="black", linestyle="--", linewidth=1.2, label="阈值 = 0")
    ax.axvline(x=mean_score, color="#3498DB", linestyle="-", linewidth=1.8,
               label=f"均值 = {mean_score:.2f}")

    ax.set_xlabel("情感得分 (sentence_score)", fontsize=12)
    ax.set_ylabel("影评数量", fontsize=12)
    ax.set_title("《流浪地球》影评词典法情感得分分布\n(n=480)", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
    print(f"情感得分直方图已保存: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
