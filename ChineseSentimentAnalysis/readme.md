使用conda环境conda activate machine:
    python3.11,cuda12.4，thulac
.\hit_stopwords.txt：
    哈工大停用词表
.\datasets\ChineseNlpCorpus:
    中文酒店评论数据集
.\datasets\IMDB:
    英文imdb影评

dels.py`: classical and BERT model utilities
- `train.py`: training and evaluation entry point
    python train.py --model tfidf_lr # 只跑传统基线
    
    <!-- python train.py --mode train --model bert # 只训练
    python train.py --model bert --mode train_eval # 训练后立刻评估
    python train.py --mode eval --model bert --checkpoint "某个权重目录" # 只评估 -->
    # 指定版本号
    python train.py --model bert --mode train_eval --version 8 # 训练
    python train.py --model bert --mode eval --version 9  --checkpoint D:\machine_learning_pww\outputs\models\chinese_hotel_sentiment_bert\version_v5\checkpoint-404 # 评估

- `config.py`: centralized paths and hyperparameters
- `utils.py`: helper functions for metrics and saving results