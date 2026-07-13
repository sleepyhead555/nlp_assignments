规则法：
python D:\machine_learning_pww\nlp\lexicon_sentiment.py

BERT 训练（7:2:1 划分，保存 train/valid/test 切分与最佳模型）：
python D:\machine_learning_pww\nlp\train_bert_sentiment.py

BERT 评估（读取已保存的 test.csv 与 best_model）：
python D:\machine_learning_pww\nlp\evaluate_bert_sentiment.py

python D:\machine_learning_pww\nlp\evaluate_bert_sentiment.py --checkpoint-path D:\machine_learning_pww\nlp\v1_output\checkpoints\checkpoint-108

样例预测：
python nlp/test_sample.py --bert-checkpoint nlp/v2_output/checkpoints/checkpoint-81
