"""
HMM 分词模型 - 训练和评测脚本
直接修改下方的命令，然后运行: python run_hmm.py
"""

import subprocess
import sys


# 训练模式 
# mode = "train"
# training = r"E:\NLP_wjm\1\icwb2-data\training\pku_training.txt"
# model = r"E:\NLP_wjm\1\model\hmm_v4.json"
# # CMD = ["python", "hmm_segmentation.py", "-m", mode,
# #        "-t", training,
# #        "-o", model]
# CMD = ["python", "hmm_dict.py", "-m", mode,
#        "-t", training,
#        "-o", model]

# 评测模式 - 测试 HMM+Dict，不需要词典就--no-dict
mode = "eval"
model = r"E:\NLP_wjm\1\model\hmm_v4.json"
testing = r"E:\NLP_wjm\1\实训专题1\flightnews.txt"
# CMD = ["python", "hmm_segmentation.py", "-m", mode,
#        "-i", testing,
#        "-o", model]
CMD = ["python", "hmm_dict.py", "-m", mode,
       "-i", testing,
       "-o", model]

def main():
    print("=" * 60)
    print("HMM 分词模型")
    print("=" * 60)
    print(f"执行命令: {' '.join(CMD)}")
    print("=" * 60 + "\n")

    try:
        subprocess.run(CMD, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\n命令执行失败 (返回码: {e.returncode})")
        sys.exit(1)


if __name__ == "__main__":
    main()
