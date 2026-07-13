"""
BiLSTM + CRF 中文分词模型

基于字符级别的序列标注，使用 BMES 标注体系：
- B: 词的开始 (Begin)
- M: 词的中间 (Middle)
- E: 词的结束 (End)
- S: 单字词 (Single)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CRF(nn.Module):
    """
    Conditional Random Field (CRF) layer

    实现简化版 CRF，支持 batch_first=True
    """

    def __init__(self, num_tags: int, pad_idx: int = 0):
        super(CRF, self).__init__()
        self.num_tags = num_tags
        self.pad_idx = pad_idx

        # 转移矩阵: transitions[i][j] 表示从标签 i 转移到标签 j 的分数
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))
        # 起始分数
        self.start_transitions = nn.Parameter(torch.randn(num_tags))
        # 结束分数
        self.end_transitions = nn.Parameter(torch.randn(num_tags))

        self._init_transitions()

    def _init_transitions(self):
        """初始化转移矩阵"""
        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)

    def forward(self, emissions, tags, mask=None, reduction='mean'):
        """
        计算负对数似然损失

        Args:
            emissions: 发射分数 [batch_size, seq_len, num_tags]
            tags: 标签 [batch_size, seq_len]
            mask: 掩码 [batch_size, seq_len]
            reduction: 损失 reduction 方式

        Returns:
            负对数似然
        """
        if mask is None:
            mask = torch.ones_like(tags, dtype=torch.bool)

        # 计算损失
        numerator = self._compute_score(emissions, tags, mask)
        denominator = self._compute_normalizer(emissions, mask)
        llh = numerator - denominator

        if reduction == 'mean':
            return -llh.mean()
        elif reduction == 'sum':
            return -llh.sum()
        else:
            return -llh

    def _compute_score(self, emissions, tags, mask):
        """计算给定标签序列的分数"""
        batch_size, seq_len = tags.shape

        # 加上起始转移分数
        score = self.start_transitions[tags[:, 0]]

        # 加上每个位置的发射分数和转移分数
        for i in range(seq_len - 1):
            cur_tag = tags[:, i]
            next_tag = tags[:, i + 1]
            mask_val = mask[:, i].float()

            # 转移分数 + 发射分数
            step_score = self.transitions[cur_tag, next_tag] + emissions[:, i, cur_tag]
            score = score + step_score * mask_val

        # 最后一个位置
        last_idx = mask.long().sum(dim=1) - 1
        batch_indices = torch.arange(batch_size, device=tags.device)
        last_tags = tags[batch_indices, last_idx]

        score = score + self.end_transitions[last_tags] + emissions[batch_indices, last_idx, last_tags]

        return score

    def _compute_normalizer(self, emissions, mask):
        """计算配分函数（所有可能路径的分数和）"""
        batch_size, seq_len, num_tags = emissions.shape

        # 初始化：加上起始转移分数
        score = self.start_transitions + emissions[:, 0]

        for i in range(1, seq_len):
            # 扩展当前分数
            broadcast_score = score.unsqueeze(2)  # [batch, num_tags, 1]
            broadcast_emissions = emissions[:, i].unsqueeze(1)  # [batch, 1, num_tags]

            # 计算下一个位置的分数
            next_score = broadcast_score + self.transitions + broadcast_emissions

            # 取 logsumexp
            next_score = torch.logsumexp(next_score, dim=1)

            # 更新分数
            score = next_score * mask[:, i].unsqueeze(1).float() + score * (~mask[:, i]).unsqueeze(1).float()

        # 加上结束转移分数
        score += self.end_transitions
        return torch.logsumexp(score, dim=1)

    def decode(self, emissions, mask=None):
        """
        使用 Viterbi 算法解码最优路径

        Args:
            emissions: 发射分数 [batch_size, seq_len, num_tags]
            mask: 掩码 [batch_size, seq_len]

        Returns:
            最优标签序列
        """
        if mask is None:
            mask = torch.ones(emissions.shape[:2], dtype=torch.bool, device=emissions.device)

        return self._viterbi_decode(emissions, mask)

    def _viterbi_decode(self, emissions, mask):
        """Viterbi 解码"""
        batch_size, seq_len, num_tags = emissions.shape

        # 初始化
        score = self.start_transitions + emissions[:, 0]
        history = []

        for i in range(1, seq_len):
            broadcast_score = score.unsqueeze(2)
            broadcast_emissions = emissions[:, i].unsqueeze(1)
            next_score = broadcast_score + self.transitions + broadcast_emissions

            # 保存最佳路径
            best_score, best_idx = next_score.max(dim=1)
            history.append(best_idx)

            # 更新分数
            score = best_score * mask[:, i].unsqueeze(1).float() + score * (~mask[:, i]).unsqueeze(1).float()

        # 加上结束转移分数
        score += self.end_transitions

        # 回溯找到最优路径
        seq_ends = mask.long().sum(dim=1) - 1
        best_tags_list = []

        for idx in range(batch_size):
            _, best_last_tag = score[idx].max(dim=0)
            best_tags = [best_last_tag.item()]

            # 回溯
            for hist in reversed(history[:seq_ends[idx]]):
                best_last_tag = hist[idx][best_tags[-1]]
                best_tags.append(best_last_tag.item())

            best_tags.reverse()
            best_tags_list.append(best_tags)

        return best_tags_list


class BiLSTM_CRF(nn.Module):
    """
    BiLSTM + CRF 模型用于中文分词

    Architecture:
        Input -> Embedding -> BiLSTM -> FC -> CRF -> Output
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 200,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0
    ):
        """
        初始化模型
        """
        super(BiLSTM_CRF, self).__init__()

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.num_tags = 4  # B, M, E, S

        # 字符嵌入层
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx
        )

        # BiLSTM 层
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # 映射到标签
        self.fc = nn.Linear(hidden_dim * 2, self.num_tags)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # CRF 层
        self.crf = CRF(num_tags=self.num_tags, pad_idx=pad_idx)

    def forward(self, x, mask=None):
        """
        前向传播
        """
        # 嵌入
        embedded = self.embedding(x)
        embedded = self.dropout(embedded)

        # BiLSTM
        lstm_out, _ = self.lstm(embedded)
        lstm_out = self.dropout(lstm_out)

        # 映射到标签
        emissions = self.fc(lstm_out)

        return emissions

    def decode(self, x, mask=None):
        """
        解码，预测最优标签序列
        """
        emissions = self.forward(x)
        return self.crf.decode(emissions, mask)

    def loss(self, x, tags, mask=None):
        """
        计算 CRF 损失
        """
        emissions = self.forward(x)
        return self.crf(emissions, tags, mask=mask, reduction='mean')


class CharTokenizer:
    """字符级分词器"""

    def __init__(self):
        self.char_to_idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx_to_char = {0: '<PAD>', 1: '<UNK>'}
        self.vocab_size = 2

    def build_vocab(self, texts):
        """从文本构建词表"""
        char_freq = {}
        for text in texts:
            for line in text.split('\n'):
                for char in line:
                    if char not in char_freq:
                        char_freq[char] = 0
                    char_freq[char] += 1

        sorted_chars = sorted(char_freq.items(), key=lambda x: x[1], reverse=True)
        for char, freq in sorted_chars:
            if char not in self.char_to_idx:
                idx = len(self.char_to_idx)
                self.char_to_idx[char] = idx
                self.idx_to_char[idx] = char

        self.vocab_size = len(self.char_to_idx)

    def encode(self, text, max_length=None):
        """将文本编码为索引序列"""
        indices = [self.char_to_idx.get(c, self.char_to_idx['<UNK>']) for c in text]

        if max_length is not None:
            if len(indices) < max_length:
                indices += [self.char_to_idx['<PAD>']] * (max_length - len(indices))
            else:
                indices = indices[:max_length]

        return indices

    def decode(self, indices):
        """将索引序列解码为文本"""
        return ''.join([self.idx_to_char.get(idx, '<UNK>') for idx in indices])

    def save(self, path):
        """保存词表"""
        import json
        data = {
            'char_to_idx': self.char_to_idx,
            'idx_to_char': {str(k): v for k, v in self.idx_to_char.items()},
            'vocab_size': self.vocab_size
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, path):
        """加载词表"""
        import json
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.char_to_idx = data['char_to_idx']
        self.idx_to_char = {int(k): v for k, v in data['idx_to_char'].items()}
        self.vocab_size = data['vocab_size']


def char_to_bmes(word):
    """将单词转换为 BMES 标签"""
    length = len(word)
    if length == 0:
        return []
    elif length == 1:
        return ['S']
    else:
        return ['B'] + ['M'] * (length - 2) + ['E']


def bmes_to_words(chars, tags):
    """将 BMES 标签转换为分词结果"""
    words = []
    current_word = ''

    for char, tag in zip(chars, tags):
        if tag == 'S':
            if current_word:
                words.append(current_word)
            words.append(char)
            current_word = ''
        elif tag == 'B':
            if current_word:
                words.append(current_word)
            current_word = char
        elif tag == 'M':
            current_word += char
        elif tag == 'E':
            current_word += char
            words.append(current_word)
            current_word = ''

    if current_word:
        words.append(current_word)

    return words


# 标签映射
TAG_TO_IDX = {'B': 0, 'M': 1, 'E': 2, 'S': 3}
IDX_TO_TAG = {0: 'B', 1: 'M', 2: 'E', 3: 'S'}


if __name__ == '__main__':
    # 测试
    print("Testing BiLSTM-CRF model...")

    model = BiLSTM_CRF(vocab_size=100, embedding_dim=64, hidden_dim=64, num_layers=1)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 测试前向传播
    x = torch.randint(0, 100, (2, 10))  # batch=2, seq_len=10
    tags = torch.randint(0, 4, (2, 10))

    emissions = model(x)
    print(f"Emissions shape: {emissions.shape}")

    loss = model.loss(x, tags)
    print(f"Loss: {loss.item():.4f}")

    decoded = model.decode(x)
    print(f"Decoded: {decoded}")

    print("Test passed!")
