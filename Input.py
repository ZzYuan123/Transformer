'''
该脚本用来构建 Transformer 中输入层的词向量 和 位置编码

Transformer 中的输入层由两部分组成:
    词嵌入层(Word Embedding)
        作用: 把输入的文字 转成 向量数值
        也就是把计算机看不懂的文字转化为向量 让计算机能读懂
    位置编码(Positional Encoding)
        作用: 给词向量加上位置信息
        也就是 Transformer 本身不明白词的顺序 所以额外给每一个位置一个坐标标签 告诉模型谁在前 谁在后

Attention 能知道和谁有关 但是不知道谁在前谁在后 所以如果没有 Position Encoding
那么" 狗 咬 人 "和 " 人 咬 狗 " 拥有完全相同的词 只是排列顺序不同 模型无法区分他们 所以 必须加入位置编码

位置编码的作用:
    1、记住词的顺序
        通过周期性函数 给每一个位置贴上了独特的位置标签 让模型区分开 我爱你 和 你爱我
    2、计算高效
        靠线性组合推导新位置编码 不用重复计算三角函数 省算力
    3、适应任意长度
        不管句子有多上 随时可以计算位置编码 泛化能力枪
    4、模型处理语言时 更聪明 更灵活
'''

# 导包
import torch
import math
import numpy as np
import torch.nn as nn
from torch.nn.modules.module import T


# 定义类 模拟词嵌入层 实现输入部分的词嵌入层功能
class Embedding(nn.Module):
    # 初始化函数 传入词表大小 和 词向量维度
    def __init__(self,vocab_size,embed_dim):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        # 创建词嵌入层
        # 参1 词表大小
        # 参2 词向量维度
        self.embed = nn.Embedding(vocab_size,embed_dim)

    # 定义函数 用来前向传播
    def forward(self,x):
        # 将输入的单词索引映射为词向量 并 乘以 根号词向量维度 进行缩放
        # 缩放的目的 是为了平衡梯度 避免梯度消失和梯度爆炸
        return self.embed(x) * math.sqrt(self.embed_dim)

# 自定义类 模拟位置编码 实现将位置编码和词向量相加
# 最终得到的形状和词嵌入层得出的形状是一样的 但是不同的是 加上了位置编码
class PositionalEncoding(nn.Module):
    def __init__(self,embed_dim,max_len=60,dropout=0.1):
        super().__init__()
        # 创建随机失活
        # 参数 神经元随机失活的概率
        self.dropout = nn.Dropout(p=dropout)
        # 定义pe(Positional Encoding) 用于保存位置编码结果
        pe = torch.zeros(max_len,embed_dim)
        # 定义一个位置列向量 保证pos的范围从 0 ~ max_len - 1
        position = torch.arange(0, max_len).unsqueeze(1)
        # 定义一个变化矩阵 就是用代码来实现公式
        div_term = torch.exp(torch.arange(0, embed_dim, 2) * (-math.log(10000.0) / embed_dim))
        # 计算三角函数
        position_value = position * div_term
        # 进行pe赋值 偶数用sin 奇数用cos
        # pos 第一次算出来的 一对 sin/cos 值 分别加到这个词向量的偶数维和相邻奇数维上
        # 第二个词的pos也是从0开始计算的 不会累加 每个 pos 都是独立的原始值 pos=1 就是 1 不是 0+1 pos=2 就是 2 是 0+1+2
        pe[:, 0::2] = torch.sin(position_value)
        pe[:, 1::2] = torch.cos(position_value)
        # 将pe进行升维 在第0个位置添加维度
        pe = pe.unsqueeze(0)
        # 把pe注册到缓冲区 不断更新参数
        self.register_buffer('pe',pe)

    # 定义函数 前向传播
    def forward(self,x):
        # x 是词向量 形状 [batch_size, seq_len, embed_dim]
        # self.pe 位置编码信息
        # x.size(1) --> 取得是seq_len 句子有多长 我们要取的位置编码就有多长
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

# 定义函数 用来测试词嵌入层
def test_Embedding():
    # 自定义词表长度和词向量维度
    # 词表最大长度为1000 每一个词转化为512个数字的词向量
    vocab_size, embed_dim = 1000,512
    # 调用词嵌入层 实例化Embedding类对象embed
    embed = Embedding(vocab_size,embed_dim)
    # 创建一个张量 2个句子 每一个句子4个词
    # 张量形状 (batch_size, seq_len) = (2, 4)
    x = torch.tensor([
        [100, 2, 3, 4],
        [2, 4, 4, 5]
    ])
    res = embed(x)
    # shape [2, 4, 512] 经过词嵌入层 升维了
    print(f"res is {res}", f"res.shape is {res.shape}")

# 定义函数 用来测试位置编码
def test_PositionalEncoding():
    # 自定义词表长度和词向量维度
    # 词表最大长度为1000 每一个词转化为512个数字的词向量
    vocab_size, embed_dim = 1000,512
    # 调用词嵌入层 实例化Embedding类对象embed
    embed = Embedding(vocab_size,embed_dim)
    # 创建一个张量 2个句子 每一个句子4个词
    # 张量形状 (batch_size, seq_len) = (2, 4)
    x = torch.tensor([
        [100, 2, 3, 4],
        [2, 4, 4, 5]
    ])
    embed_x = embed(x)
    # 创建位置编码层对象
    position = PositionalEncoding(embed_dim = embed_dim, dropout = 0.1)
    res = position(embed_x)
    return res


if __name__ == '__main__':
    # test_Embedding()
    test_PositionalEncoding()