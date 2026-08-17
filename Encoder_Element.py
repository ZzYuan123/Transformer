'''
该脚本用来演示Transformer的组件
'''

'''
注意力机制的过程流程:
    输入一个句子 先将句子通过Embeddeding层进行编码 得到每一个词的词向量 然后送入一个Attention层 经过 Q K 的矩阵乘法 计算出每一个词的权重 得到一个权重矩阵
    得到权重矩阵 之后再利用权重矩阵对每一个词的 Value 做加权求和 将句子中的每一个词都重新生成一个包含上下文信息的向量 最终得到一个整句话
    

注意力机制 本质 用有限的精力从海量信息中快速筛选高价值的信息
自注意力机制 就是让模型拥有人类的大脑 让模型学会如何从海量信息中快速筛选出最有用的信息

核心:
Attention 注意力机制 不依赖hidden state 也不依赖 cell state
而是直接计算当前词与所有词之间的相关性 再重点关注最相关的信息 从而获得最有用的信息

多头注意力机制 让模型同时从多个角度管制句子里的词
Q K V 三者分工明确 协同完成 聚焦关键信息的任务
Query(Q): 查询张量 表示 我要找什么? --- 当前要解决的问题 也是触发注意力计算的需求向量
Key(K): 索引张量 表示 我是什么? --- 用来匹配问题的索引 用来和Q计算相似度
Value(V): 值张量 表示 我真正提供的信息 --- 最终要获取的实际内容
Q K V 是注意力机制的核心组件 他们协同工作以使模型能够灵活的关注输入数据的不同部分 从而提升模型的性能和表达能力

什么是自注意力机制?
    所有词都在句子内部互相查询 不是去查询数据库 也不是去查询互联网 而是自己查自己

Attention 本质上是给每一个词重新生成一个包含上下文的词向量
    Q和所有的K来计算相似度 -> 得到Attention的权重 -> 用权重加权所有的 V -> 得到一个包含上下文的新向量 Z
    所以说不是在更新 Q 而是得到了一个新的 Q'
    新的到的 Q' 会在下一层的 encoder 层中使用

核心:
    每一个词都会根据自己的 Query 去关注所有的 Key 得到注意力权重 在对所有的词的 Value 做加权求和
    生成一个融合了上下文信息的新的词向量 传给下一层残差神经网络与归一化层 然后 送入前馈神将网络层 对每一个词本身的特征进行更加深度的抽象和拟合
    然后在送入一层残差神将网络与归一化层 得到最终状态 然后送给下一层 encoder 层

与 word2vec 的区别:
    Word2Vec 为每个词只学习了一个固定的词向量 不能修改 也不能理解语义
    而 Transformer 中的每一个词都会经过 Self - Attention 融合上下文信息 产生新的上下文向量 可以理解不同的语义

自注意力机制计算公式:
    Attention(Q, K, V) = SoftMax (Q * K^T / √d_K ) * V
    拿一个词去查询其他词和它的关系 然后根据关系大小 把重要的信息加权汇总回来
    Attention就是 拿 Q 去和所有 K 计算关系 得到关注权重 再按照权重把 V 的信息加权求和
    拿我想找的东西(Q)去和大家打的标签(K)比对 算出一个相关性分数 把分数化成百分比(SoftMax) 最后按照百分比去提取大家各自包含的干货信息(V)
公式拆解:
    Q * Kᵀ : 计算我和其他词的匹配程度
    除以 √dk : 为什么要除? 如果向量维度很大 点积之后结果会很大 控制一下分数大小 让注意力不要太极端
    SoftMax : 将得到的分数转化为概率
    乘 V : 现在开始取信息 按照权重也就是刚刚的概率对应取出相关的信息

    Q → 我想知道我应该关注谁
    K → 我能不能被你关注
    Q * Kᵀ → 你们之间有多相关
    Softmax → 到底关注多少
    * V → 把被关注词的信息拿过来
    ↓   
    新的词向量

Transformer Mask(掩码)
    作用:
        Mask 用来告诉Attention 哪些位置可以看 哪些位置不能看
        Mask就是Attention的门卫 在Softmax之前检查哪些词可以关注 1 表示放行 0 表示禁止 禁止的位置变成-1e9 经过Softmax后权重变成 0
'''

'''
前馈全连接层(Feed-Forward Layer)
    作用:
        前馈全连接层是一个包含两个线性变换的层 首先是升维 然后是降维 最中间还有一个激活函数
        前馈全连接层的输入和输出形状是相同的
        前馈全连接层的参数是共享的
    输入:
        X: 输入张量 形状:[batch_size, seq_len, embed_dim]
    输出:
        X: 输出张量 形状:[batch_size, seq_len, embed_dim]
'''

# 导包
from turtle import forward
import torch
import math
import numpy as np
import torch.nn as nn
import copy
import torch.nn.functional as F
from Input import *

# 定义函数 用来对注意力进行计算
def Attention(qurey, key, value, mask = None, dropout = None):
    '''
    自定义代码 用来模拟注意力计算
    :param qurey: 查询张量 形状:[batch_size, seq_len, embed_dim]
    :param key: 键张量 形状:[batch_size, seq_len, embed_dim]
    :param value: 值张量 形状:[batch_size, seq_len, embed_dim]
    :param mask: 掩码张量形状一般和最后计算出来的Attention得分匹配
    :param dropout: 随机失活 防止过拟合
    :return:
    '''
    # 定义查询张量 Q 的特征维度
    # 形状为 [2, 4, 512] 每一个批次有两个句子 每一个句子有四个单词 每一个单词的词向量维度为512
    # 取出d_K 动态获取 Query 向量的最后一个维度的大小(即词向量的特征维度大小 d_k)
    d_K = qurey.size(-1)
    # 按照公式计算注意力得分
    # key.transpose(-2, -1) 就是 Kᵀ 将原来的维度[batch_size, seq_len, embed_dim] 转化为 [batch_size, embed_dim, seq_len]
    scores = torch.matmul(qurey, key.transpose(-2, -1)) / math.sqrt(d_K)
    # 掩码处理(如果是decoder解码器中的掩码注意力机制必须要打开)
    if mask is not None:
        # 把模型不允许看的位置 直接打成一个超级小的分数 让 Softmax 后它的权重接近 0
        scores = scores.masked_fill(mask == 0, -1e9)
    # 计算注意力权重
    # 在最后一个维度上做归一化 让每一个query位置的权重总和为 1
    # 因为 Attention 的本质就是 对于当前这个词 计算它应该关注句子中每一个词的比例
    # Key的形状 [batch_size, embed_dim, seq_len]
    # scores的形状 [batch_size, seq_len, embed_dim]
    # 两者做矩阵相乘 Batch 维度不参与矩阵乘法 它只是告诉 PyTorch 这里有多少组矩阵要分别计算 真正做矩阵乘法的是后面的两个维度
    # 所以会得到的最总矩阵为 [batch_size, seq_len, seq_len] 表示 有几个个句子 每一个句子有几个词 每一个词和其他词之间的联系
    # scores 是“谁和谁相关” Softmax 是“当前词应该把注意力分给哪些词” 所以必须沿着 key 的数量(句子长度)归一化
    p_attn = F.softmax(scores, dim = -1)
    # 随机失活(可选)
    if dropout is not None:
        p_attn = dropout(p_attn)
    # 计算最终的结果 和 Value 加权求之后 返回
    return torch.matmul(p_attn, value), p_attn

# 定义函数 用来做克隆 实现多头注意力机制
def clones(module, N):
    '''
    克隆一个层
    :param module: 层
    :param N: 克隆的个数
    :return:
    '''
    # copy.deepcopy(module) 具体的深拷贝动作
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

# 自定义类 用来实现多头注意力机制
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout = 0.1):
        super().__init__()
        # 分头动作 确保词向量可以被均匀分配到每一个头上
        # assert 表示 只有这一行代码是正确的才会继续执行 也就是 embed_dim 必须能够被 num_heads 整除
        assert embed_dim % num_heads == 0
        # 计算每一个头的维度大小
        self.d_k = embed_dim // num_heads
        # 计算有多少个头
        self.num_heads = num_heads
        # 定义线性层 用来将输入的词向量映射为 Q K V
        # 参1 每一个线性层的输入和输出维度
        # 参2 线性层的数量 一共四个 三个用来Q K V 最后一个用来输出
        self.linear_layers = clones(nn.Linear(embed_dim, embed_dim), 4)
        # 定义dropout层 用来防止过拟合
        self.dropout = nn.Dropout(p=dropout)

    # 定义函数 用来前向传播
    def forward(self, query, key, value, mask = None):
        # 如果有mask的话 就传入mask
        if mask is not None:
            # 把mask扩展成和Q K V的维度一样
            # 原始mask的形状是[batch_size, seq_len]
            # 要进行升维 和词向量做矩阵相乘
            mask = mask.unsqueeze(1)
        # 获取batch_size
        # PyTorch在进行view()操作时 必须明确知道batch维度的大小 才能正确地重新排列张量 
        batch_size = query.size(0)
        # 将输入的词向量映射为 Q K V
        # 将 Q K V 分头
        # Linear(x) 通过一个线性层 将输入映射为embed_dim的维度 也就是512维
        # view(...) 把输入张量[batch_size, seq_len, embed_dim]  也就是 [2, 4, 512] 变为 [batch_size, seq_len, heads, d_k] 也就是 [2, 4, 8, 64] 方便后续计算 注意力得分
        # transpose(1, 2) 将第二个维度和第三个维度交换位置 也就是 [2, 4, 8, 64] 变为 [2, 8, 4, 64] 
        # 因为以后我们计算注意力得分的时候 我们希望按照 第几个句子 第几个头 这个头里边的几个词 每一个词的维度 来进行计算
        # 循环
        # zip 将三个 Linear 层分别和 query、key、value 一一对应
        # Linear_Q → query
        # Linear_K → key
        # Linear_V → value
        query, key, value = [Linear(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
                             for Linear, x in zip(self.linear_layers, (query, key, value))]
        # 计算注意力得分
        x, self.attn = Attention(query, key, value, mask = mask, dropout = self.dropout)
        # 将 Q K V 的维度拼接为 [batch_size, seq_len, embed_dim]
        # 将 Q K V 的维度还原为 [batch_size, seq_len, embed_dim]
        # 将多个头进行合并
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        return self.linear_layers[-1](x)
# 自定义类 用来实现前馈全连接层
class FeedForward(nn.Module):
    # 定义函数 初始化前馈全连接层 
    # 参1 词向量维度 这里是经过多头自注意力机制得到的词向量维度
    # 参2 输出的维度 前馈全连接层的维度 一般比输入维度大一倍
    # 参3 随机失活
    def __init__(self, embed_dim, ff_dim, dropout=0.1):
        super().__init__()
        # 创建第一个线性层 用来升维度
        self.linear1 = nn.Linear(embed_dim, ff_dim) 
        # 创建第二个线性层 用来将维度降下来
        self.linear2 = nn.Linear(ff_dim, embed_dim)
        # 创建随机失活层
        self.dropout = nn.Dropout(p=dropout)

    # 定义函数 用来前向传播
    def forward(self, x):
        x = self.linear1(x)
        x = self.dropout(F.relu(x))
        x = self.linear2(x)
        return x

# 自定义类 用来实现归一化层
class Norm(nn.Module):
    # 初始化函数 
    # 参1 词向量维度
    # 参2 eps 避免除以零
    def __init__(self, embed_dim, eps = 1e-6):
        super().__init__()
        # 创建缩放系数a 初始化为1 形状为[embed_dim]
        # a 的作用 对标准化后的数据进行缩放
        self.a = nn.Parameter(torch.ones(embed_dim))
        # 创建偏置系数b 初始化为0 形状为[embed_dim]
        # b 的作用 对标准化后的数据进行平移
        self.b = nn.Parameter(torch.zeros(embed_dim))
        # 创建小常数 避免分母为 0 
        self.eps = eps

    # 定义函数 用来前向传播
    def forward(self, x):
        # 输入的x的形状是[batch_size, seq_len, embed_dim] 
        # 计算最后一个维度(词向量维度)的均值
        # 参1 -1 表示最后一个维度
        # 参2 表示保持维度
        # 将[2, 4, 512] 变为 [2, 4, 1]
        x_mean = x.mean(-1, keepdim=True)
        # 计算最后一个维度(词向量维度)的标准差
        # 将[2, 4, 512] 变为 [2, 4, 1]
        x_std = x.std(-1, keepdim=True)
        # 标准化处理
        return self.a * (x - x_mean) / (x_std + self.eps) + self.b

# 定义函数 用来测试自注意力机制
def test_Attention():
    # 因为是最初的自注意力机制 所以 Q = K = V
    query = key = value = test_PositionalEncoding()
    # 没有掩码
    res1, p_attn = Attention(query, key, value)
    print(f"res1: {res1}")
    print(f"p_attn: \n{p_attn}")
    print(f"res1.shape: {res1.shape}")
    print(f"p_attn.shape: \n{p_attn.shape}")

    # 加上掩码
    mask = torch.zeros(2, 4, 4)
    res2, p_attn = Attention(query, key, value, mask = mask)
    print(f"res2: {res2}")
    print(f"p_attn: \n{p_attn}")
    print(f"res2.shape: {res2.shape}")
    print(f"p_attn.shape: \n{p_attn.shape}")
    print(mask)

# 定义函数 用来测试多头注意力机制
def test_MultiHeadAttention():
    # 创建多头注意力机制函数
    multi_head_attention = MultiHeadAttention(embed_dim=512, num_heads=8)
    # 获取词嵌入层传来的结果
    positional_encoding = test_PositionalEncoding()
    # 初始化Q K V
    query = key = value = positional_encoding
    # 创建掩码张量 形状是[batch_size, seq_len, seq_len]
    mask = torch.zeros(2, 4, 4)
    output, attention_weights = multi_head_attention(query, key, value, mask)
    print(f"attention_weights: {attention_weights}")
    # attention_weights.shape: torch.Size([2, 8, 4, 4])
    # 两个句子 每一个句子分给了8个头 当前正在计算的4个词(作为提问者 Query方向 -- 每一行) 每一个头都关注了4个词(作为被关注者 Key方向 -- 每一列)
    # attention_weights 是每个头的注意力权重 形状是[batch_size, num_heads, seq_len, seq_len]
    # 只是一个权重矩阵 还没有和value进行矩阵相乘
    # 表示每一个头侧重关注哪一个词
    # attention_weights = softmax(Q @ K.transpose(-2, -1))
    print(f"attention_weights.shape: {attention_weights.shape}")
    # output.shape: torch.Size([2, 4, 512])
    # output 是经过多头注意力机制之后 每个词融合了上下文信息的 高级词向量 已经和Value做过矩阵相乘之后的最终结果
    # output = attention_weights @ V 每一个头其实是64维 因为有8个头 所以最终结果是512维
    print(f"output: {output}")
    # 前馈全连接层: torch.Size([2, 4, 512])
    # 虽然形状一样 但是经过前馈全连接层先升维度 然后激活 + 随机失活 然后再将维度 里边的内容已经不一样了
    print(f"output.shape: {output.shape}")
    return output

# 定义函数 用来测试前馈全连接层
def test_FeedForward():
    # 创建前馈全连接层函数
    feed_forward = FeedForward(embed_dim=512, ff_dim=2048)
    # 获取多头注意力机制传来的结果
    output = test_MultiHeadAttention()
    # 送给全连接层 得出结果
    res = feed_forward(output)
    print(f"前馈全连接层: {res.shape}")
    return res

# 定义函数 用来测试归一化层
def test_Norm():
    # 获取前馈全连接层传来的结果
    output = test_FeedForward()
    # 创建规范化层对象
    norm = Norm(embed_dim=512)
    # 送入规范化层
    res = norm(output)
    print(f"归一化层: {res.shape}")
    return res

if __name__ == '__main__':
    # test_Attention()
    # test_MultiHeadAttention()
    # test_FeedForward()
    test_Norm()
