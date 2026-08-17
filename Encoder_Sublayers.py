'''
该脚本用来实现Transformer的编码器的子层 包括多头自注意力机制层和前馈全连接层

子层1: 多头自注意力机制层
    多头自注意力机制层 + 残差连接 + 归一化层

子层2: 前馈全连接层
    前馈全连接层 + 残差连接 + 归一化层

'''

# 导包
import torch
from Input import *
from Encoder_Element import *

# 自定义类 用来实现子层的连接结构
# 核心是 残差连接 + 归一化层 让模型训练更加稳定 避免梯度消失或者梯度爆炸
class SublayerConnection(nn.Module):
    # 初始化函数 
    # 参1 词向量维度
    # 参2 随机失活概率
    def __init__(self, embed_dim, dropout = 0.1):
        super().__init__()
        # 创建归一化层对象
        self.norm = Norm(embed_dim)
        # 创建随机失活对象
        self.dropout = nn.Dropout(dropout)

    # 定义函数 用来前向传播 
    # 函数功能用来实现完整的子层计算
    # 参1 输入的词向量 形状一般是 (batch_size, seq_len, embed_dim)
    # 参2 输入的子层的对象 例如 多头自注意力机制层或者前馈全连接层
    def forward(self, x, sublayer):
        # 子层的核心逻辑 有两种常见的实现方式
        # 方式1 先归一化再子层处理 最后残差连接和随机失活 (Pre-Norm)
        return x + self.dropout(sublayer(self.norm(x)))
        # 方式2 先子层处理 再残差连接 最后归一化 (Post-Norm) 
        # return self.norm(x + self.dropout(sublayer(x)))

# 定义函数 用来测试子层连接结构
def test_SublayerConnection():
    # 设置参数
    embed_dim = 512
    batch_size = 2
    seq_len = 4
    
    # 1. 创建位置编码实例
    pos_encoding = PositionalEncoding(embed_dim=embed_dim)  
    # 2. 创建输入张量（模拟词向量）
    x_tensor = torch.randn(batch_size, seq_len, embed_dim)  
    # 3. 应用位置编码，得到编码后的张量
    x = pos_encoding(x_tensor)  # ✅ x 现在是张量，形状 [batch_size, seq_len, embed_dim]   
    # 4. 创建子层连接实例
    sublayer_conn = SublayerConnection(embed_dim=embed_dim)
    # 5. 测试前馈全连接子层
    print("=" * 50)
    print("测试前馈全连接子层：")
    # 创建前馈全连接层
    feed_forward = FeedForward(embed_dim=embed_dim, ff_dim=2048)
    # 应用子层连接（包含残差连接和归一化）
    output = sublayer_conn(x, feed_forward)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print(f"输入类型: {type(x)}")
    print(f"输出类型: {type(output)}")
    print("=" * 50)
    
    # 6. 测试多头注意力子层（可选）
    print("\n测试多头注意力子层：")
    # 创建多头注意力层
    multi_head_attn = MultiHeadAttention(embed_dim=embed_dim, num_heads=8)
    # 应用子层连接（使用多头注意力）
    # 注意：MultiHeadAttention的forward需要 query, key, value 三个参数
    # 这里使用相同的输入作为 Q, K, V
    attn_output = sublayer_conn(x, lambda x: multi_head_attn(x, x, x)[0])
    print(f"输入形状: {x.shape}")
    print(f"多头注意力输出形状: {attn_output.shape}")
    print("=" * 50)
    print("\n所有测试通过！")


if __name__ == '__main__':
    test_SublayerConnection()