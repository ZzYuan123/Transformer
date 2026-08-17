'''
该脚本用来实现Transformer的Encoder Layers结构 包括多头自注意力机制层和前馈全连接层
'''

# 导包
import torch
import torch.nn as nn
from Input import *
from Encoder_Element import *
from Encoder_Sublayers import *

# 自定义类 用来实现编码器层
# 所谓的编码器层 就是把自注意力机制层和前馈全连接层串联起来
class Encoder_Layers(nn.Module):
    # 初始化函数
    # 参1 词向量维度
    # 参2 多头注意力对象
    # 参3 前馈全连接层对象
    # 参4 随机失活
    def __init__(self, embed_dim, self_attn, feed_forward, dropout = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        # 修复：正确克隆SublayerConnection
        self.sublayer = clones(SublayerConnection(embed_dim, dropout), 2)

    # 定义函数 用来前向传播
    def forward(self, x, mask):
        # 第一层 多头注意力层 - lambda函数需要接收参数x
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask)[0])
        # 第二层 前馈全连接层 - lambda函数需要接收参数x
        x = self.sublayer[1](x, lambda x: self.feed_forward(x))
        return x

# 定义函数 用来测试编码器层
def test_Encoder_Layers():
    print("=" * 50)
    print("测试编码器层")
    print("=" * 50)
    
    # 设置参数
    embed_dim = 512
    batch_size = 2
    seq_len = 4
    num_heads = 8
    ff_dim = 2048
    
    # 1. 创建位置编码实例
    pos_encoding = PositionalEncoding(embed_dim=embed_dim)
    
    # 2. 创建输入张量（模拟词向量）
    x_tensor = torch.randn(batch_size, seq_len, embed_dim)
    
    # 3. 应用位置编码，得到编码后的张量
    x = pos_encoding(x_tensor)
    print(f"输入形状: {x.shape}")
    
    # 4. 实例化多头注意力层 - 注意这里是MultiHeadAttention
    multi_head_attn = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads)
    
    # 5. 实例化前馈全连接层 - 注意这里是FeedForward，不是PositionwiseFeedForward
    feed_forward = FeedForward(embed_dim=embed_dim, ff_dim=ff_dim)
    
    # 6. 实例化编码器层
    encoder_layers = Encoder_Layers(
        embed_dim=embed_dim,
        self_attn=multi_head_attn,
        feed_forward=feed_forward,
        dropout=0.1
    )
    
    # 7. 创建可选的掩码（这里使用None，表示没有掩码）
    mask = None
    
    # 8. 前向传播
    output = encoder_layers(x, mask=mask)
    
    # 9. 打印结果
    print(f"输出形状: {output.shape}")
    print(f"输出张量前5个元素: {output[0, 0, :5]}")
    print("=" * 50)
    print("测试通过！")
    return output

if __name__ == '__main__':
    test_Encoder_Layers()