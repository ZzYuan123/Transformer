'''
该脚本用来实现编码器部分
'''

# 导包
from Encoder_Layers import *

# 自定义类 用来实现编码器
class Encoder(nn.Module):
    # 初始化参数
    # 参1 编码器层
    # 参2 编码器层个数
    def __init__(self, layer, N):
        super().__init__()
        # 克隆N个编码器层对象
        self.layers = clones(layer, N)
        # 创建最后一个层规范化对象
        self.norm = Norm(layer.embed_dim)

    # 定义函数 用来前向传播
    def forward(self, x, mask):
        # 将待处理的x经过N个编码器层
        for layer in self.layers:
            x = layer(x, mask)
        # 经过最后的层规范化并返回
        return self.norm(x)

# 定义函数 用来测试编码器层
def test_encoder():
    # 获取数据
    x = test_PositionalEncoding()
    # 创建编码器对象
    # 创建多头注意力层对象
    multi_head = MultiHeadAttention(embed_dim=512, num_heads=8)
    # 创建前馈全连接层
    feed_forward = FeedForward(embed_dim=512, ff_dim=2048)
    # 将前馈全连接层和多头注意力层组合
    encoder_layer = Encoder_Layers(embed_dim = 512, self_attn = multi_head, feed_forward = feed_forward)
    # 创建编码器对象
    encoder = Encoder(encoder_layer, N=3)
    # 创建掩码张量
    mask = torch.zeros(2, 4, 4)
    # 前向传播
    output = encoder(x, mask)
    # 打印结果
    print(f"编码器输出结果的形状: {output.shape}")
    print(f"编码器输入结果的前5个元素: {x[0, 0, :5]}")
    print(f"编码器输出结果的前5个元素: {output[0, 0, :5]}")
    return output

if __name__ == '__main__':
    test_encoder()
