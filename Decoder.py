'''
该脚本用来实现Decoder部分
'''

# 导包
from Decoder_Layers import *

# 自定义类 用来实现Decoder
class Decoder(nn.Module):
    # 初始化函数
    # 参1 单个解码器层
    # 参2 解码器层数量
    def __init__(self, layers, N):
        super().__init__()
        # 克隆N个解码器层
        self.layers = clones(layers, N)
        # 创建最后一个最终的规范化层
        self.norm = Norm(layers.embed_dim)

    # 定义函数 用来前向传播
    # 参1 输入的张量
    # 参2 编码器输出
    # 参3 源序列掩码 作用于 编码器-解码器 注意力
    # 参4 目标序列掩码 作用于 自注意力机制
    def forward(self, x, encoder_output, source_mask, target_mask):
        # 循环调用解码器层
        for layer in self.layers:
            x = layer(x, encoder_output, source_mask, target_mask)
        # 返回最终的规范化层
        return self.norm(x)

# 定义函数用来测试解码器
def test_Decoder():
    # 定义一个变量 也就是出入的Q
    # 有2个句子 每一个句子又4个词
    y = torch.tensor([
        [1,2,3,4],
        [5,6,7,8]
    ])
    # 将变量传入词嵌入层
    # 参1 词表大小1000
    # 参2 词向量维度512
    embed_y = Embedding(1000,512)
    embed_y = embed_y(y)
    # 将变量传入位置编码层
    position_y = PositionalEncoding(embed_dim=512, max_len=60, dropout=0.1)
    position_y = position_y(embed_y)
    # 创建多头注意力层
    self_attn = MultiHeadAttention(embed_dim=512, num_heads=8)
    cross_attn = MultiHeadAttention(embed_dim=512, num_heads=8)
    # self_attn = copy.deepcopy(mulit_attn)
    # cross_attn = copy.deepcopy(mulit_attn)
    # 创建前馈神经网络层
    feed_forward = FeedForward(embed_dim=512, ff_dim=2048)
    # 获取解码器层的结果
    encoder_output = test_encoder()
    # 定义掩码张量
    source_mask = torch.zeros(2, 4, 4)
    target_mask = torch.zeros(2, 4, 4)
    # 实例化解码器对象
    decoder_layer = DecoderLayer(embed_dim=512, self_attn=self_attn, cross_attn=cross_attn, feed_forward=feed_forward)
    # 循环堆叠6层解码器层
    decoder = Decoder(decoder_layer, N=6)
    # 获取最终的输出
    result = decoder(position_y, encoder_output, source_mask, target_mask)
    print(result.shape)
    print("解码器对象: {decoder}")
    return result

if __name__ == "__main__":
    test_Decoder()
    