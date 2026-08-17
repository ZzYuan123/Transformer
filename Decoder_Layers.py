'''
该脚本用来实现解码器层部分

解码器中包含三个子层:   
    1. 掩码多头注意力 Mask-MultiHeadAttention
    2. 多头注意力 MultiHeadAttention
    3. 前馈神经网络 FeedForwardNetwork
'''

# 导包
from Encoder_Element import *
from Encoder_Sublayers import *
from Encoder import *


# 自定义类 用来实现解码器层
class DecoderLayer(nn.Module):
    # 初始化函数
    # 参1 词向量维度
    # 参2 注意力机制 用来处理解码器内部关系 也就是解码器的输入
    # 参3 源序列 是编码器中输出的结果
    # 参4 前馈神经网络
    # 参5 随机失活
    def __init__(self, embed_dim, self_attn, cross_attn, feed_forward, dropout = 0.1):
        super().__init__()
        # 定义属性
        self.embed_dim = embed_dim
        self.self_attn = self_attn
        self.cross_attn = cross_attn
        self.feed_forward = feed_forward
        # 定义3个子层结构
        self.sublayer = clones(SublayerConnection(embed_dim, dropout), 3)

    # 定义函数 用来前向传播
    # 参1 输入张量 词向量 + 位置编码
    # 参2 编码器输出
    # 参3 源序列掩码 用于 编码器-解码器 注意力 用于遮挡Padding补充的无效词
    # 参4 目标序列掩码 用于 自注意力 用于遮挡未来词 
    def forward(self, x, encoder_output, source_mask, target_mask):
        # 经过第一个子层 也就是自注意力层(掩码多头注意力层)
        # 这里需要的参数是 Q K V
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, target_mask))
        # 经过第二个子层 也就是编码器-解码器 注意力层
        # 这里需要的参数也是 Q K V
        # Q 是解码器的输入 也就是上一层自注意力机制的输出
        # K V 是编码器的输出 也就是encoder_output
        # x = self.sublayer[1](x, lambda x: self.cross_attn(x, encoder_output, encoder_output, source_mask))
        x = self.sublayer[1](x, lambda x: self.cross_attn(x, encoder_output.clone(), encoder_output.clone(), source_mask))
        # 经过第三个子层 也就是前馈神经网络层
        x = self.sublayer[2](x, self.feed_forward)
        return x
    
# 定义函数 用来测试解码器层
def test_Decoder_Layers():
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
    # 将数据传给解码器 获取结果
    result = decoder_layer(position_y, encoder_output, source_mask, target_mask)
    print(result.shape)
    print("解码器对象: {decoder_layer}")


if __name__ == "__main__":
    test_Decoder_Layers()