'''
该脚本用来实现Transformer的输出
最后的输出经过一个全连接层和一个SoftMax激活
'''

# 导包
from Decoder import *

# 自定义类 用来实现Transformer的输出
class Output(nn.Module):
    def __init__(self, embed_dim, vocab_size):
        super().__init__()
        # 创建一个全连接层
        self.linear = nn.Linear(embed_dim, vocab_size)

    # 定义函数 用来前向传播
    def forward(self, x):
        # 将x传入全连接层
        x = self.linear(x)
        # 将x传入SoftMax激活
        x = F.softmax(x, dim=-1)
        # 返回x
        return x

# 定义函数 用来测试Transformer的输出
def test_Output():
    # 获取解码器层的结果
    result = test_Decoder()
    # 实例化输出层对象
    output = Output(512, 1000)
    # 将解码器层的结果传入输出层
    result = output(result)
    # 打印输出层的结果
    print(f"模型最终的输出结果为: {result}")
    print("输出层对象: {output}")


if __name__ == '__main__':
    test_Output()