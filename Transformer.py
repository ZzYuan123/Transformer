'''
Transformer框架:   
    Transformer模型由Encoder和Decoder组成，Encoder和Decoder都是由多个 identical layers 组成的。
    Encoder和Decoder的每个layer由Multi-Head Attention和Feed Forward组成。
    Multi-Head Attention由Q,K,V三个矩阵组成，Q和K是输入的序列，V是输出的序列。
    Feed Forward由两个线性层组成，第一个线性层输出的维度是第二个线性层的输入维度。

总结:
    Encoder 负责读懂原文 把原文编码成带有上下文语义的表示 
    Decoder 一边看自己生成的内容 一边通过 Cross Attention 去 Encoder 中查看原文信息 然后预测下一个 Token
    SoftMax 得到的就是下一个 Token 的分布概率

    Encoder 不是让 Decoder “直接知道答案”，而是让 Decoder 拿到了“原始输入的上下文语义信息”。
    Encoder 提供“原文的上下文语义”，Decoder 根据“已经生成的内容 + Encoder提供的原文信息”，不断预测下一个 Token 的概率分布。

'''

'''
GPT模型:
    GPT模型由Transformer模型和Decoder模型组成，GPT模型在Transformer模型上添加了Decoder模型。
    现在使用的GPT是已经训练好的模型 当我们发送一句话给GPT的时候 这句话的所有Token会作为当前的上下文送入模型
    Self-Attention会让这些Token之间建立语义关系 从而形成 "当前这句话再说什么" 的上下文表示
    GPT根据这个上下文表示 预测最合适的下一个Token 然后把这个Token加回到上下文 继续预测
'''

'''
Transformer 的核心是 Self-Attention，让不同 Token 之间建立关系；Encoder 用它理解输入，
经典 Decoder 用它理解已经生成的内容，再通过 Cross-Attention 去读取 Encoder 的信息；
GPT 则直接使用 Decoder-only，让 Self-Attention 根据已有上下文预测下一个 Token，一个一个生成最终答案。
'''

'''
BERT 使用双向 Encoder Self-Attention 获取完整上下文表示，再通过任务头完成预测，因此特别适合需要“理解整个文本”的任务。
'''