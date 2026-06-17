# Softmax回归

## 一句话解释

在线性层后加 Softmax，把任意实数输出转换为概率分布，用于多分类任务。

## 正式定义

$$\hat{y}_k = \text{softmax}(\mathbf{o})_k = \frac{e^{o_k}}{\sum_{j=1}^{K} e^{o_j}}$$

整体模型：$\hat{\mathbf{y}} = \text{softmax}(\mathbf{W}^\top \mathbf{x} + \mathbf{b})$

配合交叉熵损失：$L = -\log \hat{y}_{y^*}$（只看真实类别的预测概率）

## 生活类比

考试结果有三个等级（A/B/C），老师给你打了原始分 [90, 70, 50]，Softmax 把这三个分数变成概率，比如 [0.88, 0.12, 0.00]——表示"有88%的可能是A"。

## 所属课程

- [[第02课-线性神经网络]]

## 前置知识

- [[线性回归]]

## 相关知识

- [[交叉熵损失]]（Softmax 回归的标配损失函数）
- [[多层感知机]]（把 Softmax 放到更深的网络末尾）

## 常见误区

1. **名字是"回归"但做的是分类** — 历史遗留命名
2. **PyTorch 使用时不要手动加 Softmax** — `nn.CrossEntropyLoss` 内置了 log-softmax，若先 softmax 再传入会重复计算导致结果错误
3. **Softmax 不改变类别排序** — $o_i > o_j \Rightarrow \hat{y}_i > \hat{y}_j$，只是把数值压缩到 (0,1)

## 实际应用

```python
# 正确用法：直接传 logits（线性层输出），不要先 softmax
model = nn.Linear(784, 10)
loss_fn = nn.CrossEntropyLoss()   # 内置 softmax + 交叉熵

output = model(X)           # logits，shape: (batch, 10)
loss = loss_fn(output, y)   # y 是类别索引，不是 one-hot
```

## 用户掌握记录

- 当前掌握程度：未接触
- 最近一次反馈：—
- 可迁移经验：类比二分类中的 Sigmoid，Softmax 是多分类版本
