# MNIST 手写数字识别 — 神经网络反向传播（Java 实现）

人工智能课程作业。使用两层神经网络 + 反向传播算法实现 MNIST 手写数字识别，并提供 Swing GUI 支持手写输入实时预测。

## 项目结构

```
MNIST/
├── pom.xml                          # Maven 配置 (JDK 17, EJML)
├── source/                          # MNIST 数据集 (IDX 格式)
│   ├── train-images-idx3-ubyte      # 60,000 训练图像
│   ├── train-labels-idx1-ubyte      # 60,000 训练标签
│   ├── t10k-images-idx3-ubyte       # 10,000 测试图像
│   └── t10k-labels-idx1-ubyte       # 10,000 测试标签
├── model/
│   └── weights.dat                  # 预训练权重文件
└── src/main/java/io/github/yitian_chen/
    ├── Activation.java              # Sigmoid 激活函数及其导数
    ├── MnistDataLoader.java         # IDX 二进制格式数据加载
    ├── NeuralNetwork.java           # 神经网络核心：前向/反向传播/训练/评估
    ├── Main.java                    # 命令行训练入口
    └── GuiApp.java                  # Swing GUI：手写识别体验
```

## 网络架构

```
输入层 (784) → 隐藏层 (128) → 输出层 (10)
     │              │              │
     │          Sigmoid        Sigmoid
     │              │              │
     └──  全连接  ──┴──  全连接  ──┘
```

| 参数 | 值 |
|------|-----|
| 输入维度 | 784 (28×28) |
| 隐藏层神经元 | 128 |
| 输出类别 | 10 (数字 0-9) |
| 激活函数 | Sigmoid |
| 损失函数 | MSE (均方误差) |
| 优化器 | Mini-batch SGD |
| 权重初始化 | Xavier Uniform |
| 学习率 | 0.1 |
| 批大小 | 32 |
| 训练轮数 | 30 |

## 反向传播公式

**前向传播：**

$$z_1 = W_1 x + b_1,\quad a_1 = \sigma(z_1)$$
$$z_2 = W_2 a_1 + b_2,\quad a_2 = \sigma(z_2)$$

**MSE 损失：** $L = \frac{1}{2}\sum_j (a_{2j} - t_j)^2$

**反向传播（链式法则）：**

$$\delta_2 = (a_2 - t) \odot a_2 \odot (1 - a_2)$$
$$\delta_1 = (W_2^T \delta_2) \odot a_1 \odot (1 - a_1)$$
$$\frac{\partial L}{\partial W_2} = \delta_2 a_1^T,\quad \frac{\partial L}{\partial b_2} = \delta_2$$
$$\frac{\partial L}{\partial W_1} = \delta_1 x^T,\quad \frac{\partial L}{\partial b_1} = \delta_1$$

**权重更新：** $W \leftarrow W - \eta \cdot \frac{1}{m}\sum \frac{\partial L}{\partial W}$

## 运行方式

### 环境要求

- JDK 17+
- Maven 3.6+

### 命令行训练

```bash
mvn compile
java -cp "target/classes:$(find ~/.m2/repository/org/ejml -name '*.jar' | tr '\n' ':')" \
    io.github.yitian_chen.Main
```

训练完成后自动保存模型到 `model/weights.dat`。

### GUI 手写识别

在 IntelliJ 中运行 `GuiApp.main()`，或命令行：

```bash
java -cp "target/classes:$(find ~/.m2/repository/org/ejml -name '*.jar' | tr '\n' ':')" \
    io.github.yitian_chen.GuiApp
```

首次启动自动训练模型（约 13 分钟，有进度条）；后续启动秒加载。

GUI 操作：
1. 在左侧画布用鼠标绘制数字
2. 点击"识别"按钮
3. 右侧显示预测结果及各数字置信度

## 实验结果

30 轮训练后：

| 指标 | 数值 |
|------|------|
| 训练准确率 | 94.76% |
| 测试准确率 | 94.67% |
| 最终 Loss | 0.048 |

## 技术栈

- **JDK 17** — 语言与运行时
- **EJML 0.43.1** — 矩阵运算库
- **Swing** — GUI 框架（JDK 内置）
- **Maven** — 项目构建
