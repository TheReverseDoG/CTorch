# Ctorch

一个用 **纯 C（C99 + 标准库）从零实现** 的迷你深度学习框架。不依赖任何第三方库，包含张量、计算层、自动反向传播、优化器、数据读取与参数存取，附带一个**波士顿房价回归**的完整示例。

框架的设计目标是把神经网络“拆开来看”：网络是一个双向链表，每一层是一个 `module`，前向/反向传播是挂在节点上的函数指针。所以它更适合用来**学习与实验**反向传播的细节，而不是替代 PyTorch。

---

## 目录结构

```
Ctorch/
├── .vscode/
│   └── tasks.json                  # VS Code 一键编译任务（gcc）
├── src/
│   └── ctorch/                     # 框架本体
│       ├── Ctorch.h                # 总头文件，包含下面所有头文件
│       ├── Tensor.h / Tensor.c     # 张量与取值、切片
│       ├── network.h / network.c   # module / network 结构、前向与反向传播、参数存取
│       ├── modules.h / modules.c   # 层构造函数：input / linear / sigmoid / ReLU
│       ├── forward.h / forward.c   # 各层的前向传播实现
│       ├── backward.h / backward.c # 各层的反向传播实现
│       ├── mathematic.h / .c       # sigmoid 与 MSE 损失
│       ├── data.h / data.c         # 数据读取与 min-max 归一化
│       └── optimizer.h / optimizer.c # SGD 与带动量的 SGD
└── examples/
    └── Boston_Housing/
        ├── main.c                  # 波士顿房价回归示例
        ├── data/housing.csv        # 数据集：506 行 × 14 列（13 特征 + 1 目标）
        └── model/model.csv         # 训练好的参数（每次运行结束时被覆盖写）
```

---

## 环境要求与编译运行

只需要一个支持 C99 的编译器（示例使用 gcc）。**不需要** 额外的构建系统或依赖库。

### Windows / PowerShell

```powershell
# 在仓库根目录编译
gcc -O2 -o examples\Boston_Housing\main.exe examples\Boston_Housing\main.c src\ctorch\Tensor.c src\ctorch\backward.c src\ctorch\data.c src\ctorch\forward.c src\ctorch\mathematic.c src\ctorch\modules.c src\ctorch\network.c src\ctorch\optimizer.c -lm

# 必须在示例目录下运行：程序内部使用 data/、model/ 相对路径
cd examples\Boston_Housing
.\main.exe
```

### Linux / macOS / MSYS2 bash

```bash
gcc -O2 -o examples/Boston_Housing/main.exe examples/Boston_Housing/main.c src/ctorch/*.c -lm
cd examples/Boston_Housing && ./main.exe
```

### VS Code

直接按 `Ctrl+Shift+B` 执行 `.vscode/tasks.json` 中的默认任务（已配置好源文件列表与工作目录 `examples/Boston_Housing`）。

> 注意：**工作目录必须是 `examples/Boston_Housing`**，因为 `data_read("data/housing.csv", ...)` 与 `network_save("model/model.csv", ...)` 都使用相对路径。

---

## 核心概念

### 1. 张量 Tensor

张量是「`l` 层 `m × n` 矩阵」堆叠而成的三维结构，数据以一维数组存储：

```c
typedef struct Tensor
{
    int m;          // 每层矩阵的行数
    int n;          // 每层矩阵的列数
    int l;          // 层数
    double* data;   // 一维存储
} Tensor;
```

取值下标为 `(行 i, 列 j, 层 k)`，线性索引为 `k * m * n + i * n + j`。

**约定：所有向量都使用 `1 × 1 × size` 的形状**（把数据放在「层」这一维上），`linear` 层、激活层、`network_forward` 的输入输出都遵循这一约定。

### 2. 层 module 与网络 network

```c
typedef struct module
{
    Tensor* unit;       // 本层神经单元的值（前向传播时写入）
    Tensor* delta;      // 损失对本层每个单元的偏导（反向传播时由后一层写入）
    Tensor* parameter;  // 本层参数（只有 linear 层有）
    Tensor* grad;       // 损失对本层参数的偏导（linear 层内累加）

    struct module* next;   // 下一层（前向传播方向）
    struct module* last;   // 上一层（反向传播方向）

    void (*forward)(struct module*);    // 本层前向传播函数
    void (*backward)(struct module*);   // 本层反向传播函数
} module;

typedef struct network
{
    module* head;   // 哨兵头结点
    module* tail;   // 尾结点
} network;
```

`network_create(Structure)` 先建一个「全 NULL 的哨兵头结点」，再调用你传入的结构函数依次挂载各层，形成双向链表。前向传播沿 `next` 走，反向传播沿 `last` 走。

### 3. 用结构函数描述网络

```c
typedef void (*Structure)(network*);

void structure_1(network* model)
{
    input(model, 1, 1, 13);   // 13 维输入
    linear(model, 50);        // 全连接：13 -> 50
    ReLU(model);
    linear(model, 20);        // 全连接：50 -> 20
    ReLU(model);
    linear(model, 1);         // 全连接：20 -> 1
}

int main(void)
{
    Structure s = structure_1;
    network* model = network_create(s);
    /* ... */
}
```

### 4. 一次训练迭代的固定顺序

```c
double* out  = network_forward(model, X);   // 1. 前向传播，返回输出数组
double* loss = MSE(out, Y, 1);              // 2. 计算损失对输出的偏导
network_backward(model, loss);              // 3. 反向传播，梯度累加到各层 grad
optimizer->step(optimizer);                 // 4. 按 grad 更新参数
optimizer->zero_grad(optimizer);            // 5. 梯度清零
```

梯度是**累加**的：多次「前向 + 反向」后再 `step` 一次、`zero_grad` 一次，就等价于一个 batch（`batch_size` 只用于把梯度除以批大小，前向传播本身始终是单样本的）。

---

## 内存所有权约定（重要）

这个框架大量使用「函数内部顺手释放上游内存」的写法，以减少调用者的负担。**必须清楚谁释放谁**，否则容易出现 double free 或内存泄漏：

| 函数 | 内存行为 |
| --- | --- |
| `MSE(x, y, size)` | **释放 `x` 和 `y`**，返回新分配的梯度数组 |
| `network_forward(model, X)` | **接管 `X`**（在下一次前向传播或 `network_free` 时释放）；返回数组由调用者或损失函数释放 |
| `network_backward(model, loss)` | **释放 `loss`** |
| `Tensor_to_array(t)` | **释放 `t`**，返回普通数组（调用者负责释放） |
| `array_to_Tensor(a, size)` | **释放 `a`** ⚠ 因此不能把栈数组传给它 |
| `Tensor_free` / `optim_free` / `network_free` | 显式释放，需与创建配对 |

因此上面那段标准流程里**不需要**任何 `free`：`X` 交给网络，`out`/`Y` 被 `MSE` 吃掉，`loss` 被 `network_backward` 吃掉。只有在**纯推理**（不调用 `MSE`/`network_backward`）时才需要自己 `free(network_forward(...))`。

---

## API 参考

### Tensor（`Tensor.h`）

| 函数 | 说明 |
| --- | --- |
| `Tensor* Tensor_create(int m, int n, int l)` | 创建 `m × n × l` 张量（数据未初始化） |
| `void Tensor_free(Tensor* t)` | 释放（对 `NULL` 安全） |
| `double value_of(Tensor* t, int i, int j, int k)` | 取第 `k` 层第 `i` 行第 `j` 列的值，越界会 `assert` 失败 |
| `void give_value(Tensor* t, int i, int j, int k, double x)` | 赋值 |
| `void Tensor_print(Tensor* t)` | 打印；当 `m == n == 1` 时按向量格式打印 |
| `Tensor* array_to_Tensor(double* a, int size)` | 数组 → `1×1×size` 张量（**会释放 `a`**） |
| `double* Tensor_to_array(Tensor* t)` | `1×1×size` 张量 → 数组（**会释放 `t`**） |
| `Tensor* Tensor_extract(Tensor* t, int x1, int x2, int y1, int y2, int z1, int z2)` | 切片，区间为**左闭右开**；只要有一个维度退化为 0，结果就是 `1×1×len` 的向量 |

### network（`network.h`）

| 函数 | 说明 |
| --- | --- |
| `network* network_create(Structure structure)` | 按结构函数创建网络 |
| `double* network_forward(network* model, Tensor* input)` | 前向传播，返回输出数组（长度为输出层单元数） |
| `void network_backward(network* model, double* loss)` | 反向传播，`loss` 是损失对网络输出的偏导 |
| `void network_summary(network* model)` | 打印每层输出形状、参数量与总参数量 |
| `void network_print(network* model)` | 打印所有参数矩阵的内容 |
| `void network_save(const char* file_name, network* model)` | 保存参数到文本文件（每层一行，十六进制浮点 `%a`，空格分隔） |
| `void network_load(const char* file_name, network* model)` | 从文件读回参数，**要求网络结构与文件一致** |
| `void network_free(network* model)` | 释放整个网络 |

### modules（`modules.h`）

| 函数 | 说明 |
| --- | --- |
| `void input(network* model, int m, int n, int l)` | 输入层，无参数、无梯度；**必须是网络的第一层**，`l` 为输入维数 |
| `void linear(network* model, int size)` | 全连接层。参数矩阵形状 `(上一层单元数 + 1) × size`，**第 0 行是偏置**；偏置初始化为 0，权重初始化为 `(-0.1, 0.1)` 均匀随机数 |
| `void sigmoid(network* model)` | Sigmoid 激活层，输出形状与上一层相同 |
| `void ReLU(network* model)` | ReLU 激活层，输出形状与上一层相同 |

随机种子在**第一次调用 `linear`** 时用 `srand(time(NULL))` 初始化一次，因此每次运行结果都不同。

### mathematic / data / optimizer

| 函数 | 说明 |
| --- | --- |
| `double sigma(double x)` | Sigmoid 函数 |
| `double* MSE(double* x, double* y, int size)` | 均方误差损失对 `x` 的偏导 `2(x-y)/size`，并释放 `x`、`y` |
| `Tensor* data_read(const char* f, int m, int n, int l)` | 从空白分隔的文本文件连续读取 `m*n*l` 个数填充张量（**无表头、无格式校验**） |
| `void MIN_MAX(Tensor* dataset)` | 按**列**做 min-max 归一化，分母为 `max - min + 0.001` |
| `optim* SGD(network* model, int batch_size, double lr)` | SGD 优化器：`param -= lr * grad / batch_size` |
| `optim* SGD_momentum(network* model, int batch_size, double lr, double mu)` | 带动量：`v = mu * v + lr * grad / batch_size; param -= v` |
| `optim->step(optim*)` / `optim->zero_grad(optim*)` | 通过函数指针调用：更新参数 / 梯度清零 |
| `void optim_free(optim* o)` | 释放优化器 |

---

## 快速上手：拟合异或

下面是一个可以独立编译运行的最小例子（2 维输入 → 8 神经元 ReLU → 1 维输出）：

```c
#include <stdio.h>
#include <stdlib.h>
#include "src/ctorch/Ctorch.h"

void structure(network* model)
{
    input(model, 1, 1, 2);      /* 2 维输入 */
    linear(model, 8);
    ReLU(model);
    linear(model, 1);
}

int main(void)
{
    Structure s = structure;
    network* model = network_create(s);
    optim* opt = SGD(model, 1, 0.05);       /* 批大小 1，学习率 0.05 */

    double x[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};   /* 异或数据集 */
    double y[4]    = { 0,      1,      1,      0   };

    for(int e = 0; e < 2000; e++)
    {
        for(int i = 0; i < 4; i++)
        {
            Tensor* X = Tensor_create(1, 1, 2);
            give_value(X, 0, 0, 0, x[i][0]);
            give_value(X, 0, 0, 1, x[i][1]);

            Tensor* Y_t = Tensor_create(1, 1, 1);
            give_value(Y_t, 0, 0, 0, y[i]);
            double* Y = Tensor_to_array(Y_t);

            double* out  = network_forward(model, X);       /* X 的所有权转交网络 */
            double* loss = MSE(out, Y, 1);                  /* 释放 out 与 Y */
            network_backward(model, loss);                  /* 释放 loss */

            opt->step(opt);
            opt->zero_grad(opt);
        }
    }

    for(int i = 0; i < 4; i++)                          /* 训练完成后推理 */
    {
        Tensor* X = Tensor_create(1, 1, 2);
        give_value(X, 0, 0, 0, x[i][0]);
        give_value(X, 0, 0, 1, x[i][1]);

        double* out = network_forward(model, X);
        printf("%.0f, %.0f -> %.3f\n", x[i][0], x[i][1], out[0]);
        free(out);                                      /* 推理时由调用者释放 */
    }

    optim_free(opt);
    network_free(model);
    return 0;
}
```

实测输出（随机初始化，每次略有不同）：

```
0, 0 -> 0.000
0, 1 -> 1.000
1, 0 -> 1.000
1, 1 -> 0.000
```

---

## 示例：波士顿房价预测

### 数据集

`examples/Boston_Housing/data/housing.csv`：**506 行 × 14 列**，前 13 列是特征（CRIM、ZN、INDUS …… LSTAT），第 14 列是目标 `MEDV`（自住房屋价格中位数，单位：千美元，取值范围 5 ~ 50）。文件是空白分隔、无表头的纯数字文本。

### 网络结构与参数量

`main.c` 中的结构函数：

```c
void structure_1(network* model)
{
    input(model, 1, 1, 13);
    linear(model, 50);
    ReLU(model);
    linear(model, 20);
    ReLU(model);
    linear(model, 1);
}
```

调用 `network_summary(model)` 实测得到：

```
Layer No.1:   Output shape: 1 * 1 * 13      No Parameters
Layer No.2:   Output shape: 1 * 1 * 50      Parameters: 700    (14 * 50 * 1)
Layer No.3:   Output shape: 1 * 1 * 50      No Parameters
Layer No.4:   Output shape: 1 * 1 * 20      Parameters: 1020   (51 * 20 * 1)
Layer No.5:   Output shape: 1 * 1 * 20      No Parameters
Layer No.6:   Output shape: 1 * 1 * 1       Parameters: 21     (21 * 1 * 1)
--------------------------------------------------------
6 layers, and 1741 parameters in total.
```

### 训练流程

```c
int epochs = 300;               // 训练轮数
double learning_rate = 0.11;
double mu = 0.5;                // 动量系数
int train_size = 400;           // 用前 400 条做训练集
int batch_size = 1;             // 批大小

Structure structure = structure_1;
network* model = network_create(structure);
optim* optimizer = SGD_momentum(model, batch_size, learning_rate, mu);

Tensor* dataset = data_read("data/housing.csv", 506, 14, 1);
MIN_MAX(dataset);               // 逐列归一化到 [0, 1]，因此输出也是归一化后的房价
```

每个 epoch 遍历 400 条数据，每条数据做一次「切片取 X/Y → 前向 → MSE → 反向」，每 `batch_size` 条更新一次参数：

```c
Tensor* X   = Tensor_extract(dataset, j, j, 0, 13, 0, 0);   // 13 个特征
Tensor* Y_t = Tensor_extract(dataset, j, j, 13, 14, 0, 0);  // 标签
double* Y   = Tensor_to_array(Y_t);

double* result = network_forward(model, X);
l += (*result - *Y) * (*result - *Y);       // 顺便累计平方误差，作为进度显示
double* loss = MSE(result, Y, 1);
network_backward(model, loss);
```

### 实测运行结果

一次完整运行（Release 编译，约 **1.5 秒**，300 轮 × 400 条）的控制台输出节选：

```
Epochs 0, current loss = 11.358850
Epochs 40, current loss = 2.796359
Epochs 80, current loss = 1.409138
Epochs 120, current loss = 1.124638
Epochs 160, current loss = 1.124979
Epochs 200, current loss = 1.121367
Epochs 240, current loss = 0.919713
Epochs 280, current loss = 1.171840
Training process completed!
Test data No.0     |  predict: -0.028103  |  real: 0.013333
Test data No.1     |  predict: 0.007588   |  real: 0.048888
Test data No.100   |  predict: 0.284007   |  real: 0.262216
Test data No.103   |  predict: 0.483160   |  real: 0.419991
Test data No.105   |  predict: 0.392455   |  real: 0.153330
```

这里的 `current loss` 是**该轮 400 个样本的平方误差之和**（归一化尺度），不是均值；`predict` 与 `real` 都是 min-max 归一化后的值。

在剩余 106 条测试数据上实测：归一化 **MSE ≈ 0.034，RMSE ≈ 0.185**，还原到房价尺度大致是 **RMSE ≈ 8.3 千美元**（目标列跨度 5 ~ 50）。

> **关于 `main.c` 第 82 行的 `network_load("model/model.csv", model);`**
> 这一行在训练结束后、评估之前，把**上一次运行保存到本地的参数**读回网络，覆盖掉刚刚训练好的权重。
> 因此：**打印出来的测试集预测结果对应的是 `model/model.csv` 里的模型，而不是本次训练得到的权重**；它同时演示了「加载已训练模型做推理」的用法，而本次训练的结果则在末尾由 `network_save` 写入 `model/model.csv`，供下一次运行使用。
> 因为 `network_load` 内部没有检查 `fopen` 是否成功，**如果 `model/model.csv` 不存在，程序会在读取时崩溃**——仓库中已附带该文件，首次运行不会遇到这个问题。

---

## 已知限制与注意事项

**框架能力**

- 只实现了全连接层与 `sigmoid` / `ReLU` 两种激活，没有卷积、池化、Dropout、BatchNorm、损失函数也只有 MSE。
- 没有自动微分图，反向传播是**按层手写**的链式法则（`forward.c` / `backward.c`）。
- 没有真正的批量前向传播：`batch_size` 只影响梯度累加与平均，每次前向仍是单样本。
- 输入必须是 `1 × 1 × l` 的向量，张量的 `m`、`n` 维度目前只用于存储参数矩阵，未参与运算。
- 没有学习率调度、正则化、参数初始化策略选择；随机种子固定用 `time(NULL)`，**无法复现实验结果**（未提供手动设定种子的接口）。
- 参数初始化固定为 `U(-0.1, 0.1)`，偏置为 0。

**健壮性**

- `data_read` 与 `network_load` 都没有检查文件是否打开成功，也没有校验数据个数；文件缺失或格式不符时会崩溃或读入错误数据。
- `data_read` 要求文件是**空白分隔、无表头**的数字，列数必须严格等于 `n`。
- `network_load` 只按顺序读参数，**不会校验网络结构**：结构与文件不匹配时会静默地读入错位的参数。
- `MIN_MAX` 只处理了 `dataset->l == 1`（第 0 层）的情况，并且按列独立归一化（包括目标列）。

**编译告警**

用 `-Wall` 编译会有若干无害但值得清理的告警：

- `modules.c` 的 `input` 中未使用的 `i`、`j`；`backward.c` 的 `linear_backward` 中未使用的 `k`；`main.c` 中未使用的 `c`。
- `Tensor.c` 的 `Tensor_extract` 中 `ret` 可能未初始化：逻辑上 `dim == 1` / `dim == 2` 时必然命中其中一个 `if`，属于编译器无法证明的误报，可用 `else` 分支断言消除。

---

## 修复记录

- **`network_load` 的参数读取格式**：原实现使用 `fscanf(f, "%a", double*)`。在 `scanf` 中 `%a` 要求的参数类型是 `float*`（`%la` 才是 `double*`），因此只会写入 `double` 的低 4 字节，导致**从文件加载的参数与保存的值全部不一致**（实测加载结果与文件内容完全不匹配，用被损坏的权重推理时输出几乎退化为常数）。现已改为 `%la`，实测加载值与文件内容逐位一致。注意 `network_save` 用的 `fprintf(f, "%a", double)` 是正确的（`printf` 中 `%a` 接收 `double`），所以只有读取端需要修改。
