# MNIST -> CTMN 单文件二进制

把 MNIST 官方 IDX(.gz) 转换成 C 侧可一次 `mmap` 直接使用的单文件格式。

## 为什么需要转换

官方格式用起来对 C 不友好，问题不在"解压慢"，而在**每次训练都要重新解析**：

| 问题 | 官方 IDX | CTMN v1 |
|---|---|---|
| 解压 | 每次运行都要 gzip 解压 ~55 MB | 一次性解开落盘，之后零解压 |
| 文件数 | 4 个，images 与 labels 是两个独立流 | 1 个，一次 mmap 全拿到 |
| 头部 | big-endian，需逐字段解析 | 小端、固定 80 B，可直接 cast |
| 游标 | 两条流要同步推进 | 一个基址 + 固定 stride |
| 像素/标签对齐 | 785 B 记录跨步，起点错位 | 784 B stride，每张图 16 B 对齐 |
| 校验 | 无 | magic + version + 自检函数 |

## 快速使用

`idx2bin.exe` 是已构建好的工具（放在 `data/` 下，因为它是构建产物）。在 `data/` 目录执行：

```
idx2bin.exe
```

不带参数时它会读取当前目录下那四个官方文件名，输出 `mnist-uint8.bin`。
已存在的输出会被拒绝，除非加 `--force`。

重新构建：

```
gcc -O2 -Wall -Wextra -std=gnu11 ..\tools\idx2bin.c -o idx2bin.exe -lz
```

没有 zlib 时加 `-DMNIST_BIN_NO_ZLIB` 并去掉 `-lz`，届时需先自行解压 `.gz`。

## 文件格式 (CTMN v1)

定义以 `tools/mnist_bin.h` 为唯一权威，下面只是便于阅读的摘要。

```
offset 0    +------------------------------------------+
            | MNISTBinHeader (80 B, 小端)              |
offset 80   +------------------------------------------+
            | train 像素  47040000 B  (60000 x 784)    |  u8, 行主序
            +------------------------------------------+
            | test  像素   7840000 B  (10000 x 784)    |
            +------------------------------------------+
            | train 标签     60000 B                   |  u8, 取值 0..9
            +------------------------------------------+
            | test  标签     10000 B                   |
            +------------------------------------------+
            总计 54,950,080 B
```

头部字段（全部小端）：

| 偏移 | 类型 | 字段 | 说明 |
|---|---|---|---|
| 0 | u32 | magic | `0x4E4D5443`，即 ASCII `"CTMN"` |
| 4 | u32 | version | 1 |
| 8 | u32 | px_count | 像素总字节数 43,904,000 |
| 12 | u32 | label_count | 标签总数 70,000 |
| 16 | u32 | rows | 28 |
| 20 | u32 | cols | 28 |
| 24 | u32 | classes | 10 |
| 28 | u32 | reserved | 恒为 0 |
| 32 | u64 | off_train_px | 80 |
| 40 | u64 | off_test_px | 47,040,080 |
| 48 | u64 | off_train_y | 54,880,080 |
| 56 | u64 | off_test_y | 54,940,080 |
| 64 | u32 | n_train_px | 47,040,000 |
| 68 | u32 | n_test_px | 7,840,000 |
| 72 | u32 | n_train_y | 60,000 |
| 76 | u32 | n_test_y | 10,000 |

### 两个关键设计点

**全 uint8，不做 float 预转换。** 原始像素本来就是 u8，单字节数据没有字节序问题，
文件天然跨平台。归一化留到 batch 组装时做一次乘加即可，而预转 float32 会让文件从
55 MB 涨到 280 MB，MNIST 这个规模下换不来可观收益。

**16 字节对齐是算出来的，不是碰巧。** 头部 80 和 stride 784 都是 16 的倍数，
所以 `base + off_train_px + i * 784` 对任意 `i` 都 16 字节对齐，AVX/SSE 的
aligned load 可以直接用。这也是为什么选"像素区在前 + SoA"而不是 785 字节的整记录。

## C 侧怎么读

```c
#include "tools/mnist_bin.h"

/* 1) 整个文件读进内存（或 mmap / MapViewOfFile） */
const MNISTBinHeader *h;
char err[128];
if (mnist_bin_check(base, len, &h, err, sizeof err) != 0) {
    fprintf(stderr, "mnist: %s\n", err);
    return -1;
}

/* 2) 取指针 */
const uint8_t *train_px = MNIST_BIN_TRAIN_PX(base, h);
const uint8_t *train_y  = MNIST_BIN_TRAIN_Y(base, h);

/* 3) batch 组装时转 float */
float x[784];
for (int j = 0; j < 784; ++j)
    x[j] = MNIST_BIN_PX_AT(train_px, h, i, j) * MNIST_BIN_SCALE;  /* 1/255 */
int label = train_y[i];
```

`mnist_bin_check` 会校验 magic、version、各 block 是否完整落在文件内、
图像数与标签数是否自洽，所以不需要在训练代码里再写一遍防御性检查。

## 正确性验证

转换工具落盘后会把文件整体读回来跑一遍 `mnist_bin_check`，并打印：

- 标签直方图（10 类合计 70000，与样本总数吻合）
- 第 1000 张图像的起点对齐情况

此外做过一次独立的逐字节对拍：把四个 `.gz` 用 `zlib` 的 `gzopen/gzread` 现场
解压，与 `.bin` 的 54,950,080 字节全量比较（非抽样），四个 block 全部 identical，
标签值域全部落在 0..9。该验证程序是一次性脚本，验证完已删除。

## 文件清单

| 文件 | 说明 |
|---|---|
| `tools/mnist_bin.h` | 格式定义 + 静态断言 + `mnist_bin_check`，生成方与读取方共用 |
| `tools/idx2bin.c` | 转换工具源码，直读 `.gz`（zlib），流式搬运 |
| `data/idx2bin.exe` | 已构建的工具，放在 `data/` 是构建产物的取舍 |
| `data/mnist-uint8.bin` | 转换结果，54,950,080 B |

原始四个 `.gz` 文件保持不动，任何时候都可以重新生成。
