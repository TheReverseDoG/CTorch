/*
 * mnist_bin.h -- MNIST 单文件二进制格式说明 (v1)
 * ============================================================================
 *
 * 本文件是 mnist-uint8.bin 的唯一权威格式定义。生成方 (tools/idx2bin.c) 与
 * 使用方 (Ctorch 的 dataset loader) 都应 include 本文件，不要各自手写 struct。
 *
 * ---------------------------------------------------------------------------
 * 设计要点
 * ---------------------------------------------------------------------------
 *  - 全 uint8 存储：MNIST 原始像素本来就是 u8，单字节数据无字节序问题，
 *    文件天然跨平台 (x86 / ARM64 通吃)。归一化到 float 的工作留到 batch
 *    组装时做，避免 4 倍内存膨胀 (u8: 55 MB  vs  f32: 280 MB)。
 *  - 头部 80 字节且 4 字节对齐：mmap / MapViewOfFile 之后可直接
 *    (const MNISTBinHeader *)base，无需 memcpy、无需逐字段解析。
 *  - 像素区在标签区之前，四个 block 各自连续。80 是 16 的倍数、784 是 16 的
 *    倍数，因此每一张训练/测试图像的起点都天然 16 字节对齐，
 *    AVX/SSE 的 aligned load 可以直接用，不需要处理 misalign。
 *  - 单文件包含 train + test 两个 split，一次 mmap 全部拿到。
 *
 * ---------------------------------------------------------------------------
 * 布局
 * ---------------------------------------------------------------------------
 *   offset 0    +------------------------------------------+
 *               | MNISTBinHeader (80 B)                    |
 *   offset 80   +------------------------------------------+
 *               | train 像素  n_train_px * 784  (u8)       | 行主序
 *               +------------------------------------------+
 *               | test  像素  n_test_px  * 784  (u8)       |
 *               +------------------------------------------+
 *               | train 标签  n_train_y         (u8)       |
 *               +------------------------------------------+
 *               | test  标签  n_test_y          (u8)       |
 *               +------------------------------------------+
 *
 * 标准 MNIST 的取值：n_train_px = 60000, n_test_px = 10000,
 * rows = cols = 28, classes = 10, 文件总长 = 80 + 43904000 + 70000 = 43974080。
 *
 * ---------------------------------------------------------------------------
 * 用法示例
 * ---------------------------------------------------------------------------
 *   // 1) 读一遍自检
 *   size_t len; void *base = mnist_bin_map("mnist-uint8.bin", &len);
 *   const MNISTBinHeader *h;
 *   char err[128];
 *   if (mnist_bin_check(base, len, &h, err, sizeof err) != 0) { ... }
 *
 *   // 2) 取指针
 *   const uint8_t *train_px = MNIST_BIN_TRAIN_PX(base, h);
 *   const uint8_t *train_y  = MNIST_BIN_TRAIN_Y(base, h);
 *
 *   // 3) batch 组装时转 float（连续 784 字节，便于 SIMD）
 *   float x[784];
 *   for (int j = 0; j < 784; ++j)
 *       x[j] = MNIST_BIN_PX_AT(train_px, h, i, j) * MNIST_BIN_SCALE;
 *   int label = train_y[i];
 *
 * 注意：本文件依赖 <stdint.h> / <stddef.h>，是纯 header-only，
 *       所有函数都是 static inline，可以被任意多个 .c 包含。
 */

#ifndef MNIST_BIN_H
#define MNIST_BIN_H

#include <stdint.h>
#include <stddef.h>

/* 魔数："CTMN"，即文件头前 4 字节恰为 'C','T','M','N' */
#define MNIST_BIN_MAGIC     0x4E4D5443u
#define MNIST_BIN_MAGIC_STR "CTMN"

#define MNIST_BIN_VERSION     1u
#define MNIST_BIN_HEADER_SIZE 80u

/* 标准 MNIST 的常量，供调用方做尺寸假设时引用 */
#define MNIST_BIN_ROWS      28u
#define MNIST_BIN_COLS      28u
#define MNIST_BIN_PIXELS    (MNIST_BIN_ROWS * MNIST_BIN_COLS)  /* 784 */
#define MNIST_BIN_CLASSES   10u
#define MNIST_BIN_N_TRAIN   60000u
#define MNIST_BIN_N_TEST    10000u

/* ------------------------------------------------------------------------ */
/* 头部结构。所有字段都是 4/8 字节且偏移均为 4 的倍数，理论上无需 packed，  */
/* 但为防呆仍显式 pack(1)，并用下面的静态断言钉死布局。                     */
/* ------------------------------------------------------------------------ */
#if defined(_MSC_VER)
#  pragma pack(push, 1)
#  define MNIST_BIN_PACKED
#else
#  define MNIST_BIN_PACKED __attribute__((packed))
#endif

typedef struct MNIST_BIN_PACKED MNISTBinHeader {
    uint32_t magic;        /*  0   必须 == MNIST_BIN_MAGIC        */
    uint32_t version;      /*  4   必须 == MNIST_BIN_VERSION      */
    uint32_t px_count;     /*  8   像素总字节数 = train + test    */
    uint32_t label_count;  /* 12   标签总字节数 = train + test    */

    uint32_t rows;         /* 16   28                              */
    uint32_t cols;         /* 20   28                              */
    uint32_t classes;      /* 24   10                              */
    uint32_t reserved;     /* 28   恒为 0，写入时清零，读取时忽略 */

    /* 以下 offset 均相对于文件起始，即 (const uint8_t *)base + off */
    uint64_t off_train_px; /* 32                                   */
    uint64_t off_test_px;  /* 40                                   */
    uint64_t off_train_y;  /* 48                                   */
    uint64_t off_test_y;   /* 56                                   */

    uint32_t n_train_px;   /* 64   训练像素字节数 60000*784        */
    uint32_t n_test_px;    /* 68   测试像素字节数 10000*784        */
    uint32_t n_train_y;    /* 72   训练标签数 60000                */
    uint32_t n_test_y;     /* 76   测试标签数 10000                */
} MNISTBinHeader;

#if defined(_MSC_VER)
#  pragma pack(pop)
#endif

/* 把格式钉死在编译期：任何字段增删都会在这里报错，避免悄悄破坏兼容性 */
#if defined(__cplusplus)
#  define MNIST_BIN_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#  define MNIST_BIN_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#  define MNIST_BIN_STATIC_ASSERT(cond, msg) \
       typedef char mnist_bin_static_assert_[(cond) ? 1 : -1]
#endif

MNIST_BIN_STATIC_ASSERT(sizeof(MNISTBinHeader)  == MNIST_BIN_HEADER_SIZE,
                        "MNISTBinHeader must be exactly 80 bytes");
MNIST_BIN_STATIC_ASSERT(offsetof(MNISTBinHeader, magic)        ==  0, "layout drift");
MNIST_BIN_STATIC_ASSERT(offsetof(MNISTBinHeader, px_count)     ==  8, "layout drift");
MNIST_BIN_STATIC_ASSERT(offsetof(MNISTBinHeader, rows)         == 16, "layout drift");
MNIST_BIN_STATIC_ASSERT(offsetof(MNISTBinHeader, off_train_px) == 32, "layout drift");
MNIST_BIN_STATIC_ASSERT(offsetof(MNISTBinHeader, n_train_px)   == 64, "layout drift");
MNIST_BIN_STATIC_ASSERT(MNIST_BIN_PIXELS == 784u, "pixel count changed");

/* 对齐保证：header 80 是 16 的倍数，且 stride 784 也是 16 的倍数，
 * 因此每张图像的起始地址相对 base 天然 16 字节对齐。 */
MNIST_BIN_STATIC_ASSERT(MNIST_BIN_HEADER_SIZE % 16u == 0u, "header must keep 16B alignment");
MNIST_BIN_STATIC_ASSERT(MNIST_BIN_PIXELS % 16u == 0u, "stride must keep 16B alignment");

/* ------------------------------------------------------------------------ */
/* 自检                                                                      */
/* ------------------------------------------------------------------------ */

/* 把 msg 写进 err（容量 err_cap，保证以 '\0' 结尾）。 */
static inline void mnist_bin__seterr(char *err, size_t err_cap, const char *msg)
{
    size_t i = 0;
    if (!err || err_cap == 0) return;
    while (msg[i] != '\0' && i + 1 < err_cap) { err[i] = msg[i]; ++i; }
    err[i] = '\0';
}

/* 校验一个已映射/读入内存的 .bin 缓冲区。返回 0 表示通过，负数为具体错误码。
 * hdr_out 可为 NULL。 */
static inline int mnist_bin_check(const void *base, size_t len,
                                  const MNISTBinHeader **hdr_out,
                                  char *err, size_t err_cap)
{
    const MNISTBinHeader *h;
    uint32_t px_per_image;

    if (err && err_cap) err[0] = '\0';

    if (!base) {
        mnist_bin__seterr(err, err_cap, "null buffer");
        return -1;
    }
    if (len < MNIST_BIN_HEADER_SIZE) {
        mnist_bin__seterr(err, err_cap, "file smaller than 80-byte header");
        return -2;
    }

    h = (const MNISTBinHeader *)base;

#define MNIST_BIN_FAIL(code, msg)                                              \
    do {                                                                       \
        mnist_bin__seterr(err, err_cap, (msg));                                \
        return (code);                                                         \
    } while (0)

    if (h->magic != MNIST_BIN_MAGIC)
        MNIST_BIN_FAIL(-3, "bad magic (not a CTMN file?)");
    if (h->version != MNIST_BIN_VERSION)
        MNIST_BIN_FAIL(-4, "unsupported version");
    if (h->rows == 0 || h->cols == 0)
        MNIST_BIN_FAIL(-5, "rows/cols is zero");
    if (h->reserved != 0)
        MNIST_BIN_FAIL(-6, "reserved field not zero");
    if (h->px_count != h->n_train_px + h->n_test_px)
        MNIST_BIN_FAIL(-7, "px_count != n_train_px + n_test_px");
    if (h->label_count != h->n_train_y + h->n_test_y)
        MNIST_BIN_FAIL(-8, "label_count != n_train_y + n_test_y");

    px_per_image = h->rows * h->cols;
    /* 这里用 64 位算，避免 rows*cols 极端取值时溢出 */
    if ((uint64_t)h->n_train_px % px_per_image != 0)
        MNIST_BIN_FAIL(-9, "n_train_px not a multiple of rows*cols");
    if ((uint64_t)h->n_test_px % px_per_image != 0)
        MNIST_BIN_FAIL(-10, "n_test_px not a multiple of rows*cols");
    if ((uint64_t)h->n_train_px / px_per_image != h->n_train_y)
        MNIST_BIN_FAIL(-11, "train image/label count mismatch");
    if ((uint64_t)h->n_test_px / px_per_image != h->n_test_y)
        MNIST_BIN_FAIL(-12, "test image/label count mismatch");

    /* 每个 block 都必须完整落在文件内 */
    if (h->off_train_px < MNIST_BIN_HEADER_SIZE)
        MNIST_BIN_FAIL(-13, "off_train_px points inside header");
    if (h->off_train_px + h->n_train_px > len)
        MNIST_BIN_FAIL(-14, "train pixels truncated");
    if (h->off_test_px + h->n_test_px > len)
        MNIST_BIN_FAIL(-15, "test pixels truncated");
    if (h->off_train_y + h->n_train_y > len)
        MNIST_BIN_FAIL(-16, "train labels truncated");
    if (h->off_test_y + h->n_test_y > len)
        MNIST_BIN_FAIL(-17, "test labels truncated");

#undef MNIST_BIN_FAIL

    if (hdr_out) *hdr_out = h;
    return 0;
}

/* ------------------------------------------------------------------------ */
/* 便捷取值宏。base 为文件起始地址，h 为已校验的头部。                       */
/* ------------------------------------------------------------------------ */

#define MNIST_BIN_TRAIN_PX(base, h) ((const uint8_t *)(base) + (h)->off_train_px)
#define MNIST_BIN_TEST_PX(base, h)  ((const uint8_t *)(base) + (h)->off_test_px)
#define MNIST_BIN_TRAIN_Y(base, h)  ((const uint8_t *)(base) + (h)->off_train_y)
#define MNIST_BIN_TEST_Y(base, h)   ((const uint8_t *)(base) + (h)->off_test_y)

/* 取实际样本数。注意与上面的编译期常量 MNIST_BIN_N_TRAIN / _N_TEST 区分：
 * 常量是"标准 MNIST 应该是多少"，这两个宏是"这个文件里实际有多少"。 */
#define MNIST_BIN_COUNT_TRAIN(h) ((int)((h)->n_train_y))
#define MNIST_BIN_COUNT_TEST(h)  ((int)((h)->n_test_y))

/* 取第 i 张图像的第 j 个像素 (0..783)，返回 u8 原始灰度 */
#define MNIST_BIN_PX_AT(px, h, i, j) \
    ((px)[(size_t)(i) * (size_t)((h)->rows * (h)->cols) + (size_t)(j)])

/* uint8 -> [0,1] float 的缩放因子 */
#define MNIST_BIN_SCALE (1.0f / 255.0f)

/* ------------------------------------------------------------------------ */
/* 便捷加载函数                                                              */
/* ------------------------------------------------------------------------ */
/*
 * 本文件新增三个函数，用于直接打开 mnist-uint8.bin 并以 double 形式获取数据。
 *
 * 用法：
 *   // 1) 初始化（只需调用一次）
 *   if (mnist_bin_init("mnist-uint8.bin") != 0) { ... 出错 }
 *
 *   // 2) 取第 i 张图片的像素（double 数组，调用方 free）
 *   double *px = load_images(0, 100);    // 训练集第 100 张，784 个 double
 *   double lb = load_label(0, 100);      // 训练集第 100 张的标签（0.0 ~ 9.0）
 *   free(px);
 *
 *   // 3) 用完释放
 *   mnist_bin_close();
 *
 * 注意：load_images 返回的数组由 malloc 分配，调用方必须 free。
 *       type = 0 表示训练集，type = 1 表示测试集。
 *       省略 mnist_bin_close 在进程退出时由 OS 回收，但显式调用更规范。
 */

#include <stdio.h>
#include <stdlib.h>

/* 内部静态变量：缓存的文件基址、头部指针、文件长度 */
static const void         *mnist_bin__base = NULL;
static const MNISTBinHeader *mnist_bin__h  = NULL;
static size_t              mnist_bin__len  = 0;
static int                 mnist_bin__init_done = 0;

/*
 * mnist_bin_close —— 释放内部缓存
 */
static inline void mnist_bin_close(void)
{
    if (mnist_bin__base) {
        free((void *)mnist_bin__base);
    }
    mnist_bin__base = NULL;
    mnist_bin__h    = NULL;
    mnist_bin__len  = 0;
    mnist_bin__init_done = 0;
}

/*
 * mnist_bin_init —— 打开并校验 .bin 文件，初始化内部缓存
 * 返回 0 成功，非零失败
 */
static inline int mnist_bin_init(const char *filepath)
{
    FILE *f;
    char  err[128];

    /* 如果已经初始化过了，先释放再重新加载 */
    if (mnist_bin__init_done) {
        mnist_bin_close();
    }

    f = fopen(filepath, "rb");
    if (!f) {
        fprintf(stderr, "[mnist_bin] 无法打开文件 '%s'\n", filepath);
        return -1;
    }

    fseek(f, 0, SEEK_END);
    mnist_bin__len = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);

    if (mnist_bin__len < MNIST_BIN_HEADER_SIZE) {
        fprintf(stderr, "[mnist_bin] 文件太小\n");
        fclose(f);
        return -2;
    }

    mnist_bin__base = malloc(mnist_bin__len);
    if (!mnist_bin__base) {
        fprintf(stderr, "[mnist_bin] 内存分配失败\n");
        fclose(f);
        return -3;
    }

    if (fread((void *)mnist_bin__base, 1, mnist_bin__len, f) != mnist_bin__len) {
        fprintf(stderr, "[mnist_bin] 读取失败\n");
        fclose(f);
        free((void *)mnist_bin__base);
        mnist_bin__base = NULL;
        return -4;
    }
    fclose(f);

    if (mnist_bin_check(mnist_bin__base, mnist_bin__len, &mnist_bin__h,
                        err, sizeof(err)) != 0) {
        fprintf(stderr, "[mnist_bin] 校验失败: %s\n", err);
        free((void *)mnist_bin__base);
        mnist_bin__base = NULL;
        mnist_bin__h = NULL;
        return -5;
    }

    mnist_bin__init_done = 1;
    return 0;
}

/*
 * load_images —— 读取第 i 张图片的像素，以 double 数组返回（归一化到 [0,1]）
 *
 *   type: 0 = 训练集，1 = 测试集
 *   i   : 图片索引（从 0 开始）
 *
 *   返回：malloc 分配的 double 数组（784 个元素），调用方必须 free。
 *         失败时返回 NULL。
 */
static inline double *load_images(int type, int i)
{
    const uint8_t *px_u8;
    double        *px_double;
    int            n_images;
    size_t         px_per_img;

    if (!mnist_bin__init_done || !mnist_bin__h) {
        fprintf(stderr, "[mnist_bin] 未初始化，请先调用 mnist_bin_init()\n");
        return NULL;
    }

    px_per_img = (size_t)mnist_bin__h->rows * mnist_bin__h->cols;  /* 784 */

    if (type == 0) {
        n_images = (int)mnist_bin__h->n_train_y;
        px_u8    = MNIST_BIN_TRAIN_PX(mnist_bin__base, mnist_bin__h);
    } else if (type == 1) {
        n_images = (int)mnist_bin__h->n_test_y;
        px_u8    = MNIST_BIN_TEST_PX(mnist_bin__base, mnist_bin__h);
    } else {
        fprintf(stderr, "[mnist_bin] type 必须为 0（训练集）或 1（测试集）\n");
        return NULL;
    }

    if (i < 0 || i >= n_images) {
        fprintf(stderr, "[mnist_bin] 索引越界: i=%d, 范围 [0, %d)\n", i, n_images);
        return NULL;
    }

    px_double = (double *)malloc(px_per_img * sizeof(double));
    if (!px_double) {
        fprintf(stderr, "[mnist_bin] 内存分配失败\n");
        return NULL;
    }

    /* 定位到第 i 张图片的像素起始位置 */
    const uint8_t *img_start = px_u8 + i * px_per_img;

    for (size_t j = 0; j < px_per_img; j++) {
        px_double[j] = img_start[j] * MNIST_BIN_SCALE;  /* 1.0 / 255.0 */
    }

    return px_double;
}

/*
 * load_label —— 读取第 i 张图片的标签（返回 double，取值 0.0 ~ 9.0）
 *
 *   type: 0 = 训练集，1 = 测试集
 *   i   : 图片索引（从 0 开始）
 *
 *   返回：标签值。失败时返回 -1.0。
 */
static inline double load_label(int type, int i)
{
    const uint8_t *y_u8;
    int            n_images;

    if (!mnist_bin__init_done || !mnist_bin__h) {
        fprintf(stderr, "[mnist_bin] 未初始化，请先调用 mnist_bin_init()\n");
        return -1.0;
    }

    if (type == 0) {
        n_images = (int)mnist_bin__h->n_train_y;
        y_u8     = MNIST_BIN_TRAIN_Y(mnist_bin__base, mnist_bin__h);
    } else if (type == 1) {
        n_images = (int)mnist_bin__h->n_test_y;
        y_u8     = MNIST_BIN_TEST_Y(mnist_bin__base, mnist_bin__h);
    } else {
        fprintf(stderr, "[mnist_bin] type 必须为 0（训练集）或 1（测试集）\n");
        return -1.0;
    }

    if (i < 0 || i >= n_images) {
        fprintf(stderr, "[mnist_bin] 索引越界: i=%d, 范围 [0, %d)\n", i, n_images);
        return -1.0;
    }

    return (double)y_u8[i];
}

/* ------------------------------------------------------------------------ */
/* 信息查询                                                                  */
/* ------------------------------------------------------------------------ */

/* MNISTInfo —— 包含数据集元信息的结构体 */
typedef struct {
    int n_train;        /* 训练集图片数量  (标准 60000) */
    int n_test;         /* 测试集图片数量  (标准 10000) */
    int rows;           /* 图片高度        (28)         */
    int cols;           /* 图片宽度        (28)         */
    int image_size;     /* 每张图片像素数  rows * cols  */
} MNISTInfo;

/*
 * get_info —— 返回当前已加载数据集的信息结构体
 *
 * 必须在 mnist_bin_init 之后调用。
 * 返回 MNISTInfo；如果未初始化，各字段均为 0。
 */
static inline MNISTInfo get_info(void)
{
    MNISTInfo info;
    info.n_train    = 0;
    info.n_test     = 0;
    info.rows       = 0;
    info.cols       = 0;
    info.image_size = 0;

    if (!mnist_bin__init_done || !mnist_bin__h) {
        fprintf(stderr, "[mnist_bin] 未初始化，请先调用 mnist_bin_init()\n");
        return info;
    }

    info.n_train    = (int)mnist_bin__h->n_train_y;
    info.n_test     = (int)mnist_bin__h->n_test_y;
    info.rows       = (int)mnist_bin__h->rows;
    info.cols       = (int)mnist_bin__h->cols;
    info.image_size = info.rows * info.cols;
    return info;
}

#endif /* MNIST_BIN_H */
