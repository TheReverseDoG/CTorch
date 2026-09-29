/*
 * test_load.c —— 测试 mnist_bin.h 新增的 load_images / load_label 函数
 *
 * 编译（在 data 目录下）：
 *   gcc -O2 -Wall -std=c11 test_load.c -o test_load
 *
 * 运行：
 *   test_load
 */

#include <stdio.h>
#include <stdlib.h>
#include "../tools/mnist_bin.h"

int main(void)
{
    double *px;
    double  lb;
    int     i;

    printf("=== 测试 mnist_bin.h 新函数 ===\n\n");

    /* 1) 初始化 */
    if (mnist_bin_init("mnist-uint8.bin") != 0) {
        fprintf(stderr, "初始化失败\n");
        return 1;
    }
    printf("初始化成功\n\n");

    /* 2) 测试训练集 */
    printf("--- 训练集 ---\n");
    for (i = 0; i < 5; i++) {
        lb = load_label(0, i);
        px = load_images(0, i);
        if (!px) {
            fprintf(stderr, "load_images(0, %d) 失败\n", i);
            continue;
        }
        printf("图片 #%d: 标签 = %.0f, 前5像素 = [%.3f %.3f %.3f %.3f %.3f]\n",
               i, lb, px[0], px[1], px[2], px[3], px[4]);
        free(px);
    }

    /* 最后一张训练集 */
    int last_train = MNIST_BIN_COUNT_TRAIN(mnist_bin__h) - 1;
    lb = load_label(0, last_train);
    px = load_images(0, last_train);
    if (px) {
        printf("最后一张 (#%d): 标签 = %.0f, 前5像素 = [%.3f %.3f %.3f %.3f %.3f]\n",
               last_train, lb, px[0], px[1], px[2], px[3], px[4]);
        free(px);
    }

    printf("\n");

    /* 3) 测试测试集 */
    printf("--- 测试集 ---\n");
    for (i = 0; i < 5; i++) {
        lb = load_label(1, i);
        px = load_images(1, i);
        if (!px) {
            fprintf(stderr, "load_images(1, %d) 失败\n", i);
            continue;
        }
        printf("图片 #%d: 标签 = %.0f, 前5像素 = [%.3f %.3f %.3f %.3f %.3f]\n",
               i, lb, px[0], px[1], px[2], px[3], px[4]);
        free(px);
    }

    /* 最后一张测试集 */
    int last_test = MNIST_BIN_COUNT_TEST(mnist_bin__h) - 1;
    lb = load_label(1, last_test);
    px = load_images(1, last_test);
    if (px) {
        printf("最后一张 (#%d): 标签 = %.0f, 前5像素 = [%.3f %.3f %.3f %.3f %.3f]\n",
               last_test, lb, px[0], px[1], px[2], px[3], px[4]);
        free(px);
    }

    printf("\n");

    /* 4) 测试边界情况：索引越界 */
    printf("--- 边界测试 ---\n");
    lb = load_label(0, -1);
    printf("索引 -1: 标签 = %.0f (应为 -1.0)\n", lb);
    lb = load_label(0, 60000);
    printf("索引 60000: 标签 = %.0f (应为 -1.0)\n", lb);
    px = load_images(2, 0);
    printf("type=2: px = %p (应为 NULL)\n", (void *)px);

    /* 5) 测试 get_info */
    printf("--- 测试 get_info() ---\n");
    {
        MNISTInfo info = get_info();
        printf("  n_train    = %d  (应 60000)\n", info.n_train);
        printf("  n_test     = %d  (应 10000)\n", info.n_test);
        printf("  rows       = %d  (应 28)\n", info.rows);
        printf("  cols       = %d  (应 28)\n", info.cols);
        printf("  image_size = %d  (应 784)\n", info.image_size);
    }

    /* 6) 关闭 */
    mnist_bin_close();
    printf("\n测试完成\n");

    return 0;
}
