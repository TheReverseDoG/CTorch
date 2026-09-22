#ifndef MODULES_H
#define MODULES_H

#include "Tensor.h"
#include "network.h"

void input(network* model, int m, int n, int l);        //输入层构造函数 (只有单元，无参数，也不计算梯度)
void linear(network* model, int size);                  //线性层（全连接层）构造函数
void convolution(network* model, int kernal_size, int out_channels, int stride, int padding);     //卷积层

void max_pool(network* model, int kernal_size, int stride);                          //最大池化
void avg_pool(network* model, int kernal_size, int stride);                          //平均池化

void flatten(network* model);                           //展开层

void sigmoid(network* model);                           //激活函数sigmoid层构造函数
void ReLU(network* model);                              //激活函数ReLU层构造函数

#endif