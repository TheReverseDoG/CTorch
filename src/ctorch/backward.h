#ifndef BACKWARD_H
#define BACKWARD_H

#include "Tensor.h"
#include "network.h"

void linear_backward(module* layer);        //线性层反向传播方法
void sigmoid_backward(module* layer);       //sigoid激活函数层反向传播方法
void convolution_backward(module* layer);   //卷积层反向传播方法

void flatten_backward(module* layer);       //展开层反向传播方法
void bias_backward(module* layer);          //偏置层反向传播方法

void avgpool_backward(module* layer);       //平均池化层反向传播方法
void maxpool_backward(module* layer);        //最大池化层反向传播方法

void ReLU_backward(module* layer);          //ReLU激活函数层反向传播方法


#endif