#ifndef FORWARD_H
#define FORWARD_H

#include "Tensor.h"
#include "network.h"

void linear_forward(module* layer);         //线性层的前向传播方法
void sigmoid_forward(module* layer);        //sigmoid激活函数的前向传播方法
void convolution_forward(module* layer);    //卷积层前向传播方法

void flatten_forward(module* layer);        //展开层前向传播方法
void bias_forward(module* layer);           //偏置层前向传播方法

void avgpool_forward(module* layer);        //平均池化层前向传播方法
void maxpool_forward(module* layer);        //最大池化层前向传播方法

void ReLU_forward(module* layer);           //RELU激活函数的前向传播方法

#endif  