#ifndef FORWARD_H
#define FORWARD_H

#include "Tensor.h"
#include "network.h"

void linear_forward(module* layer);     //线性层的前向传播方法
void sigmoid_forward(module* layer);    //sigmoid激活函数的前向传播方法
void ReLU_forward(module* layer);       //RELU激活函数的前向传播方法

#endif  