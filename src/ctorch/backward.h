#ifndef BACKWARD_H
#define BACKWARD_H

#include "Tensor.h"
#include "network.h"

void linear_backward(module* layer);        //线性层反向传播方法
void sigmoid_backward(module* layer);       //sigoid激活函数层反向传播方法
void ReLU_backward(module* layer);          //ReLU激活函数层反向传播方法

#endif