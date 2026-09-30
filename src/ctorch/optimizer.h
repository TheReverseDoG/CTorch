#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include "Tensor.h"
#include "network.h"

//优化器
typedef struct optimizer
{

    network* model;
    DTYPE learning_rate;
    DTYPE mu;
    int batch_size;

    Tensor** v;                                 //动量矩阵
    int layer_num;                              //带有参数的层数
    
    void (*zero_grad)(struct optimizer* o);     //清除网络累计的梯度
    void (*step)(struct optimizer* o);          //更新一次网络参数

}optim;

void zero_grad(optim* o);                                           //所有优化器共用的梯度清零方法
void optim_free(optim* o);                                          //回收优化器

void SGD_step(optim* o);                                            //SGD更新参数的step方法
optim* SGD(network* model, int batch_size, DTYPE learning_rate);   //创建一个SGD优化器

void SGD_momentum_step(optim* o);                                                       //带动量的SGD更新参数的step方法
optim* SGD_momentum(network* model, int batch_size, DTYPE learning_rate, DTYPE mu);   //创建带动量的SGD优化器

#endif
