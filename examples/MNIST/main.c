#include<stdio.h>
#include<stdlib.h>
#include "../../src/ctorch/Ctorch.h"

void structure_1(network* model)
{
    input(model, 28, 28, 3);
    convolution(model, 3, 20, 1, 0);
    avg_pool(model, 2, 2);
    flatten(model);
    linear(model, 10);
}

int main()
{
    int i, j;

    //训练参数配置
    int epochs = 3000;              //总训练轮数
    double learning_rate = 0.1;     //学习率
    double mu = 0.2;                //动量系数
    int train_size = 400;           //训练集大小
    int batch_size = 1;             //批大小

    //创建网络和优化器
    Structure structure = structure_1;                                          //定义一个网络结构
    network* model = network_create(structure);                                 //利用网络结构创建网络

    Tensor* x = Tensor_create(28, 28, 3);
    for(i = 0; i < 28 * 28 * 3; i ++)
        x->data[i] = i;

    double* y = network_forward(model, x);
    for(i = 0; i < 10; i++)
        printf("%lf ", y[i]);
    
    network_backward(model, y);
    //network_summary(model);

    network_free(model);

    return 0;
}
