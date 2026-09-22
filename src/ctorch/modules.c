#include "Tensor.h"
#include "network.h"
#include "backward.h"
#include "forward.h"
#include "mathematic.h"
#include <stdlib.h>


void input(network* model, int m, int n, int l)
{
    int i,j;

    //增加链表节点，每一层相同
    model->tail->next = malloc(sizeof(module));     //在尾节点后插入新节点
    model->tail->next->last = model->tail;          //构建反向连接
    model->tail = model->tail->next;                //尾指针指向修改
    model->tail->next = NULL;                       //尾节点指向NULL 

    //神经单元初始化，不记录对于本层的偏导
    model->tail->unit = malloc(sizeof(Tensor));
    model->tail->unit->m = m;
    model->tail->unit->n = n;
    model->tail->unit->l = l;
    model->tail->unit->data = NULL;
    model->tail->delta = NULL;
    
    //无参数和梯度
    model->tail->parameter = NULL;
    model->tail->grad = NULL;

    //无额外信息
    model->tail->info = NULL;

    //纯数据层，自身无前向传播、反向传播方法
    model->tail->backward = NULL;
    model->tail->forward = NULL;
}

void linear(network* model, int size)
{
    int i,j;

    //增加链表节点，同上
    model->tail->next = malloc(sizeof(module));
    model->tail->next->last = model->tail;
    model->tail = model->tail->next;
    model->tail->next = NULL;

    //创建神经单元向量与偏导向量，用张量的第三维储存向量数据
    model->tail->unit = Tensor_create(1, 1, size);
    model->tail->delta = Tensor_create(1, 1, size);

    //创建参数矩阵与梯度矩阵，用张量的前两维储存矩阵数据
    model->tail->parameter = Tensor_create(model->tail->last->unit->l + 1, size, 1);
    model->tail->grad = Tensor_create(model->tail->last->unit->l + 1, size, 1);
    
    //将参数矩阵初始化
    kaiming(model->tail->parameter, model->tail->last->unit->l);
    for(j = 0; j < size; j ++)
        give_value(model->tail->parameter, 0, j, 0, 0.01);

    //将梯度矩阵全部初始化为0
    for(i = 0; i < model->tail->grad->n * model->tail->grad->m; i++)
        model->tail->grad->data[i] = 0;

    //无额外信息
    model->tail->info = NULL;

    //获取反向传播与正向传播方法
    model->tail->forward = linear_forward;
    model->tail->backward = linear_backward;

}

void convolution(network* model, int kernal_size, int out_channels, int stride, int padding)
{
    int i, j, k;

    //增加卷积节点，同上
    model->tail->next = malloc(sizeof(module));
    model->tail->next->last = model->tail;
    model->tail = model->tail->next;
    model->tail->next = NULL;

    //计算新层的尺寸
    int m = (model->tail->last->unit->m + 2 * padding - kernal_size) / stride + 1;
    int n = (model->tail->last->unit->n + 2 * padding - kernal_size) / stride + 1;
    int l = out_channels;

    //创建神经单元向量与偏导向量
    model->tail->unit = Tensor_create(m, n, l);
    model->tail->delta = Tensor_create(m, n, l);

    //创建参数矩阵与梯度矩阵
    model->tail->parameter = Tensor_create(kernal_size, kernal_size, model->tail->last->unit->l * out_channels);
    model->tail->grad = Tensor_create(kernal_size, kernal_size, model->tail->last->unit->l * out_channels);

    //初始化权重矩阵
    glorot(model->tail->parameter, model->tail->last->unit->l, out_channels);

    //将梯度矩阵全部初始化为0
    for(i = 0; i < model->tail->grad->n * model->tail->grad->m * model->tail->grad->l; i++)
        model->tail->grad->data[i] = 0;

    //卷积前向传播方法
    model->tail->backward = convolution_backward;
    model->tail->forward = convolution_forward;

    //储存填充和步长
    model->tail->info = malloc(2 * sizeof(int));
    model->tail->info[0] = padding;
    model->tail->info[1] = stride;

    //增加偏置节点，同上
    model->tail->next = malloc(sizeof(module));
    model->tail->next->last = model->tail;
    model->tail = model->tail->next;
    model->tail->next = NULL;

    //直接指向上一层的神经单元和偏导
    model->tail->unit = model->tail->last->unit;
    model->tail->delta = model->tail->last->delta;

    //参数和梯度都是一维向量
    model->tail->parameter = Tensor_create(1, 1, out_channels);
    model->tail->grad = Tensor_create(1, 1, out_channels);

    //将参数和梯度矩阵初始化
    for(i = 0; i < out_channels; i++)
    {
        model->tail->parameter->data[i] = 0.01;
        model->tail->grad->data[i] = 0;
    }

    model->tail->info = NULL;

    //偏置层前向反向方法
    model->tail->backward = bias_backward;
    model->tail->forward = bias_forward;

}

void max_pool(network* model, int kernal_size, int stride)
{
    int i, j, k;

    //增加卷积节点，同上
    model->tail->next = malloc(sizeof(module));
    model->tail->next->last = model->tail;
    model->tail = model->tail->next;
    model->tail->next = NULL;

    //计算新层的尺寸
    int m = (model->tail->last->unit->m - kernal_size) / stride + 1;
    int n = (model->tail->last->unit->n - kernal_size) / stride + 1;
    int l = model->tail->last->unit->l;

    //创建神经单元向量与偏导向量
    model->tail->unit = Tensor_create(m, n, l);
    model->tail->delta = Tensor_create(m, n, l);

    //无参数矩阵与梯度矩阵
    model->tail->parameter = NULL;
    model->tail->grad = NULL;

    //卷积前向传播方法
    model->tail->backward = maxpool_backward;
    model->tail->forward = maxpool_forward;

    //储存步长
    model->tail->info = malloc(2 * sizeof(int));
    model->tail->info[0] = stride;
    model->tail->info[1] = kernal_size;
}

void avg_pool(network* model, int kernal_size, int stride)
{
    int i, j, k;

    //增加卷积节点，同上
    model->tail->next = malloc(sizeof(module));
    model->tail->next->last = model->tail;
    model->tail = model->tail->next;
    model->tail->next = NULL;

    //计算新层的尺寸
    int m = (model->tail->last->unit->m - kernal_size) / stride + 1;
    int n = (model->tail->last->unit->n - kernal_size) / stride + 1;
    int l = model->tail->last->unit->l;

    //创建神经单元向量与偏导向量
    model->tail->unit = Tensor_create(m, n, l);
    model->tail->delta = Tensor_create(m, n, l);

    //无参数矩阵与梯度矩阵
    model->tail->parameter = NULL;
    model->tail->grad = NULL;

    //卷积前向传播方法
    model->tail->backward = avgpool_backward;
    model->tail->forward = avgpool_forward;

    //储存步长
    model->tail->info = malloc(2 * sizeof(int));
    model->tail->info[0] = stride;
    model->tail->info[1] = kernal_size;

}


void flatten(network* model)
{
    //增加链表节点，同上
    model->tail->next = malloc(sizeof(module));
    model->tail->next->last = model->tail;
    model->tail = model->tail->next;
    model->tail->next = NULL;

    //神经单元数量与上一层相同
    model->tail->unit = Tensor_create(1, 1, model->tail->last->unit->m * model->tail->last->unit->n * model->tail->last->unit->l);
    model->tail->delta = Tensor_create(1, 1, model->tail->last->unit->m * model->tail->last->unit->n * model->tail->last->unit->l);

    //无参数和梯度
    model->tail->parameter = NULL;
    model->tail->grad = NULL;

    //无额外信息
    model->tail->info = NULL;

    //获取反向传播与正向传播方法
    model->tail->backward = flatten_backward;
    model->tail->forward = flatten_forward;
}


void sigmoid(network* model)
{
    //增加链表节点，同上
    model->tail->next = malloc(sizeof(module));
    model->tail->next->last = model->tail;
    model->tail = model->tail->next;
    model->tail->next = NULL;

    //神经单元形状与上一层相同
    model->tail->unit = Tensor_create(model->tail->last->unit->m, model->tail->last->unit->n, model->tail->last->unit->l);
    model->tail->delta = Tensor_create(model->tail->last->unit->m, model->tail->last->unit->n, model->tail->last->unit->l);

    //无参数和梯度
    model->tail->parameter = NULL;
    model->tail->grad = NULL;

    //无额外信息
    model->tail->info = NULL;

    //获取反向传播与正向传播方法
    model->tail->backward = sigmoid_backward;
    model->tail->forward = sigmoid_forward;
}

void ReLU(network* model)
{
    //增加链表节点，同上
    model->tail->next = malloc(sizeof(module));
    model->tail->next->last = model->tail;
    model->tail = model->tail->next;
    model->tail->next = NULL;

    //神经单元形状与上一层相同
    model->tail->unit = Tensor_create(model->tail->last->unit->m, model->tail->last->unit->n, model->tail->last->unit->l);
    model->tail->delta = Tensor_create(model->tail->last->unit->m, model->tail->last->unit->n, model->tail->last->unit->l);

    //无参数和梯度
    model->tail->parameter = NULL;
    model->tail->grad = NULL;

    //无额外信息
    model->tail->info = NULL;

    //获取反向传播与正向传播方法
    model->tail->backward = ReLU_backward;
    model->tail->forward = ReLU_forward;
}