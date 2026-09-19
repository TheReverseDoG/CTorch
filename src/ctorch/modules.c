#include "Tensor.h"
#include "network.h"
#include "backward.h"
#include "forward.h"
#include <stdlib.h>
#include <time.h>

static int initialized = 0;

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

    //纯数据层，自身无前向传播、反向传播方法
    model->tail->backward = NULL;
    model->tail->forward = NULL;
}

void linear(network* model, int size)
{
    int i,j;

    //保证随机种子只初始化一次
    if(!initialized)
    {
        srand(time(NULL));
        initialized = 1;
    }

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
    
    //将参数矩阵初始化为随机数
    for(i = 0; i < model->tail->parameter->m; i++)
    {
        for(j = 0; j < model->tail->parameter->n; j++)
        {
            if(i == 0)
                give_value(model->tail->parameter, i, j, 0, 0.0);   //偏置对应权重初始化为0
            else
            {
                double min = -0.1;
                double max = 0.1;
                double temp = min + (max - min) * ((double)rand() / RAND_MAX);  //初始化为(-0.1, 0.1)区间内的随机数
                give_value(model->tail->parameter, i, j, 0, temp);

            }
        }
    }

    //将梯度矩阵全部初始化为0
    for(i = 0; i < model->tail->grad->n * model->tail->grad->m; i ++)
        model->tail->grad->data[i] = 0;

    //获取反向传播与正向传播方法
    model->tail->forward = linear_forward;
    model->tail->backward = linear_backward;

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

    //获取反向传播与正向传播方法
    model->tail->backward = ReLU_backward;
    model->tail->forward = ReLU_forward;
}