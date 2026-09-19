#include "network.h"
#include "modules.h"
#include "optimizer.h"
#include "Tensor.h"
#include <stdlib.h>

void zero_grad(optim* o)
{
    //从输入层的第二层开始
    module* p = o->model->head->next->next;

    int i;
    while(p)
    {
        if(p->parameter)
            for(i = 0; i < p->parameter->l * p->parameter->m * p->parameter->n; i++)
                p->grad->data[i] = 0;
        p = p->next;
    }
}

void optim_free(optim* o)
{
    int i;

    //释放动量层
    if(o->v)
    {
        for(i = 0; i < o->layer_num; i++)
            Tensor_free(o->v[i]);
        free(o->v);
    }

    free(o);
}

void SGD_step(optim* o)
{
    //从输入层的第二层开始
    module* p = o->model->head->next->next;

    int i;
    while(p)
    {
        if(p->parameter)
            for(i = 0; i < p->parameter->l * p->parameter->m * p->parameter->n; i++)
                p->parameter->data[i] -= (( o->learning_rate * p->grad->data[i] ) / o->batch_size); 
        p = p->next;
    }

}

optim* SGD(network* model, int batch_size, double learning_rate)
{
    //分配内存空间
    optim* o = malloc(sizeof(optim));

    //配置参数
    o->model = model;
    o->batch_size = batch_size;
    o->learning_rate = learning_rate;

    o->v = NULL;
    
    //导入方法
    o->zero_grad = zero_grad;
    o->step = SGD_step;

    return o;
}

void SGD_momentum_step(optim* o)
{
    //从输入层的第二层开始
    module* p = o->model->head->next->next;

    int i = 0, j;
    while(p)
    {
        if(p->parameter)
        {
            for(j = 0; j < p->grad->m * p->grad->n * p->grad->l; j++)
            {
                double v_new = o->mu * o->v[i]->data[j] + (( o->learning_rate * p->grad->data[j] ) / o->batch_size);
                p->parameter->data[j] -= v_new;
                o->v[i]->data[j] = v_new;
            }
            i++;
        }
        p = p->next;
    }
}

optim* SGD_momentum(network* model, int batch_size, double learning_rate, double mu)
{
    //分配内存空间
    optim* o = malloc(sizeof(optim));

    //配置参数
    o->model = model;
    o->batch_size = batch_size;
    o->learning_rate = learning_rate;
    o->mu = mu;

    //统计参数层数
    o->layer_num = 0;
    module* p = o->model->head->next->next;
    while(p)
    {
        if(p->parameter)
            o->layer_num ++;
        p = p->next;
    }

    //生成符合网络形状的v张量集
    int i = 0, j;
    o->v = malloc(o->layer_num * sizeof(Tensor*));
    p = o->model->head->next->next;
    while(p)
    {
        if(p->parameter)
        {
            o->v[i] = Tensor_create(p->grad->m, p->grad->n, p->grad->l);
            for(j = 0; j < p->grad->m * p->grad->n * p->grad->l; j ++)
                o->v[i]->data[j] = 0;
            i ++;
        }
        p = p->next;
    }
    
    //导入方法
    o->zero_grad = zero_grad;
    o->step = SGD_momentum_step;

    return o;
}