#include "network.h"
#include "backward.h"
#include "forward.h"
#include <stdlib.h>
#include <stdio.h>

network* network_create(Structure structure_build)
{
    network* model = malloc(sizeof(network));
    
    //头节点全部初始化为NULL
    model->head = malloc(sizeof(module));
    model->head->next = NULL;
    model->head->last = NULL;
    model->head->backward = NULL;
    model->head->forward = NULL;
    model->head->unit = NULL;
    model->head->delta = NULL;
    model->head->parameter = NULL;
    model->head->grad = NULL;
    model->head->info = NULL;

    model->tail = model->head;
    
    //调用structure函数构建链表
    structure_build(model);

    return model;
}

void network_summary(network* model)
{
    int i = 1;
    module* p = model->head->next;
    int layer_num = 0;
    int para_num = 0;
    while(p)
    {
        layer_num ++;
        printf("--------------------------------------------------------\n");
        printf("Layer No.%d:\n", i);
        printf("Output shape:       |   %d * %d * %d\n", p->unit->m, p->unit->n, p->unit->l);
        if(p->parameter)
        {
            para_num += p->parameter->l * p->parameter->m * p->parameter->n;
            printf("Parameters:         |   %d\n", p->parameter->l * p->parameter->m * p->parameter->n);
            printf("Parameters shape:   |   %d * %d * %d\n", p->parameter->m, p->parameter->n, p->parameter->l);
        }
        else
            printf("Parameters:         |   No Parameters in this layer.\n");
        i++;
        p = p->next; 
    }
    printf("--------------------------------------------------------\n");
    printf("%d layers, and %d parameters in total.\n", layer_num, para_num);
    printf("--------------------------------------------------------\n");
}

void network_print(network* model)
{
    int i = 1;
    module* p = model->head->next;
    while(p)
    {
        if(p->parameter)
        {
            printf("The Parameters Layer %d:\n", i);
            Tensor_print(p->parameter);
            printf("\n");
            i++;
        }
        p = p->next;
    }
}

void network_free(network* model)
{   
    while(model->tail->last)                //当头尾重合时结束
    {
        module* p = model->tail;
        model->tail = model->tail->last;
        int flag = 0;
        
        //偏置层只释放梯度和参数
        if(p->delta && p->last->delta)
        {
            if(p->delta == p->last->delta)
            {
                flag = 1;
                Tensor_free(p->parameter);
                Tensor_free(p->grad);
            }
        }
        
        if(!flag)
        {
            Tensor_free(p->grad);
            Tensor_free(p->delta);
            Tensor_free(p->parameter);
            Tensor_free(p->unit);

        }

        if(p->info)
        {
            free(p->info);
            p->info = NULL;
        }

        free(p);
        
    }
    free(model->tail);

    free(model);
}

double* network_forward(network* model, Tensor* input)
{
    int i;
    int n = model->tail->unit->l;   //记录最后一层单元数

    double* ret = malloc(n * sizeof(double));   //于损失函数中被free
    module* p = model->head->next;

    //释放上一次输入的内存
    if(p->unit)
        Tensor_free(p->unit);

    p->unit = input;    //给输入层的神经单元赋值
    p = p->next;        //从下一层开始逐层调用前向传播方法

    while(p)
    {
        p->forward(p);
        p = p->next;
    }

    for(i = 0; i < n; i++)
        ret[i] = value_of(model->tail->unit, 0, 0, i);

    return ret;
}

void network_backward(network* model, double* loss)
{
    int i;
    int n = model->tail->unit->l;

    for(i = 0; i < n; i++)
        give_value(model->tail->delta, 0, 0, i, loss[i]);
    
    free(loss);
    
    module* p = model->tail;
    while(p->backward)
    {
        p->backward(p);
        p = p->last;
    }
}

void network_save(const char* file_name, network* model)
{
    int i;
    FILE* f = fopen(file_name, "w");
    
    module* p = model->head;

    while(p)
    {
        if(p->parameter)
        {
            for(i = 0; i < p->grad->m * p->grad->n * p->grad->l; i++)
                fprintf(f, "%a ", p->parameter->data[i]);
            fprintf(f, "\n");
        }
        p = p->next;
    }

    fclose(f);
}

void network_load(const char* file_name, network* model)
{
    int i;
    FILE* f = fopen(file_name, "r");
    
    module* p = model->head;

    while(p)
    {
        if(p->parameter)
        {
            for(i = 0; i < p->grad->m * p->grad->n * p->grad->l; i++)
                fscanf(f, "%la", p->parameter->data + i);      //必须使用 %la：%a 在 scanf 中要求 float*，会只写入 double 的低 4 字节
        }
        p = p->next;
    }

    fclose(f);
}
