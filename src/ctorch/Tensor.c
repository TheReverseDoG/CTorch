#include "Tensor.h"
#include <stdlib.h>
#include <stdio.h>
#include <assert.h>

//张量创建
Tensor* Tensor_create(int m, int n, int l)
{
    Tensor* ret = malloc(sizeof(Tensor));
    ret->l = l;                                         //l层
    ret->m = m;                                         //m行
    ret->n = n;                                         //n列
    ret->data = malloc(m * n * l * sizeof(double));
    return ret;
}

void Tensor_free(Tensor* t)
{
    if(t)
    {
        if(t->data)
            free(t->data);
        free(t);
    }
    
}

void Tensor_print(Tensor* t)
{
    int i, j, k, index = 0;
    
    //如果是向量形式的张量，使用单独的输出模式
    if(t->m == 1 && t->n == 1)
    {
        printf("(");
        for(i = 0; i < t->l; i++)
        {
            printf(" %lf", t->data[i]);
            if(i < t->l - 1)
                printf(",");
        }
        printf(")\n");
    }
    else
    {
        for(i = 0; i < t->l; i++)
        {
            if(t->l > 1)
                printf("Layer No.%d:\n", i);
            for(j = 0; j < t->m; j++)
            {
                for(k = 0; k < t->n; k++)
                {
                    printf("%lf ", t->data[index]);
                    index++;
                }
                printf("\n");
            }
            printf("\n");
        }
    }
}

double value_of(Tensor* t, int i, int j, int k)
{
    //检查是否越界
    assert(k >= 0 && k < t->l);
    assert(i >= 0 && i < t->m);
    assert(j >= 0 && j < t->n);
    int index = k * t->m * t->n + i * t->n + j;
    return t->data[index];
}

void give_value(Tensor* t, int i, int j, int k, double x)
{
    //检查是否越界
    assert(k >= 0 && k < t->l);
    assert(i >= 0 && i < t->m);
    assert(j >= 0 && j < t->n);
    int index = k * t->m * t->n + i * t->n + j;
    t->data[index] = x;
}

Tensor* array_to_Tensor(double* a, int size)
{
    Tensor* ret = Tensor_create(1, 1, size);
    int i = 0;
    for(i = 0; i < size; i ++)
        give_value(ret, 0, 0, i, a[i]);
    free(a);
    return ret;
}

double* Tensor_to_array(Tensor* t)
{
    int i;
    int n = t->l;
    double* ret = malloc(n * sizeof(double));

    for(i = 0; i < n; i ++)
        ret[i] = value_of(t, 0, 0, i);
    
    Tensor_free(t);
    return ret;
}

Tensor* Tensor_extract(Tensor* t, int x1, int x2, int y1, int y2, int z1, int z2)
{
    int i, j, k;
    int dim = 3;

    //判断向量维数
    int m = x2 - x1;
    int n = y2 - y1;
    int l = z2 - z1;
    if(m == 0)
        dim--;
    if(n == 0)
        dim--;
    if(l == 0)
        dim--;
    
    Tensor* ret;

    //分维度处理
    if(dim == 3)
    {
        ret = Tensor_create(m, n, l);
        for(k = 0; k < l; k++)
            for(i = 0; i < m; i++)
                for(j = 0; j < n; j++)
                    give_value(ret, i, j, k, value_of(t, x1 + i, y1 + j, z1 + k));
    }
    else if(dim == 2)
    {
        if(z1 == z2)
        {
            ret = Tensor_create(m, n, 1);
            for(i = 0; i < m; i++)
                for(j = 0; j < n; j++)
                    give_value(ret, i, j, 0, value_of(t, x1 + i, y1 + j, z1));
        }
        if(y2 == y1)
        {
            ret = Tensor_create(m, l, 1);
            for(i = 0; i < m; i++)
                for(j = 0; j < l; j++)
                    give_value(ret, i, j, 0, value_of(t, x1 + i, y1, z1 + j));
        }
        if(x2 == x1)
        {
            ret = Tensor_create(n, l, 1);
            for(i = 0; i < n; i++)
                for(j = 0; j < l; j++)
                    give_value(ret, i, j, 0, value_of(t, x1, y1 + i, z1 + j));
        }
    }
    else if(dim == 1)
    {
        if(z1 != z2)
        {
            ret = Tensor_create(1, 1, l);
            for(i = 0; i < l; i++)
                give_value(ret, 0, 0, i, value_of(t, x1, y1, z1 + i));
        }
        if(y1 != y2)
        {
            ret = Tensor_create(1, 1, n);
            for(i = 0; i < n; i++)
                give_value(ret, 0, 0, i, value_of(t, x1, y1 + i, z1));
        }
        if(x1 != x2)
        {
            ret = Tensor_create(1, 1, m);
            for(i = 0; i < m; i++)
                give_value(ret, 0, 0, i, value_of(t, x1 + i, y1, z1));
        }
    }
    else
        ret = NULL;
    
    return ret;
}