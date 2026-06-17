#include "Tensor.h"
#include <stdlib.h>
#include <stdio.h>

Tensor* Tensor_create(int m, int n, int l)
{
    Tensor* ret = malloc(sizeof(Tensor));
    ret->l = l;
    ret->m = m;
    ret->n = n;
    ret->data = malloc(m * n * l * sizeof(double));
    return ret;
}

void Tensor_free(Tensor* t)
{
    if(t)
    {
        if(t->data)
            free(t->data);
    }
    free(t);
}

void Tensor_print(Tensor* t)
{
    int i, j, k;
    for(i = 0; i < t->l; i++)
    {
        for(j = 0; j < t->m; j++)
        {
            for(k = 0; k < t->n; k++)
                printf("%lf ", value_of(t, j, k, i));
            printf("\n");
        }
        printf("\n");
    }
}

double value_of(Tensor* t, int i, int j, int k)
{
    if(!t || i < 0 || i >= t->m || j < 0 || j >= t->n || k < 0 || k >= t->l)
        return -1;
    int index = i * t->l * t->n + j * t->l + k;
    return t->data[index];
}

void give_value(Tensor* t, int i, int j, int k, double x)
{
    if(!t || i < 0 || i >= t->m || j < 0 || j >= t->n || k < 0 || k >= t->l)
        return;
    int index = i * t->l * t->n + j * t->l + k;
    t->data[index] = x;
}