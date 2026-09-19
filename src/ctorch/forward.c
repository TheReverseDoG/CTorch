#include "Tensor.h"
#include "network.h"
#include "mathematic.h"

void linear_forward(module* layer)
{
    int i, j;
    int m = layer->parameter->m;
    int n = layer->parameter->n;

    for(i = 0; i < n; i++)
    {
        //每一个大循环为上一层的神经单元向量点乘本层参数矩阵的第i列
        double sum = 0;
        for(j = 0; j < m; j++)
        {
            if(j == 0)
                sum += value_of(layer->parameter, j, i, 0); //加偏置
            else
                sum += value_of(layer->parameter, j, i, 0) * value_of(layer->last->unit, 0, 0, j - 1);
        }
        give_value(layer->unit, 0, 0, i, sum);  //赋值给本层的第i个神经单元
    }
}

void sigmoid_forward(module* layer)
{
    int i;
    int size = layer->unit->l * layer->unit->m * layer->unit->n;
    for(i = 0; i < size; i++)
        layer->unit->data[i] = sigma(layer->last->unit->data[i]);
}

void ReLU_forward(module* layer)
{
    int i;
    int size = layer->unit->l * layer->unit->m * layer->unit->n; 
    for(i = 0; i < size; i++)
        layer->unit->data[i] = (layer->last->unit->data[i] < 0) ? 0 : layer->last->unit->data[i];
}