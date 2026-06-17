#include "Tensor.h"
#include "network.h"
#include "mathematic.h"


void linear_backward(module* layer)
{
    int i, j, k;
    int m = layer->parameter->m;
    int n = layer->parameter->n;

    if(layer->last->delta)
    {
        for(i = 0; i < m - 1; i++)
        {
            double sum = 0;
            for(j = 0; j < n; j++)
            {
                sum += value_of(layer->parameter, i + 1, j, 0) * value_of(layer->delta, 0, 0, j);
            }
            give_value(layer->last->delta, 0, 0, i, sum);
        }
    }

    for(i = 0; i < m; i++)
    {
        for(j = 0; j < n; j++)
        {
            if(i == 0)
                give_value(layer->grad, i, j, 0, value_of(layer->delta, 0, 0, j));
            else
            {
                double temp = value_of(layer->last->unit, 0, 0, i - 1) * value_of(layer->delta, 0, 0, j);
                give_value(layer->grad, i, j, 0, temp);
            }
        }
    }
}

void sigmoid_backward(module* layer)
{
    int i;
    int size = layer->unit->l * layer->unit->m * layer->unit->n;
    for(i = 0; i < size; i++)
        layer->last->delta->data[i] = layer->unit->data[i] * (1 - layer->unit->data[i]) * layer->delta->data[i];
}

void ReLU_backward(module* layer)
{
    int i;
    int size = layer->unit->l * layer->unit->m * layer->unit->n;
    for(i = 0; i < size; i++)
        layer->last->delta->data[i] = (layer->last->unit->data[i] < 0) ? 0 : layer->delta->data[i];
}

