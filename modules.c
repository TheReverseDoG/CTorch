#include "Tensor.h"
#include "network.h"
#include "backward.h"
#include "forward.h"
#include <stdlib.h>
#include <time.h>

void input(network* model, int m, int n, int l)
{
    int i,j;

    model->tail->next = malloc(sizeof(module));
    model->tail->next->last = model->tail;
    model->tail = model->tail->next;
    model->tail->next = NULL;

    model->tail->unit = malloc(sizeof(Tensor));
    model->tail->unit->m = m;
    model->tail->unit->n = n;
    model->tail->unit->l = l;
    model->tail->unit->data = NULL;
    model->tail->delta = NULL;
    
    model->tail->parameter = NULL;
    model->tail->grad = NULL;

    model->tail->backward = NULL;
    model->tail->forward = NULL;
}

void linear(network* model, int size)
{
    int i,j;
    srand(time(NULL));

    model->tail->next = malloc(sizeof(module));
    model->tail->next->last = model->tail;
    model->tail = model->tail->next;
    model->tail->next = NULL;

    model->tail->unit = Tensor_create(1, 1, size);
    model->tail->delta = Tensor_create(1, 1, size);

    model->tail->parameter = Tensor_create(model->tail->last->unit->l + 1, size, 1);
    model->tail->grad = Tensor_create(model->tail->last->unit->l + 1, size, 1);
    
    for(i = 0; i < model->tail->parameter->m; i++)
    {
        for(j = 0; j < model->tail->parameter->n; j++)
        {
            if(i == 0)
                give_value(model->tail->parameter, i, j, 0, 0.0);
            else
            {
                double min = -0.1;
                double max = 0.1;
                double temp = min + (max - min) * ((double)rand() / RAND_MAX);
                give_value(model->tail->parameter, i, j, 0, temp);

            }
        }
    }

    model->tail->forward = linear_forward;
    model->tail->backward = linear_backward;

}

void sigmoid(network* model)
{
    model->tail->next = malloc(sizeof(module));
    model->tail->next->last = model->tail;
    model->tail = model->tail->next;
    model->tail->next = NULL;

    model->tail->unit = Tensor_create(model->tail->last->unit->m, model->tail->last->unit->n, model->tail->last->unit->l);
    model->tail->delta = Tensor_create(model->tail->last->unit->m, model->tail->last->unit->n, model->tail->last->unit->l);

    model->tail->parameter = NULL;
    model->tail->grad = NULL;

    model->tail->backward = sigmoid_backward;
    model->tail->forward = sigmoid_forward;
}

void ReLU(network* model)
{
    model->tail->next = malloc(sizeof(module));
    model->tail->next->last = model->tail;
    model->tail = model->tail->next;
    model->tail->next = NULL;

    model->tail->unit = Tensor_create(model->tail->last->unit->m, model->tail->last->unit->n, model->tail->last->unit->l);
    model->tail->delta = Tensor_create(model->tail->last->unit->m, model->tail->last->unit->n, model->tail->last->unit->l);

    model->tail->parameter = NULL;
    model->tail->grad = NULL;

    model->tail->backward = ReLU_backward;
    model->tail->forward = ReLU_forward;
}