#include "network.h"
#include "backward.h"
#include "forward.h"
#include <stdlib.h>
#include <stdio.h>

network* network_create(void (*structure_build)(network*))
{
    network* model = malloc(sizeof(network));
    
    model->head = malloc(sizeof(module));
    model->head->next = NULL;
    model->head->last = NULL;
    model->head->backward = NULL;
    model->head->forward = NULL;
    model->head->unit = NULL;
    model->head->delta = NULL;
    model->head->parameter = NULL;
    model->head->grad = NULL;
    model->tail = model->head;
    
    structure_build(model);

    return model;
}

double* network_forward(network* model, Tensor* input)
{
    int i;
    int n = model->tail->unit->l;

    double* ret = malloc(n * sizeof(double));
    module* p = model->head->next;

    p->unit = input;  
    p = p->next;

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
    
    module* p = model->tail;
    while(p->backward)
    {
        p->backward(p);
        p = p->last;
    }
}

void network_update(network* model, double learning_rate)
{
    module* p = model->head->next;
    int i, j, k;

    while(p)
    {
        if(p->parameter) 
        {
            int size = p->parameter->l * p->parameter->n * p->parameter->m;
            for(i = 0; i < size; i++)
                p->parameter->data[i] -= learning_rate * p->grad->data[i];
        }
        p = p->next;
    }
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
    while(model->tail->last)
    {
        module* p = model->tail;
        model->tail = model->tail->last;
        
        Tensor_free(p->grad);
        Tensor_free(p->delta);
        Tensor_free(p->parameter);
        Tensor_free(p->unit);

        free(p);
    }
    free(model->tail);

    free(model);
}