#ifndef NETWORK_H
#define NETWORK_H

#include "Tensor.h"

typedef struct module
{
    Tensor* unit;
    Tensor* delta;
    Tensor* parameter;
    Tensor* grad;

    struct module* next;
    struct module* last;

    void (*forward)(struct module*);
    void (*backward)(struct module*);

}module;

typedef struct network
{
    module* head;
    module* tail;
}network;

void network_free(network* model);
network* network_create(void (*structure_build)(network*));
double* network_forward(network* model, Tensor* input);
void network_backward(network* model, double* loss);
void network_update(network* model ,double learning_rate);
void network_print(network* model);

#endif