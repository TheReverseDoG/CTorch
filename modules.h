#ifndef MODULES_H
#define MODULES_H

#include "Tensor.h"
#include "network.h"

void input(network* model, int m, int n, int l);
void linear(network* model, int size);
void sigmoid(network* model);
void ReLU(network* model);

#endif