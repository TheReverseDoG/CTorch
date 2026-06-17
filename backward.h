#ifndef BACKWARD_H
#define BACKWARD_H

#include "Tensor.h"
#include "network.h"

void linear_backward(module* layer);
void sigmoid_backward(module* layer);
void ReLU_backward(module* layer);

#endif