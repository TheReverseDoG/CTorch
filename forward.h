#ifndef FORWARD_H
#define FORWARD_H

#include "Tensor.h"
#include "network.h"

void linear_forward(module* layer);
void sigmoid_forward(module* layer);
void ReLU_forward(module* layer);

#endif  