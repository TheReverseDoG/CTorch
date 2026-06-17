#ifndef DATA_H
#define DATA_H

#include "Tensor.h"
#include<stdio.h>
#include<stdlib.h>

Tensor* data_read(const char* file_name, int m, int n, int l);
void MIN_MAX(Tensor* dataset);

#endif