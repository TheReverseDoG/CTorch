#ifndef DATA_H
#define DATA_H

#include "Tensor.h"
#include<stdio.h>
#include<stdlib.h>

Tensor* data_read(const char* file_name, int m, int n, int l);      //传入文件路径，将本地文件转化为张量,传入文件路径、张量形状，返回张量
void MIN_MAX(Tensor* dataset);                                      //min-max 归一化

#endif