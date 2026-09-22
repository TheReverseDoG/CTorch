#ifndef MATHEMATIC_H
#define MATHEMATIC_H

#include "Tensor.h"

double sigma(double x);                         //sigmoid函数
double* MSE(double* x, double* y, int size);    //均方误差，返回总损失对于每个x的偏导，同时释放传入的x, y数组内存空间

void glorot(Tensor* t, int nin, int nout);      //对一个参数矩阵进行glorot初始化
void kaiming(Tensor* t, int nin);               //对一个参数矩阵进行kaiming初始化

#endif              