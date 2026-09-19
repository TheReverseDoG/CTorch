#include <math.h>
#include <stdlib.h>

//sigmoid函数
double sigma(double x)
{
    return 1.0/(1 + exp(-x));
}

//均方误差，返回总损失对于每个x的偏导，同时释放传入的x, y数组内存空间
double* MSE(double* x, double* y, int size)
{
    int i;
    double* ret = malloc(size * sizeof(double));
    for(i = 0; i < size; i++)
        ret[i] = 2 * (x[i] - y[i]) / size;
    
    free(x);
    free(y);

    return ret;
}