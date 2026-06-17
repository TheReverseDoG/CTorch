#include <math.h>
#include <stdlib.h>

double sigma(double x)
{
    return 1.0/(1 + exp(-x));
}

double* MSE(double* x, double* y, int size)
{
    int i;
    double* ret = malloc(size * sizeof(double));
    for(i=0; i<size ;i++)
        ret[i] = 2*(x[i] - y[i]);
    return ret;
}