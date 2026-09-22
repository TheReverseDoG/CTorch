#include <math.h>
#include <stdlib.h>
#include <time.h>
#include "Tensor.h"

static int initialized = 0;

double sigma(double x)
{
    return 1.0/(1 + exp(-x));
}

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

void glorot(Tensor* t, int nin, int nout)
{
    //保证随机种子只初始化一次
    if(!initialized)
    {
        srand(time(NULL));
        initialized = 1;
    }

    double bound = sqrt(6.0 / (double)(nin + nout));

    int i;
    for(i = 0; i < t->l * t->m * t->n; i++)
    {
        double min = -bound;
        double max = bound;
        double temp = min + (max - min) * ((double)rand() / RAND_MAX);  
        t->data[i] = temp;
    }
}

void kaiming(Tensor* t, int nin)
{
    //保证随机种子只初始化一次
    if(!initialized)
    {
        srand(time(NULL));
        initialized = 1;
    }

    double bound = sqrt(6.0 / (double)(nin));

    int i;
    for(i = 0; i < t->l * t->m * t->n; i++)
    {
        double min = -bound;
        double max = bound;
        double temp = min + (max - min) * ((double)rand() / RAND_MAX);  
        t->data[i] = temp;
    }
}