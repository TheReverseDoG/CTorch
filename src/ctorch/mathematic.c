#include <math.h>
#include <stdlib.h>
#include <time.h>
#include "Tensor.h"

static int initialized = 0;

DTYPE sigma(DTYPE x)
{
    return 1.0/(1 + exp(-x));
}

DTYPE* MSE(DTYPE* x, DTYPE* y, int size)
{
    int i;
    DTYPE* ret = malloc(size * sizeof(DTYPE));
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

    DTYPE bound = sqrt(6.0 / (DTYPE)(nin + nout));

    int i;
    for(i = 0; i < t->l * t->m * t->n; i++)
    {
        DTYPE min = -bound;
        DTYPE max = bound;
        DTYPE temp = min + (max - min) * ((DTYPE)rand() / RAND_MAX);  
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

    DTYPE bound = sqrt(6.0 / (DTYPE)(nin));

    int i;
    for(i = 0; i < t->l * t->m * t->n; i++)
    {
        DTYPE min = -bound;
        DTYPE max = bound;
        DTYPE temp = min + (max - min) * ((DTYPE)rand() / RAND_MAX);  
        t->data[i] = temp;
    }
}