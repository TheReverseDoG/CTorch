#include "Tensor.h"
#include<stdio.h>
#include<stdlib.h>

Tensor* data_read(const char* file_name, int m, int n, int l)
{
    int i, j, k;
    FILE* f = fopen(file_name, "r");
    Tensor* ret = Tensor_create(m, n, l);
    for(i = 0; i < l; i++)
    {
        for(j = 0; j < m; j++)
        {
            for(k = 0; k < n; k++)
            {
                double temp;
                fscanf(f, "%lf", &temp);
                give_value(ret, j, k, i, temp);
            }
        }
    }
    fclose(f);
    return ret;
}

void MIN_MAX(Tensor* dataset)
{
    int i, j;
    double epsilon = 0.001;

    //按列处理，标签纸不归一化
    for(i = 0; i < dataset->n ; i++)
    {   
        //先找出最大最小值
        double min, max;
        for(j = 0; j < dataset->m; j++)
        {
            if(j == 0)
            {
                min = value_of(dataset, j, i, 0);
                max = value_of(dataset, j, i, 0);
            }
            else
            {
                if(value_of(dataset, j, i, 0) < min)
                    min = value_of(dataset, j, i, 0);
                if(value_of(dataset, j, i, 0) > max)
                    max = value_of(dataset, j, i, 0);
            }
        }

        //对整列进行归一化
        for(j = 0; j < dataset->m; j++)
        {
            double temp = (value_of(dataset, j, i, 0) - min) / (max - min + epsilon);
            give_value(dataset, j, i, 0, temp);
        }
    }
}