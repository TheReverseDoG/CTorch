#include "Tensor.h"
#include "network.h"
#include "mathematic.h"

void linear_forward(module* layer)
{
    int i, j;
    int m = layer->parameter->m;
    int n = layer->parameter->n;

    for(i = 0; i < n; i++)
    {
        //每一个大循环为上一层的神经单元向量点乘本层参数矩阵的第i列
        double sum = 0;
        for(j = 0; j < m; j++)
        {
            if(j == 0)
                sum += value_of(layer->parameter, j, i, 0); //加偏置
            else
                sum += value_of(layer->parameter, j, i, 0) * value_of(layer->last->unit, 0, 0, j - 1);
        }
        give_value(layer->unit, 0, 0, i, sum);  //赋值给本层的第i个神经单元
    }
}

void convolution_forward(module* layer)
{
    int i, j, k, l, a, b;

    int in_channels = layer->last->unit->l;
    int out_channels = layer->unit->l;
    int kernal_size = layer->grad->m;
    int padding = layer->info[0];
    int stride = layer->info[1];
    
    //padding填充
    int n_m = layer->last->unit->m + 2 * padding;
    int n_n = layer->last->unit->n + 2 * padding;
    int n_l = layer->last->unit->l;
    Tensor* temp = Tensor_create(n_m, n_n, n_l);
    for(k = 0; k < n_l; k++)
    {
        for(i = 0; i < n_m; i++)
        {
            for(j = 0; j < n_n; j ++)
            {
                if((i < padding || i >= n_m - padding) || (j < padding || j >= n_n - padding))
                    give_value(temp, i, j, k, 0.0);
                else
                    give_value(temp, i, j, k, value_of(layer->last->unit, i - padding, j - padding, k)); 
            }
        }
    }

    //将该层神经单元清零
    for(i = 0; i < layer->unit->l * layer->unit->m * layer->unit->n; i ++)
        layer->unit->data[i] = 0;
    
    //卷积运算,六层循环
    for(k = 0; k < out_channels; k++)   //计算每一个输出通道
    {
        for(l = 0; l < in_channels; l++) //计算每一个输入通道
        {
            int x = 0;
            int y = 0;

            for(i = 0; i < layer->unit->m; i++)
            {
                for(j = 0; j < layer->unit->n; j++)
                {
                    //进行一次卷积运算
                    double sum = 0;
                    for(a = 0; a < kernal_size; a++)
                        for(b = 0; b < kernal_size; b++)
                            sum += value_of(temp, x + a, y + b, l) * value_of(layer->parameter, a, b, k * in_channels + l);    //第k个卷积核作用于第l个输入通道
                            
                    //将结果累加到该层的神经单元上
                    sum += value_of(layer->unit, i, j, k);
                    give_value(layer->unit, i, j, k, sum);

                    //更新下一次卷积核位置
                    y += stride;
                }
                x += stride;
                y = 0;
            }
        }
    }

    Tensor_free(temp);
}

void flatten_forward(module* layer)
{
    int i;
    for(i = 0; i < layer->unit->l; i++)
        layer->unit->data[i] = layer->last->unit->data[i];
}

void bias_forward(module* layer)
{
    int i, j;
    int k = 0;
    for(i = 0; i < layer->unit->l; i ++)
    {
        for(j = 0; j < layer->unit->m * layer->unit->n; j++)
        {
            layer->unit->data[k] += layer->parameter->data[i];
            k++;
        }
    }
}

void maxpool_forward(module* layer)
{
   int i, j, k, a, b;

   int m = layer->unit->m;
   int n = layer->unit->n;
   int l = layer->unit->l;
   int kernal_size = layer->info[1];
   int stride = layer->info[0];

   for(k = 0; k < l; k++)
   {
        int x = 0;
        int y = 0;
        for(i = 0; i < m; i ++)
        {
            for(j = 0; j < n; j ++)
            {
                double max = value_of(layer->last->unit, x, y, k);

                for(a = 0; a < kernal_size; a++)
                    for(b = 0; b < kernal_size; b++)
                        if(value_of(layer->last->unit, x + a, y + b, k) > max)
                            max = value_of(layer->last->unit, x + a, y + b, k);
                
                give_value(layer->unit, i, j, k, max);
                
                y += stride;
            }
            x += stride;
            y = 0;
        } 
   }

}

void avgpool_forward(module* layer)
{
   int i, j, k, a, b;

   int m = layer->unit->m;
   int n = layer->unit->n;
   int l = layer->unit->l;
   int kernal_size = layer->info[1];
   int stride = layer->info[0];

   for(k = 0; k < l; k++)
   {
        int x = 0;
        int y = 0;
        for(i = 0; i < m; i ++)
        {
            for(j = 0; j < n; j ++)
            {
                double sum = 0;

                for(a = 0; a < kernal_size; a++)
                    for(b = 0; b < kernal_size; b++)
                        sum += value_of(layer->last->unit, x + a, y + b, k);
                
                sum /= kernal_size * kernal_size;
                give_value(layer->unit, i, j, k, sum);
                
                y += stride;
            }
            x += stride;
            y = 0;
        } 
   }

}

void sigmoid_forward(module* layer)
{
    int i;
    int size = layer->unit->l * layer->unit->m * layer->unit->n;
    for(i = 0; i < size; i++)
        layer->unit->data[i] = sigma(layer->last->unit->data[i]);
}

void ReLU_forward(module* layer)
{
    int i;
    int size = layer->unit->l * layer->unit->m * layer->unit->n; 
    for(i = 0; i < size; i++)
        layer->unit->data[i] = (layer->last->unit->data[i] < 0) ? 0 : layer->last->unit->data[i];
}