#include "Tensor.h"
#include "network.h"
#include "mathematic.h"

void linear_backward(module* layer)
{
    int i, j, k;
    int m = layer->parameter->m;
    int n = layer->parameter->n;

    //更新上一层的偏导，如果上一层是input则跳过
    if(layer->last->delta)
    {
        for(i = 0; i < m - 1; i++)
        {
            double sum = 0;
            for(j = 0; j < n; j++)
            {
                sum += value_of(layer->parameter, i + 1, j, 0) * value_of(layer->delta, 0, 0, j);
            }
            give_value(layer->last->delta, 0, 0, i, sum);
        }
    }

    //计算本层的梯度，即总损失对于该层每一个参数的偏导
    for(i = 0; i < m; i++)
    {
        for(j = 0; j < n; j++)
        {
            if(i == 0)
                give_value(layer->grad, i, j, 0, value_of(layer->delta, 0, 0, j));
            else
            {
                //进行累加
                double temp = value_of(layer->grad, i, j, 0) + value_of(layer->last->unit, 0, 0, i - 1) * value_of(layer->delta, 0, 0, j);
                give_value(layer->grad, i, j, 0, temp);
            }
        }
    }
}

void convolution_backward(module* layer)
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
    Tensor* temp_delta = Tensor_create(n_m, n_n, n_l);  //记录对于上一层padding后的神经元的偏导
    for(k = 0; k < n_l; k++)
    {
        for(i = 0; i < n_m; i++)
        {
            for(j = 0; j < n_n; j ++)
            {
                
                give_value(temp_delta, i, j, k, 0.0);
                if((i < padding || i >= n_m - padding) || (j < padding || j >= n_n - padding))
                    give_value(temp, i, j, k, 0.0);
                else
                    give_value(temp, i, j, k, value_of(layer->last->unit, i - padding, j - padding, k)); 
            }
        }
    }
    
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
                    double temp_value;

                    //根据卷积运算进行一次梯度回传
                    for(a = 0; a < kernal_size; a++)
                    {
                        for(b = 0; b < kernal_size; b++)
                        {
                            //计算关于神经元的偏导
                            if(layer->last->delta)
                            {
                                temp_value = value_of(temp_delta, x + a, y + b, l) + value_of(layer->delta, i, j, k) * value_of(layer->parameter, a, b, k * in_channels + l);
                                give_value(temp_delta, x + a, y + b, l, temp_value);
                            }
                            
                            //计算关于参数的偏导
                            temp_value = value_of(layer->grad, a, b, k * in_channels + l) + value_of(layer->delta, i, j, k) * value_of(temp, x + a, y + b, l);
                            give_value(layer->grad, a, b, k * in_channels + l, temp_value);

                            //正向传播进行的计算 value_of(temp, x + a, y + b, l) * value_of(layer->parameter, a, b, k * in_channels + l) -> value_of(layer->unit, i, j, k);
                            //反向传播的映射: temp -> temp_delta; parameter -> grad; unit -> delta;
                        }
                    }       

                    //更新下一次卷积核位置
                    y += stride;
                }
                x += stride;
                y = 0;
            }
        }
    }

    //把temp_delta中计算出的偏导传入layer->last->delta
    if(layer->last->delta)
    {
        for(k = 0; k < in_channels; k++)
        {
            for(i = 0; i < layer->last->delta->m; i++)
            {
                for(j = 0; j < layer->last->delta->n; j++)
                {
                    give_value(layer->last->delta, i, j, k, value_of(temp_delta, i + padding, j + padding, k));
                }
            }
        }
    }

    Tensor_free(temp_delta);
    Tensor_free(temp);
}

void flatten_backward(module* layer)
{
    int i;
    if(layer->last->delta)
    {
        for(i = 0; i < layer->unit->l; i++)
        {
            layer->last->delta->data[i] = layer->delta->data[i];
        }
    }
}

void bias_backward(module* layer)
{
    int i, j;
    int k = 0;
    
    for(i = 0; i < layer->unit->l; i ++)
    {
        for(j = 0; j < layer->unit->m * layer->unit->n; j++)
        {
            layer->grad->data[i] += layer->delta->data[k];
            k++;   
        }
    }
}

void maxpool_backward(module* layer)
{
    if(layer->last->delta)
    {
        int i, j, k, a, b;

        int m = layer->unit->m;
        int n = layer->unit->n;
        int l = layer->unit->l;
        int kernal_size = layer->info[1];
        int stride = layer->info[0];

        //偏导清零
        for(i = 0; i < layer->last->delta->m; i++)
                for(j = 0; j < layer->last->delta->n; j++)
                    for(k = 0; k < layer->last->delta->l; k++)
                        give_value(layer->last->delta, i, j, k, 0.0);

        for(k = 0; k < l; k++)
        {
            int x = 0;
            int y = 0;
            for(i = 0; i < m; i ++)
            {
                for(j = 0; j < n; j ++)
                {
                    double max = value_of(layer->last->unit, x, y, k);
                    int max_a = 0;
                    int max_b = 0;

                    //找出最大值
                    for(a = 0; a < kernal_size; a++)
                    {
                        for(b = 0; b < kernal_size; b++)
                        {
                            if(value_of(layer->last->unit, x + a, y + b, k) > max)
                            {
                                max = value_of(layer->last->unit, x + a, y + b, k);
                                max_a = a;
                                max_b = b;
                            }
                        }
                    }
                    
                    //偏导回传
                    for(a = 0; a < kernal_size; a++)
                    {
                        for(b = 0; b < kernal_size; b++)
                        {
                            if(a == max_a && b == max_b)
                            {
                                double temp = value_of(layer->last->delta, x + a, y + b, k) + value_of(layer->delta, i, j, k);
                                give_value(layer->last->delta, x + a, y + b, k, temp);
                            }
                        }
                    }
                    
                    y += stride;
                }
                x += stride;
                y = 0;
            } 
        }
    }
}

void avgpool_backward(module* layer)
{
    if(layer->last->delta)
    {
        int i, j, k, a, b;

        int m = layer->unit->m;
        int n = layer->unit->n;
        int l = layer->unit->l;
        int kernal_size = layer->info[1];
        int stride = layer->info[0];

        //偏导清零
        for(i = 0; i < layer->last->delta->m; i++)
                for(j = 0; j < layer->last->delta->n; j++)
                    for(k = 0; k < layer->last->delta->l; k++)
                        give_value(layer->last->delta, i, j, k, 0.0);

        for(k = 0; k < l; k++)
        {
            int x = 0;
            int y = 0;
            for(i = 0; i < m; i ++)
            {
                for(j = 0; j < n; j ++)
                {
                    for(a = 0; a < kernal_size; a++)
                    {
                        for(b = 0; b < kernal_size; b++)
                        {
                            double temp = value_of(layer->last->delta, x + a, y + b, k) + value_of(layer->delta, i, j, k) / (kernal_size * kernal_size);
                            give_value(layer->last->delta, x + a, y + b, k, temp);
                        }
                    }
                    
                    y += stride;
                }
                x += stride;
                y = 0;
            } 
        }
    }
    
}

void sigmoid_backward(module* layer)
{
    if(layer->last->delta)
    {
        int i;
        int size = layer->unit->l * layer->unit->m * layer->unit->n;
        for(i = 0; i < size; i++)
            layer->last->delta->data[i] = layer->unit->data[i] * (1 - layer->unit->data[i]) * layer->delta->data[i];
    }
}

void ReLU_backward(module* layer)
{
    if(layer->last->delta)
    {
        int i;
        int size = layer->unit->l * layer->unit->m * layer->unit->n;
        for(i = 0; i < size; i++)
            layer->last->delta->data[i] = (layer->last->unit->data[i] < 0) ? 0 : layer->delta->data[i];
    }
}

