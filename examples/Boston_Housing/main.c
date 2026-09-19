#include<stdio.h>
#include<stdlib.h>
#include "../../src/ctorch/Ctorch.h"

void structure_1(network* model)
{
    input(model, 1, 1, 13);
    linear(model, 50);
    ReLU(model);
    linear(model, 20);
    ReLU(model);
    linear(model, 1);
}

int main()
{
    int i, j;

    //训练参数配置
    int epochs = 300;               //总训练轮数
    double learning_rate = 0.11;    //学习率
    double mu = 0.5;                //动量系数
    int train_size = 400;           //训练集大小
    int batch_size = 1;             //批大小

    //创建网络和优化器
    Structure structure = structure_1;                          //定义一个网络结构
    network* model = network_create(structure);                 //利用网络结构创建网络
    optim* optimizer = SGD_momentum(model, batch_size, learning_rate, mu);   //创建一个优化器

    //数据读取与处理
    Tensor* dataset = data_read("data/housing.csv", 506, 14, 1);
    MIN_MAX(dataset);

    //开始n轮训练
    for(i = 0; i < epochs; i++)
    {
        double l = 0;
        int c = epochs / 10;

        //对训练集中的每组数据进行一次正向传播，反向传播
        for(j = 0; j < train_size; j++)
        {
            //从数据集中提取一组X与Y
            Tensor* X = Tensor_extract(dataset, j, j, 0, 13, 0, 0);     //每一次给x分配的内存空间在下一组数据进入input层时被网络的前向传播函数回收，最后一个x在整个网络回收时被回收
            Tensor* Y_t = Tensor_extract(dataset, j, j, 13, 14, 0, 0);    
            double* Y = Tensor_to_array(Y_t);                               //标签值在损失函数中被回收

            //传入网络训练
            double* result = network_forward(model, X);     //正向传播获得结果，结果数组在误差函数中被回收
            l += (*result - *Y) * (*result - *Y);
            double* loss = MSE(result, Y, 1);               //计算损失，损失数组在反向传播中被回收
            network_backward(model, loss);                  //反向传播计算梯度

            if((j + 1) % batch_size == 0)                   
            {
                optimizer->step(optimizer);                 //更新网络
                optimizer->zero_grad(optimizer);            //梯度清零
            }

        }

        if(i % 20 == 0)
            printf("Epochs %d, current loss = %lf\n", i, l);

        /*
        //进度条
        if((i + 1) % c == 0)
        {
            system("cls");
            printf("Progress Bar: |");
            for(j = 0; j < i/c; j ++)
                printf("<-->");
            for(j = i/c; j < 10; j ++)
                printf("____");
            printf("| %2d %% has been completed.\n", 10 * i / c);
        }*/
    }
    
    printf("Training process completed! \n");

    network_load("model/model.csv", model);
    //验证训练结果
    
    for(i = train_size; i < 506; i++)
    {
        //从数据集中提取一组X与Y
        Tensor* X = Tensor_extract(dataset, i, i, 0, 13, 0, 0);    
        Tensor* Y = Tensor_extract(dataset, i, i, 13, 14, 0, 0);

        double* y_predict = network_forward(model, X);
        printf("Test data No.%-4d  |  predict: %lf  |  real: %lf\n", i - train_size, y_predict[0], value_of(Y, 0, 0, 0));

        free(y_predict);
        Tensor_free(Y);
    }

    //把训练好的网络参数保存到本地
    network_save("model/model.csv", model);

    //回收数据及网络
    Tensor_free(dataset);  
    optim_free(optimizer);  
    network_free(model);

    return 0;
}
