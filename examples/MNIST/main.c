#include<stdio.h>
#include<stdlib.h>
#include "../../src/ctorch/Ctorch.h"
#include "tools/mnist_bin.h"

void structure_1(network* model)
{
    input(model, 28, 28, 1);

    //block 1
    convolution(model, 3, 24, 1, 1);
    ReLU(model);
    convolution(model, 3, 24, 1, 1);
    ReLU(model);
    max_pool(model, 2, 2);

    //block 2
    convolution(model, 3, 48, 1, 1);
    ReLU(model);
    convolution(model, 3, 48, 1, 1);
    ReLU(model);
    max_pool(model, 2, 2);

    //block 3
    convolution(model, 3, 64, 1, 1);
    ReLU(model);
    convolution(model, 3, 64, 1, 1);
    ReLU(model);
    avg_pool(model, 7, 7);

    //全连接层
    flatten(model);
    linear(model, 10);
}

int main()
{
    int i, j, epoch;

    //训练参数配置
    int epochs = 30;              //总训练轮数
    double learning_rate = 0.001;     //学习率
    double mu = 0.2;                //动量系数
    int batch_size = 128;             //批大小

    //创建网络、损失函数和优化器
    Structure structure = structure_1;                                          //定义一个网络结构
    network* model = network_create(structure);                                 //利用网络结构创建网络
    optim* optimizer = SGD(model, batch_size, learning_rate);                   //创建一个优化器
    Loss_fn loss_function = MSE;
    
    //数据读取
    mnist_bin_init("data/mnist-uint8.bin");                                     //读取封装好的二进制文件
    MNISTInfo info = get_info();                

    for(epoch = 0; epoch < epochs; epoch++)
    {
        for(i = 0; i < info.n_train; i++)
        {
            double* image = load_images(0, i);
            Tensor* x = Tensor_create(28, 28, 1);
            free(x->data);
            x->data = image;
            
            double label = load_label(0, i);
            double* y = malloc(10 * sizeof(double));
            for(j = 0; j < 10; j++)
                if(j == label)
                    y[j] = 1;
                else
                    y[j] = 0;

            double* result = network_forward(model, x);
            double* loss = loss_function(result, y, 10);
            network_backward(model, loss);        

            //更新参数
            if((epoch * info.n_train + i) % batch_size == 0)
            {
                optimizer->step(optimizer);
                optimizer->zero_grad(optimizer);
            }

            printf("%d\n", i);
            
        }
        printf("Epoch %d has been completed!\n", epoch + 1);
    }

    //回收内存
    optim_free(optimizer);
    network_free(model);
    mnist_bin_close();

    return 0;
}
