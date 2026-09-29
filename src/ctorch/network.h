#ifndef NETWORK_H
#define NETWORK_H

#include "Tensor.h"

//一个模块, 网络的一层
typedef struct module
{
    Tensor* unit;                           //储存该层前向传播神经单元的值，由该层的前向传播求得
    Tensor* delta;                          //与unit形状相同，储存反向传播时 损失 对该层所有单元的偏导，由后一层的backward求得
    Tensor* parameter;                      //储存该层所有的参数，在优化器step时更新
    Tensor* grad;                           //与parameter形状相同，储存反向传播时 损失 对该层所有参数的偏导，由本层的backward求得

    struct module* next;                    //记录下一个模块(下一层)的地址，用于前向传播访问
    struct module* last;                    //记录上一个模块(上一层)的地址，用于反向传播访问

    int* info;                              //储存多余的信息

    void (*forward)(struct module*);        //函数指针，指向该层的前线传播函数
    void (*backward)(struct module*);       //函数指针，指向该层的反向传播函数

}module;

//神经网络：以module为单元的双向链表
typedef struct network
{
    module* head;                           //记录链表的头结点(模块)地址
    module* tail;                           //记录链表的尾节点(模块)地址
}network;

/*
函数指针，用于指向构造函数。构造函数应按如下规则编写：
void structure(network* x){ 
    input(x, shape_arg);
    层构造函数1(x, shape_arg);  
    层构造函数2(x, shape_arg); 
    ... 
    层构造函数n(x, shape_arg);
}*/    
typedef void (*Structure)(network*);

//损失函数类型
typedef double* (*Loss_fn)(double*, double*, int);                        

void network_free(network* model);                                  //释放网络内存空间
network* network_create(Structure structure);                       //创建一个网络，传入一个函数指针作为参数，其结构由其所指向的structure函数确定
double* network_forward(network* model, Tensor* input);             //网络前向传播，传入一个使用的网络，和作为网络输入的张量，创建并返回一个一维数组作为神经网络的输出，该返回数组的内存空间将在传入损失函数后被回收
void network_backward(network* model, double* loss);                //网络反向传播，传入一个使用的网络，和记录 损失 对所有输出单元的偏导的一维数组
void network_print(network* model);                                 //输出全部网络参数
void network_summary(network* model);                               //简要输出网络结构

void network_load(const char* file_name, network* model);          //读取文件中的参数
void network_save(const char* file_name, network* model);          //存储网络中的参数

#endif