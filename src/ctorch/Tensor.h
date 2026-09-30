#ifndef Tensor_H
#define Tensor_H

//训练数据的数据类型
typedef float DTYPE;

//张量，由 l 层 m * n 的矩阵组成
typedef struct Tensor
{
    int m; //每层矩阵的行数
    int n; //每层矩阵的列数
    int l; //总层数
    DTYPE* data; //储存数据的一维数组
}Tensor;

Tensor* Tensor_create(int m, int n, int l);                     //创建一个张量
void Tensor_free(Tensor* t);                                    //释放张量内存           
DTYPE value_of(Tensor* t, int i, int j, int k);                //张量取值
void give_value(Tensor* t, int i, int j, int k, DTYPE x);      //张量赋值
void Tensor_print(Tensor* t);                                   //输出张量内的数据   

Tensor* array_to_Tensor(DTYPE* a, int size);                                           //将一维数组转化为张量
DTYPE* Tensor_to_array(Tensor* t);                                                     //将一维数组形式的张量转化为向量

Tensor* Tensor_extract(Tensor* t, int x1, int x2, int y1, int y2, int z1, int z2);      //从母张量中抽取数据作为子张量

#endif
