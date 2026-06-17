#ifndef Tensor_H
#define Tensor_H

typedef struct Tensor
{
    int m;
    int n;
    int l;
    double* data;
}Tensor;

Tensor* Tensor_create(int m, int n, int l);
void Tensor_free(Tensor* t);
double value_of(Tensor* t, int i, int j, int k);
void give_value(Tensor* t, int i, int j, int k, double x);
void Tensor_print(Tensor* t);

#endif