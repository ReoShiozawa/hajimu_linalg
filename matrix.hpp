#pragma once
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#define HJ_LAPACK(name) name##_
#else
#ifdef _WIN32
#include <openblas/cblas.h>
#include <openblas/lapack.h>
#else
#include <cblas.h>
#include <lapack.h>
#endif
static_assert(sizeof(lapack_int)==sizeof(int),"LP64 OpenBLAS required");
#define HJ_LAPACK(name) LAPACK_##name
#endif
#include "common.hpp"
#include "numeric.hpp"

using Vec=vector<double>;
static void finiteData(const Vec& v){
    for(double x:v) if(!isfinite(x)) throw runtime_error("計算範囲外です");
}
static Vec readVec(const Value& v,int n){
    check(vectorLength(v)==n,"ベクトルの長さが一致しません");
    Vec out(n);
    for(int i=0;i<n;i++) out[i]=element(v,i);
    return out;
}
static Value pack(const Vec& v){
    finiteData(v);
    Value out=hajimu_array();
    for(double x:v) hajimu_array_push(&out,hajimu_number(x));
    return out;
}
static Value packTuple(initializer_list<Value> items){
    Value out=hajimu_array();
    for(auto item:items) hajimu_array_push(&out,item);
    return out;
}

// LAPACK列優先。境界でだけ行配列と変換する。
struct Mat {
    int m,n;
    Vec a;
    Mat(int rows,int cols):m(rows),n(cols){
        check(m>0 && n>0 && m<=4096 && n<=4096 && m*n<=4000000,"行列サイズが不正です");
        a.resize(m*n);
    }
    explicit Mat(const Value& v):Mat(
        v.type==VALUE_MATRIX?v.matrix.rows:len(v),
        v.type==VALUE_MATRIX?v.matrix.cols:vectorLength(at(v,0))){
        if(v.type==VALUE_MATRIX){
            for(int i=0;i<m;i++) for(int j=0;j<n;j++) (*this)(i,j)=matrixElement(v,i,j);
            return;
        }
        for(int i=0;i<m;i++){
            auto& row=at(v,i);
            check(vectorLength(row)==n,"行の長さが不一致です");
            for(int j=0;j<n;j++) (*this)(i,j)=element(row,j);
        }
    }
    double& operator()(int i,int j){return a[i+j*m];}
    double* data(){return a.data();}
    void square(){check(m==n,"正方行列が必要です");}
    void symmetric(){
        square();
        for(int i=0;i<n;i++) for(int j=0;j<i;j++)
            check((*this)(i,j)==(*this)(j,i),"対称行列が必要です");
    }
    Value output(){
        finiteData(a);
        Value out=hajimu_array();
        for(int i=0;i<m;i++){
            Value row=hajimu_array();
            for(int j=0;j<n;j++) hajimu_array_push(&row,hajimu_number((*this)(i,j)));
            hajimu_array_push(&out,row);
        }
        return out;
    }
};
static void lapack(int info){check(!info,"行列分解に失敗しました");}
struct SVD {
    int k;
    Mat u,vt;
    Vec s;
    explicit SVD(Mat& x):k(min(x.m,x.n)),u(x.m,k),vt(k,x.n),s(k){
        int info=0,lwork=8*max(x.m,x.n);
        Vec w(lwork);
        char job='S';
        HJ_LAPACK(dgesvd)(&job,&job,&x.m,&x.n,x.data(),&x.m,s.data(),u.data(),&u.m,
                vt.data(),&vt.m,w.data(),&lwork,&info);
        lapack(info);
        finiteData(s);
        finiteData(u.a);
        finiteData(vt.a);
    }
    int rank(){
        double tol=numeric_limits<double>::epsilon()*max(u.m,vt.n)*s[0];
        return count_if(s.begin(),s.end(),[=](double v){return v>tol;});
    }
};
