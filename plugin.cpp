#include "matrix.hpp"

static Value transposeMat(int,Args a){
    Mat x(a[0]), y(x.n,x.m);
    for(int i=0;i<x.m;i++) for(int j=0;j<x.n;j++) y(j,i)=x(i,j);
    return y.output();
}
static Value multiply(int,Args a){
    Mat x(a[0]),y(a[1]);
    check(x.n==y.m,"内側の次元が不一致です");
    Mat z(x.m,y.n);
    cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,x.m,y.n,x.n,1,
                x.data(),x.m,y.data(),y.m,0,z.data(),z.m);
    return z.output();
}
template<int mode> static Value linear(int,Args a){
    Mat x(a[0]);
    x.square();
    int n=x.n,info=0;
    vector<int> piv(n);
    HJ_LAPACK(dgetrf)(&n,&n,x.data(),&n,piv.data(),&info);
    if(mode==0){
        if(info>0) return hajimu_number(0);
        lapack(info);
        double d=1;
        for(int i=0;i<n;i++) d*=piv[i]==i+1?x(i,i):-x(i,i);
        check(isfinite(d),"行列式が範囲外です");
        return hajimu_number(d);
    }
    check(!info,"特異行列です");
    if(mode==1){
        Vec b=readVec(a[1],n);
        char trans='N';
        int one=1;
        HJ_LAPACK(dgetrs)(&trans,&n,&one,x.data(),&n,piv.data(),b.data(),&n,&info);
        lapack(info);
        return pack(b);
    }
    int size=n*64;
    Vec w(size);
    HJ_LAPACK(dgetri)(&n,x.data(),&n,piv.data(),w.data(),&size,&info);
    lapack(info);
    return x.output();
}
static Value chol(int,Args a){
    Mat x(a[0]);
    x.symmetric();
    char side='L';
    int info=0;
    HJ_LAPACK(dpotrf)(&side,&x.n,x.data(),&x.n,&info);
    check(!info,"正定値ではありません");
    for(int j=1;j<x.n;j++) for(int i=0;i<j;i++) x(i,j)=0;
    return x.output();
}
template<bool symmetric> static Value eigen(int,Args a){
    Mat x(a[0]);
    x.square();
    int n=x.n,info=0,size=64*n,one=1;
    Vec real(n),imag(n),w(size);
    if(symmetric){
        x.symmetric();
        char job='V',side='L';
        HJ_LAPACK(dsyev)(&job,&side,&n,x.data(),&n,real.data(),w.data(),&size,&info);
        lapack(info);
        return packTuple({pack(real),x.output()});
    }
    char job='N';
    double dummy=0;
    HJ_LAPACK(dgeev)(&job,&job,&n,x.data(),&n,real.data(),imag.data(),&dummy,&one,
           &dummy,&one,w.data(),&size,&info);
    lapack(info);
    return packTuple({pack(real),pack(imag)});
}
static Value qr(int,Args a){
    Mat x(a[0]);
    int k=min(x.m,x.n),size=64*x.n,info=0;
    Vec tau(k),w(size);
    HJ_LAPACK(dgeqrf)(&x.m,&x.n,x.data(),&x.m,tau.data(),w.data(),&size,&info);
    lapack(info);
    Mat r(k,x.n);
    for(int j=0;j<x.n;j++) for(int i=0;i<min(k,j+1);i++) r(i,j)=x(i,j);
    HJ_LAPACK(dorgqr)(&x.m,&k,&k,x.data(),&x.m,tau.data(),w.data(),&size,&info);
    lapack(info);
    x.n=k;
    return packTuple({x.output(),r.output()});
}
template<int mode> static Value decompose(int,Args a){
    Mat x(a[0]);
    SVD f(x);
    if(mode==0) return packTuple({f.u.output(),pack(f.s),f.vt.output()});
    int rank=f.rank();
    if(mode==1) return hajimu_number(rank);
    if(mode==2){
        Vec b=readVec(a[1],x.m),y(x.n);
        for(int k=0;k<rank;k++){
            double t=cblas_ddot(x.m,&f.u(0,k),1,b.data(),1)/f.s[k];
            cblas_daxpy(x.n,t,&f.vt(k,0),f.k,y.data(),1);
        }
        return pack(y);
    }
    Mat inv(x.n,x.m);
    for(int k=0;k<rank;k++)
        cblas_dger(CblasColMajor,x.n,x.m,1/f.s[k],&f.vt(k,0),f.k,
                   &f.u(0,k),1,inv.data(),x.n);
    return inv.output();
}

// COO入力の重複座標を合算し、行順で保持する。
struct Sparse {
    int m,n;
    map<pair<int,int>,double> cells;
    explicit Sparse(Args a):m(integer(a[0],1,1000000)),n(integer(a[1],1,1000000)){
        bool native=a[2].type==VALUE_MATRIX;
        int count=native?a[2].matrix.rows:len(a[2]);
        if(native) check(a[2].matrix.cols==3,"座標行列は3列です");
        check(count<=1000000,"要素が多すぎます");
        for(int k=0;k<count;k++){
            if(!native) check(vectorLength(at(a[2],k))==3,"[行,列,値]が必要です");
            auto field=[&](int c){
                return native?matrixElement(a[2],k,c):element(at(a[2],k),c);
            };
            int i=integer(hajimu_number(field(0)),0,m-1);
            int j=integer(hajimu_number(field(1)),0,n-1);
            double& v=cells[{i,j}];
            v+=field(2);
            check(isfinite(v),"要素が範囲外です");
            if(!v) cells.erase({i,j});
        }
    }
};
static thread_local Handles<Sparse> sparse;
static Value createSparse(int,Args a){return sparse.add(Sparse(a));}
static Value releaseSparse(int,Args a){return sparse.close(a[0]);}
static Value nnz(int,Args a){return hajimu_number(sparse.get(a[0]).cells.size());}
static Value dense(int,Args a){
    auto& s=sparse.get(a[0]);
    Mat x(s.m,s.n);
    for(auto& [ij,v]:s.cells) x(ij.first,ij.second)=v;
    return x.output();
}
template<bool trans> static Value spmv(int,Args a){
    auto& s=sparse.get(a[0]);
    Vec x=readVec(a[1],trans?s.m:s.n),y(trans?s.n:s.m);
    for(auto& [ij,v]:s.cells){
        auto [i,j]=ij;
        if(trans) swap(i,j);
        y[i]+=v*x[j];
    }
    return pack(y);
}
#include "iterative.hpp"

PLUGIN("hajimu_linalg",
    API("共役勾配法","cg",iterative<Method::CG>,4),
    API("前処理付き共役勾配法","pcg",iterative<Method::PCG>,4),
    API("安定化双共役勾配法","bicgstab",iterative<Method::BiCGSTAB>,4),
    API("疎残差","sparse_residual",residual,3),
    API("転置","transpose",transposeMat,1),
    API("行列積","matmul",multiply,2),
    API("行列式","det",linear<0>,1),
    API("連立方程式","solve",linear<1>,2),
    API("逆行列","inverse",linear<2>,1),
    API("コレスキー分解","cholesky",chol,1),
    API("対称固有分解","eigh",eigen<true>,1),
    API("固有値","eigvals",eigen<false>,1),
    API("QR分解","qr",qr,1),
    API("特異値分解","svd",decompose<0>,1),
    API("階数","rank",decompose<1>,1),
    API("最小二乗","least_squares",decompose<2>,2),
    API("擬似逆行列","pinv",decompose<3>,1),
    API("疎行列","sparse",createSparse,3),
    API("疎行列解放","sparse_free",releaseSparse,1),
    API("非零数","nnz",nnz,1),
    API("密行列化","to_dense",dense,1),
    API("疎行列積","spmv",spmv<false>,2),
    API("疎転置積","spmv_transpose",spmv<true>,2))
