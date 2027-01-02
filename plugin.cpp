#include "matrix.hpp"
#include "pca.hpp"
#include "multi_rhs.hpp"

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
enum class Factor {Svd,Rank,Condition,Pinv};
template<Factor mode> static Value decompose(int,Args a){
    Mat x(a[0]);
    SVD f(x);
    if(mode==Factor::Svd) return packTuple({f.u.output(),pack(f.s),f.vt.output()});
    int rank=f.rank();
    if(mode==Factor::Rank) return hajimu_number(rank);
    if(mode==Factor::Condition){
        check(rank==f.k,"数値ランクが不足しているため条件数を求められません");
        return hajimu_number(f.s.front()/f.s.back());
    }
    Mat inv(x.n,x.m);
    for(int k=0;k<rank;k++)
        cblas_dger(CblasColMajor,x.n,x.m,1/f.s[k],&f.vt(k,0),f.k,
                   &f.u(0,k),1,inv.data(),x.n);
    return inv.output();
}

enum class Fit {Ordinary,Weighted,Ridge};
template<Fit method,bool many=false> static Value leastSquares(int,Args a){
    Mat x(a[0]);
    Mat b=many?Mat(a[1]):Mat(x.m,1);
    if constexpr(!many) b.a=readVec(a[1],x.m);
    check(b.m==x.m,"右辺の行数が一致しません");
    Mat y(x.n,b.n);
    double lambda=0;
    if constexpr(method==Fit::Weighted){
        Vec w=readVec(a[2],x.m);
        for(double v:w) check(v>=0,"重みは0以上です");
        double largest=*max_element(w.begin(),w.end());
        check(largest>0,"正の重みが1つ以上必要です");
        // 重みの共通倍率は解に影響しない。平方根を取ってから正規化する。
        double scale=sqrt(largest);
        for(int i=0;i<x.m;i++){
            double factor=sqrt(w[i])/scale;
            for(int j=0;j<b.n;j++) b(i,j)*=factor;
            for(int j=0;j<x.n;j++) x(i,j)*=factor;
        }
    }else if constexpr(method==Fit::Ridge){
        lambda=num(a[2]);
        check(lambda>=0,"正則化係数は0以上です");
    }
    SVD f(x);
    int count=lambda>0?f.k:f.rank();
    double penalty=sqrt(lambda);
    // 右辺を一括で U の基底に射影し、全列で同じ特異値分解を使う。
    Mat projected(f.k,b.n);
    if(count) cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,count,b.n,x.m,1,
                          f.u.data(),x.m,b.data(),b.m,0,projected.data(),f.k);
    finiteData(projected.a);
    for(int j=0;j<b.n;j++) for(int k=0;k<count;k++){
        double s=f.s[k];
        double& t=projected(k,j);
        if(s==0){t=0;continue;}
        // s/(s²+lambda) を大きい方の尺度で割り、特異値の二乗を作らない。
        if(lambda==0) t/=s;
        else if(s>=penalty){
            double r=penalty/s;
            t=(t/(1+r*r))/s;
        }else{
            double r=s/penalty;
            // s/√lambda が丸めで0になっても t*s/lambda の桁を保つ。
            int et,es,el;
            double mantissa=frexp(t,&et)*frexp(s,&es)/frexp(lambda,&el);
            t=scalbn(mantissa/(1+r*r),et+es-el);
        }
    }
    finiteData(projected.a);
    if(count) cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,x.n,b.n,count,1,
                          f.vt.data(),f.k,projected.data(),f.k,0,y.data(),x.n);
    if constexpr(many) return y.output();
    return pack(y.a);
}
template<Fit method> static Value leastSquaresMany(int n,Args a){
    return leastSquares<method,true>(n,a);
}

#include "sparse_csr.hpp"
// CSR snapshots are immutable. Jobs retain the same backing arrays after the caller frees its handle.
struct SparseStore {
    Handles<shared_ptr<const Sparse>> entries;
    Value add(Sparse value){return entries.add(make_shared<const Sparse>(std::move(value)));}
    shared_ptr<const Sparse> pin(const Value& id){return entries.get(id);}
    const Sparse& get(const Value& id){return *entries.get(id);}
    Value close(const Value& id){return entries.close(id);}
};
static thread_local SparseStore sparse;
static Value createSparse(int,Args a){return sparse.add(Sparse::fromCOO(a));}
static Value createCSR(int,Args a){return sparse.add(Sparse::fromCSR(a));}
static Value exportCSR(int,Args a){return sparse.get(a[0]).exportCSR();}
static Value releaseSparse(int,Args a){return sparse.close(a[0]);}
static Value nnz(int,Args a){return hajimu_number(sparse.get(a[0]).values.size());}
static Value dense(int,Args a){
    auto& s=sparse.get(a[0]);
    Mat x(s.m,s.n);
    s.each([&](int i,int j,double v){ x(i,j)=v; });
    return x.output();
}
template<bool trans> static Value spmv(int,Args a){
    auto& s=sparse.get(a[0]);
    Vec x=readVec(a[1],trans?s.m:s.n),y(trans?s.n:s.m);
    s.each([&](int i,int j,double v){
        if(trans) swap(i,j);
        y[i]+=v*x[j];
    });
    return pack(y);
}
#include "iterative.hpp"
#include "pcg_job.hpp"
#include "sparse_qr.hpp"

PLUGIN("hajimu_linalg",
    API("疎QR開始","sparse_qr_begin",SparseQR::begin,3),
    API("疎QR進行","sparse_qr_step",SparseQR::step,2),
    API("疎QR状態","sparse_qr_info",SparseQR::info,1),
    API("疎QR複数右辺","sparse_qr_solve_many",SparseQR::solve,2),
    API("疎QR解放","sparse_qr_close",SparseQR::close,1),
    API("PCG開始","pcg_begin",pcgBegin,4),
    API("PCG進行","pcg_advance",pcgAdvance,2),
    API("PCG結果","pcg_result",pcgResult,1),
    API("PCG中断","pcg_cancel",pcgCancel,1),
    API("共役勾配法","cg",iterative<Method::CG>,4),
    API("前処理付き共役勾配法","pcg",iterative<Method::PCG>,4),
    API("安定化双共役勾配法","bicgstab",iterative<Method::BiCGSTAB>,4),
    API("疎残差","sparse_residual",residual,3),
    API("転置","transpose",transposeMat,1),
    API("行列積","matmul",multiply,2),
    API("行列式","det",linear<0>,1),
    API("連立方程式","solve",linear<1>,2),
    API("複数右辺連立方程式","solve_many",solveMany<false>,2),
    API("正定値連立方程式","solve_spd",solveMany<true>,2),
    API("複数右辺残差","residual_many",residualMany,3),
    API("逆行列","inverse",linear<2>,1),
    API("コレスキー分解","cholesky",chol,1),
    API("対称固有分解","eigh",eigen<true>,1),
    API("固有値","eigvals",eigen<false>,1),
    API("QR分解","qr",qr,1),
    API("特異値分解","svd",decompose<Factor::Svd>,1),
    API("階数","rank",decompose<Factor::Rank>,1),
    API("条件数","condition_number",decompose<Factor::Condition>,1),
    API("主成分分析","pca_fit",pcaFit,2),
    API("主成分変換","pca_transform",pcaApply<PcaOp::Project>,2),
    API("主成分逆変換","pca_inverse",pcaApply<PcaOp::Inverse>,2),
    API("主成分復元誤差","pca_reconstruction_error",pcaApply<PcaOp::Error>,2),
    API("最小二乗","least_squares",leastSquares<Fit::Ordinary>,2),
    API("重み付き最小二乗","weighted_least_squares",leastSquares<Fit::Weighted>,3),
    API("リッジ最小二乗","ridge_least_squares",leastSquares<Fit::Ridge>,3),
    API("複数右辺最小二乗","least_squares_many",leastSquaresMany<Fit::Ordinary>,2),
    API("複数右辺重み付き最小二乗","weighted_least_squares_many",leastSquaresMany<Fit::Weighted>,3),
    API("複数右辺リッジ最小二乗","ridge_least_squares_many",leastSquaresMany<Fit::Ridge>,3),
    API("擬似逆行列","pinv",decompose<Factor::Pinv>,1),
    API("疎行列","sparse",createSparse,3),
    API("CSR読込","sparse_from_csr",createCSR,5),
    API("CSR取出","sparse_to_csr",exportCSR,1),
    API("疎行列解放","sparse_free",releaseSparse,1),
    API("非零数","nnz",nnz,1),
    API("密行列化","to_dense",dense,1),
    API("疎行列積","spmv",spmv<false>,2),
    API("疎転置積","spmv_transpose",spmv<true>,2))
