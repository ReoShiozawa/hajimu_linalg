#pragma once

template<bool positive> static Value solveMany(int,Args a){
    Mat x(a[0]),b(a[1]);
    x.square();
    check(x.m==b.m,"右辺の行数が一致しません");
    int info=0;
    // 逆行列を作らず、一度の分解で全ての右辺を解く。
    if constexpr(positive){
        x.symmetric();
        char lower='L';
        HJ_LAPACK(dpotrf)(&lower,&x.n,x.data(),&x.m,&info);
        check(!info,"正定値ではありません");
        finiteData(x.a);
        HJ_LAPACK(dpotrs)(&lower,&x.n,&b.n,x.data(),&x.m,b.data(),&b.m,&info);
    }else{
        vector<int> piv(x.n);
        HJ_LAPACK(dgetrf)(&x.m,&x.n,x.data(),&x.m,piv.data(),&info);
        check(!info,"特異行列です");
        finiteData(x.a);
        char trans='N';
        HJ_LAPACK(dgetrs)(&trans,&x.n,&b.n,x.data(),&x.m,piv.data(),b.data(),&b.m,&info);
    }
    lapack(info);
    return b.output();
}

static Value residualMany(int,Args a){
    Mat x(a[0]),solution(a[1]),b(a[2]);
    check(x.n==solution.m && x.m==b.m && solution.n==b.n,"係数・解・右辺の次元が一致しません");
    Vec absolute(b.n),relative(b.n);
    // 入力から複製済みの右辺をそのまま残差の格納先に使う。
    for(int j=0;j<b.n;j++) relative[j]=cblas_dnrm2(b.m,&b(0,j),1);
    finiteData(relative);
    cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,b.m,b.n,x.n,-1,
                x.data(),x.m,solution.data(),solution.m,1,b.data(),b.m);
    finiteData(b.a);
    for(int j=0;j<b.n;j++){
        absolute[j]=cblas_dnrm2(b.m,&b(0,j),1);
        relative[j]=relative[j]==0?absolute[j]:absolute[j]/relative[j];
    }
    finiteData(absolute);
    finiteData(relative);
    return packTuple({b.output(),pack(absolute),pack(relative)});
}
