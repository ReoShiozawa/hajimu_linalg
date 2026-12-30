#pragma once

static Value pcaFit(int,Args a){
    Mat x(a[0]);
    check(x.m>=2,"主成分分析には2行以上必要です");
    int k=integer(a[1],1,min(x.m-1,x.n));
    Vec mean(x.n),variance(k),ratio(k);
    for(int j=0;j<x.n;j++){
        // 大きな共通オフセットを引いてから、補償加算で列平均を求める。
        double origin=x(0,j),sum=0,carry=0;
        for(int i=0;i<x.m;i++){
            double delta=(x(i,j)-origin)-carry;
            double next=sum+delta;
            carry=(next-sum)-delta;
            sum=next;
        }
        mean[j]=origin+sum/x.m;
        for(int i=0;i<x.m;i++) x(i,j)-=mean[j];
    }
    finiteData(x.a);
    SVD f(x);
    check(f.s[0]>0,"全ての列が一定で寄与率を計算できません");
    // 分母は切り捨てた成分も含む。最大特異値で尺度をそろえる。
    double total=0;
    for(double s:f.s){
        double r=s/f.s[0];
        total+=r*r;
    }
    Mat axes(k,x.n);
    for(int i=0;i<k;i++){
        int pivot=0;
        for(int j=1;j<x.n;j++)
            if(abs(f.vt(i,j))>abs(f.vt(i,pivot))) pivot=j;
        double sign=f.vt(i,pivot)<0?-1:1;
        for(int j=0;j<x.n;j++) axes(i,j)=sign*f.vt(i,j);
        double sd=f.s[i]/sqrt(double(x.m-1)),r=f.s[i]/f.s[0];
        variance[i]=sd*sd;
        ratio[i]=r*r/total;
    }
    finiteData(variance);
    check(variance[0]>0,"分散が小さすぎます");
    return packTuple({pack(mean),axes.output(),pack(variance),pack(ratio)});
}

enum class PcaOp {Project,Inverse,Error};
template<PcaOp op> static Value pcaApply(int,Args a){
    Mat x(a[0]);
    auto& model=a[1];
    check(len(model)==4,"主成分分析の結果が必要です");
    Mat axes(at(model,1));
    int k=axes.m,n=axes.n;
    check(k<=n && x.n==(op==PcaOp::Inverse?k:n),"主成分モデルと入力の列数が一致しません");
    Vec mean=readVec(at(model,0),n),var=readVec(at(model,2),k),ratio=readVec(at(model,3),k);
    double sum=0;
    for(int i=0;i<k;i++){
        double norm=cblas_dnrm2(n,&axes(i,0),k);
        check(abs(norm-1)<1e-8 && var[i]>=0 && ratio[i]>=0,"主成分モデルの値が不正です");
        sum+=ratio[i];
    }
    check(var[0]>0 && sum>0 && sum<=1+1e-8,"主成分モデルの分散または寄与率が不正です");
    if constexpr(op==PcaOp::Inverse){
        Mat out(x.m,n);
        cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,x.m,n,k,1,
                    x.data(),x.m,axes.data(),k,0,out.data(),x.m);
        for(int j=0;j<n;j++) for(int i=0;i<x.m;i++) out(i,j)+=mean[j];
        return out.output();
    }
    // 新しい観測にも学習時の平均を使う。
    for(int j=0;j<n;j++) for(int i=0;i<x.m;i++) x(i,j)-=mean[j];
    finiteData(x.a);
    Mat scores(x.m,k);
    cblas_dgemm(CblasColMajor,CblasNoTrans,CblasTrans,x.m,k,n,1,
                x.data(),x.m,axes.data(),k,0,scores.data(),x.m);
    if constexpr(op==PcaOp::Project) return scores.output();
    // 大きな平均を戻す前に、中心化した座標で残差を取る。
    cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,x.m,n,k,-1,
                scores.data(),x.m,axes.data(),k,1,x.data(),x.m);
    Vec errors(x.m);
    for(int i=0;i<x.m;i++) errors[i]=cblas_dnrm2(n,&x(i,0),x.m);
    return pack(errors);
}
