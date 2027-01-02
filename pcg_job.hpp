#pragma once
// 同一スナップショットを使うJacobi前処理付きCG。長い反復を小さな呼出しに分ける。
// 診断は元の右辺で再計算し、収束していない近似値を確定値として返さない。
struct PcgJob {
    shared_ptr<const Sparse> retained;
    const Sparse& a;
    Vec originalB,rhs,x,r,p,z,diagonal;
    int limit,completed=0,exponent=0;
    double tol,bn,scaledNorm,previous=0;
    string status="running",reason="none";
    bool restart=true;
    PcgJob(Args args): retained(sparse.pin(args[0])),a(*retained), originalB(readVec(args[1],a.m)),
        rhs(originalB),x(a.n),r(a.n),p(a.n),z(a.n),diagonal(a.n),
        limit(integer(args[3],1,100000)),tol(num(args[2])),bn(norm2(originalB)),scaledNorm(0){
        check(a.m==a.n && tol>0&&tol<1,"正方行列と0<tol<1が必要です");
        for(int i=0;i<a.n;++i){diagonal[i]=a.coefficient(i,i);check(diagonal[i]>0,"正の対角成分が必要です");}
        a.each([&](int i,int j,double v){check(a.coefficient(j,i)==v,"対称行列が必要です");});
        if(bn>1e100||(bn>0&&bn<1e-100)){
            frexp(bn,&exponent);for(double& v:rhs)v=scalbn(v,-exponent);
        }
        scaledNorm=norm2(rhs);r=rhs;
        if(bn==0)status="converged";
    }
    Vec originalX() const{
        Vec value=x;if(exponent)for(double& v:value)v=scalbn(v,exponent);finiteData(value);return value;
    }
    Residual residual() const{return Residual(a,originalX(),originalB,bn);}
    void iterate(){
        for(int i=0;i<a.n;++i)z[i]=r[i]/diagonal[i];
        finiteData(z);
        double rho=dot(r,z);
        check(rho>0,"非正の残差内積");
        if(restart){p=z;restart=false;}
        else {Vec next=z;addScaled(next,rho/previous,p);p.swap(next);}
        Vec prod=product(a,p);
        double denom=dot(p,prod);check(denom>0,"探索方向が非正");
        double alpha=rho/denom;
        addScaled(x,alpha,p);addScaled(r,-alpha,prod);++completed;
        previous=rho;
        if(norm2(r)/scaledNorm<=tol){
            auto actual=residual();
            if(actual.relative<=tol){status="converged";return;}
            // 漸化式の残差と真の残差がずれたら、現在位置で探索方向を再構築。
            r=rhs;addScaled(r,-1,product(a,x));restart=true;
            if(norm2(r)==0){status="breakdown";reason="precision";}
        }
    }
    Value step(int count){
        while(status=="running"&&count-->0&&completed<limit){
            try{iterate();}
            catch(const runtime_error&){status="breakdown";reason="arithmetic";}
        }
        double absolute=0,relative=0;bool verified=true;
        try {
            auto actual=residual();absolute=actual.absolute;relative=actual.relative;
            if(status=="running"&&relative<=tol)status="converged";
            if(status=="running"&&completed>=limit){status="limit";reason="iteration_limit";}
        }catch(const runtime_error&){status="breakdown";reason="residual";verified=false;}
        return packTuple({textValue(status),hajimu_number(completed),verified?hajimu_number(absolute):hajimu_null(),
                          verified?hajimu_number(relative):hajimu_null(),textValue(reason)});
    }
};
static thread_local Handles<unique_ptr<PcgJob>> pcgJobs;
static Value pcgBegin(int,Args a){
    check(pcgJobs.objects.size()<2,"同時実行は2件までです");
    return pcgJobs.add(make_unique<PcgJob>(a));
}
static Value pcgAdvance(int,Args a){return pcgJobs.get(a[0])->step(integer(a[1],1,64));}
static Value pcgResult(int,Args a){
    auto& job=*pcgJobs.get(a[0]);check(job.status=="converged","確定した収束解はありません");
    auto v=job.originalX();auto residual=job.residual();check(residual.relative<=job.tol,"残差を再確認できません");
    Value result=packTuple({pack(v),hajimu_number(job.completed),hajimu_number(residual.absolute),hajimu_number(residual.relative)});
    pcgJobs.close(a[0]);return result;
}
static Value pcgCancel(int,Args a){return pcgJobs.close(a[0]);}
