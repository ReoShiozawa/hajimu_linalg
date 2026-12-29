#pragma once

static Vec product(const Sparse& a,const Vec& x){
    Vec y(a.m);
    for(auto& [ij,v]:a.cells) y[ij.first]+=v*x[ij.second];
    finiteData(y);
    return y;
}
static double norm2(const Vec& v){
    double d=cblas_dnrm2(v.size(),v.data(),1);
    check(isfinite(d),"ノルムが範囲外です");
    return d;
}
static double dot(const Vec& a,const Vec& b){
    double d=cblas_ddot(a.size(),a.data(),1,b.data(),1);
    check(isfinite(d),"内積が範囲外です");
    return d;
}
static void addScaled(Vec& y,double scale,const Vec& x){
    check(isfinite(scale),"反復係数が範囲外です");
    cblas_daxpy(y.size(),scale,x.data(),1,y.data(),1);
    finiteData(y);
}
struct Residual {
    Vec r;
    double absolute,relative;
    Residual(const Sparse& a,const Vec& x,const Vec& b,double bn):r(b){
        addScaled(r,-1,product(a,x));
        absolute=norm2(r);
        relative=bn==0?absolute:absolute/bn;
        check(isfinite(relative),"相対残差が範囲外です");
    }
    Value report(Value first) const {
        return packTuple({first,hajimu_number(absolute),hajimu_number(relative)});
    }
};
static Value residual(int,Args args){
    auto& a=sparse.get(args[0]);
    Vec x=readVec(args[1],a.n),b=readVec(args[2],a.m);
    Residual error(a,x,b,norm2(b));
    return error.report(pack(error.r));
}

enum class Method {CG, PCG, BiCGSTAB};
template<Method method> static Value iterative(int,Args args){
    constexpr bool cg=method!=Method::BiCGSTAB;
    constexpr bool jacobi=method==Method::PCG;
    auto& a=sparse.get(args[0]);
    check(a.m==a.n,"正方行列が必要です");
    int n=a.n,limit=integer(args[3],1,100000);
    Vec b=readVec(args[1],n),x(n);
    double tol=num(args[2]),bn=norm2(b);
    check(tol>0 && tol<1,"許容誤差は0より大きく1未満です");
    Vec diagonal(jacobi?n:0);
    if(cg){
        for(int i=0;i<n;i++){
            auto diag=a.cells.find({i,i});
            check(diag!=a.cells.end() && diag->second>0,"CGには正の対角成分が必要です");
            if(jacobi) diagonal[i]=diag->second;
        }
        for(auto& [ij,v]:a.cells){
            auto it=a.cells.find({ij.second,ij.first});
            check(it!=a.cells.end() && it->second==v,"CGには対称行列が必要です");
        }
    }
    // 極端な右辺は2の累乗で正規化し、内積の二乗での桁あふれを抑える。
    int exponent=0;
    if(bn>1e100 || (bn>0 && bn<1e-100)) frexp(bn,&exponent);
    auto originalSolution=[&](){
        Vec solution=x;
        if(exponent) for(double& v:solution) v=scalbn(v,exponent);
        finiteData(solution);
        return solution;
    };
    // 漸化式の残差だけでは停止せず、元の座標と右辺で再検算する。
    auto verify=[&](int step){
        Vec solution=originalSolution();
        Residual error(a,solution,b,bn);
        check(error.relative<=tol,"再計算した残差が許容誤差を超えました");
        return packTuple({pack(solution),hajimu_number(step),hajimu_number(error.absolute),
                        hajimu_number(error.relative)});
    };
    if(bn==0) return verify(0);
    Vec rhs=b;
    if(exponent) for(double& w:rhs) w=scalbn(w,-exponent);
    const double scaledNorm=norm2(rhs);
    Vec r=rhs,p(n),v(n),z(jacobi?n:0);
    double previous=1,alpha=1,omega=1;
    for(int k=1;k<=limit;k++){
        if(jacobi){
            for(int i=0;i<n;i++) z[i]=r[i]/diagonal[i];
            finiteData(z);
        }
        const Vec& direction=jacobi?z:r;
        double rho=dot(r,cg?direction:rhs);
        check(rho!=0,"反復法が破綻しました（内積ゼロ）");
        if(k==1) p=direction;
        else {
            double beta=rho/previous;
            if(!cg){
                beta*=alpha/omega;
                addScaled(p,-omega,v);
            }
            Vec next=direction;
            addScaled(next,beta,p);
            p.swap(next);
        }
        v=product(a,p);
        double denominator=dot(cg?p:rhs,v);
        check(cg?denominator>0:denominator!=0,"探索方向が不正です");
        alpha=rho/denominator;
        addScaled(x,alpha,p);
        addScaled(r,-alpha,v);
        if(norm2(r)/scaledNorm<=tol) return verify(k);
        if(!cg){
            Vec t=product(a,r);
            double tt=dot(t,t);
            check(tt>0,"安定化方向がゼロです");
            omega=dot(t,r)/tt;
            check(omega!=0,"安定化係数がゼロです");
            addScaled(x,omega,r);
            addScaled(r,-omega,t);
            if(norm2(r)/scaledNorm<=tol) return verify(k);
        }
        previous=rho;
    }
    throw runtime_error("反復上限に達しました（相対残差 "+scalar(hajimu_number(Residual(a,originalSolution(),b,bn).relative))+"）");
}
