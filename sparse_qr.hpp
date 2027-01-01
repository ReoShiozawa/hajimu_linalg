#pragma once
// Rank-revealing least squares for bounded sparse rectangular matrices. No normal equations.
// Columns stay sparse during pivoted, twice-orthogonalized MGS; R alone uses a bounded dense triangle.
namespace SparseQR {
using Col=map<int,double>;
struct Limited {};
struct Job {
    shared_ptr<const Sparse> source;
    vector<Col> work,q;
    vector<Vec> r;
    vector<int> index;
    double scale=0,first=0,tol;
    unsigned limit,used=0;
    int k=0;
    string state="running";
    Job(shared_ptr<const Sparse> csr,double tolerance,unsigned budget):source(std::move(csr)),tol(tolerance),limit(budget){
        int n=source->n,m=source->m;
        check(m>=1&&m<=32768&&n>=1&&n<=128&&int64_t(m)*n<=250000,"疎QRの寸法上限です");
        check(tol>0&&tol<1,"相対許容誤差は0超1未満です");
        work.resize(n);q.reserve(n);r.assign(n,Vec(n));index.resize(n);
        for(int i=0;i<n;++i)index[i]=i;
        for(double x:source->values)scale=max(scale,abs(x));
        if(!scale){state="rank_deficient";return;}
        source->each([&](int i,int j,double v){work[j].emplace(i,v/scale);});
    }
    void charge(size_t n){if(n>limit-used){used=limit;throw Limited{};}used+=unsigned(n);}
    double norm(const Col& v){charge(1+v.size());double x=0;for(auto& item:v)x=hypot(x,item.second);return x;}
    double dotSparse(const Col& a,const Col& b){
        charge(1+a.size()+b.size());auto l=a.begin(),r=b.begin();double sum=0;
        while(l!=a.end()&&r!=b.end()){
            if(l->first<r->first){++l;continue;}if(r->first<l->first){++r;continue;}
            sum+=l->second*r->second;++l;++r;
        }
        check(isfinite(sum),"直交化の数値範囲外です");return sum;
    }
    void subtract(Col& a,const Col& b,double f){
        if(f==0)return;
        charge(1+b.size());for(const auto& [i,v]:b){double next=a[i]-f*v;
            check(isfinite(next),"直交化の数値範囲外です");if(next==0)a.erase(i);else a[i]=next;}
    }
    void pivot(){
        int n=source->n,chosen=k;double length=-1;
        for(int j=k;j<n;++j){double size=norm(work[j]);if(size>length){length=size;chosen=j;}}
        if(!k)first=length;
        if(length<=first*tol || k>=source->m){state="rank_deficient";return;}
        swap(index[chosen],index[k]);swap(work[chosen],work[k]);
        for(int i=0;i<k;++i)swap(r[i][chosen],r[i][k]);
        r[k][k]=length;auto basis=std::move(work[k]);charge(basis.size());
        for(auto& b:basis)b.second/=length;
        for(int j=k+1;j<n;++j)for(int pass=0;pass<2;++pass){
            double projection=dotSparse(basis,work[j]);r[k][j]+=projection;subtract(work[j],basis,projection);}
        q.push_back(std::move(basis));++k;if(k==n)state="full_rank";
    }
    Value status()const{
        Value perm=hajimu_array();for(int j:index)hajimu_array_push(&perm,hajimu_number(j));
        bool done=state=="full_rank"||state=="rank_deficient";
        return packTuple({textValue(state),done?hajimu_number(k):hajimu_null(),hajimu_number(k),hajimu_number(used),perm});
    }
    Value solve(const Value& b)const{
        check(state=="full_rank","全列ランクが確定した場合だけ解けます");
        bool native=b.type==VALUE_MATRIX;int m=source->m,n=source->n;
        check((native?b.matrix.rows:len(b))==m,"右辺の行数が違います");
        int cols=native?b.matrix.cols:vectorLength(at(b,0));
        check(cols>=1 && cols<=32 && int64_t(m)*cols<=250000,"右辺の上限です");
        for(int i=0;!native&&i<m;++i)check(vectorLength(at(b,i))==cols,"右辺の列数が違います");
        // Borrow native strided data synchronously. The RHS and its Hajimu owner are never retained.
        auto read=[&](int i,int j){return native?matrixElement(b,i,j):element(at(b,i),j);};
        vector<Vec> solutions(n,Vec(cols));Vec residual(cols);
        for(int col=0;col<cols;++col){
            double magnitude=0;for(int i=0;i<m;++i)magnitude=max(magnitude,abs(read(i,col)));
            if(magnitude==0)continue;
            Vec x(n);
            for(int i=0;i<n;++i)for(auto [row,coefficient]:q[i])x[i]+=coefficient*(read(row,col)/magnitude);
            for(int i=n-1;i>=0;--i){for(int j=i+1;j<n;++j)x[i]-=r[i][j]*x[j];x[i]/=r[i][i];}
            for(int i=0;i<n;++i){
                // Separate exponents to avoid intermediate overflow when both scales are extreme.
                int e1=0,e2=0,ex=0;double m1=frexp(magnitude,&e1),m2=frexp(scale,&e2),mx=frexp(x[i],&ex);
                solutions[index[i]][col]=ldexp(mx*m1/m2,ex+e1-e2);check(isfinite(solutions[index[i]][col]),"解が有限範囲外です");
            }
            double norm=0;for(int i=0;i<m;++i){
                double y=0;for(int j=source->offset[i];j<source->offset[i+1];++j)
                    y+=source->values[j]*solutions[source->column[j]][col];
                norm=hypot(norm,y-read(i,col));}
            check(isfinite(norm),"残差が有限範囲外です");residual[col]=norm;
        }
        auto result=hajimu_array();for(auto& row:solutions)hajimu_array_push(&result,pack(row));
        return packTuple({result,pack(residual)});
    }
};
static thread_local Handles<unique_ptr<Job>> jobs;
static Value begin(int,Args a){check(jobs.objects.size()<2,"疎QRを解放してください");
    return jobs.add(make_unique<Job>(sparse.pin(a[0]),num(a[1]),integer(a[2],1,50000000)));}
static Value info(int,Args a){return jobs.get(a[0])->status();}
static Value step(int,Args a){
    auto& j=*jobs.get(a[0]);int maxCols=integer(a[1],1,8);
    try{while(maxCols-- && j.state=="running")j.pivot();}catch(const Limited&){j.state="limit";}
    catch(const std::runtime_error&){j.state="breakdown";}
    return j.status();
}
static Value solve(int,Args a){return jobs.get(a[0])->solve(a[1]);}
static Value close(int,Args a){return jobs.close(a[0]);}
}
