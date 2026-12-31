#pragma once
// 行の非零要素を連続した範囲 [offset[i], offset[i+1]) に保管する。
// 左から列順に巡回するので、従来のCOO入力の加算順序も変えない。
struct Sparse {
    int m,n;
    vector<int> offset, column;
    Vec values;
    Sparse(int rows,int cols): m(rows), n(cols), offset(rows+1,0) {}

    static Sparse fromCOO(Args a) {
        Sparse s(integer(a[0],1,1000000),integer(a[1],1,1000000));
        bool native=a[2].type==VALUE_MATRIX;
        int count=native?a[2].matrix.rows:len(a[2]);
        if(native) check(a[2].matrix.cols==3,"座標行列は3列です");
        check(count<=1000000,"要素が多すぎます");
        // 要素行列から同一座標に集まる寄与は、入力順のまま合算する。
        map<pair<int,int>,double> cells;
        for(int k=0;k<count;++k){
            if(!native) check(vectorLength(at(a[2],k))==3,"[行,列,値]が必要です");
            auto field=[&](int c){ return native?matrixElement(a[2],k,c):element(at(a[2],k),c); };
            int i=integer(hajimu_number(field(0)),0,s.m-1), j=integer(hajimu_number(field(1)),0,s.n-1);
            double& v=cells[{i,j}];
            v+=field(2);
            check(isfinite(v),"要素が範囲外です");
            if(v==0) cells.erase({i,j});
        }
        s.column.reserve(cells.size()); s.values.reserve(cells.size());
        for(const auto& [ij,v]:cells){
            ++s.offset[ij.first+1]; s.column.push_back(ij.second); s.values.push_back(v);
        }
        for(int i=0;i<s.m;++i) s.offset[i+1]+=s.offset[i];
        return s;
    }

    static Sparse fromCSR(Args a) {
        int m=integer(a[0],1,1000000), n=integer(a[1],1,1000000);
        int entries=vectorLength(a[3]);
        check(entries<=1000000 && vectorLength(a[4])==entries,"CSRの列番号と値の件数が不正です");
        check(vectorLength(a[2])==m+1,"CSRの行ポインタ長は行数+1です");
        Sparse s(m,n);
        for(int i=0;i<=m;++i){
            s.offset[i]=integer(hajimu_number(element(a[2],i)),0,entries);
            if(i>0) check(s.offset[i]>=s.offset[i-1],"CSRの行ポインタは非減少です");
        }
        check(s.offset.front()==0 && s.offset.back()==entries,"CSRの行ポインタは0から要素数までです");
        s.column.reserve(entries); s.values.reserve(entries);
        for(int i=0;i<m;++i){
            int prev=-1;
            for(int k=s.offset[i];k<s.offset[i+1];++k){
                int j=integer(hajimu_number(element(a[3],k)),0,n-1);
                double v=element(a[4],k);
                check(j>prev,"CSRの列番号は行内で重複のない昇順にしてください");
                check(isfinite(v) && v!=0,"CSRでは有限の非零値を指定してください");
                s.column.push_back(j); s.values.push_back(v); prev=j;
            }
        }
        return s;
    }
    template<class F> void each(F f) const {
        for(int i=0;i<m;++i)
            for(int k=offset[i];k<offset[i+1];++k) f(i,column[k],values[k]);
    }
    double coefficient(int i,int j) const {
        auto end=column.begin()+offset[i+1];
        auto it=lower_bound(column.begin()+offset[i],end,j);
        return it!=end && *it==j ? values[it-column.begin()] : 0.0;
    }
    Value exportCSR() const {
        auto indices=[](const vector<int>& input){
            Value out=hajimu_array();
            for(int x:input) hajimu_array_push(&out,hajimu_number(x));
            return out;
        };
        return packTuple({indices(offset),indices(column),pack(values)});
    }
};
