"""Rank/least-squares reference uses exact Fraction Gaussian elimination, not plugin QR."""
from pathlib import Path
from fractions import Fraction as F
import json,random,math,subprocess,sys,tempfile
root=Path(__file__).resolve().parents[1];rt=Path(sys.argv[1]).resolve();rnd=random.Random(179131)
def assert_near(expr,v,abs_tol,rel_tol):
    return f"print(abs({expr}-({v:.17g}))<={abs_tol:.17g}+{rel_tol:.17g}*abs({v:.17g}))"
def oracle(A,B):
    m,n=len(A),len(A[0]);cols=len(B[0])
    R=[[sum(F(A[i][j])*A[i][k] for i in range(m)) for k in range(n)] +
       [sum(F(A[i][j])*B[i][k] for i in range(m)) for k in range(cols)] for j in range(n)]
    for j in range(n):
        p=max(range(j,n),key=lambda i:abs(R[i][j]));R[p],R[j]=R[j],R[p];d=R[j][j]
        assert d;R[j]=[x/d for x in R[j]]
        for i in range(n):
            if i!=j:
                alpha=R[i][j];R[i]=[x-alpha*y for x,y in zip(R[i],R[j])]
    X=[row[n:] for row in R]
    norm=[math.sqrt(float(sum((sum(A[i][j]*X[j][c] for j in range(n))-B[i][c])**2 for i in range(m)))) for c in range(cols)]
    return [[float(v) for v in row] for row in X],norm
def lit(x):return json.dumps(x,separators=(",",":"))
with tempfile.TemporaryDirectory() as tmp:
    work=Path(tmp);src=[f'取り込む "{root.as_posix()}/hajimu_linalg.hjp" として L'];checks=0
    for m,n,c in [(5,2,2),(16,6,3),(31,12,4),(80,16,2)]:
        A=[[rnd.randrange(-4,5) if rnd.random()<.27 else 0 for _ in range(n)] for _ in range(m)]
        for i in range(n):A[i][i]=9
        B=[[rnd.randrange(-10,11) for j in range(c)] for i in range(m)];X,res=oracle(A,B)
        cells=[[i,j,v] for i,row in enumerate(A) for j,v in enumerate(row) if v]
        # Double-transpose is not needed: a transposed column-major representation is a real strided view.
        BT=[list(col) for col in zip(*B)]
        src += [f'var h=L["sparse"]({m},{n},{lit(cells)})','var j=L["sparse_qr_begin"](h,1e-12,50000000)',
                'print(L["sparse_free"](h))','var st=L["sparse_qr_info"](j)','print(st[1]==null)',
                'print(L["sparse_qr_solve_many"](j,[[0]])==null)','while st[0]=="running":',
                '    st=L["sparse_qr_step"](j,2)','end',f'print(st[0]=="full_rank" and st[1]=={n})',
                f'var rhs=転置(行列({lit(BT)}))','var answer=L["sparse_qr_solve_many"](j,rhs)']
        for i in range(n):
            for k in range(c):src.append(assert_near(f"answer[0][{i}][{k}]",X[i][k],2e-13,3e-12))
        for k in range(c):src.append(assert_near(f"answer[1][{k}]",res[k],1e-11,3e-12))
        src.append('print(L["sparse_qr_close"](j))')
    # Column 2 almost duplicates column 1: changing explicit relative tolerance changes numerical rank.
    src+=['var h=L["sparse"](3,3,[[0,0,1],[0,1,1],[1,1,1e-10],[2,2,2]])',
          'var rank2=L["sparse_qr_begin"](h,1e-8,500000)','var rank3=L["sparse_qr_begin"](h,1e-14,500000)',
          'var s=L["sparse_qr_step"](rank2,3)','print(s[0]=="rank_deficient" and s[1]==2)',
          'print(L["sparse_qr_solve_many"](rank2,[[1],[1],[1]])==null)',
          'print(L["sparse_qr_close"](rank2))','print(L["sparse_qr_step"](rank3,3)[1]==3)',
          'print(L["sparse_qr_close"](rank3))','var limit=L["sparse_qr_begin"](h,1e-9,1)',
          'var s=L["sparse_qr_step"](limit,1)','print(s[0]=="limit" and s[1]==null and s[3]==1)',
          'print(L["sparse_qr_solve_many"](limit,[[1],[1],[1]])==null)','print(L["sparse_qr_close"](limit))',
          'var c=L["sparse_qr_begin"](h,1e-12,500000)','print(L["sparse_qr_close"](c))',
          'print(L["sparse_qr_step"](c,1)==null)','print(L["sparse_free"](h))',
          'var z=L["sparse"](2,2,[])','var j=L["sparse_qr_begin"](z,1e-10,100)',
          'var s=L["sparse_qr_step"](j,1)','print(s[0]=="rank_deficient" and s[1]==0)',
          'print(L["sparse_qr_close"](j))','print(L["sparse_free"](z))']
    # Power-of-two scaling must leave the system solution unchanged, including tiny & large coefficients.
    for scale in [1e-200,1e200]:
        src += [f'var h=L["sparse"](2,2,[[0,0,{scale}],[1,1,{scale*2}]])',
                'var j=L["sparse_qr_begin"](h,1e-12,5000)','print(L["sparse_qr_step"](j,2)[1]==2)',
                f'var r=L["sparse_qr_solve_many"](j,[[{scale*3}],[{scale*8}]])',
                'print(abs(r[0][0][0]-3)<1e-12 and abs(r[0][1][0]-4)<1e-12)',
                'print(L["sparse_qr_close"](j))','print(L["sparse_free"](h))']
    p=work/"test.jp";p.write_text("\n".join(src)+"\n",encoding="utf8")
    resp=subprocess.run([rt,p],cwd=work,capture_output=True,encoding='utf8',timeout=60)
    chk=[s for s in src if s.startswith('print(')];ans=resp.stdout.splitlines()
    assert not resp.returncode and ans==['真']*len(chk),([chk[i] for i,x in enumerate(ans) if x!='真'][:3],resp.stderr[-600:])
print(f"PASS sparse QR {len(chk)} checks, 4 exact rational matrices/11 RHS; rank threshold, strided input, residual, scale, limit, cancel and freed source")
