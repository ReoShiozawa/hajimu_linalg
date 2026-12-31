import json
from pathlib import Path
import subprocess
import sys
import tempfile
runtime=Path(sys.argv[1]).resolve()
plugin=Path(__file__).resolve().parents[1]/"hajimu_linalg.hjp"
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    def run(src):
        p=root/"job.jp";p.write_text(f'取り込む "{plugin}" として L\n'+src,encoding="utf8")
        r=subprocess.run([runtime,p],cwd=root,check=True,capture_output=True,text=True,timeout=30)
        assert not r.stderr,r.stderr
        return r.stdout.splitlines()
    n=128
    cells=[[i,i,2] for i in range(n)]+[[i,i+1,-1] for i in range(n-1)]+[[i+1,i,-1] for i in range(n-1)]
    b=[0]*(n-1)+[1]
    lines=run(f'''var h = L["sparse"]({n},{n},{cells})
var job_id = L["PCG開始"](h,{b},0.00000000001,200)
print(L["sparse_free"](h))
var state = L["PCG進行"](job_id,7)
print(state[0])
print(state[1])
print(L["pcg_result"](job_id))
while state[0] == "running":
    state = L["pcg_advance"](job_id,7)
end
print(state[0])
print(state[1])
print(state[3]<0.00000000001)
print(L["PCG結果"](job_id)[0])
print(L["pcg_cancel"](job_id))
''')
    assert lines[:7]==["真","running","7","null","converged","128","真"] and lines[-1]=="null",lines
    answer=json.loads(lines[7]);assert max(abs(x-(i+1)/129) for i,x in enumerate(answer))<1e-6
    lines=run('''var h = L["sparse"](2,2,[[0,0,2],[0,1,-1],[1,0,-1],[1,1,2]])
var limited = L["pcg_begin"](h,[1,0],0.00000000001,1)
print(L["pcg_advance"](limited,1)[0])
print(L["pcg_result"](limited))
print(L["pcg_cancel"](limited))
var cancelled = L["pcg_begin"](h,[1,0],0.00000000001,20)
print(L["PCG中断"](cancelled))
print(L["pcg_advance"](cancelled,1))
var zero_rhs = L["pcg_begin"](h,[0,0],0.00000000001,20)
print(L["pcg_advance"](zero_rhs,1)[0])
print(L["pcg_result"](zero_rhs)[0])
var indef = L["sparse"](2,2,[[0,0,1],[0,1,2],[1,0,2],[1,1,1]])
var broken = L["pcg_begin"](indef,[1,-1],0.00000000001,20)
print(L["pcg_advance"](broken,1)[0])
print(L["pcg_result"](broken))
print(L["pcg_cancel"](broken))
''')
    assert lines==["limit","null","真","真","null","converged","[0, 0]","breakdown","null","真"],lines
print("PASS PCG resumable jobs: 128-step analytic heat solution, bounded step, matrix snapshot, limit/breakdown/cancel")
