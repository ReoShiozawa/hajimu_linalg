"""実ランタイムでCSR交換・空行/重複・1次元熱伝導の解析解を確かめる。"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
runtime = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as tmp:
    def run(src):
        f = Path(tmp)/"case.jp"
        f.write_text(f'取り込む "{root / "hajimu_linalg.hjp"}" として L\n'+src,encoding="utf8")
        p = subprocess.run([runtime,f],cwd=tmp,capture_output=True,text=True,timeout=30,check=True)
        assert not p.stderr,p.stderr
        return p.stdout.splitlines()

    result=run('''var handle_a = L["疎行列"](3,4,[[2,3,5],[0,2,3],[0,0,4],[0,2,-1],[0,1,7],[0,1,-7]])
var saved_a = L["CSR取出"](handle_a)
print(saved_a)
var handle_b = L["CSR読込"](3,4,saved_a[0],saved_a[1],saved_a[2])
print(L["spmv"](handle_b,[2,3,4,5]))
print(L["spmv_transpose"](handle_b,[1,2,3]))
print(L["to_dense"](handle_b))
print(L["sparse_free"](handle_a))
print(L["sparse_to_csr"](handle_a))
var empty_h = L["sparse_from_csr"](3,4,[0,0,0,0],[],[])
print(L["sparse_to_csr"](empty_h))''')
    assert [json.loads(line) for line in result[:4]] == [
        [[0,2,2,3],[0,2,3],[4,2,5]],[16,0,25],[4,0,2,15],[[4,0,2,0],[0,0,0,0],[0,0,0,5]]]
    assert result[4:6]==["真","null"] and json.loads(result[6])==[[0,0,0,0],[],[]]
    for rp,ci,val in [
        ([1,1,2],[0,1],[1,1]), ([0,2,1],[0,1],[1,1]), ([0,0,1],[0,1],[1,1]), ([0,1],[0],[1]),
        ([0,1,1],[2],[1]), ([0,1.5,2],[0,1],[1,1]), ([0,2,2],[1,0],[1,1]),
        ([0,2,2],[0,0],[1,1]), ([0,1,1],[0],[0]), ([0,1,1],[0],[])]:
        assert run(f'print(L["sparse_from_csr"](2,2,{rp},{ci},{val}))')==["null"]

    # 一様係数・境界温度を0,1に固定。内部温度の解析解T_i=(i+1)/(n+1)と比較する。
    n=128
    rp=[0]; ci=[]; vals=[]
    for i in range(n):
        if i: ci.append(i-1); vals.append(-1)
        ci.append(i); vals.append(2)
        if i+1<n: ci.append(i+1); vals.append(-1)
        rp.append(len(ci))
    rhs=[0]*(n-1)+[1]
    result=run(f'''var h = L["sparse_from_csr"]({n},{n},{rp},{ci},{vals})
var answer = L["pcg"](h,{rhs},0.00000000001,200)
print(L["nnz"](h))
print(answer[1])
print(answer[3] < 0.00000000001)
print(answer[0])
print(L["sparse_free"](h))''')
    assert int(result[0])==382 and int(result[1])==128 and result[2]=="真" and result[4]=="真"
    approx=json.loads(result[3])
    # 表示されたHajimuの数値は有効桁数に丸められている。
    assert len(approx)==128 and max(abs(v-(i+1)/129) for i,v in enumerate(approx))<0.000001
print("PASS CSR roundtrip/matvec, transpose, 10 input rejections, heat profile with 128 unknowns (382 nnz)")
