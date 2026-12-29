import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
runtime = Path(sys.argv[1]).resolve()
plugin = (root / "hajimu_linalg.hjp").resolve().as_posix()


def run(path):
    p = subprocess.run([runtime.as_posix(), (root / path).resolve().as_posix()], cwd=root, capture_output=True,
                       encoding="utf-8", timeout=30)
    assert p.returncode == 0 and not p.stderr, (p.stdout, p.stderr)
    return p.stdout.splitlines()


def compare(actual, expected):
    if isinstance(expected, list):
        assert len(actual) == len(expected)
        for x, y in zip(actual, expected):
            compare(x, y)
    else:
        assert math.isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-7), (actual, expected)


def verify(lines, expected):
    assert len(lines) == len(expected), lines
    for line, ref in zip(lines, expected):
        if ref == "真":
            assert line == ref, lines
        else:
            compare(json.loads(line), ref)


verify(run("examples/quickstart.jp"), [[1, 3], [1, 2], [1, 2], [4, 9]])
verify(run("examples/iterative.jp"), [[1, 2, 3], 3, 0, [1, 2], 0])
verify(run("examples/pcg.jp"), [[2, 3, 4], 1, 0])
source = f"""
取り込む "{plugin}" として P
変数 A = [[1,2],[3,4],[5,6]]
変数 B = P["転置"](A)
変数 Q = P["QR分解"](B)
表示(P["行列積"](Q[0],Q[1]))
表示(P["matmul"](P["transpose"](Q[0]),Q[0]))
変数 S = P["svd"](A)
変数 D = [[S[1][0],0],[0,S[1][1]]]
表示(P["matmul"](P["matmul"](S[0],D),S[2]))
表示(P["matmul"](P["pinv"](A),A))
表示(P["階数"]([[1,2],[2,4]]))
表示(P["least_squares"]([[1,1],[2,2]],[2,4]))
表示(P["最小二乗"]([[1,1]],[4]))
表示(P["行列式"]([[0,1],[2,3]]))
表示(P["det"]([[0]]))
表示(P["逆行列"]([[2]]))
表示(P["cholesky"]([[4,2],[2,5]]))
表示(P["固有値"]([[0,-1],[1,0]]))
表示(P["eigh"]([[5]])[0])
変数 H = P["sparse"](2,3,[[1,2,1],[0,0,3],[0,0,-3],[1,2,2]])
表示(P["非零数"](H))
表示(P["密行列化"](H))
表示(P["疎転置積"](H,[3,4]))
表示(P["sparse_free"](H))
変数 Z = P["疎行列"](1,2,[])
表示(P["疎行列積"](Z,[1,1]))
P["疎行列解放"](Z)
"""
identity = [[1, 0], [0, 1]]
expected = [[[1, 3, 5], [2, 4, 6]], identity, [[1, 2], [3, 4], [5, 6]],
            identity, 1, [1, 1], [2, 2], -2, 0, [[0.5]], [[2, 0], [1, 2]],
            [[0, 0], [1, -1]], [5], 1, [[0, 0, 0], [0, 0, 3]], [0, 0, 12],
            "真", [0]]
source += """
変数 M = 型変換(行列([[1,2,3],[4,5,6]]),"f32")
表示(P["transpose"](転置(M)))
表示(P["solve"](行列([[2,0],[0,4]]),行列([[2],[8]])))
表示(P["least_squares"]([ベクトル([1]),ベクトル([1])],ベクトル([2,4])))
変数 C = P["sparse"](2,2,型変換(行列([[0,0,2],[1,1,3]]),"i32"))
表示(P["cg"](C,[0,0],0.000001,1))
表示(P["cg"](C,ベクトル([2,6]),0.0000000001,2)[0])
表示(P["sparse_residual"](C,ベクトル([1,1]),[2,6]))
表示(P["疎残差"](C,[0,1],[0,0]))
表示(P["spmv_transpose"](C,行列([[2,3]])))
変数 N = P["sparse"](2,2,[ベクトル([0,1,1]),[0,0,2],[1,1,3]])
表示(P["安定化双共役勾配法"](N,[4,6],0.0000000001,10)[0])
変数 E = P["sparse"](1,1,[])
"""
expected.extend([[[1, 2, 3], [4, 5, 6]], [1, 2], [3], [[0, 0], 0, 0, 0],
                 [1, 2], [[0, 3], 3, 3/math.sqrt(40)], [[0, -3], 3, 3], [4, 9], [1, 2]])
source += """
変数 T = P["sparse"](2,2,[[0,0,4],[0,1,1],[1,0,1],[1,1,3]])
変数 pc = P["pcg"](T,行列([[6],[7]]),0.0000000001,2)
表示(pc[0])
表示(pc[1])
表示(pc[3]<=0.0000000001)
表示(P["pcg"](T,[0,0],0.0001,1))
変数 U = P["sparse"](1,1,[[0,0,1]])
変数 big = 10000000000
変数 huge = big*big*big*big*big
変数 scale = huge*huge*huge*huge
表示(P["cg"](U,[scale],0.000001,1)[0][0]/scale)
表示(P["bicgstab"](U,[1/scale],0.000001,1)[0][0]*scale)
表示(P["pcg"](U,[1/scale],0.000001,1)[0][0]*scale)
変数 neg = P["sparse"](1,1,[[0,0,-1]])
"""
expected.extend([[1, 2], 2, "真", [[0, 0], 0, 0, 0], 1, 1, 1])
errors = [
    'P["pcg"](T,[6,7],0.0000000001,1)', 'P["pcg"](E,[1],0.1,1)',
    'P["pcg"](neg,[1],0.1,1)', 'P["pcg"](N,[4,6],0.01,10)',
    'P["前処理付き共役勾配法"](H,[1,2],0.01,10)',
    'P["cg"](C,[2,6],0.0000000001,1)', 'P["cg"](N,[4,6],0.001,10)',
    'P["bicgstab"](E,[1],0.001,10)', 'P["cg"](C,[1,1],0,10)',
    'P["cg"](C,[1],0.01,10)', 'P["sparse_residual"](C,[1],[2,6])',
    'P["sparse"](2,2,行列([[0,0.5,2]]))', 'P["sparse"](1,1,行列([[1,2]]))',
    'P["nnz"](H)', 'P["疎行列解放"](H)', 'P["sparse"](1,2,[[1,0,2]])',
    'P["inverse"]([[1,2],[2,4]])', 'P["solve"]([[1]],[1,2])',
    'P["コレスキー分解"]([[-1]])', 'P["eigh"]([[1,1],[0,1]])',
    'P["qr"]([])', 'P["特異値分解"]([[1],[2,3]])', 'P["matmul"]([[1]],A)',
    'P["eigvals"](A)', 'P["rank"]([["x"]])',
]
recovery = """
P["sparse_free"](T)
P["sparse_free"](U)
P["sparse_free"](neg)
P["sparse_free"](C)
P["sparse_free"](N)
P["sparse_free"](E)
P["rank"](A)
"""
for expr in errors:
    source += f'{expr}\n表示(P["エラー"]()!="")\n表示(P["error_info"]()[1]=="operation")\n'
    expected.extend(["真", "真"])
source += recovery + '\n表示(P["last_error"]()=="")\n'
expected.append("真")

with tempfile.TemporaryDirectory(dir=root) as tmp:
    path = Path(tmp) / "test.jp"
    path.write_text(source, encoding="utf-8")
    verify(run(path), expected)
print(f"PASS quickstart + {len(expected)} checks via {runtime}")
