import json
import math
import shutil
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


def verify_example(name, expected):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        script = Path(tmp) / name
        shutil.copyfile(root / "examples" / name, script)
        shutil.copyfile(plugin, Path(tmp) / Path(plugin).name)
        p = subprocess.run([runtime.as_posix(), script.as_posix()], cwd=tmp,
                           capture_output=True, encoding="utf-8", timeout=30)
        assert p.returncode == 0 and not p.stderr, (p.stdout, p.stderr)
        verify(p.stdout.splitlines(), expected)


verify_example("advanced.jp", [16/17, math.sqrt(5), [20.8, 21.6], [0, 3/math.sqrt(5)]])
verify_example("workflow.jp", [[[1, 8.4], [2, 1.4]], [[1, 10], [2, -1]], [0, 8], [9, 6]])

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
source += """
変数 design = 行列([[1,0],[1,1],[1,2]])
変数 obs = ベクトル([1,4,5])
変数 weights = ベクトル([1,2,1])
表示(P["条件数"](design))
表示(P["condition_number"](転置(行列([[3,0],[4,0],[0,2]]))))
表示(P["condition_number"]([[scale,0],[0,scale/4]]))
表示(P["condition_number"]([[-5]]))
表示(P["重み付き最小二乗"](design,obs,weights))
表示(P["weighted_least_squares"](design,obs,[scale,2*scale,scale]))
表示(P["weighted_least_squares"]([[1],[1],[1]],[1,5,900],行列([[1],[3],[0]])))
表示(P["weighted_least_squares"]([[1,1],[0,1]],[4,8],[1,0]))
表示(P["weighted_least_squares"]([[1,2]],[5],[3]))
表示(P["リッジ最小二乗"](design,obs,1))
表示(P["ridge_least_squares"]([[1,2]],[12],1))
表示(P["ridge_least_squares"]([[1,1],[2,2]],[2,4],2))
表示(P["ridge_least_squares"]([[1,1],[2,2]],[2,4],0))
表示(P["ridge_least_squares"]([[0,0]],[3],1))
表示(P["ridge_least_squares"]([[scale]],[scale],1))
表示(P["ridge_least_squares"]([[1/scale]],[scale],1))
表示(P["ridge_least_squares"]([[1]],[scale],scale))
表示(P["ridge_least_squares"]([[1/(scale*huge)]],[scale*huge],scale)[0]*scale)
表示(P["transpose"](design))
表示(obs[1]==4 and weights[1]==2)
"""
expected.extend([math.sqrt((4+math.sqrt(10))/(4-math.sqrt(10))), 2.5, 4, 1,
                 [1.5, 2], [1.5, 2], [4], [2, 2], [1, 2],
                 [1.2, 26/15], [2, 4], [5/6, 5/6], [1, 1], [0, 0], [1], [1], [1],
                 1, [[1, 1, 1], [0, 1, 2]], "真"])
source += """
変数 pcData = 転置(行列([[18,22,19,21],[16,24,20.5,19.5]]))
変数 pcOne = P["pca_fit"](pcData,1)
表示(pcOne[0])
表示(pcOne[1])
表示(pcOne[2])
表示(pcOne[3])
表示(P["pca_transform"]([[20,20],[21,22]],pcOne))
表示(P["pca_inverse"]([[0]],pcOne))
表示(P["pca_reconstruction_error"]([[18,16],[19,20.5]],pcOne))
変数 pcFull = P["主成分分析"](pcData,2)
表示(pcFull[2])
表示(絶対値(pcFull[3][0]+pcFull[3][1]-1)<0.000000000001)
表示(P["主成分逆変換"](P["主成分変換"](pcData,pcFull),pcFull))
表示(P["主成分復元誤差"](pcData,pcFull)[2]<0.000000000001)
変数 pcWide = P["pca_fit"]([[0,1,9],[2,5,9]],1)
表示(P["pca_inverse"](P["pca_transform"]([[1,3,9]],pcWide),pcWide))
変数 pcShift = P["pca_fit"]([[1000000000000],[1000000000001],[1000000000002]],1)
表示(pcShift[2])
表示(P["pca_transform"]([[1000000000004]],pcShift))
表示(P["transpose"](pcData))
"""
expected.extend([[20, 20], [[1/math.sqrt(5), 2/math.sqrt(5)]], [40/3], [16/17],
                 [[0], [math.sqrt(5)]], [[20, 20]], [0, math.sqrt(1.25)],
                 [40/3, 2.5/3], "真", [[18, 16], [22, 24], [19, 20.5], [21, 19.5]],
                 "真", [[1, 3, 9]], [1], [[3]], [[18, 22, 19, 21], [16, 24, 20.5, 19.5]]])
source += """
変数 pcOffset = P["pca_fit"]([[1000000000000,1],[1000000000001,1],[1000000000002,1]],1)
表示(P["pca_reconstruction_error"]([[1000000000001,1.25]],pcOffset))
変数 pcRepeated = P["pca_fit"]([[1,0],[-1,0],[0,1],[0,-1]],2)
表示(pcRepeated[3])
表示(P["pca_inverse"](P["pca_transform"]([[3,4]],pcRepeated),pcRepeated))
"""
expected.extend([[0.25], [0.5, 0.5], [[3, 4]]])
source += """
変数 pivotA = 行列([[0,2],[1,3]])
変数 rightSides = 転置(行列([[4,7],[8,15]]))
変数 solved = P["solve_many"](pivotA,rightSides)
表示(solved)
表示(P["複数右辺連立方程式"](pivotA,[[4],[7]]))
表示(P["solve_spd"]([[4,1],[1,3]],[[6,16],[7,15]]))
表示(P["正定値連立方程式"]([[2]],[[2,4,6]]))
表示(P["residual_many"](pivotA,solved,rightSides)[1])
表示(P["複数右辺残差"]([[1,0],[0,2],[0,0]],[[1,3],[2,2]],[[1,0],[4,0],[2,0]]))
表示(P["transpose"](rightSides))
表示(P["transpose"](pivotA))
変数 responses = [[1,5],[4,3],[5,1]]
変数 byGroup = P["least_squares_many"](design,responses)
表示(byGroup)
表示(絶対値(byGroup[1][0]-P["least_squares"](design,obs)[1])<0.000000000001)
表示(P["複数右辺最小二乗"]([[1,1],[2,2]],[[2,4],[4,8]]))
表示(P["least_squares_many"]([[0,0]],[[2,3]]))
表示(P["least_squares_many"]([[1,2]],[[5,10]]))
変数 wGroup = P["weighted_least_squares_many"](design,responses,weights)
表示(wGroup)
表示(絶対値(wGroup[0][0]-P["weighted_least_squares"](design,obs,weights)[0])<0.000000000001)
表示(P["複数右辺重み付き最小二乗"]([[1],[1]],[[1,2],[10,4]],[0,scale]))
変数 rGroup = P["ridge_least_squares_many"]([[1,2]],[[12,6]],1)
表示(rGroup)
表示(絶対値(rGroup[1][0]-P["ridge_least_squares"]([[1,2]],[12],1)[1])<0.000000000001)
表示(P["複数右辺リッジ最小二乗"]([[1,1]],[[4,8]],0))
表示(P["ridge_least_squares_many"]([[scale]],[[scale,2*scale]],1))
表示(P["residual_many"]([[1]],[[0,0]],[[scale,1/scale]])[2])
"""
expected.extend([[[1, 3], [2, 4]], [[1], [2]], [[1, 3], [2, 4]], [[1, 2, 3]], [0, 0],
                 [[[0, -3], [0, -4], [2, 0]], [2, 5], [2/math.sqrt(21), 5]],
                 [[4, 7], [8, 15]], [[0, 1], [2, 3]], [[4/3, 5], [2, -2]], "真",
                 [[1, 2], [1, 2]], [[0, 0], [0, 0]], [[1, 2], [2, 4]],
                 [[1.5, 5], [2, -2]], "真", [[10, 4]], [[2, 1], [4, 2]], "真",
                 [[2, 4], [2, 4]], [[1, 2]], [1, 1]])
errors = [
    'P["solve_many"]([[1,1],[2,2]],rightSides)', 'P["複数右辺連立方程式"](pivotA,[[1,2]])',
    'P["solve_many"](design,responses)', 'P["solve_many"](pivotA,[1,2])',
    'P["正定値連立方程式"](pivotA,rightSides)', 'P["solve_spd"]([[1,2],[2,1]],rightSides)',
    'P["residual_many"](pivotA,solved,[[1],[2]])', 'P["複数右辺残差"](design,[[1]],responses)',
    'P["least_squares_many"](design,rightSides)', 'P["複数右辺最小二乗"](design,[[1],[1,2],[3]])',
    'P["weighted_least_squares_many"](design,responses,[1,-1,1])',
    'P["複数右辺重み付き最小二乗"](design,responses,[0,0,0])',
    'P["ridge_least_squares_many"](design,responses,-0.1)',
    'P["複数右辺リッジ最小二乗"](design,responses,"0")',
    'P["pca_fit"]([[1,2]],1)', 'P["主成分分析"]([[1,2],[1,2]],1)',
    'P["pca_fit"]([[1,2],[3,4]],2)', 'P["pca_fit"](pcData,0)',
    'P["pca_fit"]([[scale],[-scale]],1)',
    'P["pca_transform"]([[1]],pcOne)', 'P["主成分逆変換"]([[1,2]],pcOne)',
    'P["pca_inverse"]([[0]],[[0],[[1]],[1],[-1]])',
    'P["主成分変換"]([[1,2]],[[0],[[1,0]],[1],[1]])',
    'P["主成分復元誤差"]([[1]],[[0],[[2]],[1],[1]])',
    'P["pca_reconstruction_error"](pcData,[])',
    'P["条件数"]([[1,2],[2,4]])', 'P["condition_number"]([[0]])',
    'P["condition_number"]([[1,0],[0,1/scale]])',
    'P["重み付き最小二乗"](design,obs,[1,2,-1])',
    'P["weighted_least_squares"](design,obs,[0,0,0])',
    'P["weighted_least_squares"](design,obs,[1,2])',
    'P["weighted_least_squares"](design,[1],weights)',
    'P["リッジ最小二乗"](design,obs,-1)', 'P["ridge_least_squares"](design,obs,"1")',
    'P["ridge_least_squares"](design,[1,2],0.01)',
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
    source += f'表示(is_null({expr}) and P["エラー"]()!="")\n表示(P["error_info"]()[1]=="operation")\n'
    expected.extend(["真", "真"])
source += recovery + '\n表示(P["last_error"]()=="")\n'
expected.append("真")

with tempfile.TemporaryDirectory(dir=root) as tmp:
    path = Path(tmp) / "test.jp"
    path.write_text(source, encoding="utf-8")
    verify(run(path), expected)
print(f"PASS linalg: {len(expected)} checks + examples including isolated advanced/workflow via {runtime}")
