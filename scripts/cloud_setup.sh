#!/usr/bin/env bash
# 云服务器环境准备 + 自检。在 rsdet/ 目录下运行：bash scripts/cloud_setup.sh
# 幂等：可以重复跑，不会重复装包（已装就跳过）。
set -uo pipefail

ok()   { printf "  \033[32m✔\033[0m %s\n" "$1"; }
bad()  { printf "  \033[31m✘\033[0m %s\n" "$1"; }
warn() { printf "  \033[33m!\033[0m %s\n" "$1"; }
head2(){ printf "\n\033[1m== %s ==\033[0m\n" "$1"; }

FAIL=0
RC_ULTRA="8.4.228"      # 必须锁死：slide_eval.py 是按这个版本的 API 写的
EXPECT_TRAIN=19639
EXPECT_VAL=6112
EXPECT_ORIG=458

# ---------------------------------------------------------------- 0. 位置
head2 "0) 工作目录"
if [ ! -d data ] || [ ! -d scripts ]; then
    bad "当前目录不是 rsdet 根目录（找不到 data/ 或 scripts/）"
    echo "     请先： cd /path/to/rsdet"
    exit 1
fi
ok "PWD = $(pwd)"
echo "     （所有 yaml 的 path 都是相对路径，必须在这个目录下运行命令）"

# ---------------------------------------------------------------- 1. GPU
head2 "1) GPU"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/  /'
else
    bad "没有 nvidia-smi —— 这台机器没有 GPU，训练会退回 CPU（慢 50 倍）"
    FAIL=1
fi

# ---------------------------------------------------------------- 2. Python
head2 "2) Python 与依赖"
if command -v python >/dev/null 2>&1; then PY=python
elif command -v python3 >/dev/null 2>&1; then PY=python3
else bad "找不到 python"; exit 1; fi
ok "$($PY -V 2>&1)"

$PY - <<'PYEOF'
import importlib, sys
need = {"torch": None, "ultralytics": None, "numpy": None, "cv2": None}
for k in need:
    try:
        m = importlib.import_module(k)
        need[k] = getattr(m, "__version__", "?")
    except Exception:
        pass
print("  已装:", {k: v for k, v in need.items() if v})
missing = [k for k, v in need.items() if v is None]
if missing:
    print("  缺失:", missing)
    sys.exit(3)
PYEOF

# 逐项装，缺什么补什么
$PY - <<'PYEOF' || {
import importlib, sys
sys.exit(0 if all(importlib.util.find_spec(k) for k in ("torch","cv2")) else 1)
PYEOF
    warn "缺 torch 或 opencv —— 正在装（torch 较大，可能要几分钟）"
    $PY -m pip install -q torch torchvision --index-url https://pypi.tuna.tsinghua.edu.cn/simple 2>/dev/null \
        || $PY -m pip install -q torch torchvision
}

# ultralytics 必须锁版本
CUR=$($PY -c "import ultralytics;print(ultralytics.__version__)" 2>/dev/null || echo "none")
if [ "$CUR" != "$RC_ULTRA" ]; then
    warn "ultralytics 当前=$CUR，目标=$RC_ULTRA，正在重装"
    $PY -m pip install -q "ultralytics==$RC_ULTRA" "numpy<2" \
        -i https://pypi.tuna.tsinghua.edu.cn/simple \
        || $PY -m pip install -q "ultralytics==$RC_ULTRA" "numpy<2"
fi

# ---------------------------------------------------------------- 3. 版本断言
head2 "3) 版本断言（这一步不过，后面全白跑）"
$PY - <<'PYEOF'
import sys
import numpy, torch, ultralytics
ok = True
if ultralytics.__version__ != "8.4.228":
    print(f"  ✘ ultralytics={ultralytics.__version__}，必须 8.4.228"); ok = False
if not numpy.__version__.startswith("1."):
    print(f"  ✘ numpy={numpy.__version__}，必须 1.x（2.x 与旧 torch 冲突）"); ok = False
print(f"  torch={torch.__version__}  cuda={torch.version.cuda}  available={torch.cuda.is_available()}")
print(f"  ultralytics={ultralytics.__version__}  numpy={numpy.__version__}")
if not torch.cuda.is_available():
    print("  ✘ CUDA 不可用"); ok = False
sys.exit(0 if ok else 4)
PYEOF
[ $? -eq 0 ] && ok "版本全部正确" || { bad "版本不对，先解决再往下走"; FAIL=1; }

# ---------------------------------------------------------------- 4. 数据完整性
head2 "4) 数据完整性（数量不对 = 传输没传完）"
check_cnt() {
    local d=$1 exp=$2 name=$3
    if [ ! -d "$d" ]; then bad "$name 目录不存在: $d"; FAIL=1; return; fi
    local n=$(find "$d" -maxdepth 1 -type f ! -name "*.cache" | wc -l)
    if [ "$n" -eq "$exp" ]; then ok "$name = $n"
    else bad "$name = $n（应为 $exp，差 $((exp-n))）→ 重传"; FAIL=1; fi
}
check_cnt data/dota_tiles/images/train $EXPECT_TRAIN "瓦片 train 图"
check_cnt data/dota_tiles/images/val   $EXPECT_VAL   "瓦片 val 图"
check_cnt data/DOTAv1/images/val       $EXPECT_ORIG  "原图 val（评测要用）"

head2 "5) yaml 与权重"
for f in data/dota_tiles.yaml data/dota_all.yaml; do
    [ -f "$f" ] && ok "$f" || { bad "$f 缺失"; FAIL=1; }
done
for f in yolov8n-obb.pt yolov8s-obb.pt; do
    [ -f "$f" ] && ok "$f ($(du -h "$f" | cut -f1))" || warn "$f 缺失 → 会从 GitHub 现下载，国内可能卡死，建议本地传上去"
done

# ---------------------------------------------------------------- 6. 路径解析冒烟
head2 "6) 数据集解析冒烟（ultralytics 能否找到图）"
$PY - <<'PYEOF'
import sys, pathlib
try:
    from ultralytics.data.utils import check_det_dataset
    d = check_det_dataset("data/dota_tiles.yaml")
    for k in ("train", "val"):
        p = pathlib.Path(d[k])
        n = len(list(p.glob("*"))) if p.exists() else 0
        print(f"  {k:5}: {p}  文件数={n}")
    sys.exit(0 if pathlib.Path(d["train"]).exists() and pathlib.Path(d["val"]).exists() else 1)
except Exception as e:
    print("  ✘", type(e).__name__, e)
    print("     常见原因：不在 rsdet/ 目录下运行；或 yaml 的 path 被改成了绝对路径")
    sys.exit(1)
PYEOF
[ $? -eq 0 ] && ok "数据集可解析" || FAIL=1

# ---------------------------------------------------------------- 结论
head2 "结论"
if [ "$FAIL" -eq 0 ]; then
    echo "  ✅ 环境就绪。下一步（按顺序）："
    echo "     1) $PY scripts/slide_eval.py --weights runs/tiles20/weights/best.pt \\"
    echo "          --mode slide --conf 0.001 --max-det 1000 --limit 5 --merge-iou 0.3"
    echo "        ↑ 用你本地已知结果的权重做“校准”：跑出来和 0.7405 接近，说明环境+数据+脚本全对"
    echo "     2) $PY scripts/bench_speed.py --models n,s --batch 16"
    echo "        ↑ 测速，决定要不要在这台机器上跑完整训练"
    echo "     3) 训练（见 docs/上云步骤.md 第 4 步）"
else
    echo "  ❌ 有未通过项，逐条修完再往下。别在环境没验完时开训练——"
    echo "     否则 40 分钟后你拿到的是一个失败，而不是一个结果。"
fi
