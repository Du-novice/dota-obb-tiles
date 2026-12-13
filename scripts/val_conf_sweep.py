"""置信度阈值扫描：用现有 best.pt 重新验证，不训练。

目的：验证"高 P 低 R 的类（roundabout / baseball_diamond / helicopter）
是不是被过高的 conf 阈值压住了"。

只改 conf 一个变量，imgsz / max_det 全部保持不变，保证可比。

用法：
    F:\\anaconda\\envs\\DL\\python.exe scripts\\val_conf_sweep.py
"""
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "runs" / "sub10_n" / "weights" / "best.pt"
DATA = ROOT / "data" / "dota_all.yaml"
CONFS = [0.25, 0.10, 0.05]

if not WEIGHTS.exists():
    raise SystemExit(f"[x] 找不到权重 {WEIGHTS}")

rows = []
for conf in CONFS:
    print("\n" + "=" * 60)
    print(f"[conf={conf}] 开始验证")
    print("=" * 60)
    model = YOLO(str(WEIGHTS))
    r = model.val(
        data=str(DATA),
        imgsz=640,
        batch=4,
        workers=0,
        conf=conf,
        max_det=300,      # 固定，只改 conf，保证单变量
        plots=False,
        verbose=False,
        project=str(ROOT / "runs"),
        name=f"val_conf{int(conf * 100):02d}",
        exist_ok=True,
    )
    d = r.results_dict
    p = d["metrics/precision(B)"]
    rc = d["metrics/recall(B)"]
    m50 = d["metrics/mAP50(B)"]
    m95 = d["metrics/mAP50-95(B)"]
    print(f"[conf={conf}] P={p:.4f}  R={rc:.4f}  mAP50={m50:.4f}  mAP50-95={m95:.4f}")
    rows.append({"conf": conf, "P": round(p, 4), "R": round(rc, 4),
                 "mAP50": round(m50, 4), "mAP50_95": round(m95, 4)})

out = ROOT / "runs" / "conf_sweep.json"
out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

print("\n" + "=" * 60)
print(f"{'conf':>6} {'P':>8} {'R':>8} {'mAP50':>8} {'mAP50-95':>9}")
for r in rows:
    print(f"{r['conf']:>6.2f} {r['P']:>8.4f} {r['R']:>8.4f} {r['mAP50']:>8.4f} {r['mAP50_95']:>9.4f}")
print("=" * 60)
print(f"结果已存 {out}")
