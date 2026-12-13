"""解压 DOTAv1.zip 到 data/，顺便校验结构。

用法：
    F:\\anaconda\\envs\\DL\\python.exe scripts\\unzip_dota.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZIP = ROOT / "data" / "DOTAv1.zip"
DST = ROOT / "data"

if not ZIP.exists():
    raise SystemExit(f"[x] 找不到 {ZIP}")

size_mb = ZIP.stat().st_size / 1048576
print(f"[zip] {ZIP.name}  {size_mb:.0f} MB")

with zipfile.ZipFile(ZIP) as z:
    bad = z.testzip()
    if bad:
        raise SystemExit(f"[x] 压缩包损坏，坏在 {bad}")
    print("[zip] 完整性校验通过")
    z.extractall(DST)

root = DST / "DOTAv1"
if not (root / "images").exists():
    raise SystemExit(f"[x] 解压后找不到 {root / 'images'}，检查压缩包内容")

for split in ("train", "val", "test"):
    d = root / "images" / split
    n = len(list(d.glob("*"))) if d.exists() else 0
    print(f"  images/{split:<6} {n} 张")

print(f"\n[done] 数据集在 {root}")
print("下一步：python scripts\\make_subset.py --all")
