# DOTA 遥感旋转目标检测 · 切片训练 + 滑窗推理

> 一句话：**模型看不清不是参数没调好，是图片在进网络前就被缩小到看不清了。**
> 不缩，改成切块看——原图口径 mAP50 从 **0.4539** 涨到 **0.7505**，且涨的正好是预测会涨的那几类。

本仓库只放**代码、文档与结果记录**（约 300 KB）。数据集与权重不入库，见下文「数据与权重」。

---

## 1. 结果（全部为**原图口径**，458 张 val 原图，同一套滑窗与去重）

| 实验 | 输入方式 | 模型 | batch | mAP50 | mAP50-95 | P | R |
|---|---|---|---|---|---|---|---|
| baseline | 整图缩到 640 | yolov8n-obb | 4 | 0.4539 | 0.3382 | 0.679 | 0.437 |
| tiles20 | 640 瓦片训练 + 滑窗拼接 | yolov8n-obb | 4 | 0.7286 | 0.5433 | 0.714 | 0.728 |
| tiles20 + merge0.3 | 同上，跨窗口去重收紧到 0.3 | yolov8n-obb | 4 | 0.7405 | 0.5475 | 0.7415 | 0.730 |
| cloud_n | 同上（云上 3090 重跑对照） | yolov8n-obb | 16 | 0.7480 | 0.5558 | 0.7567 | 0.7367 |
| cloud_s | 同上 | yolov8s-obb | 16 | **0.7505** | **0.5721** | **0.7787** | 0.7258 |

**关键读法：**

- 收益的 **88% 来自"切不切片"，不是"训多久"**：2 epoch → 18 epoch 只涨 0.032，而整图 → 切片涨了 0.28。
- **n → s（3.7 倍算力）只换来 mAP50 +0.0025**，但 mAP50-95 **+0.0163**、P **+0.0220**、检出框 **−32%**。即大模型买到的不是"找得更多"，而是"框画得更准"。**容量已不是瓶颈，输入方式才是。**
- 瓦片验证集上的 0.758 之类数字**不能对外引用**：瓦片间标注重复 2.17 倍（62615 vs 原图 28853），口径天然偏高。

---

## 2. 方法

```
原图 (800~4000px)
   └─ 切片 tile=640 / overlap=160(scride 480) / trunc / min-keep-ratio 0.3 / min-area 16px²
        └─ 训练 yolov8n-obb / yolov8s-obb @ imgsz 640, 18 ep
             └─ 推理：同一套滑窗切原图 → 逐窗推理 → 跨窗口合并(merge-iou) → 原图坐标
                  └─ 原图口径评测（ultralytics 指标实现，conf 0.001 保留完整 PR 曲线）
```

**为什么是这个顺序**：整图推理的最大问题不是模型小，而是目标在缩放时被压成几个像素（实测压缩 3~21 倍）。切片把"尺度崩塌"这件事从输入侧消掉了，所以 88% 的收益来自输入改造，而不是模型或超参。

---

## 3. 目录

```
scripts/
  make_tiles.py        切片（trunc/keep 两种裁切策略，丢弃 iof<0.3 的残片）
  train_obb.py         训练封装（固定 seed / 关闭 AMP 之外的随机性）
  slide_eval.py        滑窗推理 + 跨窗口合并 + 原图口径评测（支持 whole / slide / both）
  make_compare_table.py 从评测 JSON 出对比表，自动校验"图数是否同口径"
  fp_breakdown.py      虚警四桶分解（同类重复 / 跨类重叠 / 巨框 / 孤立虚警）
  val_conf_sweep.py    阈值扫描
  gt_size_stats.py     统计 GT 尺寸分布（判断"是不是小目标问题"的第一步）
  bench_speed.py       新机器测速探针（只用于"能不能跑"，不用于预测时长）
  cloud_setup.sh       云上 6 项环境自检（版本断言 + 数据完整性计数）
docs/
  新手导读.md           10 个概念 + 15 行实验表 + 11 问自测（先读这个）
  代码与实验逻辑.md      逐脚本、逐实验的推理链与排除过程
  云上对比_一页看懂.md    n vs s 横向对比与"被追问时怎么答"
  今日复盘_上云全过程.md  每条命令在验什么、判据是什么
experiments.csv        15 条实验记录（含失败与负结果）
log.md                 按时间的过程日志（含被系统重启中断的那次）
runs/slide_eval/*.json 各实验的评测原始结果（含逐类 AP）
runs/cloud_*/          云端两次训练的 results.csv 与 args.yaml（条件对齐的证据）
```

---

## 4. 复现

```bash
# 0) 环境：ultralytics==8.4.228, torch 2.x+cu12x, numpy<2
pip install ultralytics==8.4.228 "numpy<2"

# 1) 切瓦片（数据放 data/DOTAv1/{images,labels}/{train,val}）
python scripts/make_tiles.py --src data/DOTAv1 --dst data/dota_tiles --tile 640 --overlap 160

# 2) 训练（瓦片口径）
python scripts/train_obb.py --model yolov8n-obb.pt --data data/dota_tiles.yaml \
    --epochs 18 --batch 4 --imgsz 640 --max-det 300 --workers 8 --name tiles20

# 3) 滑窗推理 + 原图口径评测
python scripts/slide_eval.py --weights runs/tiles20/weights/best.pt --mode slide \
    --conf 0.001 --max-det 1000 --merge-iou 0.3 --out runs/slide_eval/tiles20_merge30.json

# 4) 出对比表（会自动校验各行是否同口径）
python scripts/make_compare_table.py --add tiles20_merge30=runs/slide_eval/tiles20_merge30.json
```

**两个容易踩的坑（已写进脚本注释）：**

1. `conf` 必须开到极低（0.001）。算 AP 要完整 PR 曲线，用 0.25 会把曲线尾巴截掉，AP 虚高。
2. 所有数字**只在同一口径内可比**。官方 `val`（multi_label=True）、自建整图、滑窗拼接是三把不同的尺子，混排即失效。

---

## 5. 数据与权重

- **DOTA v1.0** 需自行申请下载：<https://captain-whu.github.io/DOTA/>。本仓库**不包含任何 DOTA 图像或标注**（版权与许可归原作者）。
- 权重（`best.pt`，13 MB/个）不入库；如需，可在 Release 中另行提供，或按上面命令自行训练（单卡 3090 约 30~37 分钟 / 18 epoch）。
- 目录约定：`data/DOTAv1/images/{train,val}`、`data/DOTAv1/labels/{train,val}`；瓦片由 `make_tiles.py` 生成到 `data/dota_tiles/`。

---

## 6. 已知局限

- 虚警成因分解显示，部署阈值下 **97.8% 是孤立虚警**，任何 NMS / 后处理都碰不到——这条路的天花板只有 P +0.005。真实的降虚警必须动训练侧（背景负样本、难负样本、TAL 参数）。
- 切片口径下模型容量已不是瓶颈，继续加参数（n→s→m）收益在噪声量级。
- 单数据集、单划分（DOTA val），未做跨数据集泛化验证。
- 15 类里小样本类（如 helicopter，val 仅 73 个实例）的逐类 AP 波动可达 ±0.2，**不可单独引用**。

---

## 7. 记录

- `experiments.csv`：15 条，含 5 条负结果（阈值扫描无效、NMS/TTA 无效、虚警后处理到顶）
- `log.md`：按时间的过程日志，含一次被 Windows Update 凌晨重启打断的训练
- `docs/`：面向"能讲清为什么"的文档，不是教程
