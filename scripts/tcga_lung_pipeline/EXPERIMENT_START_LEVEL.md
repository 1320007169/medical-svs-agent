# TCGA 肺癌轨迹合成起始层实验

## 数据与起始层

- 数据来自 `/data5/gx/TCGA_lung`。仅纳入 `.svs` 文件，以 `tcga_lung_svs_labels.csv` 的 `binary_label=tumor` 和 `malignant_subtype` 确定恶性样本及 LUAD / LUSC 亚型。纳入原发与复发肿瘤，未启用 `--dx-only`。
- 先用 OpenSlide 保留 `level_count >= 3` 的切片。逐层以扫描物镜倍率除以 `level_downsamples[level]` 计算原生倍率。缺失物镜倍率时沿用 Step 0 的 MPP 回退规则。本批候选切片均有 20× 或 40× 的物镜倍率。
- 起始层同时满足原生倍率 `>= 1.24` 和 `level >= 2`（放宽 `0.01×` 容差以避免 OpenSlide 下采样浮点取整误杀名义 `1.25×` 的切片）。符合条件时选编号最大的一层，使轨迹从最粗的合格视野起步。Level 2 包含 Level 2、1、0 三个可用层，可以执行 `2 → 1 → 0` 两次逐级放大。若按 `level > 2` 执行，则本批只有一张切片符合。
- 此前严格使用 `>= 1.25` 时，有 195 张边界切片因 OpenSlide 下采样系数微小浮点偏差导致 Level 2 原生倍率介于 `1.249286×` 和 `1.249985×` 而被误过滤；改为 `>= 1.24` 后可完整回收这 195 张切片（需在服务器上重跑下方筛选脚本与 Step 0 更新 manifest）。
- Step 0 从标签表的 `overview_level` 指定层生成概览图、坐标网格和组织掩码，概览长边上限为 1536 像素。低于 1.24× 的 `overview_effective_mag` 可由概览缩放造成，筛选使用缩放前的原生层倍率。Step 2 的提示列出起始层及更细的层，裁图工具每次只能放大一级。
- Step 0 按患者分层划分，随机种子为 42，验证集和测试集各按 10% 的患者比例划分。Step 2 使用其中的训练切片。

## 数据统计

2,167 张 SVS 中有 1,576 张恶性切片，其中 1,504 张具有至少三层。应用起始层条件后，保留 1,309 张切片，涉及 901 位患者。

| 亚型 | Level 2 起始 | Level 3 起始 | 合计 |
|---|---:|---:|---:|
| LUAD | 730 | 1 | 731 |
| LUSC | 578 | 0 | 578 |
| 合计 | 1,308 | 1 | 1,309 |

Step 0 已生成全部 1,309 张切片的概览和掩码。训练集 1,053 张（723 位患者），验证集 130 张（89 位患者），测试集 126 张（89 位患者）。逐条核对起始层和倍率后，实际概览的有效倍率范围为 0.422× 至 4.270×，其中 479 张缩放后低于 1.25×。

## 复现

在仓库根目录运行。实测使用 OpenSlide 4.0.0 和 openslide-python 1.4.2，依赖安装见[管线 README](README.md)。

```bash
export TCGA_SLIDES="${TCGA_SLIDES:-/data5/gx/TCGA_lung}"
export TCGA_RUN="${TCGA_RUN:-outputs/tcga_lung_malignant_levels_ge3}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

python - <<'PY'
import csv
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openslide import OpenSlide
from scripts.tcga_lung_pipeline.step0_prepare_manifest import _number

root = Path(os.environ["TCGA_SLIDES"]).resolve()
output = Path(os.environ["TCGA_RUN"])
output.mkdir(parents=True, exist_ok=True)
with (root / "tcga_lung_svs_labels.csv").open(encoding="utf-8-sig", newline="") as handle:
    tumor_rows = [row for row in csv.DictReader(handle) if row["binary_label"] == "tumor"]

def select(row):
    path = root / row["svs_path"]
    if path.suffix.lower() != ".svs":
        return None
    with OpenSlide(path) as slide:
        properties = slide.properties
        objective = _number(properties.get("openslide.objective-power"))
        mpp_x = _number(properties.get("openslide.mpp-x"))
        mpp_y = _number(properties.get("openslide.mpp-y"))
        base_mag = objective or 10 / (mpp_x or mpp_y or 0.25)
        for level in range(slide.level_count - 1, 1, -1):
            magnification = base_mag / slide.level_downsamples[level]
            if magnification >= 1.24:
                return {
                    "slide_path": str(path),
                    "label": row["malignant_subtype"],
                    "overview_level": level,
                    "level_count": slide.level_count,
                    "overview_magnification": magnification,
                }

with ThreadPoolExecutor(max_workers=8) as executor:
    selected = [row for row in executor.map(select, tumor_rows) if row is not None]
fields = ["slide_path", "label", "overview_level", "level_count", "overview_magnification"]
with (output / "priority_labels_start_mag_ge1p24.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(selected)
PY

python scripts/tcga_lung_pipeline/step0_prepare_manifest.py \
    --input-dir "$TCGA_SLIDES" \
    --labels "$TCGA_RUN/priority_labels_start_mag_ge1p24.csv" \
    --output-dir "$TCGA_RUN/manifest_start_mag_ge1p24" \
    --overview-side 1536 --seed 42 --val-fraction 0.1 --test-fraction 0.1 --workers 12
```

如果已有本次筛选产出的标签表，可以直接运行上面的 Step 0 命令。生成的 `manifest_start_mag_ge1p25/manifest.json` 可作为 Step 2 的输入。本次筛选还保留了 `overview_level_audit.csv` 和 `overview_level_summary.json`，用于核对全部 1,504 张候选切片的倍率与筛选结果。
