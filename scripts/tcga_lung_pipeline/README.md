# TCGA LUAD / LUSC 轨迹数据管线

这套管线将 TCGA 肺癌 `.svs` 切片转换成多轮 OpenSlide 轨迹、SFT / RL 数据和离线审校页。划分以 TCGA Barcode 前 12 位为患者 ID。同一患者的肿瘤片和正常片共用 split。Stage 2 只合成训练集的 LUAD 和 LUSC，`normal` 可在 Stage 1 的 `tumor_vs_normal` 模式中作为负样本。

本批 TCGA 肺癌切片的筛选规则、起始层设置和复现命令见 [实验记录](EXPERIMENT_START_LEVEL.md)。

## 服务器运行（基础直通版，跳过 UNI2-h）

在仓库根目录使用 Python 3.10+，先安装系统 OpenSlide 库（Ubuntu 包 `libopenslide0`）。直接走 `Step 0 → Step 2 → Step 3 → Step 4` 即可零 GPU 跑通基础管线：

```bash
pip install -e '.[test]' openai

export TCGA_SLIDES=/data/tcga-lung
export TCGA_RUN=/data/tcga-lung-annotations
export OPENAI_BASE_URL=https://teacher.example/v1
export OPENAI_MODEL=gpt-astra
# Export OPENAI_API_KEY from the server's credential store.

python3 scripts/tcga_lung_pipeline/step0_prepare_manifest.py \
    --input-dir "$TCGA_SLIDES" \
    --output-dir "$TCGA_RUN/manifest" \
    --val-fraction 0.1 --test-fraction 0.1 --workers 8

python3 scripts/tcga_lung_pipeline/step2_synthesize_trajectories.py \
    --manifest "$TCGA_RUN/manifest/manifest.json" \
    --output-dir "$TCGA_RUN/synthesis" \
    --tool-mode text --timeout 120 \
    --workers 4 --max-attempts 3 --max-turns 10 --max-crop-side 2048

python3 scripts/tcga_lung_pipeline/step3_qc_and_export.py \
    --manifest "$TCGA_RUN/manifest/manifest.json" \
    --trajectory-dir "$TCGA_RUN/synthesis" \
    --output-dir "$TCGA_RUN/export"

python3 scripts/tcga_lung_pipeline/step4_render_review_html.py \
    --trajectory-dir "$TCGA_RUN/synthesis" \
    --qc-summary "$TCGA_RUN/export/qc_summary.json" \
    --output "$TCGA_RUN/review.html" --samples 40
```

### 可选增强：加入 Stage 1（`UNI2-h` 空间锚点）

如需启用肿瘤区域锚点辅助与防蒙对空间质检，再安装 PyTorch / `timm` / `huggingface_hub` 并登录 Hugging Face 账号（`hf auth login`），额外运行 Stage 1，并在 Stage 2 / 3 传入 `--anchors "$TCGA_RUN/anchors/roi_anchors.json"`：

```bash
pip install 'timm>=1.0.3' huggingface_hub

python3 scripts/tcga_lung_pipeline/step1_uni2_roi_anchors.py \
    --manifest "$TCGA_RUN/manifest/manifest.json" \
    --output-dir "$TCGA_RUN/anchors" \
    --mode tumor_vs_normal --target-mag 10 --folds 5
```

### 输入和运行选项

- **Stage 0** 从 `LUAD/`、`LUSC/`、`normal/` 递归扫描，或用 `--labels labels.csv` / `--labels labels.json` 读取 `filename,label` 记录。可用 `slide_path` 或 `file_path` 指定相对输入目录的路径，也可用 `barcode` 提供文件名里缺失的 TCGA Barcode。`--dx-only` 保留含 `-DX` 的诊断片，若正常片为 `-TS` 等类型，对应的 Stage 1 命令使用 `--mode luad_vs_lusc`。缓存包含干净概览、教师坐标网格和同尺寸 Otsu 掩码。自动概览从最粗的 OpenSlide 层生成，默认长边最多 1536 像素。
- 标签表可通过可选的整数列 `overview_level` 为每张切片指定起始层。OpenSlide 从 Level 0 编号，从 Level 2 起步可以两次逐级放大到 Level 0。概览图按 `--overview-side` 缩放，实际显示倍率记录在 `overview_effective_mag`。
- **Stage 1** 按物理倍率采样组织前景，缓存 UNI2-h 特征。ABMIL 在 Train 内做患者分组交叉拟合，每张训练片的锚点由未见过该患者的折模型评分。`--target-mag 20` 可切换到 20×。锚点是模型估计的候选区，可作为教师定位提示和空间质检依据。
- **Stage 2** 可跳过 Stage 1，并省略 Stage 2 和 Stage 3 的 `--anchors` 参数。教师收到网格概览及可选的中性候选编号，落盘概览引用干净图。每张片的 `trajectory_with_returns.json` 按工具执行顺序记录视野，`output_patch` 是该次调用返回的视野，回溯时 `return_view` 保留离开前的视野以兼容旧字段。失败调用的反馈留在教师会话中。重复执行按 `slide_id` 跳过完成样本。`synthesis_summary.json` 记录本次结果、耗时和 token 用量。可用 `--enable-reference-fallback` 对自主采样失败的切片进行参考引导，也可附加 `--reference-reports reports.json`，格式为 `{"slide_id": "English report text"}` 的映射。报告仅用于参考引导的教师请求。
- **Stage 3** 输出 `tcga_lung_sft.jsonl`、`tcga_lung_rl.jsonl`、`dataset_info.json` 和含切片及逐步指标的 `qc_summary.json`。提供锚点时，SFT 需至少有一张 Level 0 或 1 裁图命中对应切片的肿瘤锚点。默认从 Train 中挑出 SFT 未使用的肿瘤片进入 RL，`--rl-all-train` 扩展到全部 Train 肿瘤片。`--blind-filter-results` 接收 `slide_id` 到低倍预测的 JSON 映射或含 `slide_id,prediction` 字段的 JSONL，排除低倍已经答对的 RL 样本。
- **Stage 4** 使用随机种子抽样，将带编号的概览、裁图、回溯、工具参数、英文依据和 QC 结果嵌入单个 HTML。可直接离线打开 `review.html`。

## 用参考标签重跑失败样本

对已完成 Step 2 和 Step 3 的批次，可重跑合成汇总中标记为 `no_correct_trajectory` 的训练切片。教师从第一轮起收到 manifest 的 LUAD / LUSC 标签，用它寻找对应的形态证据。训练消息只包含图像、裁图操作和依据，导出的 `source` 字段标记为 `reference_guided`。

```bash
python scripts/tcga_lung_pipeline/retry_failed_with_reference.py \
    --manifest "$TCGA_RUN/manifest/manifest.json" \
    --original-run "$TCGA_RUN" \
    --output-dir "${TCGA_RUN}_reference_retry"
```

使用与 Step 2 相同的教师 API 环境变量。新目录保存失败切片的 `retry_manifest.json`、重跑轨迹、质检和数据导出。离线 `batch_comparison.html` 从两批通过质检的轨迹中分别随机抽样，默认各 15 条，随机种子为 42。

## 复用现有数据构建器

`export/` 中的 SFT 文件可直接用数据集名 `tcga_lung_sft` 在 LLaMA-Factory 加载，也可运行现有构建器生成 SFT slide registry。RL 构建器会按 `patient_id` 将导出的 Train 题库再切出训练和内部验证子集，Step 0 的 Val / Test 继续保留在 manifest。运行 RL 构建需至少两个训练患者。

```bash
python3 scripts/build_sft.py \
    --input "$TCGA_RUN/export/tcga_lung_sft.jsonl" \
    --output "$TCGA_RUN/sft/sft.jsonl" \
    --media-dir "$TCGA_RUN/manifest/slides"

python3 scripts/build_rl.py \
    --input "$TCGA_RUN/export/tcga_lung_rl.jsonl" \
    --output-dir "$TCGA_RUN/rl" \
    --media-dir "$TCGA_RUN/manifest/slides"

pytest -q
```
