# ROSE 细胞病理亚型分类

## 九路计时实验的标签层级

原实验使用三级标签，最深的路径是「恶性 → 非小细胞癌 → 亚型」。下图叶节点括号内为原实验的 `global_label`。

```mermaid
flowchart TD
    A["ROSE 细胞病理"] --> B["良性（0）"]
    A --> C["恶性"]
    C --> D["小细胞癌 SCLC（3）"]
    C --> E["非小细胞癌"]
    C --> F["其他恶性 OTHERS（5）"]
    E --> G["腺癌 LUAD（1）"]
    E --> H["鳞癌 LUSC（2）"]
    E --> I["非小细胞癌-未定型 NSCLC_NOS（4）"]
```

## 轨迹中的观察和结论

ROSE 轨迹任务从五个恶性叶节点中直接选择一个亚型。模型先看低倍概览，选取细胞丰富的区域，按需逐级放大，记录每一步看到的形态和下一步动作。高倍观察后，简要写出支持结论的图像依据，再直接输出一个亚型代码，例如 `<answer>SCLC</answer>`。

标签树用于解释原始标签和映射亚型代码。轨迹中的观察顺序由视野和图像依据决定。证据支持非小细胞癌且亚型仍无法确定时，使用 `NSCLC_NOS`。

## 数据入口

从仓库根目录运行以下命令，按九路金标准清单生成 ROSE 概览和切片清单。

```bash
.venv/bin/python scripts/rose_trajectory_pipeline.py \
    --labels outputs/rose_five_class_annotation/annotation_manifest_242.json \
    --output-dir outputs/rose_trajectory_pipeline \
    --prepare-only
```

入口沿用原训练和测试名单。正式合成使用训练切片，配置教师 API 后去掉 `--prepare-only` 即可运行。`--limit` 可限制本次送给教师的待处理训练切片数。合成和质检输出位于运行目录的 `synthesis/` 和 `export/`。

[ROSE 入口脚本](../../scripts/rose_trajectory_pipeline.py)
