# GRAIN on DMSD-CL clean data

本目录独立适配 DMSD-CL 的去偏数据，直接导入主仓库当前的 `GrainSarcasmModel`、`GrainTrainer` 与分类指标；不复制或修改主干模型。当前模型包含拼接分类、GELU 和单次跨模态残差 dropout。

## 数据协议

`data_dir` 指向 DMSD-CL 的 **data 目录**，其中必须同时包含 `clean_data/` 和 `train_id.txt`、`valid_id.txt`、`test_id.txt`、`ood_id.txt`。不重新随机划分。

| 划分 | 样本数 | label=0 | label=1 |
|---|---:|---:|---:|
| train | 19635 | 11026 | 8609 |
| valid | 2410 | 1451 | 959 |
| clean test | 2409 | 1450 | 959 |
| OOD | 400 | 242 | 158 |

- `train.txt` 含 29040 行，但只按官方 `train_id.txt` 取训练样本，并保留 ID 文件顺序。
- train 使用最后一列标签；valid/test 同样使用最后一列，与 baseline 的 `util.py` 一致。valid/test 倒数第二列与最后一列分别有 87/144 条不一致，不应误用旧标签。
- train/valid/test 用 `ast.literal_eval` 解码原始列表，保留文本内容；不采用 baseline 的按空格拆分、手工截断字符串方式。
- OOD 文本未加引号，按第一个和最后一个逗号拆分，保留文本内部逗号。样本 ID 为 `o123...`，图像对应 `123....jpg`。
- OOD 的 400 张图像均出现在 clean test 中，与训练、验证图像无交集；两套测试结果分别报告，不合并计算指标。
- `opposite.txt` 是 baseline 的反事实训练增强数据，`clean_image_text.txt` 是图像文字资源；本实验不使用它们，也不引入 DMSD-CL 的对比损失或文本增强。这是 **GRAIN 在其 clean/OOD 划分上的实验**，不是 DMSD-CL 方法复现。
- 图像缺失或损坏会报错，不会用零图像替代，也不会静默删除样本。

## 配置与运行

先修改 `debias/config.yaml` 的 `data_dir`、`image_path`、`roberta_model`。数据、图像和输出目录的相对路径以 YAML 所在目录为基准；`roberta_model` 使用绝对本地路径或 HuggingFace 模型 ID。图像文件名应为 `<image_id>.jpg`。

以下命令从 grain 根目录执行，使用与主模型相同的 Python 依赖。

```bash
# 解析全部官方划分、核对标签，并输出 JSONL 和数据指纹；不加载模型
python -m debias.train --config debias/config.yaml --prepare-only

# 同时核对所有图像是否存在
python -m debias.train --config debias/config.yaml --prepare-only --check-images

# 默认 GPU 0、1；前台运行
bash debias/run_train.sh debias/config.yaml

# 单 GPU
CUDA_VISIBLE_DEVICES=0 bash debias/run_train.sh debias/config.yaml

# 单独评估已保存的模型；配置须与训练时模型设置一致
python -m debias.train --config debias/config.yaml \
  --eval-checkpoint debias/runs/clean_seed42/best_model
```

默认 batch_size=128 是每个进程的 batch size，两卡有效 batch size 为 256。其余训练超参数沿用主版本：15 epochs、5e-5、AdamW weight decay 0.05、constant LR、梯度裁剪 5.0、FP16、冻结编码器、RoBERTa 前一层。

每轮评估 valid、clean test、OOD；按 **valid binary F1** 保存并加载最佳 checkpoint。训练结束后，再用该 checkpoint 评估 test/OOD。每轮的测试指标用于观察，不用于选择最佳模型。与主入口相比，保存及最终选择逻辑仅在本实验目录实现。

若切换 seed 或配置，使用新的 `output_dir`，避免覆盖已有结果。所有输出要求位于 `debias/` 内。

## 输出

默认在 `debias/runs/clean_seed42/`：

- `prepared/*.jsonl`：四套已适配数据。
- `prepared/manifest.json`：来源文件 SHA-256、类别计数及划分交集。
- `resolved_config.json`：解析后的实验配置。
- `epoch_XX_metrics.json`：每轮 test/OOD 指标（0–1 小数，乘 100 得百分数）。
- `best_valid_metrics.json`：验证集最佳模型的最终 test/OOD 指标。
- `predictions/*_test.jsonl`、`*_ood.jsonl`：样本 ID、原文本、标签、预测和 logits。
- `checkpoints/`、`best_model/`：训练 checkpoint 和最终选定模型。
- `run_manifest.json`：模型源码指纹和 checkpoint 来源。

指标包括 accuracy，以及 binary/macro precision、recall、F1。不同 Transformers 版本可能保存为 `pytorch_model.bin` 或 `model.safetensors`；独立评估入口支持两者。TensorBoard 日志位于运行输出目录内。

## 检查

```bash
python -m unittest discover -s debias/tests -v
```

测试覆盖官方数据格式、标签列、OOD 图像映射、缺图报错，以及使用小型替代编码器和合成图像的训练、验证选优、两套测试集预测导出和 checkpoint 重载。真实数据已完成解析核验；这些测试不代表已完成真实 GPU 训练。
