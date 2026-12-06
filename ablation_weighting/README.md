# Granularity weighting ablation

本目录隔离实现审稿人要求的粒度权重消融。直接继承当前主模型，只替换各层、各方向的 `cross.selector`，不修改主干文件。

| 配置 | 实验 | 权重 | 选择器噪声 |
|---|---|---|---|
| uniform.yaml | A | 固定 1/K | 无 |
| static.yaml | B | 每层、每方向独立学习 logits，softmax(logits / tau) | 无 |
| dynamic.yaml | C | 原动态 MLP，softmax(MLP(ctx) / tau) | 无 |
| gumbel.yaml | C-original | 完整保留原选择器 | 训练用 Gumbel；评估关闭 |

B、C 和原版均采用相同的温度退火 10 → 0.5。A 不受温度影响。候选半径依次为 3、2、1、0，四层分别开放前 1、2、3、4 个候选。B 共 20 个 logits，第一层单候选的 logit 不影响输出。B 的权重在训练及评估时均不读取输入内容，所有样本共用；其锚点和注意力仍与输入有关。

模型仍使用当前主干的双向同步精修、拼接 GELU 分类头、单次跨模态残差 dropout、冻结参数的 RoBERTa 第一层和 ViT。未修改编码器 train/eval 策略或其他正则化。

## 公平对照

四组都先构建完整主模型再替换 selector。相同 seed 的公共参数初值相同，C 与 C-original 的 MLP 初值也相同。静态 logits 初始化为零（初始等权）；训练前重新设置随机种子。Gumbel 版本会额外消耗随机数，因此不宣称四组整个训练过程具有逐操作相同的随机噪声。

所有组共享数据、优化器和超参数，按验证集 binary F1 选 checkpoint。保留每轮测试评估，但最终比较 `best_valid_metrics.json`，不选择测试集峰值。静态向量与动态 MLP 的参数量不同，manifest 会记录参数数目；这一实验隔离全局偏好与输入条件化选择，不宣称严格控制了所有容量因素。

## 配置

先编辑 `configs/base.yaml` 中数据、图像、RoBERTa 路径。四个变体配置均继承该文件，避免超参数意外漂移。数据为主实验 JSONL，字段 `image`、`text`、`label`；相对数据路径以 grain 根目录为基准。默认 batch size 128 为每 GPU 的大小，保持各组 GPU 数相同。

输出固定在 `ablation_weighting/runs/<mode>_seed<seed>/`。已有训练记录时拒绝覆盖；重跑同一 seed 前请自行归档旧目录。图像缺失或损坏直接报错。

## 运行

从 grain 根目录执行，使用主模型的 Python 环境。

```bash
# 在物理 2 号 GPU 上跑 B
CUDA_VISIBLE_DEVICES=2 bash ablation_weighting/run_train.sh \
  ablation_weighting/configs/static.yaml --seed 42

# 顺序运行四组，三个配对 seed（失败即停止）
set -e
for seed in 42 43 44; do
  for mode in uniform static dynamic gumbel; do
    CUDA_VISIBLE_DEVICES=2 bash ablation_weighting/run_train.sh \
      "ablation_weighting/configs/${mode}.yaml" --seed "$seed"
  done
done

# 两卡运行示例
CUDA_VISIBLE_DEVICES=0,1 bash ablation_weighting/run_train.sh \
  ablation_weighting/configs/dynamic.yaml --seed 42

# 无 launcher 的单进程入口
CUDA_VISIBLE_DEVICES=2 python -m ablation_weighting.train \
  --config ablation_weighting/configs/gumbel.yaml --seed 42

# 重载验证集最佳模型；mode 和模型配置必须与该 checkpoint 一致
CUDA_VISIBLE_DEVICES=2 python -m ablation_weighting.train \
  --config ablation_weighting/configs/static.yaml --seed 42 \
  --eval-checkpoint ablation_weighting/runs/static_seed42/best_model

# 汇总各组均值、样本标准差、同 seed 差值（单位：F1 百分点）
python -m ablation_weighting.summarize
```

脚本前台运行。默认使用 0、1 两卡，也可设置 `CUDA_VISIBLE_DEVICES`。不要同时在相同 mode/seed 输出目录启动多个任务。不同组比较时保持设备数量及有效 batch size 一致。

## 输出与解读

- `resolved_config.json`：完整配置。
- `manifest.json`：主模型和适配源码指纹、数据指纹、参数量。
- `epoch_XX_metrics.json`：每轮测试指标。
- `best_model/`：验证集最佳模型，支持 bin/safetensors。
- `selection.json`：最佳验证集指标及 checkpoint 来源。
- `best_valid_metrics.json`：正式比较的测试指标（0–1）。
- `best_valid_predictions.jsonl`：每条样本 ID、标签、预测、logits 和各层权重。
- `best_valid_weights.json`：各层各方向的权重均值、标准差。
- `checkpoint_*`：独立重载评估结果。

权重数组为 `[方向, 层, 粒度]`，方向顺序 `text_to_image, image_to_text`；未开放的粒度补 0，不要将这些位置当作可选粒度。统计在 eval 模式进行，无 Gumbel 或 dropout 噪声。B 的同层同方向权重应跨样本一致（浮点统计可能有微小误差）。C 的权重变化只能说明输入依赖，性能优势仍需由 C−B 证明。

汇总报告 B−A、C−B 和 C-original−C 的同 seed 差值，只配对双方都存在的 seed。每组不足两个 seed 时标准差为 null。请保证汇总目录中的数据划分和公共配置一致。

## 验证

```bash
python -m unittest discover -s ablation_weighting/tests -v
```

覆盖静态输入独立性与可训练性、动态无噪声、公共初始化一致性、原版 Gumbel 等价性、双向梯度、权重形状、四组训练/保存/重载/预测导出。测试使用 CPU 合成数据及小型替代编码器，不下载预训练权重，也不代表完成真实数据训练。

## 评估日志与内存设置

每轮测试会在 rank 0 终端输出 `[epoch_XX] TEST METRICS: ...`，同时调用 Trainer 日志接口写入 TensorBoard，并继续保存原有 JSON 指标和预测。训练完成后的测试标记为 `[best_valid]`，独立重载评估标记为 `[checkpoint]`。

`num_workers: 4` 只用于训练。新增 `eval_num_workers: 0` 控制验证和测试：默认在各 rank 主进程读取数据，不创建评估 worker，也不启用 worker 预取或持久化。这避免训练后创建 DataLoader 时 fork 大内存进程导致 `OSError: [Errno 12] Cannot allocate memory` 的路径。旧配置未指定该项时也默认使用 0。评估可能稍慢，但不改变模型或数据划分。

如果训练已完成，只在最终评估阶段报错，先确认 `runs/uniform_seed42/best_model/` 包含权重文件。同步修复后的代码后可单卡补评估，无需重训：

```bash
CUDA_VISIBLE_DEVICES=2 bash ablation_weighting/run_train.sh \
  ablation_weighting/configs/uniform.yaml --seed 42 \
  --eval-checkpoint ablation_weighting/runs/uniform_seed42/best_model
```

结果输出为 `checkpoint_metrics.json`、`checkpoint_predictions.jsonl`、`checkpoint_weights.json`。这不会覆盖此前每轮结果；汇总脚本默认读取 `best_valid_metrics.json`，独立评估的结果需在确认 checkpoint 来源后单独纳入报告。请使用实际实验 seed。
