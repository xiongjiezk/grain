# GRAIN

Granularity-aware Cross-modal Alignment for Multimodal Sarcasm Detection.

模型使用 RoBERTa 文本特征与 ViT-B/32 图像 patch 特征，在四层双向对齐中同步更新两种模态。每层逐步加入更细的局部窗口，半径依次为 3、2、1、0；窗口在边界截断。粒度选择器加权整合跨模态信息，最终将两种模态的池化表示拼接后分类。

## 数据与配置

在 `config/config_mask.yaml` 中设置训练、验证、测试 JSONL 路径、图像目录及预训练模型路径。每行包含 `text`、`image` 和二分类 `label`（0 或 1）；图像文件名为 `<image>.jpg`。

运行环境需要 Python、PyTorch、torchvision、transformers、timm、numpy、scikit-learn、PyYAML、Pillow、tqdm、tensorboard 和 accelerate。

## 训练

```bash
bash run_train.sh config/config_mask.yaml
```

默认使用 GPU 0、1，可通过 `CUDA_VISIBLE_DEVICES` 指定设备。也可直接运行：

```bash
python main_mask.py config/config_mask.yaml
```

