# !/usr/bin/python
# -*- coding: utf-8 -*-
# @author: xiongjie <xiongjiezk@163.com>
# @date: 2025/6/19
import random
import time

import os
os.environ.setdefault("USE_TF", "0")

import numpy as np
import yaml

import torch

from transformers import Trainer, TrainingArguments
from grain_data.dataset_mask import SarcasmDataset, collate_fn
from models.model_mask import GrainSarcasmModel
from utils import compute_metrics, EpochEvaluationCallback
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, RandomSampler, DistributedSampler

from transformers import HfArgumentParser
from dataclasses import dataclass, field
from torch.optim import AdamW
from typing import Any, Dict, List, Literal, Optional, Tuple, Union
import logging
import sys
import os

from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_info()
hf_logging.enable_default_handler()
hf_logging.enable_explicit_format()

import logging

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,  # ✅ VERY IMPORTANT
)
logging.getLogger("transformers.trainer").setLevel(logging.WARNING)
logging.getLogger("transformers").setLevel(logging.WARNING)


def _is_main_process() -> bool:
    return int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))) == 0


class GrainTrainer(Trainer):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.step_losses = {}

    def create_optimizer(self):
        if hasattr(self.model, 'module'):
            model = self.model.module
        else:
            model = self.model

        # backbone（encoder 内）原则上冻结；若解冻则给单独的低学习率
        encoder = getattr(model, "encoder", None)
        encoder_ids = set(id(p) for p in encoder.parameters()) if encoder is not None else set()

        trainable = [p for p in model.parameters() if p.requires_grad]
        base_params = [p for p in trainable if id(p) not in encoder_ids]
        enc_params = [p for p in trainable if id(p) in encoder_ids]

        optimizer_grouped_parameters = []
        if enc_params:
            optimizer_grouped_parameters.append({"params": enc_params, "lr": model.model_args.backbone_lr})
        if base_params:
            optimizer_grouped_parameters.append({"params": base_params})
        else:
            # 兜底：全无可训练参数时退回模型全体参数
            optimizer_grouped_parameters.append({"params": model.parameters()})

        if len(optimizer_grouped_parameters) > 1:
            logging.info("************use specific learning rate !!!!!****************")
        self.optimizer = AdamW(optimizer_grouped_parameters, lr=self.args.learning_rate, weight_decay=0.05)
        logging.info(
            "Optimizer initialized: base_lr=%s, groups=%s",
            self.args.learning_rate,
            [
                {"lr": group["lr"], "params": sum(p.numel() for p in group["params"] if p.requires_grad)}
                for group in self.optimizer.param_groups
            ],
        )
        return self.optimizer

    def prediction_step(
        self,
        model: torch.nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[List[str]] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return main classifier logits and cross-entropy loss."""
        inputs = self._prepare_inputs(inputs)
        labels = inputs.get("label") if "label" in inputs else inputs.get("labels")
        labels = labels.detach() if torch.is_tensor(labels) else labels

        with torch.no_grad(), self.compute_loss_context_manager():
            outputs = model(**inputs)

        loss = None
        if isinstance(outputs, dict) and outputs.get("loss") is not None:
            loss = outputs["loss"].detach()
        elif isinstance(outputs, tuple) and len(outputs) > 0 and torch.is_tensor(outputs[0]):
            loss = outputs[0].detach()

        if prediction_loss_only:
            return loss, None, None

        logits = outputs["logits"].detach()
        return loss, logits, labels

    def _reset_step_state(self):
        """评估/预测前清空训练阶段残留的 step-level 日志。

        评估循环走 prediction_step，不会更新 step_losses；
        若不清理，log() 会把「最后一个训练 batch」的值带进 eval 日志，
        造成 eval_main_loss ≈ 8e-06 之类的误导性指标。
        """
        self.step_losses = {}
        self.latest_logs = {}

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval", **gen_kwargs):
        self._reset_step_state()
        return super().evaluate(
            eval_dataset=eval_dataset,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
            **gen_kwargs,
        )

    def predict(self, test_dataset, ignore_keys=None, metric_key_prefix="test", **gen_kwargs):
        self._reset_step_state()
        return super().predict(
            test_dataset,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
            **gen_kwargs,
        )

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, **kwargs)
        self.latest_logs = {}
        def _scalar_for_log(v):
            if v is None:
                return None
            if torch.is_tensor(v):
                return v.detach().float().mean().item() if v.numel() > 1 else v.detach().cpu().item()
            if isinstance(v, (float, int, bool)):
                return float(v)
            return None

        def _vec_scalars(prefix, v):
            """把 [L] 向量拆成 prefix_l0..prefix_l{L-1} 的独立标量键。

            TensorBoard 的 add_scalar 只接受数值；字符串会被丢弃（见
            integration_utils.py 的 warning），所以逐粒度拆成独立标量曲线。
            """
            if v is None:
                return {}
            if torch.is_tensor(v):
                v = v.detach().float().cpu().numpy()
            return {f"{prefix}_l{i}": float(x) for i, x in enumerate(np.asarray(v).reshape(-1))}

        # 记录我们关心的 step 级指标（统一加 step_ 前缀，
        # 与完整 test/val 集上重算的 *_ce 指标严格区分）
        self.step_losses = {}
        for key in (
            "loss",
            "main_loss",
            "selector_entropy",
            "anchor_drift",
            "span_selector_entropy",
            "tau",
        ):
            if key not in outputs or outputs[key] is None:
                continue
            val = _scalar_for_log(outputs[key])
            if val is not None:
                self.step_losses[f"step_{key}"] = val

        # 粒度选择监控：每个粒度一个标量（step_selector_mean_l0~l3 等）
        if "selector_alpha" in outputs and outputs["selector_alpha"] is not None:
            mean_p = outputs["selector_alpha"].detach().mean(dim=0)
            self.step_losses.update(_vec_scalars("step_selector_mean", mean_p))
        # 文本侧堆栈粒度选择监控：各文本窗口粒度使用占比（step_span_selector_mean_l0~l2）
        if "span_selector_alpha" in outputs and outputs["span_selector_alpha"] is not None:
            span_alpha = outputs["span_selector_alpha"].detach().mean(dim=0)
            self.step_losses.update(_vec_scalars("step_span_selector_mean", span_alpha))
        if "scope_usage" in outputs and outputs["scope_usage"] is not None:
            self.step_losses.update(_vec_scalars("step_scope_usage", outputs["scope_usage"]))

        if self.args.world_size <= 1:
            loss = loss.squeeze()  # 单卡时做 squeeze，避免 tr_loss += tr_loss_step 报错

        return (loss, outputs) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        if _is_main_process() and "learning_rate" in logs:
            logging.info(
                "train step=%s epoch=%s lr=%s loss=%s grad_norm=%s",
                logs.get("step", self.state.global_step), logs.get("epoch"),
                logs.get("learning_rate"), logs.get("loss"), logs.get("grad_norm"),
            )
        if self.step_losses:
            logs.update(self.step_losses)
            # 清空，准备下一批
            self.step_losses = {}
        formatted_logs = {}
        for key, value in logs.items():
            if isinstance(value, float):
                formatted_logs[key] = float(f"{value:.6f}")
            else:
                formatted_logs[key] = value
        super().log(formatted_logs, *args, **kwargs)

    def training_step(self, model, inputs, *args, **kwargs):
        module = model.module if hasattr(model, "module") else model
        if _is_main_process() and self.state.global_step == 0:
            logging.info("trainable parameters: %s", sum(p.numel() for p in module.parameters() if p.requires_grad))
        if hasattr(module, "set_step"):
            module.set_step(
                self.state.global_step,
                self.state.max_steps,
            )
        return super().training_step(model, inputs, *args, **kwargs)

@dataclass
class ModelConfig:
    train_file: str = field(default='data/train.jsonl')
    val_file: str = field(default='data/val.jsonl')
    test_file: str = field(default='data/test.jsonl')
    image_path: str = field(default='data/images')
    output_dir: str = field(default='./output')
    roberta_model: str = field(default='roberta-base')
    vit_model: str = field(default='vit_base_patch32_224')
    roberta_layer: int = field(default=1)
    selector_tau_min: float = field(default=0.5)
    anchor_mode: str = field(default="hard")
    max_length: int = field(default=128)
    batch_size: int = field(default=8)
    lr: float = field(default=2e-5)
    backbone_lr: float = field(default=1e-6)
    epochs: int = field(default=5)
    logging_dir: str = field(default='./logs')
    use_fp16: bool = field(default=False)
    seed: int = field(default=42)
    test_only: bool = field(default=False)
    eval_checkpoint: Optional[str] = field(default=None)
    freeze_backbone: bool = field(default=True)


def load_yaml_config(yaml_path: str):
    with open(yaml_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    # 兼容旧配置文件：router_tau_min -> selector_tau_min
    if "router_tau_min" in config_dict and "selector_tau_min" not in config_dict:
        config_dict["selector_tau_min"] = config_dict.pop("router_tau_min")
    return ModelConfig(**config_dict)


def load_model_checkpoint(model, checkpoint_path: str):
    ckpt_file = checkpoint_path
    if os.path.isdir(checkpoint_path):
        ckpt_file = os.path.join(checkpoint_path, "pytorch_model.bin")
    if not os.path.exists(ckpt_file):
        raise FileNotFoundError(f"checkpoint file not found: {ckpt_file}")

    state_dict = torch.load(ckpt_file, map_location="cpu")
    load_result = model.load_state_dict(state_dict, strict=True)
    if load_result.missing_keys:
        logging.warning(f"Missing keys when loading checkpoint: {load_result.missing_keys[:10]}")
    if load_result.unexpected_keys:
        logging.warning(f"Unexpected keys when loading checkpoint: {load_result.unexpected_keys[:10]}")
    logging.info(f"Loaded checkpoint from: {ckpt_file}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    start_time = time.time()

    if len(sys.argv) == 2 and sys.argv[1].endswith(".yaml"):
        logging.info(f"load config file: {sys.argv[1]}")
        model_args = load_yaml_config(sys.argv[1])
    else:
        parser = HfArgumentParser(ModelConfig)
        model_args = parser.parse_args_into_dataclasses()[0]

    model_name = GrainSarcasmModel.__module__.split(".")[-1]
    model_args.output_dir = os.path.join(model_args.output_dir, model_name)
    os.makedirs(model_args.output_dir, exist_ok=True)

    if _is_main_process():
        os.makedirs(model_args.logging_dir, exist_ok=True)
        log_path = os.path.join(model_args.logging_dir, "train.log")
        file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
                datefmt="%m/%d/%Y %H:%M:%S",
            )
        )
        logging.getLogger().addHandler(file_handler)
        logging.info(f"Resolved output_dir: {model_args.output_dir}")

    logging.info(f"load model args done, cost {time.time() - start_time:.3f}s, args list: \n {model_args}")
    start_time = time.time()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    dataloader_num_workers = 4 if world_size > 1 else 16
    dataloader_prefetch_factor = 2 if world_size > 1 else 8
    if world_size > 1 and _is_main_process():
        logging.info(
            f"Multi-GPU detected (world_size={world_size}): "
            f"disable image preload, dataloader_num_workers={dataloader_num_workers}"
        )

    train_seed = model_args.seed
    training_args = TrainingArguments(
        seed=train_seed,
        data_seed=train_seed,
        full_determinism=True,
        output_dir=model_args.output_dir,
        eval_strategy="epoch",
        save_strategy="no",
        save_total_limit=2,
        load_best_model_at_end=False,
        learning_rate=model_args.lr,
        per_device_train_batch_size=model_args.batch_size,
        per_device_eval_batch_size=model_args.batch_size,
        num_train_epochs=model_args.epochs,
        logging_dir=model_args.logging_dir,
        logging_strategy="steps",
        logging_first_step=True,
        log_level="info",
        disable_tqdm=True,
        logging_steps=5,
        report_to="tensorboard" if _is_main_process() else "none",
        fp16=model_args.use_fp16,
        metric_for_best_model="main_f1_binary",
        greater_is_better=True,
        save_safetensors=False,
        dataloader_num_workers=dataloader_num_workers,
        dataloader_prefetch_factor=dataloader_prefetch_factor,
        dataloader_pin_memory=True,
        max_grad_norm=5.0,
        weight_decay=0.05,
        warmup_ratio=0.1,
        lr_scheduler_type="constant",
        remove_unused_columns=False,
        label_names=["label"],
        ddp_find_unused_parameters=True,
    )

    set_seed(training_args.seed)

    train_set = val_set = None
    if not model_args.test_only:
        train_set = SarcasmDataset(
            model_args.train_file,
            roberta_model=model_args.roberta_model,
            max_length=model_args.max_length,
            image_path=model_args.image_path,
        )
        val_set = SarcasmDataset(
            model_args.val_file,
            roberta_model=model_args.roberta_model,
            max_length=model_args.max_length,
            image_path=model_args.image_path,
        )
    test_set = SarcasmDataset(
        model_args.test_file,
        roberta_model=model_args.roberta_model,
        max_length=model_args.max_length,
        image_path=model_args.image_path,
    )

    logging.info(f"load dataset done, cost {time.time() - start_time:.3f}s")
    start_time = time.time()

    model = GrainSarcasmModel(
        model_args,
        max_length=model_args.max_length,
        freeze_backbone=model_args.freeze_backbone,
        roberta_layer=model_args.roberta_layer,
        tau_min=model_args.selector_tau_min,
        anchor_mode=model_args.anchor_mode,
    )

    logging.info(f"load model done, cost {time.time() - start_time:.3f}s")
    start_time = time.time()

    if _is_main_process():
        # 诊断：打印有效模型配置与各模块可训练参数量。
        # 用于核对"不同版本模型"是否真的不同（如两个 run 的参数量一致，
        # 说明实际加载的是同一个变体）。
        module_counts = {
            name: int(sum(p.numel() for p in mod.parameters() if p.requires_grad))
            for name, mod in model.named_children()
            if sum(p.numel() for p in mod.parameters() if p.requires_grad) > 0
        }
        logging.info(
            "Model diagnostic: roberta_layer=%s freeze_backbone=%s selector_tau_min=%s anchor_mode=%s trainable=%d modules=%s",
            getattr(model, "roberta_layer", None),
            getattr(model, "freeze_backbone", None),
            getattr(model, "tau_min", None),
            getattr(model, "anchor_mode", None),
            int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            module_counts,
        )

    trainer = GrainTrainer(
        model=model,
        args=training_args,
        train_dataset=train_set,
        eval_dataset=val_set,
        compute_metrics=compute_metrics,
        data_collator=collate_fn,
    )

    writer = SummaryWriter(f"{model_args.logging_dir}/grain") if _is_main_process() else None
    trainer.add_callback(EpochEvaluationCallback(trainer, writer, test_set, model_args.output_dir))

    logging.info(f"trainer start, cost {time.time() - start_time:.3f}s")

    if model_args.test_only:
        checkpoint_path = model_args.eval_checkpoint or f"{model_args.output_dir}/best_model"
        load_model_checkpoint(model, checkpoint_path)
        test_metrics = trainer.evaluate(eval_dataset=test_set, metric_key_prefix="test")
        if _is_main_process():
            logging.info(f"Test-only evaluation results: {test_metrics}")
    else:
        trainer.train()

        # best_model_path = f"{model_args.output_dir}/best_model"
        # trainer.save_model(best_model_path)
        if _is_main_process():
            logging.info(f"Best model not saved.")
            # logging.info(f"Best model saved to {best_model_path}")

    if writer is not None:
        writer.close()


if __name__ == '__main__':
    main()