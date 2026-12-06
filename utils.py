"""Classification metrics and per-epoch test evaluation for GRAIN."""
import copy
import json
import logging
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import TrainerCallback


def compute_metrics(eval_pred):
    logits = np.asarray(eval_pred.predictions)
    labels = np.asarray(eval_pred.label_ids)
    predictions = logits.argmax(axis=-1)
    metrics = {
        "main_ce": F.cross_entropy(torch.tensor(logits, dtype=torch.float32),
                                   torch.tensor(labels, dtype=torch.long)).item(),
        "main_accuracy": accuracy_score(labels, predictions),
    }
    for average in ("binary", "macro"):
        for name, fn in (("f1", f1_score), ("precision", precision_score), ("recall", recall_score)):
            metrics[f"main_{name}_{average}"] = fn(labels, predictions, average=average, zero_division=0)
    return metrics


class EpochEvaluationCallback(TrainerCallback):
    """Evaluate the test set and export predictions after every epoch."""
    def __init__(self, trainer, writer, test_dataset, output_dir):
        self.trainer = trainer
        self.writer = writer
        self.test_dataset = test_dataset
        self.output_dir = output_dir

    def on_epoch_end(self, args, state, control, **kwargs):
        saved_control = copy.copy(control)
        was_training = self.trainer.model.training
        try:
            result = self.trainer.predict(self.test_dataset, metric_key_prefix="test")
        finally:
            control.__dict__.update(saved_control.__dict__)
            self.trainer.model.train(was_training)
        if not self.trainer.is_world_process_zero():
            return
        logging.info("Epoch %.0f test metrics: %s", state.epoch, result.metrics)
        if self.writer is not None:
            for key, value in result.metrics.items():
                self.writer.add_scalar(f"test/{key}", value, state.global_step)
            self.writer.flush()
        directory = os.path.join(self.output_dir, "predictions")
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"epoch_{int(state.epoch):02d}_main.jsonl")
        with open(path, "w", encoding="utf-8") as stream:
            for idx, (logits, label) in enumerate(zip(result.predictions, result.label_ids)):
                sample = self.test_dataset.data[idx]
                pred = int(np.argmax(logits))
                record = dict(idx=idx, id=sample.get("image", idx), text=sample.get("text", ""),
                              label=int(label), pred=pred, correct=pred == int(label), logit=logits.tolist())
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
