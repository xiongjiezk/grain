"""Train matched weighting ablations on the main GRAIN JSONL dataset."""
import argparse
import copy
from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import yaml
from PIL import Image
from transformers import TrainingArguments, TrainerCallback
from main_mask import GrainTrainer, set_seed
from grain_data.dataset_mask import SarcasmDataset, collate_fn
from utils import compute_metrics as main_metrics
from ablation_weighting.model import WeightingModel

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_config(path, seed=None):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    base = cfg.pop('base', None)
    if base:
        parent = yaml.safe_load((path.parent/base).read_text())
        parent.update(cfg)
        cfg = parent
    if seed is not None:
        cfg['seed'] = seed
    for key in ('train_file','val_file','test_file','image_path'):
        value = Path(cfg[key]).expanduser()
        cfg[key] = str(value if value.is_absolute() else (ROOT/value).resolve())
    cfg['output_dir'] = str(ROOT/'ablation_weighting/runs'/f"{cfg['weighting_mode']}_seed{cfg['seed']}")
    return cfg


class ExperimentDataset(SarcasmDataset):
    def _transform_image(self, image_id):
        # Do not silently replace missing/corrupt images with zeros in the ablation.
        with Image.open(Path(self.image_path)/f'{image_id}.jpg') as image:
            return self.image_transform(image.convert('RGB'))


class WeightingTrainer(GrainTrainer):
    def __init__(self, *args, eval_num_workers=0, **kwargs):
        if eval_num_workers < 0:
            raise ValueError('eval_num_workers must be nonnegative')
        self.eval_num_workers = eval_num_workers
        super().__init__(*args, **kwargs)

    @contextmanager
    def _evaluation_loader_settings(self):
        # Loader settings are captured when constructed. Restore train settings
        # immediately afterwards, including when construction raises an error.
        changes = dict(dataloader_num_workers=self.eval_num_workers,
                       dataloader_persistent_workers=False)
        if self.eval_num_workers == 0:
            changes['dataloader_prefetch_factor'] = None
        saved = {key: getattr(self.args, key) for key in changes if hasattr(self.args, key)}
        try:
            for key in saved:
                setattr(self.args, key, changes[key])
            yield
        finally:
            for key, value in saved.items():
                setattr(self.args, key, value)

    def get_eval_dataloader(self, eval_dataset=None):
        with self._evaluation_loader_settings():
            return super().get_eval_dataloader(eval_dataset)

    def get_test_dataloader(self, test_dataset):
        with self._evaluation_loader_settings():
            return super().get_test_dataloader(test_dataset)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        loss, logits, labels = super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)
        if prediction_loss_only:
            return loss, None, None
        module = self.accelerator.unwrap_model(model)
        return loss, (logits, module.routing_weights()), labels


def compute_metrics(prediction):
    return main_metrics(SimpleNamespace(predictions=prediction.predictions[0], label_ids=prediction.label_ids))


def export_result(result, dataset, output, tag):
    logits, weights = result.predictions
    if len(logits) != len(dataset):
        raise ValueError('Prediction count does not match dataset')
    (output/f'{tag}_metrics.json').write_text(json.dumps(result.metrics, indent=2))
    with (output/f'{tag}_predictions.jsonl').open('w',encoding='utf-8') as stream:
        for row, scores, label, alpha in zip(dataset.data, logits, result.label_ids, weights):
            record = dict(id=row.get('id',row.get('image')),label=int(label),pred=int(scores.argmax()),
                          logits=scores.tolist(),weights=alpha.tolist())
            stream.write(json.dumps(record,ensure_ascii=False)+'\n')
    summary = dict(directions=['text_to_image','image_to_text'],radii=[3,2,1,0],
                   available_scales=[1,2,3,4],mean=weights.mean(0).tolist(),
                   std=weights.std(0).tolist())
    (output/f'{tag}_weights.json').write_text(json.dumps(summary,indent=2))


def run(cfg, eval_checkpoint=None):
    output = Path(cfg['output_dir'])
    if not eval_checkpoint and (output/'resolved_config.json').exists():
        raise FileExistsError(f'Run already exists: {output}; use a new seed or archive the old run.')
    options = dict(output_dir=str(output/'checkpoints'),seed=cfg['seed'],data_seed=cfg['seed'],
        full_determinism=True,per_device_train_batch_size=cfg['batch_size'],
        per_device_eval_batch_size=cfg['batch_size'],num_train_epochs=cfg['epochs'],
        learning_rate=cfg['lr'],weight_decay=0.05,max_grad_norm=5.0,lr_scheduler_type='constant',
        fp16=cfg['use_fp16'],eval_strategy='no' if eval_checkpoint else 'epoch',
        save_strategy='no' if eval_checkpoint else 'epoch',load_best_model_at_end=not bool(eval_checkpoint),
        save_total_limit=2,metric_for_best_model='main_f1_binary',greater_is_better=True,
        remove_unused_columns=False,label_names=['label'],ddp_find_unused_parameters=True,
        dataloader_num_workers=cfg['num_workers'],logging_steps=5,report_to=cfg.get('report_to','tensorboard'))
    for key, value in dict(warmup_ratio=0.1,save_safetensors=False,logging_dir=str(output/'logs')).items():
        if key in inspect.signature(TrainingArguments).parameters:
            options[key] = value
    args = TrainingArguments(**options)
    set_seed(cfg['seed'])
    datasets = {split: ExperimentDataset(cfg[key],roberta_model=cfg['roberta_model'],
        max_length=cfg['max_length'],image_path=cfg['image_path'],preload_images=False)
        for split,key in [('train','train_file'),('valid','val_file'),('test','test_file')]
        if not eval_checkpoint or split=='test'}
    model = WeightingModel(SimpleNamespace(**cfg),weighting_mode=cfg['weighting_mode'],
        max_length=cfg['max_length'],freeze_backbone=cfg['freeze_backbone'],
        roberta_layer=cfg['roberta_layer'],anchor_mode=cfg['anchor_mode'],
        temperature=cfg['temperature'],tau_min=cfg['selector_tau_min'])
    if eval_checkpoint:
        path = Path(eval_checkpoint)
        if path.is_dir():
            path = path/('pytorch_model.bin' if (path/'pytorch_model.bin').exists() else 'model.safetensors')
        if path.suffix=='.safetensors':
            from safetensors.torch import load_file
            state = load_file(str(path))
        else:
            state = torch.load(path,map_location='cpu',weights_only=True)
        model.load_state_dict(state,strict=True)
        del state  # Do not keep a second CPU copy of the checkpoint during inference.
    # Reset training RNG after constructing all modules and datasets.
    set_seed(cfg['seed'])
    trainer = WeightingTrainer(model=model,args=args,train_dataset=datasets.get('train'),
        eval_dataset=datasets.get('valid'),data_collator=collate_fn,compute_metrics=compute_metrics,
        eval_num_workers=cfg.get('eval_num_workers', 0))
    if trainer.is_world_process_zero():
        output.mkdir(parents=True,exist_ok=True)
        if not eval_checkpoint:
            (output/'resolved_config.json').write_text(json.dumps(cfg,indent=2))
            manifest = dict(model_sha256=digest(ROOT/'models/model_mask.py'),
                sources={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'ablation_weighting').glob('*.py')},
                datasets={key:digest(cfg[key]) for key in ('train_file','val_file','test_file')},
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                selector_parameters=sum(p.numel() for n,p in model.named_parameters() if '.selector.' in n),
                torch=torch.__version__)
            (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    def evaluate(tag):
        result = trainer.predict(datasets['test'],metric_key_prefix='test')
        # predict() returns metrics but does not log them like evaluate().
        trainer.log(dict(result.metrics))
        if trainer.is_world_process_zero():
            print(f'[{tag}] TEST METRICS: {json.dumps(result.metrics, ensure_ascii=False)}', flush=True)
            export_result(result,datasets['test'],output,tag)
        return result
    class Callback(TrainerCallback):
        def on_epoch_end(self,args,state,control,**kwargs):
            saved = copy.copy(control); was_training = trainer.model.training
            try:
                evaluate(f'epoch_{int(state.epoch):02d}')
            finally:
                control.__dict__.update(saved.__dict__)
                trainer.model.train(was_training)
    trainer.add_callback(Callback())
    if not eval_checkpoint:
        trainer.train()
        trainer.save_model(str(output/'best_model'))
    result = evaluate('checkpoint' if eval_checkpoint else 'best_valid')
    if trainer.is_world_process_zero():
        (output/('evaluation.json' if eval_checkpoint else 'selection.json')).write_text(json.dumps(dict(
            checkpoint=str(eval_checkpoint or trainer.state.best_model_checkpoint),
            best_validation_f1=trainer.state.best_metric,metrics=result.metrics),indent=2))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--eval-checkpoint')
    args = parser.parse_args()
    run(load_config(args.config,args.seed),args.eval_checkpoint)


if __name__=='__main__':main()
