"""Run with python -m debias.train --config debias/config.yaml."""
import argparse
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace
import yaml
from debias.data import load_splits, write_prepared, check_images

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT/'debias/config.yaml'))
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--check-images', action='store_true')
    parser.add_argument('--eval-checkpoint')
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    cfg = yaml.safe_load(config_path.read_text())
    for key in ('data_dir','image_path','output_dir'):
        path = Path(cfg[key]).expanduser()
        cfg[key] = str((config_path.parent/path).resolve()) if not path.is_absolute() else str(path)
    if not Path(cfg['output_dir']).is_relative_to(ROOT/'debias'):
        raise ValueError('output_dir must be inside grain/debias/')
    splits, manifest = load_splits(cfg['data_dir'])
    if args.check_images or not args.prepare_only:
        check_images(splits, cfg['image_path'])
    main_process = int(os.environ.get('RANK', '0')) == 0
    output = Path(cfg['output_dir'])
    if main_process:
        write_prepared(splits, manifest, output/'prepared')
        (output/'resolved_config.json').write_text(json.dumps(cfg, indent=2))
        print(json.dumps(manifest['splits'], indent=2), flush=True)
    if args.prepare_only:
        return

    import torch
    from transformers import TrainingArguments, TrainerCallback
    from main_mask import GrainTrainer, set_seed
    from models.model_mask import GrainSarcasmModel
    from grain_data.dataset_mask import collate_fn
    from utils import compute_metrics
    from debias.dataset import CleanDataset
    set_seed(cfg['seed'])
    model_args = SimpleNamespace(**cfg)
    datasets = {name: CleanDataset(rows, cfg['roberta_model'], cfg['image_path'], cfg['max_length'])
                for name, rows in splits.items() if not args.eval_checkpoint or name in ('test','ood')}
    model = GrainSarcasmModel(model_args, max_length=cfg['max_length'],
        freeze_backbone=cfg['freeze_backbone'],roberta_layer=cfg['roberta_layer'],
        tau_min=cfg['selector_tau_min'],anchor_mode=cfg['anchor_mode'])
    if args.eval_checkpoint:
        checkpoint = Path(args.eval_checkpoint)
        if checkpoint.is_dir():
            checkpoint = checkpoint / ('pytorch_model.bin' if (checkpoint/'pytorch_model.bin').exists() else 'model.safetensors')
        if checkpoint.suffix == '.safetensors':
            from safetensors.torch import load_file
            state = load_file(str(checkpoint))
        else:
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(state, strict=True)
    training_options = dict(output_dir=str(output/'checkpoints'),
        seed=cfg['seed'],data_seed=cfg['seed'],full_determinism=True,
        per_device_train_batch_size=cfg['batch_size'],per_device_eval_batch_size=cfg['batch_size'],
        num_train_epochs=cfg['epochs'],learning_rate=cfg['lr'],weight_decay=0.05,
        max_grad_norm=5.0,warmup_ratio=0.1,lr_scheduler_type='constant',fp16=cfg['use_fp16'],
        eval_strategy='no' if args.eval_checkpoint else 'epoch',
        save_strategy='no' if args.eval_checkpoint else 'epoch',save_total_limit=2,
        load_best_model_at_end=not bool(args.eval_checkpoint),metric_for_best_model='main_f1_binary',
        greater_is_better=True,save_safetensors=False,remove_unused_columns=False,label_names=['label'],
        dataloader_num_workers=cfg['num_workers'],ddp_find_unused_parameters=True,
        logging_dir=str(output/'logs'),logging_steps=5,report_to='tensorboard')
    # Transformers 5 removed these legacy options; constant scheduling needs no warmup.
    supported = inspect.signature(TrainingArguments).parameters
    for key in ('warmup_ratio', 'save_safetensors', 'logging_dir'):
        if key not in supported:
            training_options.pop(key)
    training_args = TrainingArguments(**training_options)
    trainer = GrainTrainer(model=model,args=training_args,train_dataset=datasets.get('train'),
        eval_dataset=datasets.get('valid'),compute_metrics=compute_metrics,data_collator=collate_fn)

    def evaluate(tag):
        metrics = {}
        for split in ('test','ood'):
            prediction = trainer.predict(datasets[split],metric_key_prefix=split)
            metrics[split] = prediction.metrics
            if trainer.is_world_process_zero():
                directory = output/'predictions'
                directory.mkdir(exist_ok=True)
                with (directory/f'{tag}_{split}.jsonl').open('w',encoding='utf-8') as stream:
                    for row, logits, label in zip(splits[split], prediction.predictions, prediction.label_ids):
                        stream.write(json.dumps(dict(row, pred=int(logits.argmax()), logits=logits.tolist()),ensure_ascii=False)+'\n')
        if trainer.is_world_process_zero():
            (output/f'{tag}_metrics.json').write_text(json.dumps(metrics,indent=2))
            print(tag, json.dumps(metrics),flush=True)
        return metrics

    class EvaluationCallback(TrainerCallback):
        def on_epoch_end(self,args,state,control,**kwargs):
            saved = copy.copy(control)
            was_training = trainer.model.training
            try:
                evaluate(f'epoch_{int(state.epoch):02d}')
            finally:
                control.__dict__.update(saved.__dict__)
                trainer.model.train(was_training)
    trainer.add_callback(EvaluationCallback())
    if not args.eval_checkpoint:
        trainer.train()
        trainer.save_model(str(output/'best_model'))
    evaluate('checkpoint' if args.eval_checkpoint else 'best_valid')
    if trainer.is_world_process_zero():
        provenance = dict(best_checkpoint=trainer.state.best_model_checkpoint,
            evaluated_checkpoint=args.eval_checkpoint or str(output/'best_model'),
            model_sha256=hashlib.sha256((ROOT/'models/model_mask.py').read_bytes()).hexdigest(),
            torch=torch.__version__)
        (output/'run_manifest.json').write_text(json.dumps(provenance,indent=2))


if __name__ == '__main__':
    main()
