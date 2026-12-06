# !/usr/bin/python
# -*- coding: utf-8 -*-
# @author: xiongjie <xiongjiezk@163.com>
# @date: 2025/6/19


import torch
from torch.utils.data import Dataset
import json
import os
from PIL import Image  # 加在文件顶部
import random
import numpy as np
from transformers import RobertaTokenizer
from torchvision import transforms
import time
import logging
from tqdm import tqdm
import concurrent.futures




MAX_WORKERS = 16


def _is_main_process() -> bool:
    return int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))) == 0


def _load_image(item, image_path_root):
    image_id = item['image']
    image_path = os.path.join(image_path_root, f"{image_id}.jpg")
    try:
        image_pil = Image.open(image_path).convert("RGB")
        return image_id, image_pil
    except Exception as e:
        print(f"❌ Failed to load image {image_path}: {e}")
        return image_id, None

class SarcasmDataset(Dataset):
    def __init__(self, jsonl_path, roberta_model='roberta-base', max_length=128, preload_images=None,
                 image_path='/home/xiongjie/data/msd/data/dataset_image/'):
        start_time = time.time()
        with open(jsonl_path, encoding="utf-8") as stream:
            self.data = [json.loads(line) for line in stream if line.strip()]
        logging.info(f"load json data done, cost {time.time() - start_time:.3f}s, length: {len(self.data)}")
        start_time = time.time()

        # 文本分词器
        self.text_tokenizer = RobertaTokenizer.from_pretrained(roberta_model)

        # 图像预处理：timm ViT 需要 ImageNet 归一化
        self.image_transform = transforms.Compose([
            transforms.Resize([224,224]),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        logging.info(f"load tokenizer done, cost {time.time() - start_time:.3f}s")
        start_time = time.time()

        self.max_length = max_length
        
        self.image_path = image_path

        if preload_images is None:
            preload_images = int(os.environ.get("WORLD_SIZE", "1")) <= 1
        self.preload_images = preload_images
        self.image_cache = {}

        if self.preload_images:
            if _is_main_process():
                logging.info("Preloading images into memory...")
            self.image_cache = self._preload_images()
            if _is_main_process():
                logging.info(
                    f"Preloaded {len(self.image_cache)} images into memory. "
                    f"cost {time.time() - start_time:.3f}s"
                )
        elif _is_main_process():
            logging.info("On-demand image loading enabled (preload disabled for multi-GPU memory safety).")

    def _preload_images(self):
        cache = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(_load_image, item, self.image_path): item
                for item in self.data
            }

            progress = concurrent.futures.as_completed(futures)
            if _is_main_process():
                progress = tqdm(progress, total=len(self.data), desc="Preloading images")

            for future in progress:
                image_id, image_pil = future.result()
                if image_pil is not None:
                    cache[image_id] = image_pil

        return cache

    def _load_image_from_disk(self, image_id):
        image_path = os.path.join(self.image_path, f"{image_id}.jpg")
        return Image.open(image_path).convert("RGB")

    def _transform_image(self, image_id):
        try:
            if self.preload_images:
                image = self.image_cache[image_id]
            else:
                image = self._load_image_from_disk(image_id)
            image_tensor = self.image_transform(image)
            if not self.preload_images:
                image.close()
            return image_tensor
        except Exception as e:
            print(f"Failed to load image {image_id}: {e}")
            return torch.zeros(3, 224, 224)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        
        item = self.data[idx]
        image_tensor = self._transform_image(item["image"])

        text_tok = self.text_tokenizer(item['text'], truncation=True, padding='max_length',
                              max_length=self.max_length, return_tensors='pt')

        return {
            "image": image_tensor,
            "text_input_ids": text_tok["input_ids"].squeeze(0),
            "text_attention_mask": text_tok["attention_mask"].squeeze(0),
            "label": torch.tensor(int(item["label"]), dtype=torch.long),
            "text": item["text"],
            "image_id": item["image"],
        }


def collate_fn(batch):
    batch_out = {}
    keys = batch[0].keys()
    for key in keys:
        value = batch[0][key]
        if isinstance(value, torch.Tensor):
            batch_out[key] = torch.stack([x[key] for x in batch])
    return batch_out

