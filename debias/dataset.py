"""Use GRAIN tokenization/preprocessing, fail on absent or corrupt images."""
from pathlib import Path
from PIL import Image
from transformers import RobertaTokenizer
from torchvision import transforms
from grain_data.dataset_mask import SarcasmDataset


class CleanDataset(SarcasmDataset):
    def __init__(self, rows, roberta_model, image_path, max_length=100):
        self.data = rows
        self.max_length = max_length
        self.image_path = image_path
        self.text_tokenizer = RobertaTokenizer.from_pretrained(roberta_model)
        self.image_transform = transforms.Compose([
            transforms.Resize([224,224]), transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])])

    def _transform_image(self, image_id):
        path = Path(self.image_path) / f'{image_id}.jpg'
        with Image.open(path) as image:
            return self.image_transform(image.convert('RGB'))
