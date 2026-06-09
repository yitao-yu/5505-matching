import random
from collections import defaultdict

import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

import config


def load_captions(split_file, caption_file):
    with open(split_file) as f:
        split_imgs = set(line.strip() for line in f if line.strip())
    img_to_captions = defaultdict(list)
    with open(caption_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if "\t" not in line:
                continue
            img_cap, caption = line.split("\t", 1)
            img_name = img_cap.split("#")[0]
            if img_name in split_imgs:
                img_to_captions[img_name].append(caption.strip())
    return list(img_to_captions.items())


class Flickr8kTrainDataset(Dataset):
    def __init__(self, split_file=config.TRAIN_SPLIT, caption_file=config.CAPTION_FILE):
        self.data = load_captions(split_file, caption_file)
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name, captions = self.data[idx]
        img = Image.open(f"{config.IMAGE_DIR}/{img_name}").convert("RGB")
        img = self.transform(img)
        caption = random.choice(captions)
        return img, caption


class Flickr8kEvalDataset(Dataset):
    def __init__(self, split_file=config.VAL_SPLIT, caption_file=config.CAPTION_FILE):
        self.data = load_captions(split_file, caption_file)
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name, captions = self.data[idx]
        img = Image.open(f"{config.IMAGE_DIR}/{img_name}").convert("RGB")
        img = self.transform(img)
        return img, captions


def collate_train(batch):
    images = torch.stack([item[0] for item in batch])
    captions = [item[1] for item in batch]
    return images, captions


def collate_eval(batch):
    images = torch.stack([item[0] for item in batch])
    all_captions = [item[1] for item in batch]
    return images, all_captions
