# preprocess_and_split.py
import os, sys
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

import random
from PIL import Image
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import transforms

from utils.data_preprocessing import resize_and_pad, VaeDataset, transform, vae_dataloader
from src.config import Config

Config = Config()

# ----------------------------
# 1️⃣ Paths
# ----------------------------
raw_dir = Config.SOURCE_DATA_DIR  # folder with original images
clean_dir = Config.CLEAN_DATA_DIR   # folder to save preprocessed images
os.makedirs(clean_dir, exist_ok=True)

# Split files
train_file = Config.VAE_TRAIN_SPLIT_FILE
val_file = Config.VAE_TEST_SPLIT_FILE

# ----------------------------
# 2️⃣ Preprocess Images
# ----------------------------
print("Preprocessing images...")
for fname in os.listdir(raw_dir):
    if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
        img_path = os.path.join(raw_dir, fname)
        img = Image.open(img_path).convert('L')
        img = resize_and_pad(img)
        save_path = os.path.join(clean_dir, fname)
        img.save(save_path)

print(f"Preprocessed {len(os.listdir(clean_dir))} images.")

# ----------------------------
# 4️⃣ Create Train/Validation Split
# ----------------------------
images = [os.path.join(clean_dir, f) for f in os.listdir(clean_dir)]
random.shuffle(images)
split_idx = int(0.85 * len(images))
train_imgs = images[:split_idx]
val_imgs = images[split_idx:]

with open(train_file, 'w') as f:
    f.writelines([img+'\n' for img in train_imgs])

with open(val_file, 'w') as f:
    f.writelines([img+'\n' for img in val_imgs])

print(f"Train: {len(train_imgs)} images, Val: {len(val_imgs)} images")
print(f"Split files created: {train_file}, {val_file}")

# ----------------------------
# 5️⃣ Test DataLoader
# ----------------------------
print("Testing DataLoader...")
train_loader = vae_dataloader(clean_dir, batch_size=8)
for batch in train_loader:
    print(f"Batch shape: {batch.shape}")  # [8, 1, 64, 256]
    break

print("Preprocessing and split completed successfully!")
