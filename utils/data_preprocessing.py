# src/data_preprocessing.py
import os, sys
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)



import random
from PIL import Image
import torchvision.transforms.functional as TF
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from src.config import Config
import torch

Config = Config()

# ----------------------------
# 1️⃣ Image resizing and padding
# ----------------------------
def resize_and_pad(image, target_height=Config.IMG_HEIGHT, target_width=Config.IMG_WIDTH):
    """
    Resize image to target height keeping aspect ratio, then pad width to target width.
    Center padding applied if necessary.
    """
    w, h = image.size
    new_w = int(w * (target_height / h))
    image = image.resize((new_w, target_height), Image.BILINEAR)

    pad_w = target_width - new_w
    if pad_w > 0:
        left = pad_w // 2
        right = pad_w - left
        image = TF.pad(image, padding=(left, 0, right, 0), fill=0)
    else:
        image = image.resize((target_width, target_height), Image.BILINEAR)

    return image

# ----------------------------
# 2️⃣ Custom augmentation for training
# ----------------------------
class RandomCaptchaAugment:
    """Applies random augmentation to captcha images for better generalization."""
    def __call__(self, img):
        # Random rotation
        angle = random.uniform(-10, 10)
        img = TF.rotate(img, angle)

        # Random horizontal shift (translation)
        max_shift = 5
        x_shift = random.randint(-max_shift, max_shift)
        img = TF.affine(img, angle=0, translate=(x_shift, 0), scale=1.0, shear=0)

        # Convert to tensor and add small Gaussian noise
        img_tensor = TF.to_tensor(img)
        noise = torch.randn_like(img_tensor) * 0.02
        img_tensor = torch.clamp(img_tensor + noise, 0., 1.)

        # Normalize to [-1,1]
        img_tensor = img_tensor * 2 - 1
        return img_tensor

class VaeDataset(Dataset):
    """Reads image paths from a split file (train/test) or directly from a folder."""
    def __init__(self, path, transform=None):
        self.transform = transform

        if os.path.isdir(path):  # if folder, collect all images
            self.image_paths = [os.path.join(path, f)
                                for f in os.listdir(path)
                                if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        elif os.path.isfile(path):  # if split file, read lines
            with open(path, 'r') as f:
                self.image_paths = [line.strip() for line in f.readlines()]
        else:
            raise ValueError(f"Path {path} is not a folder or file")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('L')
        except Exception as e:
            print(f"[WARNING] Failed to load {img_path}: {e}")
            return torch.zeros(1, Config.IMG_HEIGHT, Config.IMG_WIDTH)

        image = resize_and_pad(image)

        if self.transform:
            image = self.transform(image)
        else:
            # Ensure tensor output if transform is None
            image = transforms.ToTensor()(image)
            image = transforms.Normalize((0.5,), (0.5,))(image)

        return image

# ----------------------------
# 4️⃣ Helper function: vae_dataloader
# ----------------------------
def vae_dataloader(split_file, batch_size=Config.BATCH_SIZE, shuffle=True, augment=False):
    """
    Returns a DataLoader for any given split file (train/test).
    augment=True applies online augmentation (training only)
    """
    if augment:
        transform = RandomCaptchaAugment()
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
    dataset = VaeDataset(split_file, transform=transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True
    )

# ----------------------------
# 5️⃣ Full dataset preprocessing + split generation
# ----------------------------
def preprocess_dataset(input_dir=Config.SOURCE_DATA_DIR,
                       output_dir=Config.CLEAN_DATA_DIR,
                       train_file=Config.VAE_TRAIN_SPLIT_FILE,
                       val_file=Config.VAE_TEST_SPLIT_FILE,
                       train_ratio=0.85,
                       visualize=False):
    """
    Preprocess all images: grayscale, resize, pad, save to clean dir.
    Split into train/val and save split files.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Preprocess all images
    print("Preprocessing images...")
    processed_paths = []
    for fname in os.listdir(input_dir):
        if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            img_path = os.path.join(input_dir, fname)
            img = Image.open(img_path).convert('L')
            img = resize_and_pad(img)
            save_path = os.path.join(output_dir, fname)
            img.save(save_path)
            processed_paths.append(save_path)

    print(f"Processed {len(processed_paths)} images into {output_dir}")

    # Optional visualization
    if visualize:
        import matplotlib.pyplot as plt
        for sample_path in processed_paths[:5]:
            img = Image.open(sample_path)
            plt.imshow(img, cmap='gray')
            plt.title(os.path.basename(sample_path))
            plt.show()

    # Train/Validation split
    random.shuffle(processed_paths)
    split_idx = int(train_ratio * len(processed_paths))
    train_imgs = processed_paths[:split_idx]
    val_imgs = processed_paths[split_idx:]

    with open(train_file, 'w') as f:
        f.writelines([img+'\n' for img in train_imgs])
    with open(val_file, 'w') as f:
        f.writelines([img+'\n' for img in val_imgs])

    print(f"Train: {len(train_imgs)}, Val: {len(val_imgs)}")
    print(f"Split files created: {train_file}, {val_file}")

# ----------------------------
# 6️⃣ Script execution example
# ----------------------------
if __name__ == "__main__":
    preprocess_dataset(visualize=True)

    # Test train and val dataloaders
    train_loader = vae_dataloader(Config.VAE_TRAIN_SPLIT_FILE, batch_size=8, shuffle=True, augment=True)
    val_loader = vae_dataloader(Config.VAE_TEST_SPLIT_FILE, batch_size=8, shuffle=False, augment=False)

    for batch in train_loader:
        print(f"Train batch shape: {batch.shape}")  # [BATCH_SIZE, 1, 64, 256]
        break

    for batch in val_loader:
        print(f"Val batch shape: {batch.shape}")  # [BATCH_SIZE, 1, 64, 256]
        break
