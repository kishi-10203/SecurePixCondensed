# src/config.py
import os
import sys
import torch

# Add project root to sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)


class Config:
    # ==========================
    # Image preprocessing
    # ==========================
    IMG_CHANNELS = 1
    IMG_HEIGHT = 64
    IMG_WIDTH = 256

    # ==========================
    # VAE latent space
    # ==========================
    LATENT_DIM = 64

    # ==========================
    # Training parameters
    # ==========================
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-4
    EPOCHS = 50
    AUGMENTATION_TRAIN = True

    # Number of workers for dataloaders
    NUM_WORKERS = 0 if os.name == 'nt' else 4

    # VAE loss weight (β-VAE)
    BETA = 1.0

    # Stability features
    EARLY_STOPPING_PATIENCE = 7
    CLIP_GRAD_NORM = 5.0

    # ==========================
    # Paths
    # ==========================
    SOURCE_DATA_DIR = "E:\\SecurePix\\dataset\\captcha_img"
    CLEAN_DATA_DIR = "E:\\SecurePix\\dataset\\clean_img"
    STEGWARE_DATA_DIR = "E:\\SecurePix\\dataset\\stegware"

    CHECKPOINTS_DIR = "E:\\SecurePix\\checkpoints"
    LOGS_DIR = "E:\\SecurePix\\logs"
    RESULTS_DIR = "E:\\SecurePix\\results"  # Base results folder

    # VAE dataset splits
    VAE_TRAIN_SPLIT_FILE = "E:\\SecurePix\\dataset\\vae_train.txt"
    VAE_TEST_SPLIT_FILE = "E:\\SecurePix\\dataset\\vae_test.txt"

    # ==========================
    # Device
    # ==========================
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # ==========================
    # General testing / evaluation parameters
    # ==========================
    EVAL_MODEL_TYPE = "VAE"       # Current model type, e.g., "VAE", "CGAN"
    EVAL_USECASE = "CLEAN_EVAL"   # Evaluation type: "CLEAN_EVAL", "STEGO_EVAL", "FULL_EVAL"

    # Random seed for reproducibility
    RANDOM_SEED = 42

    # ==========================
    # Dynamic evaluation paths
    # ==========================
    @property
    def EVAL_ROOT(self):
        return os.path.join(self.RESULTS_DIR, self.EVAL_MODEL_TYPE, self.EVAL_USECASE)

    @property
    def EVAL_SAMPLES_DIR(self):
        return os.path.join(self.EVAL_ROOT, "samples")

    @property
    def EVAL_RESULTS_DIR(self):
        return os.path.join(self.EVAL_ROOT, "results")

    @property
    def HEATMAPS_DIR(self):
        return os.path.join(self.EVAL_ROOT, "heatmaps")

    @property
    def REPORTS_DIR(self):
        return os.path.join(self.EVAL_ROOT, "reports")

    # ==========================
    # VAE clean evaluation settings
    # ==========================
    NUM_SAVE_SAMPLES = 10          # Number of sample reconstructions to save
    LATENT_VISUALIZATION = True    # Generate latent space visualization
    LATENT_METHOD = "tsne"         # "pca" or "tsne"
    SAVE_HEATMAPS = True           # Save pixel-wise anomaly/reconstruction heatmaps
    GENERATE_PDF_REPORT = True     # Generate PDF report with metrics, charts, and sample images
    REPORT_TITLE = "VAE Clean Evaluation Report"
    REPORT_AUTHOR = "SecurePix Team"

    # ==========================
    # Helper methods
    # ==========================
    def ensure_eval_dirs(self):
        """
        Create all evaluation directories if they don't exist.
        """
        for path in [
            self.EVAL_ROOT,
            self.EVAL_SAMPLES_DIR,
            self.EVAL_RESULTS_DIR,
            self.HEATMAPS_DIR,
            self.REPORTS_DIR
        ]:
            os.makedirs(path, exist_ok=True)
