import os, sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)


import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from model.vae import VAE
from utils.data_preprocessing import VaeDataset , vae_dataloader
from src.config import Config

from skimage.metrics import structural_similarity as ssim
from math import log10

from reportlab.lib.pagesizes import letter, landscape
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader


Config = Config()   

# ================================================================
# Utility Functions
# ================================================================

def compute_psnr(img1, img2):
    mse = F.mse_loss(img1, img2, reduction="mean").item()
    if mse == 0:
        return 100
    return 20 * log10(2) - 10 * log10(mse)  # [-1,1] range → peak=2


def compute_ssim(img1, img2):
    x = img1.squeeze().cpu().numpy()
    y = img2.squeeze().cpu().numpy()
    return ssim(x, y, data_range=2.0)


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def save_triplet(original, recon, heatmap, save_path):
    plt.figure(figsize=(10, 3))

    plt.subplot(1, 3, 1)
    plt.title("Original")
    plt.imshow(original, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("Reconstruction")
    plt.imshow(recon, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Heatmap")
    plt.imshow(heatmap, cmap="hot")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# ================================================================
# Latent Visualization (Clean Only)
# ================================================================

def generate_latent_visualization(latent_vectors, save_dir, method="tsne"):
    print(f"[INFO] Generating latent visualization using {method.upper()}...")

    if method.lower() == "pca":
        reducer = PCA(n_components=2)
        reduced = reducer.fit_transform(latent_vectors)

    else:  # default TSNE
        reducer = TSNE(n_components=2, perplexity=30, learning_rate=200)
        reduced = reducer.fit_transform(latent_vectors)

    plt.figure(figsize=(8, 6))
    plt.scatter(reduced[:, 0], reduced[:, 1], s=6, alpha=0.6)
    plt.title(f"Latent Space Visualization ({method.upper()})")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.grid(True)

    out_path = os.path.join(save_dir, "latent_space.png")
    plt.savefig(out_path)
    plt.close()

    print("[INFO] Latent visualization saved:", out_path)
    return out_path


# ================================================================
# PDF Report Generator
# ================================================================

def generate_pdf_report(
        metrics_file,
        latent_img,
        sample_imgs,
        pdf_path,
        title="VAE Clean-img Evaluation Report",
        author="SecurePix Team - REC"
):
    print("[INFO] Generating PDF report...")

    c = canvas.Canvas(pdf_path, pagesize=landscape(letter))
    width, height = landscape(letter)

    # Title Page
    c.setFont("Helvetica-Bold", 24)
    c.drawString(100, height - 80, title)

    c.setFont("Helvetica", 14)
    c.drawString(100, height - 120, f"Author: {author}")

    c.showPage()

    # Metrics Page
    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, height - 60, "Clean Evaluation Metric Summary")

    c.setFont("Helvetica", 12)
    with open(metrics_file, "r") as f:
        text = f.readlines()

    y = height - 100
    for line in text:
        c.drawString(50, y, line.strip())
        y -= 15
        if y < 50:
            c.showPage()
            y = height - 60

    c.showPage()

    # Latent Visualization Page
    if latent_img:
        c.setFont("Helvetica-Bold", 18)
        c.drawString(50, height - 50, "Latent Space Visualization")
        c.drawImage(ImageReader(latent_img), 100, 120, width=600, preserveAspectRatio=True)
        c.showPage()

    # Sample Reconstructions Page
    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, height - 50, "Sample Reconstructions & Heatmaps")

    y = height - 180
    for img in sample_imgs[:6]:  # limit samples in PDF
        try:
            c.drawImage(ImageReader(img), 50, y, width=250, preserveAspectRatio=True)
            y -= 220
            if y < 80:
                c.showPage()
                y = height - 180
        except:
            continue

    c.showPage()
    c.save()
    print("[INFO] PDF report saved at:", pdf_path)


# ================================================================
# Main Clean Evaluation
# ================================================================

def evaluate_clean_vae():
    print("\n==============================")
    print("   VAE CLEAN EVALUATION")
    print("==============================\n")

    # -----------------------------------------------------------------
    # Prepare Directories
    # -----------------------------------------------------------------
    ensure_dir(Config.EVAL_SAMPLES_DIR)
    ensure_dir(Config.EVAL_RESULTS_DIR)
    ensure_dir(Config.HEATMAPS_DIR)
    ensure_dir(Config.REPORTS_DIR)

    # -----------------------------------------------------------------
    # Load VAE
    # -----------------------------------------------------------------
    print("[INFO] Loading VAE model...")
    model = VAE().to(Config.DEVICE)

    ckpt_path = os.path.join(Config.CHECKPOINTS_DIR, "vae_best.pt")
    model.load_state_dict(torch.load(ckpt_path, map_location=Config.DEVICE))  # <- direct load
    print("[INFO] VAE Loaded.")

    # -----------------------------------------------------------------
    # Load Clean - Test  Dataset
    # -----------------------------------------------------------------
    dataset = VaeDataset(Config.VAE_TEST_SPLIT_FILE)
    
    loader = vae_dataloader(
        split_file=Config.VAE_TEST_SPLIT_FILE,  # use the test split for clean evaluation
        batch_size=1,                        # evaluation: batch_size=1
        shuffle=False,                        # do not shuffle during evaluation
        augment=False                         # no augmentation for clean evaluation
    )

    # Output Lists
    latents = []
    sample_imgs = []
    metrics = {
        "mse": [],
        "mae": [],
        "ssim": [],
        "psnr": [],
        "kl": [],
        "latent_norm": []
    }

    # -----------------------------------------------------------------
    # Evaluate Clean Images
    # -----------------------------------------------------------------
    print("[INFO] Evaluating clean dataset...")

    model.eval()
    with torch.no_grad():
        for idx, img in enumerate(loader):
            img = img.to(Config.DEVICE)

            recon, mu, logvar = model(img)

            # Reconstruction metrics
            mse = F.mse_loss(recon, img).item()
            mae = F.l1_loss(recon, img).item()
            ssim_val = compute_ssim(img, recon)
            psnr_val = compute_psnr(img, recon)

            # Latent metrics
            latent_norm = torch.norm(mu, p=2).item()
            kl = 0.5 * torch.sum(mu.pow(2) + logvar.exp() - logvar - 1).item()

            # Save metrics
            metrics["mse"].append(mse)
            metrics["mae"].append(mae)
            metrics["ssim"].append(ssim_val)
            metrics["psnr"].append(psnr_val)
            metrics["kl"].append(kl)
            metrics["latent_norm"].append(latent_norm)

            # Collect latent vector for visualization
            latents.append(mu.squeeze().cpu().numpy())

            # Save a few samples
            if idx < Config.NUM_SAVE_SAMPLES:
                orig_np = img.squeeze().cpu().numpy()
                recon_np = recon.squeeze().cpu().numpy()
                heat = np.abs(orig_np - recon_np)

                triplet_path = os.path.join(Config.EVAL_SAMPLES_DIR, f"sample_{idx}.png")
                save_triplet(orig_np, recon_np, heat, triplet_path)
                sample_imgs.append(triplet_path)

                # Save heatmap if enabled
                if Config.SAVE_HEATMAPS:
                    hm_path = os.path.join(Config.HEATMAPS_DIR, f"heatmap_{idx}.png")
                    plt.imshow(heat, cmap="hot")
                    plt.axis("off")
                    plt.savefig(hm_path)
                    plt.close()

    # -----------------------------------------------------------------
    # Save Metric Summary
    # -----------------------------------------------------------------
    metrics_path = os.path.join(Config.EVAL_RESULTS_DIR, "metrics.txt")
    with open(metrics_path, "w") as f:
        f.write("===== CLEAN EVALUATION METRICS =====\n")
        for k, v in metrics.items():
            f.write(f"{k.upper()}: mean={np.mean(v):.6f}, std={np.std(v):.6f}\n")

    # -----------------------------------------------------------------
    # Latent Visualization
    # -----------------------------------------------------------------
    latent_img = None
    if Config.LATENT_VISUALIZATION:
        latent_vectors = np.array(latents)
        latent_img = generate_latent_visualization(
            latent_vectors,
            Config.EVAL_RESULTS_DIR,
            method=Config.LATENT_METHOD
        )

    # -----------------------------------------------------------------
    # PDF Report
    # -----------------------------------------------------------------
    if Config.GENERATE_PDF_REPORT:
        pdf_path = os.path.join(Config.REPORTS_DIR, "vae_clean_eval_report.pdf")
        generate_pdf_report(
            metrics_file=metrics_path,
            latent_img=latent_img,
            sample_imgs=sample_imgs,
            pdf_path=pdf_path,
            title=Config.REPORT_TITLE,
            author=Config.REPORT_AUTHOR
        )

    print("\n[INFO] CLEAN EVALUATION COMPLETE\n")


# ================================================================
# Entrypoint
# ================================================================

if __name__ == "__main__":
    evaluate_clean_vae()
