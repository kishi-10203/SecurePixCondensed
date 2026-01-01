# utils/vae_full_evaluation.py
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
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, auc
from skimage.metrics import structural_similarity as ssim
from math import log10
from PIL import Image

from model.vae import VAE
from utils.data_preprocessing import VaeDataset
from src.config import Config

from reportlab.lib.pagesizes import letter, landscape
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

Config = Config()

# -------------------------
# Utility Functions
# -------------------------
def compute_psnr(img1, img2):
    mse = F.mse_loss(img1, img2, reduction="mean").item()
    if mse == 0: return 100
    return 20 * log10(2) - 10 * log10(mse)

def compute_ssim(img1, img2):
    x = img1.detach().squeeze().cpu().numpy()
    y = img2.detach().squeeze().cpu().numpy()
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

# -------------------------
# Latent Visualization
# -------------------------
def generate_latent_visualization(latent_vectors, labels, save_dir, method="tsne"):
    print(f"[INFO] Generating latent visualization using {method.upper()}...")
    latent_vectors = np.array(latent_vectors)
    labels = np.array(labels)

    if method.lower() == "pca":
        reducer = PCA(n_components=2)
        reduced = reducer.fit_transform(latent_vectors)
    else:  # tsne
        reducer = TSNE(n_components=2, perplexity=30, learning_rate=200)
        reduced = reducer.fit_transform(latent_vectors)

    plt.figure(figsize=(8, 6))
    for lbl in np.unique(labels):
        idx = labels == lbl
        plt.scatter(reduced[idx, 0], reduced[idx, 1], s=6, alpha=0.6, label=lbl)
    plt.title(f"Latent Space Visualization ({method.upper()})")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.legend()
    plt.grid(True)

    out_path = os.path.join(save_dir, "latent_space_full.png")
    plt.savefig(out_path)
    plt.close()
    print("[INFO] Latent visualization saved:", out_path)
    return out_path

# -------------------------
# PDF Report
# -------------------------
def generate_pdf_report(metrics_file, latent_img, sample_imgs, roc_img, pr_img, pdf_path,
                        title="VAE Full Evaluation Report", author="SecurePix Team - REC"):
    print("[INFO] Generating PDF report...")
    c = canvas.Canvas(pdf_path, pagesize=landscape(letter))
    width, height = landscape(letter)

    # Title page
    c.setFont("Helvetica-Bold", 24)
    c.drawString(100, height - 80, title)
    c.setFont("Helvetica", 14)
    c.drawString(100, height - 120, f"Author: {author}")
    c.showPage()

    # Metrics page
    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, height - 60, "Evaluation Metric Summary")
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

    # Latent visualization
    if latent_img:
        c.setFont("Helvetica-Bold", 18)
        c.drawString(50, height - 50, "Latent Space Visualization")
        c.drawImage(ImageReader(latent_img), 100, 120, width=600, preserveAspectRatio=True)
        c.showPage()

    # ROC curve
    if roc_img:
        c.setFont("Helvetica-Bold", 18)
        c.drawString(50, height - 50, "ROC Curve")
        c.drawImage(ImageReader(roc_img), 100, 120, width=600, preserveAspectRatio=True)
        c.showPage()

    # PR curve
    if pr_img:
        c.setFont("Helvetica-Bold", 18)
        c.drawString(50, height - 50, "Precision-Recall Curve")
        c.drawImage(ImageReader(pr_img), 100, 120, width=600, preserveAspectRatio=True)
        c.showPage()

    # Sample reconstructions
    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, height - 50, "Sample Reconstructions & Heatmaps")
    y = height - 180
    for img in sample_imgs[:6]:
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

# -------------------------
# Main Full Evaluation
# -------------------------
def evaluate_full_vae():
    print("\n==============================")
    print("   VAE FULL EVALUATION")
    print("==============================\n")

    # Prepare directories
    ensure_dir(Config.EVAL_SAMPLES_DIR)
    ensure_dir(Config.EVAL_RESULTS_DIR)
    ensure_dir(Config.HEATMAPS_DIR)
    ensure_dir(Config.REPORTS_DIR)

    # Load model
    print("[INFO] Loading VAE model...")
    model = VAE().to(Config.DEVICE)
    ckpt_path = os.path.join(Config.CHECKPOINTS_DIR, "vae_best.pt")
    model.load_state_dict(torch.load(ckpt_path, map_location=Config.DEVICE))
    model.eval()
    print("[INFO] VAE Loaded.")

    # Folders for evaluation
    folders = [Config.CLEAN_DATA_DIR,
               os.path.join(Config.STEGWARE_DATA_DIR, "Family_Alpha_LSB1"),
               os.path.join(Config.STEGWARE_DATA_DIR, "Family_Beta_LSB3"),
               os.path.join(Config.STEGWARE_DATA_DIR, "Family_Delta_Parity"),
               os.path.join(Config.STEGWARE_DATA_DIR, "Family_Gamma_PPM")]

    all_latents, all_labels, sample_imgs = [], [], []
    reconstruction_errors, true_labels = [], []

    label_map = {Config.CLEAN_DATA_DIR: "clean",
                 folders[1]: "steg1",
                 folders[2]: "steg2",
                 folders[3]: "steg3",
                 folders[4]: "steg4"}

    # Evaluate folder by folder
    for folder in folders:
        dataset = VaeDataset(folder)
        loader = DataLoader(dataset, batch_size=1, shuffle=False)

        for idx, img in enumerate(loader):
            img = img.to(Config.DEVICE)
            with torch.no_grad():  # Disable gradient computation
                recon, mu, logvar = model(img)

            # Metrics
            mse = F.mse_loss(recon, img).item()
            mae = F.l1_loss(recon, img).item()
            ssim_val = compute_ssim(img, recon)
            psnr_val = compute_psnr(img, recon)
            kl = 0.5 * torch.sum(mu.pow(2) + logvar.exp() - logvar - 1).item()

            latent_norm = torch.norm(mu, p=2).item()
            all_latents.append(mu.squeeze().detach().cpu().numpy())
            all_labels.append(label_map[folder])

            # Reconstruction error for anomaly scoring
            recon_err = mse
            reconstruction_errors.append(recon_err)
            true_labels.append(0 if folder == Config.CLEAN_DATA_DIR else 1)

            # Save samples for PDF
            if idx < Config.NUM_SAVE_SAMPLES:
                orig_np  = img.squeeze().detach().cpu().numpy()
                recon_np = recon.squeeze().detach().cpu().numpy()
                heat     = np.abs(orig_np - recon_np)

                triplet_path = os.path.join(Config.EVAL_SAMPLES_DIR,
                                            f"{label_map[folder]}_sample_{idx}.png")
                save_triplet(orig_np, recon_np, heat, triplet_path)
                sample_imgs.append(triplet_path)

                hm_path = os.path.join(Config.HEATMAPS_DIR,
                                       f"{label_map[folder]}_heatmap_{idx}.png")
                plt.imshow(heat, cmap="hot")
                plt.axis("off")
                plt.savefig(hm_path)
                plt.close()

    # ------------------------
    # Metrics Summary
    # ------------------------
    metrics_path = os.path.join(Config.EVAL_RESULTS_DIR, "metrics_full.txt")
    with open(metrics_path, "w") as f:
        f.write("===== FULL EVALUATION METRICS =====\n")
        f.write(f"Number of samples: {len(reconstruction_errors)}\n")
        f.write(f"Mean MSE: {np.mean(reconstruction_errors):.6f}, Std: {np.std(reconstruction_errors):.6f}\n")
        f.write(f"Mean Latent Norm: {np.mean([np.linalg.norm(l) for l in all_latents]):.6f}\n")

    # ------------------------
    # ROC AUC
    # ------------------------
    fpr, tpr, thresholds = roc_curve(true_labels, reconstruction_errors)
    roc_auc = roc_auc_score(true_labels, reconstruction_errors)
    plt.figure()
    plt.plot(fpr, tpr, label=f'ROC curve (AUC={roc_auc:.3f})')
    plt.plot([0,1],[0,1],'--', color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')
    roc_img = os.path.join(Config.EVAL_RESULTS_DIR, "roc_curve.png")
    plt.savefig(roc_img)
    plt.close()

    # Precision-Recall
    precision, recall, _ = precision_recall_curve(true_labels, reconstruction_errors)
    pr_auc = auc(recall, precision)
    plt.figure()
    plt.plot(recall, precision, label=f'PR curve (AUC={pr_auc:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc='lower left')
    pr_img = os.path.join(Config.EVAL_RESULTS_DIR, "pr_curve.png")
    plt.savefig(pr_img)
    plt.close()

    # ------------------------
    # Latent Visualization
    # ------------------------
    latent_img = None
    if Config.LATENT_VISUALIZATION:
        latent_img = generate_latent_visualization(all_latents, all_labels,
                                                   Config.EVAL_RESULTS_DIR,
                                                   method=Config.LATENT_METHOD)

    # ------------------------
    # PDF Report
    # ------------------------
    if Config.GENERATE_PDF_REPORT:
        pdf_path = os.path.join(Config.REPORTS_DIR, "vae_full_eval_report.pdf")
        generate_pdf_report(metrics_path, latent_img, sample_imgs, roc_img, pr_img,
                            pdf_path, title=Config.REPORT_TITLE, author=Config.REPORT_AUTHOR)

    print("\n[INFO] FULL EVALUATION COMPLETE\n")


# Entrypoint
if __name__ == "__main__":
    evaluate_full_vae()
