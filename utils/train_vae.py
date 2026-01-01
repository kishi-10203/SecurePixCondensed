# src/train_vae.py
import os, sys
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)


import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from src.config import Config
from model.vae import VAE
from utils.data_preprocessing import vae_dataloader

Config = Config()

# ----------------------------
# 1️⃣ Loss function: β-VAE
# ----------------------------
def beta_vae_loss(recon_x, x, mu, logvar, beta=Config.BETA):
    """
    recon_x: reconstructed images
    x: original images
    mu, logvar: latent distribution parameters
    """
    recon_loss = nn.MSELoss()(recon_x, x)  # Reconstruction loss
    kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)  # KL divergence
    return recon_loss + beta * kl_div, recon_loss, kl_div

# ----------------------------
# 2️⃣ Training loop
# ----------------------------
def train_vae(model, train_loader, val_loader, epochs=Config.EPOCHS, lr=Config.LEARNING_RATE,
              clip_grad=Config.CLIP_GRAD_NORM, early_stop=Config.EARLY_STOPPING_PATIENCE,
              checkpoint_dir=Config.CHECKPOINTS_DIR, log_dir=Config.LOGS_DIR):
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    device = Config.DEVICE
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # TensorBoard writer
    writer = SummaryWriter(log_dir=log_dir)
    
    best_val_loss = float('inf')
    epochs_no_improve = 0
    
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_total = 0.0
        recon_loss_total = 0.0
        kl_loss_total = 0.0
        
        start_time = time.time()
        
        for batch_idx, x in enumerate(train_loader):
            x = x.to(device)
            optimizer.zero_grad()
            
            recon_x, mu, logvar = model(x)
            loss, recon_loss, kl_loss = beta_vae_loss(recon_x, x, mu, logvar)
            
            loss.backward()
            
            # Gradient clipping
            if clip_grad:
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            
            optimizer.step()
            
            train_loss_total += loss.item()
            recon_loss_total += recon_loss.item()
            kl_loss_total += kl_loss.item()
        
        # Average training losses
        train_loss_avg = train_loss_total / len(train_loader)
        recon_loss_avg = recon_loss_total / len(train_loader)
        kl_loss_avg = kl_loss_total / len(train_loader)
        
        # Validation
        model.eval()
        val_loss_total = 0.0
        with torch.no_grad():
            for x_val in val_loader:
                x_val = x_val.to(device)
                recon_x_val, mu_val, logvar_val = model(x_val)
                val_loss, _, _ = beta_vae_loss(recon_x_val, x_val, mu_val, logvar_val)
                val_loss_total += val_loss.item()
        
        val_loss_avg = val_loss_total / len(val_loader)
        
        # Logging
        elapsed = time.time() - start_time
        log_msg = (f"Epoch [{epoch}/{epochs}] "
                   f"Train Loss: {train_loss_avg:.4f} "
                   f"(Recon: {recon_loss_avg:.4f}, KL: {kl_loss_avg:.4f}) "
                   f"Val Loss: {val_loss_avg:.4f} "
                   f"Time: {elapsed:.1f}s")
        print(log_msg)
        
        # TensorBoard logging
        writer.add_scalar('Loss/Train', train_loss_avg, epoch)
        writer.add_scalar('Loss/Train_Recon', recon_loss_avg, epoch)
        writer.add_scalar('Loss/Train_KL', kl_loss_avg, epoch)
        writer.add_scalar('Loss/Val', val_loss_avg, epoch)
        
        # Early stopping and checkpointing
        if val_loss_avg < best_val_loss:
            best_val_loss = val_loss_avg
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'vae_best.pt'))
            print(f"[INFO] Saved best model at epoch {epoch}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= early_stop:
                print(f"[INFO] Early stopping triggered after {epoch} epochs.")
                break
    
    writer.close()
    print("[INFO] Training completed.")

# ----------------------------
# 3️⃣ Script execution
# ----------------------------
if __name__ == "__main__":
    from model.vae import VAE
    
    # Load dataloaders with online augmentation for training only
    train_loader = vae_dataloader(Config.VAE_TRAIN_SPLIT_FILE, batch_size=Config.BATCH_SIZE,
                                  shuffle=True, augment=Config.AUGMENTATION_TRAIN)
    val_loader = vae_dataloader(Config.VAE_TEST_SPLIT_FILE, batch_size=Config.BATCH_SIZE,
                                shuffle=False, augment=False)
    
    # Initialize model
    model = VAE()
    
    # Start training
    train_vae(model, train_loader, val_loader)
