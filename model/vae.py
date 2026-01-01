# model/vae.py
import os, sys
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)


import torch
import torch.nn as nn
from src.config import Config

Config = Config()

class VAE(nn.Module):
    def __init__(self, latent_dim=Config.LATENT_DIM, dropout=0.2, device=Config.DEVICE):
        super(VAE, self).__init__()
        self.latent_dim = latent_dim
        self.device = device

        # --------------------
        # Encoder
        # --------------------
        self.encoder = nn.Sequential(
            nn.Conv2d(Config.IMG_CHANNELS, 32, kernel_size=4, stride=2, padding=1),  # 64x256 -> 32x128
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout2d(dropout),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),                   # 32x128 -> 16x64
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout2d(dropout),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),                  # 16x64 -> 8x32
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout2d(dropout),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),                 # 8x32 -> 4x16
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout2d(dropout)
        )

        # Fully connected layers for latent space
        self.flatten = nn.Flatten()
        self.fc_mu = nn.Linear(256 * (Config.IMG_HEIGHT // 16) * (Config.IMG_WIDTH // 16), latent_dim)
        self.fc_logvar = nn.Linear(256 * (Config.IMG_HEIGHT // 16) * (Config.IMG_WIDTH // 16), latent_dim)

        # --------------------
        # Decoder
        # --------------------
        self.fc_dec = nn.Linear(latent_dim, 256 * (Config.IMG_HEIGHT // 16) * (Config.IMG_WIDTH // 16))

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # 4x16 -> 8x32
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout2d(dropout),

            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),   # 8x32 -> 16x64
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout2d(dropout),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),    # 16x64 -> 32x128
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout2d(dropout),

            nn.ConvTranspose2d(32, Config.IMG_CHANNELS, kernel_size=4, stride=2, padding=1),  # 32x128 -> 64x256
            nn.Tanh()  # Output normalized [-1,1]
        )

    
        # Move model to device
        self.to(self.device)

    # --------------------
    # Encoder, Reparameterization, Decoder
    # --------------------
    def encode(self, x):
        x = self.encoder(x)
        x = self.flatten(x)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        x = self.fc_dec(z)
        x = x.view(-1, 256, Config.IMG_HEIGHT // 16, Config.IMG_WIDTH // 16)
        x = self.decoder(x)
        return x

    def forward(self, x):
        x = x.to(self.device)  # optional safeguard
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar
    
    def set_train_mode(self):
        """Switch model to training mode."""
        self.train()

    def set_eval_mode(self):
        """Switch model to evaluation mode."""
        self.eval()

    def infer(self, x):
        """
        Perform inference in no_grad context and move input to correct device.
        Returns reconstructed image, mu, logvar.
        """
        self.eval()  # ensure eval mode
        x = x.to(self.device)
        with torch.no_grad():
            x_hat, mu, logvar = self.forward(x)
        return x_hat, mu, logvar
