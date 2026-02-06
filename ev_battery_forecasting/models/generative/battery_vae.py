"""
Variational Autoencoder (VAE) for Battery Degradation Synthesis
Alternative generative approach using probabilistic encoding
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class BatteryEncoder(nn.Module):
    """
    Encoder network that maps battery sequences to latent distribution
    """
    
    def __init__(self, input_dim=4, hidden_dim=256, latent_dim=64, 
                 num_layers=2, dropout=0.2):
        """
        Args:
            input_dim: Number of input features
            hidden_dim: Hidden dimension of LSTM
            latent_dim: Dimension of latent space
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super(BatteryEncoder, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM encoder
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True
        )
        
        # Project to latent distribution parameters
        self.fc_mu = nn.Linear(hidden_dim * 2, latent_dim)  # *2 for bidirectional
        self.fc_logvar = nn.Linear(hidden_dim * 2, latent_dim)
        
    def forward(self, x):
        """
        Encode battery sequence to latent distribution
        
        Args:
            x: Input sequences (batch_size, sequence_length, input_dim)
            
        Returns:
            mu, logvar: Parameters of latent distribution
        """
        # LSTM encoding
        lstm_out, (h_n, _) = self.lstm(x)
        
        # Use final hidden state from both directions
        final_hidden = torch.cat([h_n[-2], h_n[-1]], dim=1)
        
        # Latent distribution parameters
        mu = self.fc_mu(final_hidden)
        logvar = self.fc_logvar(final_hidden)
        
        return mu, logvar


class BatteryDecoder(nn.Module):
    """
    Decoder network that reconstructs battery sequences from latent code
    """
    
    def __init__(self, latent_dim=64, hidden_dim=256, output_dim=4, 
                 sequence_length=100, num_layers=2, dropout=0.2):
        """
        Args:
            latent_dim: Dimension of latent space
            hidden_dim: Hidden dimension of LSTM
            output_dim: Number of output features
            sequence_length: Length of output sequences
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super(BatteryDecoder, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.sequence_length = sequence_length
        self.num_layers = num_layers
        
        # Project latent code to initial hidden state
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim * num_layers)
        self.latent_to_cell = nn.Linear(latent_dim, hidden_dim * num_layers)
        
        # LSTM decoder
        self.lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Output projection
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
            nn.Tanh()
        )
        
    def forward(self, z):
        """
        Decode latent code to battery sequence
        
        Args:
            z: Latent code (batch_size, latent_dim)
            
        Returns:
            Reconstructed sequences (batch_size, sequence_length, output_dim)
        """
        batch_size = z.size(0)
        
        # Initialize hidden and cell states
        h0 = self.latent_to_hidden(z).view(self.num_layers, batch_size, self.hidden_dim)
        c0 = self.latent_to_cell(z).view(self.num_layers, batch_size, self.hidden_dim)
        
        # Repeat latent code for each timestep
        z_seq = z.unsqueeze(1).repeat(1, self.sequence_length, 1)
        
        # LSTM decoding
        lstm_out, _ = self.lstm(z_seq, (h0, c0))
        
        # Project to output features
        output = self.fc(lstm_out)
        
        return output


class BatteryVAE:
    """
    Complete VAE system for battery degradation synthesis
    Implements beta-VAE for controlled disentanglement
    """
    
    def __init__(self, config, device='cpu'):
        """
        Args:
            config: Configuration dictionary
            device: Device to run on
        """
        self.config = config
        self.device = device
        self.beta = config.get('beta', 1.0)
        
        # Initialize networks
        self.encoder = BatteryEncoder(
            input_dim=4,
            hidden_dim=config['hidden_dim'],
            latent_dim=config['latent_dim'],
            num_layers=config['num_layers'],
            dropout=config['dropout']
        ).to(device)
        
        self.decoder = BatteryDecoder(
            latent_dim=config['latent_dim'],
            hidden_dim=config['hidden_dim'],
            output_dim=4,
            sequence_length=100,
            num_layers=config['num_layers'],
            dropout=config['dropout']
        ).to(device)
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=config['learning_rate']
        )
        
        print(f"✓ BatteryVAE initialized on {device}")
        
    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick for sampling from latent distribution
        
        Args:
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution
            
        Returns:
            Sampled latent code
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z
    
    def forward(self, x):
        """
        Forward pass through VAE
        
        Args:
            x: Input sequences
            
        Returns:
            reconstructed, mu, logvar
        """
        # Encode
        mu, logvar = self.encoder(x)
        
        # Sample latent code
        z = self.reparameterize(mu, logvar)
        
        # Decode
        reconstructed = self.decoder(z)
        
        return reconstructed, mu, logvar
    
    def compute_loss(self, x, reconstructed, mu, logvar):
        """
        Compute VAE loss (reconstruction + KL divergence)
        
        Args:
            x: Original sequences
            reconstructed: Reconstructed sequences
            mu: Latent mean
            logvar: Latent log variance
            
        Returns:
            total_loss, recon_loss, kl_loss
        """
        # Reconstruction loss (MSE)
        recon_loss = F.mse_loss(reconstructed, x, reduction='mean')
        
        # KL divergence loss
        # KL(N(mu, sigma) || N(0, 1))
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = kl_loss / x.size(0)  # Average over batch
        
        # Total loss with beta weighting
        total_loss = recon_loss + self.beta * kl_loss
        
        return total_loss, recon_loss, kl_loss
    
    def generate_samples(self, num_samples):
        """
        Generate synthetic battery sequences by sampling from prior
        
        Args:
            num_samples: Number of sequences to generate
            
        Returns:
            Generated sequences
        """
        self.decoder.eval()
        
        with torch.no_grad():
            # Sample from standard normal prior
            z = torch.randn(num_samples, self.config['latent_dim']).to(self.device)
            
            # Decode to sequences
            generated = self.decoder(z)
        
        self.decoder.train()
        
        return generated.cpu().numpy()
    
    def reconstruct(self, x):
        """
        Reconstruct input sequences
        
        Args:
            x: Input sequences
            
        Returns:
            Reconstructed sequences
        """
        self.encoder.eval()
        self.decoder.eval()
        
        with torch.no_grad():
            mu, logvar = self.encoder(x)
            z = self.reparameterize(mu, logvar)
            reconstructed = self.decoder(z)
        
        self.encoder.train()
        self.decoder.train()
        
        return reconstructed
    
    def encode(self, x):
        """
        Encode sequences to latent space
        
        Args:
            x: Input sequences
            
        Returns:
            Latent codes
        """
        self.encoder.eval()
        
        with torch.no_grad():
            mu, logvar = self.encoder(x)
            z = self.reparameterize(mu, logvar)
        
        self.encoder.train()
        
        return z.cpu().numpy()


if __name__ == '__main__':
    # Test VAE architecture
    from config import VAE_CONFIG
    
    print("\n" + "="*70)
    print("TESTING BATTERY VAE ARCHITECTURE")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    vae = BatteryVAE(VAE_CONFIG, device=device)
    
    # Test forward pass
    batch_size = 4
    x = torch.randn(batch_size, 100, 4).to(device)
    
    reconstructed, mu, logvar = vae.forward(x)
    print(f"\n✓ Input shape: {x.shape}")
    print(f"✓ Reconstructed shape: {reconstructed.shape}")
    print(f"✓ Latent mu shape: {mu.shape}")
    print(f"✓ Latent logvar shape: {logvar.shape}")
    
    # Test loss computation
    total_loss, recon_loss, kl_loss = vae.compute_loss(x, reconstructed, mu, logvar)
    print(f"\n✓ Total loss: {total_loss.item():.4f}")
    print(f"✓ Reconstruction loss: {recon_loss.item():.4f}")
    print(f"✓ KL loss: {kl_loss.item():.4f}")
    
    # Test generation
    samples = vae.generate_samples(10)
    print(f"\n✓ Generated samples shape: {samples.shape}")
    
    # Test encoding
    latent_codes = vae.encode(x)
    print(f"✓ Encoded latent codes shape: {latent_codes.shape}")
