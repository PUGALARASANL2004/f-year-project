"""
Generative Adversarial Network (GAN) for Battery Degradation Synthesis
Generates realistic battery degradation sequences to augment training data
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class BatteryGenerator(nn.Module):
    """
    Generator network for creating synthetic battery degradation sequences
    Uses LSTM to generate temporal patterns
    """
    
    def __init__(self, latent_dim=128, hidden_dim=256, output_dim=4, 
                 sequence_length=100, num_layers=3, dropout=0.2):
        """
        Args:
            latent_dim: Dimension of latent noise vector
            hidden_dim: Hidden dimension of LSTM
            output_dim: Number of output features (voltage, current, temp, cycle)
            sequence_length: Length of generated sequences
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super(BatteryGenerator, self).__init__()
        
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.sequence_length = sequence_length
        self.num_layers = num_layers
        
        # Project latent vector to initial hidden state
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim * num_layers)
        self.latent_to_cell = nn.Linear(latent_dim, hidden_dim * num_layers)
        
        # LSTM for temporal generation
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
            nn.Tanh()  # Output in range [-1, 1]
        )
        
    def forward(self, z, conditions=None):
        """
        Generate battery sequences from noise
        
        Args:
            z: Latent noise (batch_size, latent_dim)
            conditions: Optional conditioning variables (batch_size, cond_dim)
            
        Returns:
            Generated sequences (batch_size, sequence_length, output_dim)
        """
        batch_size = z.size(0)
        
        # Initialize hidden and cell states from latent vector
        h0 = self.latent_to_hidden(z).view(self.num_layers, batch_size, self.hidden_dim)
        c0 = self.latent_to_cell(z).view(self.num_layers, batch_size, self.hidden_dim)
        
        # Repeat latent vector for each timestep
        z_seq = z.unsqueeze(1).repeat(1, self.sequence_length, 1)
        
        # Generate sequence through LSTM
        lstm_out, _ = self.lstm(z_seq, (h0, c0))
        
        # Project to output features
        output = self.fc(lstm_out)
        
        return output


class BatteryDiscriminator(nn.Module):
    """
    Discriminator network to distinguish real from fake battery sequences
    Uses CNN-LSTM hybrid architecture
    """
    
    def __init__(self, input_dim=4, hidden_dim=256, sequence_length=100, 
                 num_layers=3, dropout=0.2):
        """
        Args:
            input_dim: Number of input features
            hidden_dim: Hidden dimension
            sequence_length: Length of input sequences
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super(BatteryDiscriminator, self).__init__()
        
        # 1D Convolution for local pattern extraction
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=5, padding=2),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
        )
        
        # LSTM for temporal pattern analysis
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True
        )
        
        # Classification head
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # *2 for bidirectional
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
            # No sigmoid - using Wasserstein loss
        )
        
    def forward(self, x):
        """
        Classify sequence as real or fake
        
        Args:
            x: Input sequences (batch_size, sequence_length, input_dim)
            
        Returns:
            Discriminator scores (batch_size, 1)
        """
        # Transpose for Conv1d (batch, channels, length)
        x = x.transpose(1, 2)
        
        # Convolutional feature extraction
        conv_out = self.conv(x)
        
        # Transpose back for LSTM (batch, length, channels)
        conv_out = conv_out.transpose(1, 2)
        
        # LSTM temporal analysis
        lstm_out, (h_n, _) = self.lstm(conv_out)
        
        # Use final hidden state from both directions
        final_hidden = torch.cat([h_n[-2], h_n[-1]], dim=1)
        
        # Classification
        output = self.fc(final_hidden)
        
        return output


class BatteryGAN:
    """
    Complete GAN system for battery degradation synthesis
    Implements Wasserstein GAN with Gradient Penalty (WGAN-GP)
    """
    
    def __init__(self, config, device='cpu'):
        """
        Args:
            config: Configuration dictionary
            device: Device to run on
        """
        self.config = config
        self.device = device
        
        # Initialize networks
        self.generator = BatteryGenerator(
            latent_dim=config['latent_dim'],
            hidden_dim=config['hidden_dim'],
            output_dim=4,  # voltage, current, temperature, cycle_count
            sequence_length=100,
            num_layers=config['num_layers'],
            dropout=config['dropout']
        ).to(device)
        
        self.discriminator = BatteryDiscriminator(
            input_dim=4,
            hidden_dim=config['hidden_dim'],
            sequence_length=100,
            num_layers=config['num_layers'],
            dropout=config['dropout']
        ).to(device)
        
        # Optimizers
        self.optimizer_g = torch.optim.Adam(
            self.generator.parameters(),
            lr=config['learning_rate_g'],
            betas=(config['beta1'], config['beta2'])
        )
        
        self.optimizer_d = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=config['learning_rate_d'],
            betas=(config['beta1'], config['beta2'])
        )
        
        print(f"✓ BatteryGAN initialized on {device}")
        
    def compute_gradient_penalty(self, real_data, fake_data):
        """
        Compute gradient penalty for WGAN-GP
        
        Args:
            real_data: Real sequences
            fake_data: Generated sequences
            
        Returns:
            Gradient penalty
        """
        batch_size = real_data.size(0)
        
        # Random interpolation between real and fake
        alpha = torch.rand(batch_size, 1, 1).to(self.device)
        interpolates = alpha * real_data + (1 - alpha) * fake_data
        interpolates.requires_grad_(True)
        
        # Discriminator output on interpolated data
        d_interpolates = self.discriminator(interpolates)
        
        # Compute gradients
        gradients = torch.autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=torch.ones_like(d_interpolates),
            create_graph=True,
            retain_graph=True
        )[0]
        
        # Gradient penalty
        gradients = gradients.view(batch_size, -1)
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
        
        return gradient_penalty
    
    def physics_informed_loss(self, fake_data):
        """
        Physics-informed loss to ensure realistic battery behavior
        
        Args:
            fake_data: Generated sequences (batch, seq_len, features)
            
        Returns:
            Physics loss
        """
        # Extract features (voltage, current, temperature, cycle_count)
        voltage = fake_data[:, :, 0]
        current = fake_data[:, :, 1]
        temperature = fake_data[:, :, 2]
        
        # Constraint 1: Voltage should be within realistic range (2.5V - 4.2V normalized)
        voltage_penalty = F.relu(-voltage - 1) + F.relu(voltage - 1)
        
        # Constraint 2: Temperature should increase during operation
        temp_diff = temperature[:, 1:] - temperature[:, :-1]
        temp_penalty = F.relu(-temp_diff).mean()
        
        # Constraint 3: Voltage and current should be correlated
        # During charging: positive current, increasing voltage
        # During discharging: negative current, decreasing voltage
        voltage_diff = voltage[:, 1:] - voltage[:, :-1]
        correlation_penalty = F.relu(-voltage_diff * current[:, 1:]).mean()
        
        physics_loss = voltage_penalty.mean() + temp_penalty + correlation_penalty
        
        return physics_loss
    
    def generate_samples(self, num_samples, conditions=None):
        """
        Generate synthetic battery sequences
        
        Args:
            num_samples: Number of sequences to generate
            conditions: Optional conditioning variables
            
        Returns:
            Generated sequences (num_samples, sequence_length, features)
        """
        self.generator.eval()
        
        with torch.no_grad():
            z = torch.randn(num_samples, self.config['latent_dim']).to(self.device)
            fake_data = self.generator(z, conditions)
        
        self.generator.train()
        
        return fake_data.cpu().numpy()


if __name__ == '__main__':
    # Test GAN architecture
    from config import GAN_CONFIG
    
    print("\n" + "="*70)
    print("TESTING BATTERY GAN ARCHITECTURE")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gan = BatteryGAN(GAN_CONFIG, device=device)
    
    # Test generator
    batch_size = 4
    z = torch.randn(batch_size, GAN_CONFIG['latent_dim']).to(device)
    fake_data = gan.generator(z)
    print(f"\n✓ Generator output shape: {fake_data.shape}")
    
    # Test discriminator
    real_data = torch.randn(batch_size, 100, 4).to(device)
    d_output = gan.discriminator(real_data)
    print(f"✓ Discriminator output shape: {d_output.shape}")
    
    # Test gradient penalty
    gp = gan.compute_gradient_penalty(real_data, fake_data)
    print(f"✓ Gradient penalty: {gp.item():.4f}")
    
    # Test physics loss
    physics_loss = gan.physics_informed_loss(fake_data)
    print(f"✓ Physics loss: {physics_loss.item():.4f}")
    
    # Test generation
    samples = gan.generate_samples(10)
    print(f"✓ Generated samples shape: {samples.shape}")
