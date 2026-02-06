"""
Advanced Diffusion Model for Battery Degradation Prediction
Uses Denoising Diffusion Probabilistic Models (DDPM) for high-quality synthetic data generation
and long-term degradation forecasting
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional
import math


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal time embeddings for diffusion timesteps"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ResidualBlock(nn.Module):
    """Residual block with time embedding"""
    
    def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int, dropout: float = 0.1):
        super().__init__()
        
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, out_channels),
            nn.SiLU()
        )
        
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Dropout(dropout)
        )
        
        self.block2 = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Dropout(dropout)
        )
        
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
    
    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.block1(x)
        
        # Add time embedding
        time_emb = self.time_mlp(time_emb)
        h = h + time_emb[:, :, None]
        
        h = self.block2(h)
        
        return h + self.residual_conv(x)


class AttentionBlock(nn.Module):
    """Multi-head self-attention for temporal modeling"""
    
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.proj = nn.Conv1d(channels, channels, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, length = x.shape
        
        h = self.norm(x)
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=1)
        
        # Reshape for multi-head attention
        q = q.view(batch, self.num_heads, channels // self.num_heads, length)
        k = k.view(batch, self.num_heads, channels // self.num_heads, length)
        v = v.view(batch, self.num_heads, channels // self.num_heads, length)
        
        # Attention
        scale = (channels // self.num_heads) ** -0.5
        attn = torch.einsum('bhcl,bhcm->bhlm', q, k) * scale
        attn = F.softmax(attn, dim=-1)
        
        h = torch.einsum('bhlm,bhcm->bhcl', attn, v)
        h = h.reshape(batch, channels, length)
        h = self.proj(h)
        
        return x + h


class BatteryDiffusionUNet(nn.Module):
    """
    U-Net architecture for diffusion model
    Predicts noise in battery degradation sequences
    """
    
    def __init__(
        self,
        input_dim: int = 7,
        hidden_dims: list = [64, 128, 256, 512],
        time_emb_dim: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.time_emb_dim = time_emb_dim
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim)
        )
        
        # Initial projection
        self.init_conv = nn.Conv1d(input_dim, hidden_dims[0], kernel_size=7, padding=3)
        
        # Encoder (downsampling)
        self.down_blocks = nn.ModuleList()
        self.down_attentions = nn.ModuleList()
        
        in_ch = hidden_dims[0]
        for hidden_dim in hidden_dims:
            self.down_blocks.append(nn.ModuleList([
                ResidualBlock(in_ch, hidden_dim, time_emb_dim, dropout),
                ResidualBlock(hidden_dim, hidden_dim, time_emb_dim, dropout),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1)  # Downsample
            ]))
            self.down_attentions.append(AttentionBlock(hidden_dim))
            in_ch = hidden_dim
        
        # Bottleneck
        self.mid_block1 = ResidualBlock(hidden_dims[-1], hidden_dims[-1], time_emb_dim, dropout)
        self.mid_attn = AttentionBlock(hidden_dims[-1])
        self.mid_block2 = ResidualBlock(hidden_dims[-1], hidden_dims[-1], time_emb_dim, dropout)
        
        # Decoder (upsampling)
        self.up_blocks = nn.ModuleList()
        self.up_attentions = nn.ModuleList()
        
        for i, hidden_dim in enumerate(reversed(hidden_dims)):
            out_ch = hidden_dims[-(i+2)] if i < len(hidden_dims) - 1 else hidden_dims[0]
            
            self.up_blocks.append(nn.ModuleList([
                nn.ConvTranspose1d(hidden_dim * 2, hidden_dim, kernel_size=4, stride=2, padding=1),  # Upsample
                ResidualBlock(hidden_dim, out_ch, time_emb_dim, dropout),
                ResidualBlock(out_ch, out_ch, time_emb_dim, dropout)
            ]))
            self.up_attentions.append(AttentionBlock(out_ch))
        
        # Final projection
        self.final_conv = nn.Sequential(
            nn.GroupNorm(8, hidden_dims[0]),
            nn.SiLU(),
            nn.Conv1d(hidden_dims[0], input_dim, kernel_size=7, padding=3)
        )
    
    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Forward pass predicting noise
        
        Args:
            x: Noisy input [batch, input_dim, seq_len]
            timesteps: Diffusion timesteps [batch]
            
        Returns:
            Predicted noise [batch, input_dim, seq_len]
        """
        # Time embedding
        time_emb = self.time_mlp(timesteps)
        
        # Initial conv
        x = self.init_conv(x)
        
        # Encoder
        skip_connections = []
        for (res1, res2, downsample), attn in zip(self.down_blocks, self.down_attentions):
            x = res1(x, time_emb)
            x = res2(x, time_emb)
            x = attn(x)
            skip_connections.append(x)
            x = downsample(x)
        
        # Bottleneck
        x = self.mid_block1(x, time_emb)
        x = self.mid_attn(x)
        x = self.mid_block2(x, time_emb)
        
        # Decoder
        for (upsample, res1, res2), attn, skip in zip(
            self.up_blocks, 
            self.up_attentions,
            reversed(skip_connections)
        ):
            x = upsample(x)
            
            # Adjust sizes if needed
            if x.shape[2] != skip.shape[2]:
                x = F.interpolate(x, size=skip.shape[2], mode='linear', align_corners=False)
            
            x = torch.cat([x, skip], dim=1)
            x = res1(x, time_emb)
            x = res2(x, time_emb)
            x = attn(x)
        
        # Final conv
        return self.final_conv(x)


class BatteryDiffusionModel:
    """
    Complete diffusion model for battery degradation
    Implements DDPM training and sampling
    """
    
    def __init__(
        self,
        model: BatteryDiffusionUNet,
        num_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.model = model.to(device)
        self.device = device
        self.num_timesteps = num_timesteps
        
        # Define beta schedule (linear)
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps).to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        
        # Calculations for diffusion q(x_t | x_{t-1})
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
    
    def q_sample(
        self, 
        x_start: torch.Tensor, 
        t: torch.Tensor, 
        noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward diffusion process: add noise to clean data
        
        Args:
            x_start: Clean data [batch, channels, length]
            t: Timesteps [batch]
            noise: Optional noise tensor
            
        Returns:
            Noisy data at timestep t
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t]
        
        # Reshape for broadcasting
        while len(sqrt_alphas_cumprod_t.shape) < len(x_start.shape):
            sqrt_alphas_cumprod_t = sqrt_alphas_cumprod_t.unsqueeze(-1)
            sqrt_one_minus_alphas_cumprod_t = sqrt_one_minus_alphas_cumprod_t.unsqueeze(-1)
        
        return (
            sqrt_alphas_cumprod_t * x_start +
            sqrt_one_minus_alphas_cumprod_t * noise
        )
    
    @torch.no_grad()
    def p_sample(
        self, 
        x: torch.Tensor, 
        t: int, 
        t_index: int
    ) -> torch.Tensor:
        """
        Reverse diffusion process: denoise one step
        
        Args:
            x: Noisy data [batch, channels, length]
            t: Current timestep
            t_index: Index in timestep array
            
        Returns:
            Denoised data at t-1
        """
        betas_t = self.betas[t]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t]
        sqrt_recip_alphas_t = torch.sqrt(1.0 / self.alphas[t])
        
        # Predict noise
        t_tensor = torch.full((x.shape[0],), t, device=self.device, dtype=torch.long)
        predicted_noise = self.model(x, t_tensor)
        
        # Mean of p(x_{t-1} | x_t)
        model_mean = sqrt_recip_alphas_t * (
            x - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t
        )
        
        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = self.posterior_variance[t]
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise
    
    @torch.no_grad()
    def sample(
        self, 
        shape: Tuple[int, int, int], 
        return_all_timesteps: bool = False
    ) -> torch.Tensor:
        """
        Generate samples from noise
        
        Args:
            shape: Shape of samples (batch, channels, length)
            return_all_timesteps: Whether to return intermediate steps
            
        Returns:
            Generated battery degradation sequences
        """
        batch = shape[0]
        
        # Start from pure noise
        x = torch.randn(shape, device=self.device)
        
        all_timesteps = [] if return_all_timesteps else None
        
        # Iteratively denoise
        for i in reversed(range(0, self.num_timesteps)):
            x = self.p_sample(x, i, i)
            
            if return_all_timesteps:
                all_timesteps.append(x.cpu())
        
        if return_all_timesteps:
            return torch.stack(all_timesteps)
        else:
            return x
    
    def train_step(
        self, 
        x: torch.Tensor,
        optimizer: torch.optim.Optimizer
    ) -> float:
        """
        Single training step
        
        Args:
            x: Clean battery data [batch, channels, length]
            optimizer: Optimizer
            
        Returns:
            Loss value
        """
        batch_size = x.shape[0]
        
        # Sample random timesteps
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=self.device).long()
        
        # Sample noise
        noise = torch.randn_like(x)
        
        # Add noise to clean data
        x_noisy = self.q_sample(x, t, noise=noise)
        
        # Predict noise
        predicted_noise = self.model(x_noisy, t)
        
        # Compute loss
        loss = F.mse_loss(predicted_noise, noise)
        
        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        optimizer.step()
        
        return loss.item()


if __name__ == "__main__":
    print("🧪 Testing Battery Diffusion Model...")
    
    # Create model
    unet = BatteryDiffusionUNet(
        input_dim=7,
        hidden_dims=[64, 128, 256],
        time_emb_dim=128
    )
    
    diffusion = BatteryDiffusionModel(
        model=unet,
        num_timesteps=1000
    )
    
    # Test input
    batch_size = 4
    seq_len = 100
    x = torch.randn(batch_size, 7, seq_len)
    
    # Test sampling
    print("🔄 Generating samples...")
    samples = diffusion.sample((4, 7, 100))
    print(f"✅ Generated samples: {samples.shape}")
    
    # Test training step
    optimizer = torch.optim.Adam(unet.parameters(), lr=1e-4)
    loss = diffusion.train_step(x, optimizer)
    print(f"✅ Training loss: {loss:.4f}")
    
    print("\n✅ Diffusion Model ready!")
