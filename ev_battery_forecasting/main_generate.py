"""
Main script to train GAN and generate synthetic battery data
"""

import os
import sys
import argparse
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from training.train_gan import train_gan
from models.generative.battery_gan import BatteryGAN
from visualization.plot_utils import plot_battery_degradation
from config import GAN_CONFIG, CHECKPOINT_DIR, RESULTS_DIR


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic battery data using GAN')
    parser.add_argument('--train', action='store_true', help='Train GAN model')
    parser.add_argument('--generate', action='store_true', help='Generate synthetic data')
    parser.add_argument('--num_samples', type=int, default=1000, 
                       help='Number of synthetic samples to generate')
    parser.add_argument('--epochs', type=int, default=50, 
                       help='Number of training epochs')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to checkpoint to load')
    
    args = parser.parse_args()
    
    if args.train:
        print("\n" + "="*70)
        print("TRAINING GAN MODEL")
        print("="*70 + "\n")
        
        gan, history = train_gan(GAN_CONFIG, num_epochs=args.epochs)
        
        print("\n✓ GAN training completed")
    
    if args.generate:
        print("\n" + "="*70)
        print("GENERATING SYNTHETIC DATA")
        print("="*70 + "\n")
        
        import torch
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize GAN
        gan = BatteryGAN(GAN_CONFIG, device=device)
        
        # Load checkpoint if provided
        if args.checkpoint:
            checkpoint = torch.load(args.checkpoint, map_location=device)
            gan.generator.load_state_dict(checkpoint['model_state_dict'])
            print(f"✓ Loaded checkpoint from {args.checkpoint}")
        else:
            # Try to load the latest checkpoint
            checkpoint_path = os.path.join(CHECKPOINT_DIR, 'gan_final.pt')
            if os.path.exists(checkpoint_path):
                checkpoint = torch.load(checkpoint_path, map_location=device)
                gan.generator.load_state_dict(checkpoint['model_state_dict'])
                print(f"✓ Loaded checkpoint from {checkpoint_path}")
            else:
                print("⚠ No checkpoint found. Using untrained model.")
        
        # Generate samples
        print(f"Generating {args.num_samples} synthetic samples...")
        synthetic_data = gan.generate_samples(args.num_samples)
        
        # Save synthetic data
        output_path = os.path.join(RESULTS_DIR, f'synthetic_battery_data_{args.num_samples}.npy')
        os.makedirs(RESULTS_DIR, exist_ok=True)
        np.save(output_path, synthetic_data)
        
        print(f"✓ Synthetic data saved to {output_path}")
        print(f"  Shape: {synthetic_data.shape}")
        
        # Visualize samples
        print("\nGenerating visualization...")
        
        # Load real data for comparison
        from data.data_loader import BatteryDataLoader
        from data.preprocessor import BatteryPreprocessor
        
        loader = BatteryDataLoader()
        df = loader.load_nasa_battery_data('B0005')
        
        preprocessor = BatteryPreprocessor()
        train_df, _, _ = preprocessor.split_data(df)
        preprocessor.fit_scalers(train_df, ['voltage', 'current', 'temperature', 'cycle_count'],
                                ['soc', 'soh', 'rul'])
        train_df_norm = preprocessor.normalize(train_df, 
                                               ['voltage', 'current', 'temperature', 'cycle_count'],
                                               ['soc', 'soh', 'rul'])
        
        X_real, _ = preprocessor.create_sequences(train_df_norm,
                                                   ['voltage', 'current', 'temperature', 'cycle_count'],
                                                   ['soc', 'soh', 'rul'])
        
        # Plot comparison
        viz_path = os.path.join(RESULTS_DIR, 'synthetic_vs_real.png')
        plot_battery_degradation(X_real[:10], synthetic_data[:10], save_path=viz_path)
        
        print(f"✓ Visualization saved to {viz_path}")
    
    if not args.train and not args.generate:
        print("Please specify --train or --generate (or both)")
        parser.print_help()


if __name__ == '__main__':
    main()
