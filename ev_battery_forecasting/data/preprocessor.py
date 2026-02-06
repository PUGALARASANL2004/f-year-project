"""
Data preprocessing pipeline for battery datasets
Handles normalization, feature engineering, and sequence creation
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from typing import Tuple, List, Dict
import torch
from torch.utils.data import Dataset, DataLoader


class BatteryPreprocessor:
    """
    Preprocessor for battery time-series data
    """
    
    def __init__(self, sequence_length=100, prediction_horizon=20, 
                 normalize_method='minmax'):
        """
        Args:
            sequence_length: Length of input sequences
            prediction_horizon: Number of steps to predict ahead
            normalize_method: 'minmax' or 'standard'
        """
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.normalize_method = normalize_method
        
        self.feature_scaler = None
        self.target_scaler = None
        
    def fit_scalers(self, df, feature_cols, target_cols):
        """
        Fit scalers on training data
        
        Args:
            df: Training DataFrame
            feature_cols: List of feature column names
            target_cols: List of target column names
        """
        if self.normalize_method == 'minmax':
            self.feature_scaler = MinMaxScaler()
            self.target_scaler = MinMaxScaler()
        else:
            self.feature_scaler = StandardScaler()
            self.target_scaler = StandardScaler()
        
        self.feature_scaler.fit(df[feature_cols])
        self.target_scaler.fit(df[target_cols])
        
        print(f"✓ Scalers fitted on {len(df)} samples")
        
    def normalize(self, df, feature_cols, target_cols):
        """
        Normalize features and targets
        
        Args:
            df: DataFrame to normalize
            feature_cols: Feature columns
            target_cols: Target columns
            
        Returns:
            Normalized DataFrame
        """
        df = df.copy()
        df[feature_cols] = self.feature_scaler.transform(df[feature_cols])
        df[target_cols] = self.target_scaler.transform(df[target_cols])
        return df
    
    def denormalize_targets(self, targets):
        """
        Denormalize target predictions
        
        Args:
            targets: Normalized targets (numpy array or tensor)
            
        Returns:
            Denormalized targets
        """
        if isinstance(targets, torch.Tensor):
            targets = targets.cpu().numpy()
        
        return self.target_scaler.inverse_transform(targets)
    
    def create_sequences(self, df, feature_cols, target_cols, stride=1):
        """
        Create sequences for time-series forecasting
        
        Args:
            df: DataFrame with battery data
            feature_cols: Feature column names
            target_cols: Target column names
            stride: Step size for sliding window
            
        Returns:
            X (features), y (targets) as numpy arrays
        """
        X, y = [], []
        
        # Group by battery and cycle to maintain temporal continuity
        grouped = df.groupby(['battery_id', 'cycle'])
        
        for _, group in grouped:
            group = group.sort_values('time_step')
            features = group[feature_cols].values
            targets = group[target_cols].values
            
            # Create sliding windows
            for i in range(0, len(features) - self.sequence_length - self.prediction_horizon + 1, stride):
                X.append(features[i:i + self.sequence_length])
                y.append(targets[i + self.sequence_length + self.prediction_horizon - 1])
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"✓ Created {len(X)} sequences of length {self.sequence_length}")
        return X, y
    
    def split_data(self, df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        """
        Split data into train/val/test sets (temporal split)
        
        Args:
            df: DataFrame to split
            train_ratio: Proportion for training
            val_ratio: Proportion for validation
            test_ratio: Proportion for testing
            
        Returns:
            train_df, val_df, test_df
        """
        # Sort by cycle to ensure temporal order
        df = df.sort_values(['battery_id', 'cycle', 'time_step'])
        
        # Split by cycles (not random, to preserve temporal order)
        unique_cycles = df['cycle'].unique()
        n_cycles = len(unique_cycles)
        
        train_end = int(n_cycles * train_ratio)
        val_end = int(n_cycles * (train_ratio + val_ratio))
        
        train_cycles = unique_cycles[:train_end]
        val_cycles = unique_cycles[train_end:val_end]
        test_cycles = unique_cycles[val_end:]
        
        train_df = df[df['cycle'].isin(train_cycles)]
        val_df = df[df['cycle'].isin(val_cycles)]
        test_df = df[df['cycle'].isin(test_cycles)]
        
        print(f"✓ Split: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
        return train_df, val_df, test_df


class BatteryDataset(Dataset):
    """
    PyTorch Dataset for battery time-series
    """
    
    def __init__(self, X, y):
        """
        Args:
            X: Feature sequences (N, seq_len, feature_dim)
            y: Target values (N, target_dim)
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def create_dataloaders(X_train, y_train, X_val, y_val, X_test, y_test, 
                       batch_size=32, num_workers=0):
    """
    Create PyTorch DataLoaders
    
    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data
        X_test, y_test: Test data
        batch_size: Batch size
        num_workers: Number of workers for data loading
        
    Returns:
        train_loader, val_loader, test_loader
    """
    train_dataset = BatteryDataset(X_train, y_train)
    val_dataset = BatteryDataset(X_val, y_val)
    test_dataset = BatteryDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                             shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                           shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, 
                            shuffle=False, num_workers=num_workers)
    
    print(f"✓ DataLoaders created (batch_size={batch_size})")
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    # Test preprocessing pipeline
    from data_loader import BatteryDataLoader
    
    print("\n" + "="*70)
    print("TESTING PREPROCESSING PIPELINE")
    print("="*70)
    
    # Load data
    loader = BatteryDataLoader()
    df = loader.load_nasa_battery_data('B0005')
    
    # Define columns
    feature_cols = ['voltage', 'current', 'temperature', 'cycle_count']
    target_cols = ['soc', 'soh', 'rul']
    
    # Initialize preprocessor
    preprocessor = BatteryPreprocessor(sequence_length=50, prediction_horizon=10)
    
    # Split data
    train_df, val_df, test_df = preprocessor.split_data(df)
    
    # Fit scalers on training data
    preprocessor.fit_scalers(train_df, feature_cols, target_cols)
    
    # Normalize
    train_df_norm = preprocessor.normalize(train_df, feature_cols, target_cols)
    val_df_norm = preprocessor.normalize(val_df, feature_cols, target_cols)
    test_df_norm = preprocessor.normalize(test_df, feature_cols, target_cols)
    
    # Create sequences
    X_train, y_train = preprocessor.create_sequences(train_df_norm, feature_cols, target_cols)
    X_val, y_val = preprocessor.create_sequences(val_df_norm, feature_cols, target_cols)
    X_test, y_test = preprocessor.create_sequences(test_df_norm, feature_cols, target_cols)
    
    print(f"\nSequence shapes:")
    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"X_val: {X_val.shape}, y_val: {y_val.shape}")
    print(f"X_test: {X_test.shape}, y_test: {y_test.shape}")
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        X_train, y_train, X_val, y_val, X_test, y_test, batch_size=16
    )
    
    print(f"\nDataLoader batches:")
    print(f"Train: {len(train_loader)} batches")
    print(f"Val: {len(val_loader)} batches")
    print(f"Test: {len(test_loader)} batches")
