"""
Database models for battery forecasting application
"""
from django.db import models
from django.contrib.auth.models import User
from django.core.validators import MinValueValidator, MaxValueValidator
import json


class BatteryData(models.Model):
    """
    Stores battery sensor readings and calculated metrics
    """
    timestamp = models.DateTimeField(auto_now_add=True, db_index=True)
    
    # Sensor readings
    voltage = models.FloatField(
        validators=[MinValueValidator(0), MaxValueValidator(5)],
        help_text="Battery voltage in Volts"
    )
    current = models.FloatField(
        help_text="Battery current in Amperes (negative for discharge)"
    )
    temperature = models.FloatField(
        validators=[MinValueValidator(-50), MaxValueValidator(100)],
        help_text="Battery temperature in Celsius"
    )
    cycle_count = models.IntegerField(
        default=0,
        validators=[MinValueValidator(0)],
        help_text="Number of charge-discharge cycles"
    )
    
    # Calculated metrics (can be null if not yet calculated)
    soc = models.FloatField(
        null=True, blank=True,
        validators=[MinValueValidator(0), MaxValueValidator(100)],
        help_text="State of Charge (%)"
    )
    soh = models.FloatField(
        null=True, blank=True,
        validators=[MinValueValidator(0), MaxValueValidator(100)],
        help_text="State of Health (%)"
    )
    rul = models.FloatField(
        null=True, blank=True,
        validators=[MinValueValidator(0)],
        help_text="Remaining Useful Life (cycles)"
    )
    
    # Metadata
    battery_id = models.CharField(max_length=50, default='B0001', db_index=True)
    is_synthetic = models.BooleanField(default=False)
    
    class Meta:
        ordering = ['-timestamp']
        indexes = [
            models.Index(fields=['-timestamp', 'battery_id']),
        ]
        verbose_name_plural = "Battery Data"
    
    def __str__(self):
        return f"{self.battery_id} - {self.timestamp.strftime('%Y-%m-%d %H:%M:%S')}"


class Prediction(models.Model):
    """
    Stores ML model predictions
    """
    MODEL_CHOICES = [
        ('lstm', 'LSTM'),
        ('transformer', 'Transformer'),
        ('ensemble', 'Ensemble'),
    ]
    
    timestamp = models.DateTimeField(auto_now_add=True, db_index=True)
    model_type = models.CharField(max_length=20, choices=MODEL_CHOICES)
    
    # Input data reference
    battery_data = models.ForeignKey(
        BatteryData,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='predictions'
    )
    input_data = models.JSONField(help_text="Input sequence data")
    
    # Predictions
    predicted_soc = models.JSONField(help_text="Predicted SOC values")
    predicted_soh = models.JSONField(help_text="Predicted SOH values")
    predicted_rul = models.JSONField(help_text="Predicted RUL values")
    
    # Uncertainty quantification
    confidence_intervals = models.JSONField(
        null=True, blank=True,
        help_text="Confidence intervals for predictions"
    )
    
    # Metadata
    prediction_horizon = models.IntegerField(default=20)
    execution_time = models.FloatField(
        null=True, blank=True,
        help_text="Prediction execution time in seconds"
    )
    battery_id = models.CharField(max_length=50, default='B0001', db_index=True)
    user = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True)
    
    class Meta:
        ordering = ['-timestamp']
        indexes = [
            models.Index(fields=['-timestamp', 'model_type']),
        ]
    
    def __str__(self):
        return f"{self.model_type} - {self.timestamp.strftime('%Y-%m-%d %H:%M:%S')}"
    
    def get_metrics(self):
        """Get prediction metrics summary"""
        return {
            'soc_mean': sum(self.predicted_soc) / len(self.predicted_soc) if self.predicted_soc else None,
            'soh_mean': sum(self.predicted_soh) / len(self.predicted_soh) if self.predicted_soh else None,
            'rul_mean': sum(self.predicted_rul) / len(self.predicted_rul) if self.predicted_rul else None,
        }


class SyntheticDataGeneration(models.Model):
    """
    Tracks synthetic data generation tasks
    """
    MODEL_CHOICES = [
        ('gan', 'GAN (WGAN-GP)'),
        ('vae', 'VAE (β-VAE)'),
    ]
    
    STATUS_CHOICES = [
        ('pending', 'Pending'),
        ('running', 'Running'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    ]
    
    timestamp = models.DateTimeField(auto_now_add=True)
    model_type = models.CharField(max_length=20, choices=MODEL_CHOICES)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    
    # Generation parameters
    num_samples = models.IntegerField(validators=[MinValueValidator(1)])
    latent_dim = models.IntegerField(default=128)
    
    # Results
    output_file = models.CharField(max_length=255, null=True, blank=True)
    quality_metrics = models.JSONField(
        null=True, blank=True,
        help_text="Quality metrics for generated data"
    )
    
    # Metadata
    execution_time = models.FloatField(null=True, blank=True)
    error_message = models.TextField(null=True, blank=True)
    user = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True)
    
    class Meta:
        ordering = ['-timestamp']
        verbose_name_plural = "Synthetic Data Generations"
    
    def __str__(self):
        return f"{self.model_type} - {self.num_samples} samples - {self.status}"


class Anomaly(models.Model):
    """
    Stores detected anomalies in battery data
    """
    SEVERITY_CHOICES = [
        ('low', 'Low'),
        ('medium', 'Medium'),
        ('high', 'High'),
        ('critical', 'Critical'),
    ]
    
    timestamp = models.DateTimeField(auto_now_add=True, db_index=True)
    battery_data = models.ForeignKey(
        BatteryData,
        on_delete=models.CASCADE,
        related_name='anomalies'
    )
    
    # Anomaly details
    anomaly_type = models.CharField(max_length=100)
    severity = models.CharField(max_length=20, choices=SEVERITY_CHOICES)
    description = models.TextField()
    anomaly_score = models.FloatField(
        validators=[MinValueValidator(0), MaxValueValidator(1)]
    )
    
    # Metadata
    is_resolved = models.BooleanField(default=False)
    resolved_at = models.DateTimeField(null=True, blank=True)
    
    class Meta:
        ordering = ['-timestamp']
        verbose_name_plural = "Anomalies"
    
    def __str__(self):
        return f"{self.anomaly_type} - {self.severity} - {self.timestamp.strftime('%Y-%m-%d %H:%M:%S')}"


class ModelPerformance(models.Model):
    """
    Stores model performance metrics
    """
    timestamp = models.DateTimeField(auto_now_add=True)
    model_type = models.CharField(max_length=20)
    
    # Metrics
    mae = models.FloatField(help_text="Mean Absolute Error")
    rmse = models.FloatField(help_text="Root Mean Squared Error")
    mape = models.FloatField(help_text="Mean Absolute Percentage Error")
    r2_score = models.FloatField(help_text="R² Score")
    
    # Task-specific metrics
    soc_mae = models.FloatField(null=True, blank=True)
    soh_mae = models.FloatField(null=True, blank=True)
    rul_mae = models.FloatField(null=True, blank=True)
    
    # Metadata
    dataset_size = models.IntegerField()
    training_time = models.FloatField(null=True, blank=True)
    
    class Meta:
        ordering = ['-timestamp']
        verbose_name_plural = "Model Performance Metrics"
    
    def __str__(self):
        return f"{self.model_type} - MAE: {self.mae:.4f}"
