"""
Admin configuration for forecasting app
"""
from django.contrib import admin
from .models import BatteryData, Prediction, SyntheticDataGeneration, Anomaly, ModelPerformance


@admin.register(BatteryData)
class BatteryDataAdmin(admin.ModelAdmin):
    list_display = ['battery_id', 'timestamp', 'voltage', 'current', 'temperature', 'soc', 'soh', 'rul', 'is_synthetic']
    list_filter = ['battery_id', 'is_synthetic', 'timestamp']
    search_fields = ['battery_id']
    date_hierarchy = 'timestamp'
    readonly_fields = ['timestamp']
    
    fieldsets = (
        ('Identification', {
            'fields': ('battery_id', 'timestamp', 'is_synthetic')
        }),
        ('Sensor Readings', {
            'fields': ('voltage', 'current', 'temperature', 'cycle_count')
        }),
        ('Calculated Metrics', {
            'fields': ('soc', 'soh', 'rul')
        }),
    )


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ['model_type', 'battery_id', 'timestamp', 'prediction_horizon', 'execution_time', 'user']
    list_filter = ['model_type', 'battery_id', 'timestamp']
    search_fields = ['battery_id']
    date_hierarchy = 'timestamp'
    readonly_fields = ['timestamp', 'execution_time']
    
    fieldsets = (
        ('Model Information', {
            'fields': ('model_type', 'battery_id', 'prediction_horizon', 'user')
        }),
        ('Input', {
            'fields': ('battery_data', 'input_data'),
            'classes': ('collapse',)
        }),
        ('Predictions', {
            'fields': ('predicted_soc', 'predicted_soh', 'predicted_rul')
        }),
        ('Uncertainty', {
            'fields': ('confidence_intervals',),
            'classes': ('collapse',)
        }),
        ('Metadata', {
            'fields': ('timestamp', 'execution_time')
        }),
    )


@admin.register(SyntheticDataGeneration)
class SyntheticDataGenerationAdmin(admin.ModelAdmin):
    list_display = ['model_type', 'num_samples', 'status', 'timestamp', 'execution_time', 'user']
    list_filter = ['model_type', 'status', 'timestamp']
    readonly_fields = ['timestamp', 'execution_time']
    
    fieldsets = (
        ('Generation Parameters', {
            'fields': ('model_type', 'num_samples', 'latent_dim', 'user')
        }),
        ('Status', {
            'fields': ('status', 'timestamp', 'execution_time')
        }),
        ('Results', {
            'fields': ('output_file', 'quality_metrics', 'error_message')
        }),
    )


@admin.register(Anomaly)
class AnomalyAdmin(admin.ModelAdmin):
    list_display = ['anomaly_type', 'severity', 'timestamp', 'anomaly_score', 'is_resolved']
    list_filter = ['severity', 'anomaly_type', 'is_resolved', 'timestamp']
    search_fields = ['anomaly_type', 'description']
    date_hierarchy = 'timestamp'
    readonly_fields = ['timestamp']
    
    actions = ['mark_as_resolved']
    
    def mark_as_resolved(self, request, queryset):
        from django.utils import timezone
        queryset.update(is_resolved=True, resolved_at=timezone.now())
    mark_as_resolved.short_description = "Mark selected anomalies as resolved"


@admin.register(ModelPerformance)
class ModelPerformanceAdmin(admin.ModelAdmin):
    list_display = ['model_type', 'timestamp', 'mae', 'rmse', 'r2_score', 'dataset_size']
    list_filter = ['model_type', 'timestamp']
    readonly_fields = ['timestamp']
    
    fieldsets = (
        ('Model Information', {
            'fields': ('model_type', 'timestamp', 'dataset_size', 'training_time')
        }),
        ('Overall Metrics', {
            'fields': ('mae', 'rmse', 'mape', 'r2_score')
        }),
        ('Task-Specific Metrics', {
            'fields': ('soc_mae', 'soh_mae', 'rul_mae')
        }),
    )
