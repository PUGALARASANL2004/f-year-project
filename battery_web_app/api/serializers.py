"""
DRF Serializers for API
"""
from rest_framework import serializers
from forecasting.models import BatteryData, Prediction, SyntheticDataGeneration, Anomaly, ModelPerformance


class BatteryDataSerializer(serializers.ModelSerializer):
    class Meta:
        model = BatteryData
        fields = '__all__'
        read_only_fields = ['timestamp']


class BatteryDataCreateSerializer(serializers.ModelSerializer):
    """Serializer for creating battery data"""
    class Meta:
        model = BatteryData
        fields = ['voltage', 'current', 'temperature', 'cycle_count', 'battery_id', 'is_synthetic']


class PredictionSerializer(serializers.ModelSerializer):
    metrics = serializers.SerializerMethodField()
    
    class Meta:
        model = Prediction
        fields = '__all__'
        read_only_fields = ['timestamp', 'execution_time']
    
    def get_metrics(self, obj):
        return obj.get_metrics()


class PredictionRequestSerializer(serializers.Serializer):
    """Serializer for prediction requests"""
    model_type = serializers.ChoiceField(choices=['lstm', 'transformer', 'ensemble'])
    input_data = serializers.JSONField()
    horizon = serializers.IntegerField(default=20, min_value=1, max_value=100)
    uncertainty = serializers.BooleanField(default=False)
    battery_id = serializers.CharField(max_length=50, default='B0001')


class SyntheticDataGenerationSerializer(serializers.ModelSerializer):
    class Meta:
        model = SyntheticDataGeneration
        fields = '__all__'
        read_only_fields = ['timestamp', 'status', 'output_file', 'quality_metrics', 'execution_time', 'error_message']


class GenerationRequestSerializer(serializers.Serializer):
    """Serializer for generation requests"""
    model_type = serializers.ChoiceField(choices=['gan', 'vae'])
    num_samples = serializers.IntegerField(min_value=1, max_value=10000)
    latent_dim = serializers.IntegerField(default=128, min_value=16, max_value=512)


class AnomalySerializer(serializers.ModelSerializer):
    battery_data_info = serializers.SerializerMethodField()
    
    class Meta:
        model = Anomaly
        fields = '__all__'
        read_only_fields = ['timestamp']
    
    def get_battery_data_info(self, obj):
        return {
            'voltage': obj.battery_data.voltage,
            'current': obj.battery_data.current,
            'temperature': obj.battery_data.temperature,
            'timestamp': obj.battery_data.timestamp,
        }


class ModelPerformanceSerializer(serializers.ModelSerializer):
    class Meta:
        model = ModelPerformance
        fields = '__all__'
        read_only_fields = ['timestamp']


class TaskStatusSerializer(serializers.Serializer):
    """Serializer for Celery task status"""
    task_id = serializers.CharField()
    status = serializers.CharField()
    result = serializers.JSONField(required=False)
    error = serializers.CharField(required=False)
