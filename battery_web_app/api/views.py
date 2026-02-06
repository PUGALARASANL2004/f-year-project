"""
REST API Views
"""
from rest_framework import viewsets, status
from rest_framework.decorators import action, api_view
from rest_framework.response import Response
from rest_framework.permissions import IsAuthenticatedOrReadOnly
from django_filters.rest_framework import DjangoFilterBackend
from rest_framework.filters import SearchFilter, OrderingFilter
from django.core.cache import cache
# from celery.result import AsyncResult  # Commented out for initial testing
import logging

from forecasting.models import BatteryData, Prediction, SyntheticDataGeneration, Anomaly, ModelPerformance
from .serializers import (
    BatteryDataSerializer, BatteryDataCreateSerializer, PredictionSerializer,
    PredictionRequestSerializer, SyntheticDataGenerationSerializer,
    GenerationRequestSerializer, AnomalySerializer, ModelPerformanceSerializer,
    TaskStatusSerializer
)
# from tasks.prediction_tasks import predict_battery_performance  # Commented out for initial testing
# from tasks.generation_tasks import generate_synthetic_data  # Commented out for initial testing

logger = logging.getLogger(__name__)


class BatteryDataViewSet(viewsets.ModelViewSet):
    """
    ViewSet for battery data
    """
    queryset = BatteryData.objects.all()
    permission_classes = [IsAuthenticatedOrReadOnly]
    filter_backends = [DjangoFilterBackend, SearchFilter, OrderingFilter]
    filterset_fields = ['battery_id', 'is_synthetic']
    search_fields = ['battery_id']
    ordering_fields = ['timestamp', 'voltage', 'temperature']
    ordering = ['-timestamp']
    
    def get_serializer_class(self):
        if self.action == 'create':
            return BatteryDataCreateSerializer
        return BatteryDataSerializer
    
    @action(detail=False, methods=['get'])
    def current(self, request):
        """Get current battery status"""
        battery_id = request.query_params.get('battery_id', 'B0001')
        
        # Try cache first
        cache_key = f'battery_current_{battery_id}'
        cached_data = cache.get(cache_key)
        
        if cached_data:
            return Response(cached_data)
        
        # Get from database
        latest = self.queryset.filter(battery_id=battery_id).first()
        
        if not latest:
            return Response(
                {'error': 'No data found for this battery'},
                status=status.HTTP_404_NOT_FOUND
            )
        
        serializer = self.get_serializer(latest)
        data = serializer.data
        
        # Cache for 30 seconds
        cache.set(cache_key, data, 30)
        
        return Response(data)
    
    @action(detail=False, methods=['post'])
    def bulk_create(self, request):
        """Bulk create battery data"""
        serializer = BatteryDataCreateSerializer(data=request.data, many=True)
        serializer.is_valid(raise_exception=True)
        serializer.save()
        return Response(serializer.data, status=status.HTTP_201_CREATED)


class PredictionViewSet(viewsets.ReadOnlyModelViewSet):
    """
    ViewSet for predictions (read-only)
    """
    queryset = Prediction.objects.all()
    serializer_class = PredictionSerializer
    permission_classes = [IsAuthenticatedOrReadOnly]
    filter_backends = [DjangoFilterBackend, OrderingFilter]
    filterset_fields = ['model_type', 'battery_id']
    ordering = ['-timestamp']


@api_view(['POST'])
def predict_async(request):
    """
    Async prediction endpoint
    """
    serializer = PredictionRequestSerializer(data=request.data)
    serializer.is_valid(raise_exception=True)
    
    # Start async task
    task = predict_battery_performance.delay(
        model_type=serializer.validated_data['model_type'],
        input_data=serializer.validated_data['input_data'],
        horizon=serializer.validated_data['horizon'],
        uncertainty=serializer.validated_data['uncertainty']
    )
    
    return Response({
        'task_id': task.id,
        'status': 'pending',
        'message': 'Prediction task started'
    }, status=status.HTTP_202_ACCEPTED)


@api_view(['POST'])
def predict_sync(request):
    """
    Synchronous prediction endpoint (for small datasets)
    """
    from forecasting.services import model_service
    
    serializer = PredictionRequestSerializer(data=request.data)
    serializer.is_valid(raise_exception=True)
    
    try:
        result = model_service.make_prediction(
            model_type=serializer.validated_data['model_type'],
            input_data=serializer.validated_data['input_data'],
            horizon=serializer.validated_data['horizon'],
            uncertainty=serializer.validated_data['uncertainty']
        )
        
        # Save prediction
        prediction = Prediction.objects.create(
            model_type=serializer.validated_data['model_type'],
            input_data=serializer.validated_data['input_data'],
            predicted_soc=result['soc'],
            predicted_soh=result['soh'],
            predicted_rul=result['rul'],
            confidence_intervals=result.get('confidence_intervals'),
            prediction_horizon=serializer.validated_data['horizon'],
            execution_time=result['execution_time'],
            battery_id=serializer.validated_data['battery_id'],
            user=request.user if request.user.is_authenticated else None
        )
        
        return Response({
            'prediction_id': prediction.id,
            'result': result
        })
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return Response(
            {'error': str(e)},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@api_view(['GET'])
def task_status(request, task_id):
    """
    Check status of async task
    """
    task = AsyncResult(task_id)
    
    response_data = {
        'task_id': task_id,
        'status': task.state,
    }
    
    if task.state == 'PENDING':
        response_data['message'] = 'Task is waiting to be executed'
    elif task.state == 'PROGRESS':
        response_data['progress'] = task.info
    elif task.state == 'SUCCESS':
        response_data['result'] = task.result
    elif task.state == 'FAILURE':
        response_data['error'] = str(task.info)
    
    return Response(response_data)


@api_view(['POST'])
def generate_async(request):
    """
    Async synthetic data generation endpoint
    """
    serializer = GenerationRequestSerializer(data=request.data)
    serializer.is_valid(raise_exception=True)
    
    # Start async task
    task = generate_synthetic_data.delay(
        model_type=serializer.validated_data['model_type'],
        num_samples=serializer.validated_data['num_samples'],
        latent_dim=serializer.validated_data['latent_dim']
    )
    
    return Response({
        'task_id': task.id,
        'status': 'pending',
        'message': 'Generation task started'
    }, status=status.HTTP_202_ACCEPTED)


class SyntheticDataGenerationViewSet(viewsets.ReadOnlyModelViewSet):
    """
    ViewSet for synthetic data generation records
    """
    queryset = SyntheticDataGeneration.objects.all()
    serializer_class = SyntheticDataGenerationSerializer
    permission_classes = [IsAuthenticatedOrReadOnly]
    filter_backends = [DjangoFilterBackend, OrderingFilter]
    filterset_fields = ['model_type', 'status']
    ordering = ['-timestamp']


class AnomalyViewSet(viewsets.ReadOnlyModelViewSet):
    """
    ViewSet for anomalies
    """
    queryset = Anomaly.objects.all()
    serializer_class = AnomalySerializer
    permission_classes = [IsAuthenticatedOrReadOnly]
    filter_backends = [DjangoFilterBackend, OrderingFilter]
    filterset_fields = ['severity', 'anomaly_type', 'is_resolved']
    ordering = ['-timestamp']
    
    @action(detail=False, methods=['get'])
    def recent(self, request):
        """Get recent unresolved anomalies"""
        anomalies = self.queryset.filter(is_resolved=False)[:10]
        serializer = self.get_serializer(anomalies, many=True)
        return Response(serializer.data)


class ModelPerformanceViewSet(viewsets.ReadOnlyModelViewSet):
    """
    ViewSet for model performance metrics
    """
    queryset = ModelPerformance.objects.all()
    serializer_class = ModelPerformanceSerializer
    permission_classes = [IsAuthenticatedOrReadOnly]
    filter_backends = [DjangoFilterBackend, OrderingFilter]
    filterset_fields = ['model_type']
    ordering = ['-timestamp']


@api_view(['GET'])
def analytics_trends(request):
    """
    Get analytics trends
    """
    from django.db.models import Avg, Count
    from django.utils import timezone
    from datetime import timedelta
    
    battery_id = request.query_params.get('battery_id', 'B0001')
    days = int(request.query_params.get('days', 7))
    
    cutoff_date = timezone.now() - timedelta(days=days)
    
    # Get trends
    data = BatteryData.objects.filter(
        battery_id=battery_id,
        timestamp__gte=cutoff_date
    ).values('timestamp', 'voltage', 'current', 'temperature', 'soc', 'soh', 'rul')
    
    return Response({
        'battery_id': battery_id,
        'period_days': days,
        'data': list(data)
    })
