"""
API URL Configuration
"""
from django.urls import path, include
from rest_framework.routers import DefaultRouter
from . import views

router = DefaultRouter()
router.register(r'battery', views.BatteryDataViewSet, basename='battery')
router.register(r'predictions', views.PredictionViewSet, basename='predictions')
router.register(r'generations', views.SyntheticDataGenerationViewSet, basename='generations')
router.register(r'anomalies', views.AnomalyViewSet, basename='anomalies')
router.register(r'performance', views.ModelPerformanceViewSet, basename='performance')

urlpatterns = [
    path('', include(router.urls)),
    path('predict/async/', views.predict_async, name='predict-async'),
    path('predict/sync/', views.predict_sync, name='predict-sync'),
    path('predict/status/<str:task_id>/', views.task_status, name='task-status'),
    path('generate/async/', views.generate_async, name='generate-async'),
    path('analytics/trends/', views.analytics_trends, name='analytics-trends'),
]
