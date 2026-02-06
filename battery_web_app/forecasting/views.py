"""
Forecasting app views
"""
from django.shortcuts import render
from django.http import JsonResponse
from forecasting.models import BatteryData, Prediction, Anomaly
from django.db.models import Avg, Count, Min, Max
from django.utils import timezone
from datetime import timedelta


def dashboard(request):
    """
    Main dashboard view
    """
    # Get latest battery data
    latest_data = BatteryData.objects.order_by('-timestamp').first()
    
    # Get recent anomalies
    recent_anomalies = Anomaly.objects.filter(is_resolved=False).order_by('-timestamp')[:5]
    
    # Get recent predictions
    recent_predictions = Prediction.objects.order_by('-timestamp')[:5]
    
    context = {
        'latest_data': latest_data,
        'recent_anomalies': recent_anomalies,
        'recent_predictions': recent_predictions,
        'page_title': 'Dashboard - Battery Monitoring',
    }
    
    return render(request, 'dashboard.html', context)


def forecasting_page(request):
    """
    Forecasting interface view
    """
    context = {
        'page_title': 'AI Prediction Studio',
    }
    return render(request, 'forecasting.html', context)


def generate_page(request):
    """
    Synthetic data generation view
    """
    context = {
        'page_title': 'Synthetic Data Lab',
    }
    return render(request, 'generate.html', context)


def analytics_page(request):
    """
    Analytics dashboard view
    """
    # Get analytics data
    week_ago = timezone.now() - timedelta(days=7)
    
    battery_stats = BatteryData.objects.filter(
        timestamp__gte=week_ago
    ).aggregate(
        avg_voltage=Avg('voltage'),
        avg_temperature=Avg('temperature'),
        avg_soc=Avg('soc'),
        avg_soh=Avg('soh'),
        count=Count('id')
    )
    
    context = {
        'page_title': 'Deep Insights Dashboard',
        'battery_stats': battery_stats,
    }
    return render(request, 'analytics.html', context)


def battery_3d_page(request):
    """
    3D battery visualization view
    """
    context = {
        'page_title': '3D Battery Explorer',
    }
    return render(request, 'battery_3d.html', context)


def advanced_3d_page(request):
    """
    Advanced 3D Visualizations view
    """
    context = {
        'page_title': 'Advanced 3D Visualizations',
    }
    return render(request, 'advanced_3d.html', context)


def generate_report_view(request):
    """
    Generate and download battery performance report as PDF
    """
    from django.http import HttpResponse
    from .report_service import ReportService
    
    battery_id = request.GET.get('battery_id', 'B0001')
    days = int(request.GET.get('days', 7))
    include_predictions = request.GET.get('predictions', 'true').lower() == 'true'
    
    try:
        # Generate PDF report
        pdf = ReportService.generate_battery_report(
            battery_id=battery_id,
            days=days,
            include_predictions=include_predictions
        )
        
        # Create HTTP response with PDF
        response = HttpResponse(pdf, content_type='application/pdf')
        response['Content-Disposition'] = f'attachment; filename="battery_report_{battery_id}_{timezone.now().strftime("%Y%m%d_%H%M%S")}.pdf"'
        
        return response
    except Exception as e:
        return HttpResponse(f'Error generating report: {str(e)}', status=500)


def report_viewer_page(request):
    """
    Online report viewer page
    """
    battery_id = request.GET.get('battery_id', 'B0001')
    days = int(request.GET.get('days', 7))
    
    # Get data for online viewing
    cutoff_date = timezone.now() - timedelta(days=days)
    
    battery_data = BatteryData.objects.filter(
        battery_id=battery_id,
        timestamp__gte=cutoff_date
    ).order_by('timestamp')
    
    latest_data = battery_data.last()
    
    # Get statistics
    stats = battery_data.aggregate(
        avg_voltage=Avg('voltage'),
        max_voltage=Avg('voltage'),
        min_voltage=Min('voltage'),
        avg_temp=Avg('temperature'),
        max_temp=Max('temperature'),
        min_temp=Min('temperature'),
        avg_soc=Avg('soc'),
        avg_soh=Avg('soh'),
    )
    
    # Get recent predictions
    recent_predictions = Prediction.objects.filter(
        battery_id=battery_id
    ).order_by('-timestamp')[:5]
    
    # Get active alerts
    active_alerts = Anomaly.objects.filter(
        battery_data__battery_id=battery_id,
        is_resolved=False
    ).order_by('-timestamp')[:10]
    
    context = {
        'page_title': 'Battery Performance Report',
        'battery_id': battery_id,
        'days': days,
        'latest_data': latest_data,
        'stats': stats,
        'battery_data': battery_data,
        'recent_predictions': recent_predictions,
        'active_alerts': active_alerts,
        'report_date': timezone.now(),
    }
    
    return render(request, 'report_viewer.html', context)


def sign_in_view(request):
    """
    Sign In page view
    """
    context = {
        'page_title': 'Sign In - Battery Forecasting',
    }
    return render(request, 'sign_in.html', context)


def sign_up_view(request):
    """
    Sign Up page view
    """
    context = {
        'page_title': 'Sign Up - Battery Forecasting',
    }
    return render(request, 'sign_up.html', context)
