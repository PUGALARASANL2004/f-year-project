"""
Forecasting app URL configuration
"""
from django.urls import path, re_path

from . import views

app_name = 'forecasting'

urlpatterns = [
    path('', views.dashboard, name='dashboard'),
    path('forecasting/', views.forecasting_page, name='forecasting'),
    path('generate/', views.generate_page, name='generate'),
    path('analytics/', views.analytics_page, name='analytics'),
    path('3d-battery/', views.battery_3d_page, name='battery-3d'),
    path('3d-advanced/', views.advanced_3d_page, name='advanced-3d'),
    path('report/view/', views.report_viewer_page, name='report-viewer'),
    path('report/download/', views.generate_report_view, name='report-download'),
    path('report/download/', views.generate_report_view, name='report-download'),
    
    # Auth paths with wildcard capture for Clerk sub-routes
    re_path(r'^sign-in/.*$', views.sign_in_view, name='sign-in'),
    re_path(r'^sign-up/.*$', views.sign_up_view, name='sign-up'),
    path('sign-in/', views.sign_in_view, name='sign-in-base'),
    path('sign-up/', views.sign_up_view, name='sign-up-base'),
]


