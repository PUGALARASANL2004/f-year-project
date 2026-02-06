"""
WebSocket URL routing
"""
from django.urls import re_path
from . import consumers

websocket_urlpatterns = [
    re_path(r'ws/battery/live/(?P<battery_id>\w+)/$', consumers.BatteryLiveConsumer.as_asgi()),
    re_path(r'ws/predictions/(?P<task_id>[\w-]+)/$', consumers.PredictionProgressConsumer.as_asgi()),
    re_path(r'ws/generation/(?P<task_id>[\w-]+)/$', consumers.GenerationProgressConsumer.as_asgi()),
]
