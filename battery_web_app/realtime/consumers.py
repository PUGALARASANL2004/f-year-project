"""
WebSocket consumers for real-time updates
"""
import json
import asyncio
from channels.generic.websocket import AsyncWebsocketConsumer
from channels.db import database_sync_to_async
import logging

logger = logging.getLogger(__name__)


class BatteryLiveConsumer(AsyncWebsocketConsumer):
    """
    WebSocket consumer for real-time battery metrics
    """
    
    async def connect(self):
        self.battery_id = self.scope['url_route']['kwargs'].get('battery_id', 'B0001')
        self.room_group_name = f'battery_{self.battery_id}'
        
        # Join room group
        await self.channel_layer.group_add(
            self.room_group_name,
            self.channel_name
        )
        
        await self.accept()
        logger.info(f"WebSocket connected: {self.battery_id}")
        
        # Send initial data
        initial_data = await self.get_latest_battery_data()
        await self.send(text_data=json.dumps({
            'type': 'initial_data',
            'data': initial_data
        }))
    
    async def disconnect(self, close_code):
        # Leave room group
        await self.channel_layer.group_discard(
            self.room_group_name,
            self.channel_name
        )
        logger.info(f"WebSocket disconnected: {self.battery_id}")
    
    async def receive(self, text_data):
        """
        Receive message from WebSocket
        """
        try:
            data = json.loads(text_data)
            message_type = data.get('type')
            
            if message_type == 'request_update':
                # Send latest data
                latest_data = await self.get_latest_battery_data()
                await self.send(text_data=json.dumps({
                    'type': 'battery_update',
                    'data': latest_data
                }))
        
        except Exception as e:
            logger.error(f"Error in receive: {e}")
            await self.send(text_data=json.dumps({
                'type': 'error',
                'message': str(e)
            }))
    
    async def battery_update(self, event):
        """
        Receive message from room group
        """
        await self.send(text_data=json.dumps({
            'type': 'battery_update',
            'data': event['data']
        }))
    
    @database_sync_to_async
    def get_latest_battery_data(self):
        """
        Get latest battery data from database
        """
        from forecasting.models import BatteryData
        
        try:
            latest = BatteryData.objects.filter(
                battery_id=self.battery_id
            ).order_by('-timestamp').first()
            
            if latest:
                return {
                    'timestamp': latest.timestamp.isoformat(),
                    'voltage': latest.voltage,
                    'current': latest.current,
                    'temperature': latest.temperature,
                    'soc': latest.soc,
                    'soh': latest.soh,
                    'rul': latest.rul,
                    'cycle_count': latest.cycle_count,
                }
            return {}
        
        except Exception as e:
            logger.error(f"Error getting battery data: {e}")
            return {}


class PredictionProgressConsumer(AsyncWebsocketConsumer):
    """
    WebSocket consumer for prediction task progress
    """
    
    async def connect(self):
        self.task_id = self.scope['url_route']['kwargs']['task_id']
        self.room_group_name = f'prediction_{self.task_id}'
        
        await self.channel_layer.group_add(
            self.room_group_name,
            self.channel_name
        )
        
        await self.accept()
        logger.info(f"Prediction progress WebSocket connected: {self.task_id}")
    
    async def disconnect(self, close_code):
        await self.channel_layer.group_discard(
            self.room_group_name,
            self.channel_name
        )
    
    async def prediction_progress(self, event):
        """
        Send prediction progress update
        """
        await self.send(text_data=json.dumps({
            'type': 'progress',
            'data': event['data']
        }))
    
    async def prediction_complete(self, event):
        """
        Send prediction completion notification
        """
        await self.send(text_data=json.dumps({
            'type': 'complete',
            'data': event['data']
        }))


class GenerationProgressConsumer(AsyncWebsocketConsumer):
    """
    WebSocket consumer for data generation progress
    """
    
    async def connect(self):
        self.task_id = self.scope['url_route']['kwargs']['task_id']
        self.room_group_name = f'generation_{self.task_id}'
        
        await self.channel_layer.group_add(
            self.room_group_name,
            self.channel_name
        )
        
        await self.accept()
        logger.info(f"Generation progress WebSocket connected: {self.task_id}")
    
    async def disconnect(self, close_code):
        await self.channel_layer.group_discard(
            self.room_group_name,
            self.channel_name
        )
    
    async def generation_progress(self, event):
        """
        Send generation progress update
        """
        await self.send(text_data=json.dumps({
            'type': 'progress',
            'data': event['data']
        }))
    
    async def generation_complete(self, event):
        """
        Send generation completion notification
        """
        await self.send(text_data=json.dumps({
            'type': 'complete',
            'data': event['data']
        }))
