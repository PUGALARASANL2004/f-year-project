"""
Populate database with 100 diverse battery input samples
This script generates realistic battery data and stores it in the database
"""

import os
import sys
import django
import numpy as np
from datetime import datetime, timedelta
import random

# Setup Django environment
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'battery_web_app.settings')
django.setup()

from forecasting.models import BatteryData, Anomaly
from django.utils import timezone

print("\n" + "="*70)
print("🔋 POPULATING DATABASE WITH 100 BATTERY SAMPLES")
print("="*70)

def generate_realistic_battery_data(sample_id):
    """
    Generate realistic battery sensor data
    """
    # Different battery states
    states = ['healthy', 'degrading', 'critical', 'charging', 'discharging']
    state = random.choice(states)
    
    if state == 'healthy':
        voltage = np.random.uniform(3.8, 4.2)
        current = np.random.uniform(-2.0, 2.0)
        temperature = np.random.uniform(20, 30)
        soc = np.random.uniform(60, 100)
        soh = np.random.uniform(95, 100)
        rul = np.random.uniform(800, 1000)
        cycle_count = np.random.randint(0, 200)
        
    elif state == 'degrading':
        voltage = np.random.uniform(3.5, 3.9)
        current = np.random.uniform(-3.0, 1.5)
        temperature = np.random.uniform(25, 40)
        soc = np.random.uniform(30, 70)
        soh = np.random.uniform(70, 90)
        rul = np.random.uniform(300, 600)
        cycle_count = np.random.randint(200, 500)
        
    elif state == 'critical':
        voltage = np.random.uniform(3.0, 3.5)
        current = np.random.uniform(-4.0, 1.0)
        temperature = np.random.uniform(35, 50)
        soc = np.random.uniform(10, 40)
        soh = np.random.uniform(50, 70)
        rul = np.random.uniform(50, 200)
        cycle_count = np.random.randint(500, 1000)
        
    elif state == 'charging':
        voltage = np.random.uniform(3.9, 4.2)
        current = np.random.uniform(1.0, 5.0)
        temperature = np.random.uniform(25, 35)
        soc = np.random.uniform(40, 95)
        soh = np.random.uniform(80, 100)
        rul = np.random.uniform(500, 900)
        cycle_count = np.random.randint(100, 400)
        
    else:  # discharging
        voltage = np.random.uniform(3.4, 3.9)
        current = np.random.uniform(-5.0, -1.0)
        temperature = np.random.uniform(20, 40)
        soc = np.random.uniform(20, 80)
        soh = np.random.uniform(75, 95)
        rul = np.random.uniform(400, 800)
        cycle_count = np.random.randint(150, 450)
    
    return {
        'voltage': round(voltage, 2),
        'current': round(current, 2),
        'temperature': round(temperature, 2),
        'soc': round(soc, 2),
        'soh': round(soh, 2),
        'rul': round(rul, 2),
        'cycle_count': cycle_count,
        'state': state
    }

# Clear existing data (optional)
print("\n🗑️  Clearing existing data...")
BatteryData.objects.all().delete()
Anomaly.objects.all().delete()
print("✓ Database cleared")

# Generate 100 samples
print("\n📊 Generating 100 battery samples...")
base_time = timezone.now() - timedelta(hours=100)

samples_created = 0
anomalies_created = 0

for i in range(100):
    # Generate data
    data = generate_realistic_battery_data(i)
    
    # Create timestamp (spread over last 100 hours)
    timestamp = base_time + timedelta(hours=i)
    
    # Create battery data record
    battery_data = BatteryData.objects.create(
        voltage=data['voltage'],
        current=data['current'],
        temperature=data['temperature'],
        soc=data['soc'],
        soh=data['soh'],
        rul=data['rul'],
        cycle_count=data['cycle_count'],
        battery_id=f"B{str(i+1).zfill(4)}",
        timestamp=timestamp
    )
    
    samples_created += 1
    
    # Create anomaly if critical
    if data['state'] == 'critical' or data['soh'] < 70 or data['temperature'] > 45:
        severity = 'critical' if data['soh'] < 60 else 'high'
        Anomaly.objects.create(
            battery_data=battery_data,
            anomaly_type='battery_health',
            severity=severity,
            description=f"Battery health concern: SOH={data['soh']:.1f}%, Temp={data['temperature']:.1f}°C",
            anomaly_score=0.85 if severity == 'critical' else 0.65,
            is_resolved=False
        )
        anomalies_created += 1
    
    # Progress indicator
    if (i + 1) % 10 == 0:
        print(f"  ✓ Created {i + 1}/100 samples...")

print(f"\n✅ Database population completed!")
print(f"\n📊 Summary:")
print(f"   Battery Data Records: {samples_created}")
print(f"   Anomalies: {anomalies_created}")

# Display statistics
print(f"\n📈 Data Statistics:")
all_data = BatteryData.objects.all()
print(f"   Total Records: {all_data.count()}")

if all_data.exists():
    print(f"   Voltage Range: {all_data.order_by('voltage').first().voltage:.2f}V - {all_data.order_by('-voltage').first().voltage:.2f}V")
    print(f"   Temperature Range: {all_data.order_by('temperature').first().temperature:.2f}°C - {all_data.order_by('-temperature').first().temperature:.2f}°C")
    print(f"   SOC Range: {all_data.order_by('soc').first().soc:.2f}% - {all_data.order_by('-soc').first().soc:.2f}%")
    print(f"   SOH Range: {all_data.order_by('soh').first().soh:.2f}% - {all_data.order_by('-soh').first().soh:.2f}%")

# Display anomaly statistics
print(f"\n⚠️  Anomaly Statistics:")
total_anomalies = Anomaly.objects.all().count()
critical_anomalies = Anomaly.objects.filter(severity='critical').count()
high_anomalies = Anomaly.objects.filter(severity='high').count()
print(f"   Total Anomalies: {total_anomalies}")
print(f"   Critical: {critical_anomalies}")
print(f"   High: {high_anomalies}")

print("\n" + "="*70)
print("✅ DATABASE READY!")
print("="*70)
print(f"\n🌐 View your data at: http://localhost:8000/")
print(f"📊 Analytics: http://localhost:8000/analytics/")
print(f"🔔 Anomalies: http://localhost:8000/forecasting/")
print(f"\n💡 Refresh your browser to see the new data!")
