"""
Battery Performance Report Generation Service
Generates comprehensive PDF reports with metrics, charts, and analytics
"""
from io import BytesIO
from datetime import timedelta
from django.utils import timezone
from django.db.models import Avg, Max, Min
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak, Image
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.pdfgen import canvas

from .models import BatteryData, Prediction, Anomaly


class ReportService:
    """Service for generating battery performance reports"""
    
    @staticmethod
    def generate_battery_report(battery_id='B0001', days=7, include_predictions=True):
        """
        Generate comprehensive battery performance report
        
        Args:
            battery_id: Battery identifier
            days: Number of days of historical data to include
            include_predictions: Whether to include AI predictions
            
        Returns:
            BytesIO: PDF file buffer
        """
        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter,
                               rightMargin=72, leftMargin=72,
                               topMargin=72, bottomMargin=18)
        
        # Container for the 'Flowable' objects
        elements = []
        
        # Define styles
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#1a73e8'),
            spaceAfter=30,
            alignment=TA_CENTER
        )
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#1a73e8'),
            spaceAfter=12,
            spaceBefore=12
        )
        
        # Title
        title = Paragraph(f"Battery Performance Report", title_style)
        elements.append(title)
        
        # Report metadata
        report_date = timezone.now().strftime('%Y-%m-%d %H:%M:%S')
        metadata_data = [
            ['Battery ID:', battery_id],
            ['Report Date:', report_date],
            ['Analysis Period:', f'{days} days'],
        ]
        metadata_table = Table(metadata_data, colWidths=[2*inch, 4*inch])
        metadata_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f0f0f0')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey)
        ]))
        elements.append(metadata_table)
        elements.append(Spacer(1, 20))
        
        # Get battery data
        cutoff_date = timezone.now() - timedelta(days=days)
        battery_data = BatteryData.objects.filter(
            battery_id=battery_id,
            timestamp__gte=cutoff_date
        ).order_by('timestamp')
        
        # Current Status Section
        elements.append(Paragraph("Current Battery Status", heading_style))
        
        latest_data = battery_data.last()
        if latest_data:
            status_data = [
                ['Metric', 'Value', 'Status'],
                ['Voltage', f'{latest_data.voltage:.2f} V', ReportService._get_status(latest_data.voltage, 3.0, 4.2)],
                ['Current', f'{latest_data.current:.2f} A', ReportService._get_status(abs(latest_data.current), 0, 4.0)],
                ['Temperature', f'{latest_data.temperature:.1f} °C', ReportService._get_status(latest_data.temperature, 20, 45)],
                ['State of Charge', f'{latest_data.soc:.1f}%', ReportService._get_status(latest_data.soc, 20, 100)],
                ['State of Health', f'{latest_data.soh:.1f}%', ReportService._get_status(latest_data.soh, 70, 100)],
            ]
            
            status_table = Table(status_data, colWidths=[2*inch, 1.5*inch, 2*inch])
            status_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1a73e8')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 12),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            elements.append(status_table)
        else:
            elements.append(Paragraph("No current data available", styles['Normal']))
        
        elements.append(Spacer(1, 20))
        
        # Statistical Summary
        elements.append(Paragraph("Statistical Summary", heading_style))
        
        stats = battery_data.aggregate(
            avg_voltage=Avg('voltage'),
            max_voltage=Max('voltage'),
            min_voltage=Min('voltage'),
            avg_temp=Avg('temperature'),
            max_temp=Max('temperature'),
            min_temp=Min('temperature'),
            avg_soc=Avg('soc'),
            avg_soh=Avg('soh'),
        )
        
        stats_data = [
            ['Metric', 'Average', 'Maximum', 'Minimum'],
            ['Voltage (V)', f"{stats['avg_voltage']:.2f}" if stats['avg_voltage'] else 'N/A',
             f"{stats['max_voltage']:.2f}" if stats['max_voltage'] else 'N/A',
             f"{stats['min_voltage']:.2f}" if stats['min_voltage'] else 'N/A'],
            ['Temperature (°C)', f"{stats['avg_temp']:.1f}" if stats['avg_temp'] else 'N/A',
             f"{stats['max_temp']:.1f}" if stats['max_temp'] else 'N/A',
             f"{stats['min_temp']:.1f}" if stats['min_temp'] else 'N/A'],
            ['SOC (%)', f"{stats['avg_soc']:.1f}" if stats['avg_soc'] else 'N/A', '-', '-'],
            ['SOH (%)', f"{stats['avg_soh']:.1f}" if stats['avg_soh'] else 'N/A', '-', '-'],
        ]
        
        stats_table = Table(stats_data, colWidths=[2*inch, 1.5*inch, 1.5*inch, 1.5*inch])
        stats_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1a73e8')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        elements.append(stats_table)
        elements.append(Spacer(1, 20))
        
        # Generate and add charts
        if battery_data.exists():
            elements.append(PageBreak())
            elements.append(Paragraph("Historical Trends", heading_style))
            
            # Voltage and Current Chart
            chart_buffer = ReportService._generate_voltage_current_chart(battery_data)
            if chart_buffer:
                img = Image(chart_buffer, width=6*inch, height=3*inch)
                elements.append(img)
                elements.append(Spacer(1, 10))
            
            # Temperature Chart
            temp_chart_buffer = ReportService._generate_temperature_chart(battery_data)
            if temp_chart_buffer:
                img = Image(temp_chart_buffer, width=6*inch, height=3*inch)
                elements.append(img)
                elements.append(Spacer(1, 10))
            
            # SOC and SOH Chart
            soc_soh_buffer = ReportService._generate_soc_soh_chart(battery_data)
            if soc_soh_buffer:
                img = Image(soc_soh_buffer, width=6*inch, height=3*inch)
                elements.append(img)
        
        # AI Predictions Section
        if include_predictions:
            elements.append(PageBreak())
            elements.append(Paragraph("AI Predictions", heading_style))
            
            recent_predictions = Prediction.objects.filter(
                battery_id=battery_id
            ).order_by('-timestamp')[:5]
            
            if recent_predictions.exists():
                pred_data = [['Model', 'Date', 'SOC Avg', 'SOH Avg', 'RUL Avg', 'Exec Time']]
                for pred in recent_predictions:
                    pred_data.append([
                        pred.model_type.upper(),
                        pred.timestamp.strftime('%Y-%m-%d %H:%M'),
                        f"{pred.predicted_soc[0]:.1f}%" if pred.predicted_soc else 'N/A',
                        f"{pred.predicted_soh[0]:.1f}%" if pred.predicted_soh else 'N/A',
                        f"{pred.predicted_rul[0]:.0f} cycles" if pred.predicted_rul else 'N/A',
                        f"{pred.execution_time:.2f}s"
                    ])
                
                pred_table = Table(pred_data, colWidths=[0.8*inch, 1.5*inch, 1*inch, 1*inch, 1.2*inch, 1*inch])
                pred_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1a73e8')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 9),
                    ('FONTSIZE', (0, 1), (-1, -1), 8),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black)
                ]))
                elements.append(pred_table)
            else:
                elements.append(Paragraph("No predictions available", styles['Normal']))
        
        # Alerts Section
        elements.append(Spacer(1, 20))
        elements.append(Paragraph("Active Alerts & Anomalies", heading_style))
        
        active_alerts = Anomaly.objects.filter(
            battery_data__battery_id=battery_id,
            is_resolved=False
        ).order_by('-timestamp')[:10]
        
        if active_alerts.exists():
            alert_data = [['Severity', 'Type', 'Description', 'Time']]
            for alert in active_alerts:
                alert_data.append([
                    alert.severity.upper(),
                    alert.anomaly_type.replace('_', ' ').title(),
                    alert.description[:50] + '...' if len(alert.description) > 50 else alert.description,
                    alert.timestamp.strftime('%Y-%m-%d %H:%M')
                ])
            
            alert_table = Table(alert_data, colWidths=[1*inch, 1.5*inch, 2.5*inch, 1.5*inch])
            alert_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#ea4335')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('FONTSIZE', (0, 1), (-1, -1), 8),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            elements.append(alert_table)
        else:
            elements.append(Paragraph("✓ No active alerts - Battery operating normally", styles['Normal']))
        
        # Footer
        elements.append(Spacer(1, 30))
        footer_style = ParagraphStyle(
            'Footer',
            parent=styles['Normal'],
            fontSize=8,
            textColor=colors.grey,
            alignment=TA_CENTER
        )
        footer_text = f"Generated by EV Battery Monitoring System | {report_date}"
        elements.append(Paragraph(footer_text, footer_style))
        
        # Build PDF
        doc.build(elements)
        
        # Get the value of the BytesIO buffer
        pdf = buffer.getvalue()
        buffer.close()
        
        return pdf
    
    @staticmethod
    def _get_status(value, min_good, max_good):
        """Determine status based on value range"""
        if value is None:
            return 'Unknown'
        if min_good <= value <= max_good:
            return '✓ Normal'
        elif value < min_good:
            return '⚠ Low'
        else:
            return '⚠ High'
    
    @staticmethod
    def _generate_voltage_current_chart(battery_data):
        """Generate voltage and current trend chart"""
        try:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
            
            timestamps = [data.timestamp for data in battery_data]
            voltages = [data.voltage for data in battery_data]
            currents = [data.current for data in battery_data]
            
            # Voltage plot
            ax1.plot(timestamps, voltages, color='#1a73e8', linewidth=2)
            ax1.set_ylabel('Voltage (V)', fontsize=10, fontweight='bold')
            ax1.set_title('Voltage Trend', fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
            plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
            
            # Current plot
            ax2.plot(timestamps, currents, color='#34a853', linewidth=2)
            ax2.set_ylabel('Current (A)', fontsize=10, fontweight='bold')
            ax2.set_xlabel('Time', fontsize=10, fontweight='bold')
            ax2.set_title('Current Trend', fontsize=12, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            ax2.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
            plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
            
            plt.tight_layout()
            
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
            buffer.seek(0)
            plt.close()
            
            return buffer
        except Exception as e:
            print(f"Error generating voltage/current chart: {e}")
            return None
    
    @staticmethod
    def _generate_temperature_chart(battery_data):
        """Generate temperature trend chart"""
        try:
            fig, ax = plt.subplots(figsize=(8, 3))
            
            timestamps = [data.timestamp for data in battery_data]
            temperatures = [data.temperature for data in battery_data]
            
            ax.plot(timestamps, temperatures, color='#ea4335', linewidth=2)
            ax.fill_between(timestamps, temperatures, alpha=0.3, color='#ea4335')
            ax.set_ylabel('Temperature (°C)', fontsize=10, fontweight='bold')
            ax.set_xlabel('Time', fontsize=10, fontweight='bold')
            ax.set_title('Temperature Trend', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
            
            # Add temperature zones
            ax.axhline(y=55, color='red', linestyle='--', alpha=0.5, label='Hot Zone')
            ax.axhline(y=45, color='orange', linestyle='--', alpha=0.5, label='Warm Zone')
            ax.legend(loc='upper right', fontsize=8)
            
            plt.tight_layout()
            
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
            buffer.seek(0)
            plt.close()
            
            return buffer
        except Exception as e:
            print(f"Error generating temperature chart: {e}")
            return None
    
    @staticmethod
    def _generate_soc_soh_chart(battery_data):
        """Generate SOC and SOH trend chart"""
        try:
            fig, ax = plt.subplots(figsize=(8, 3))
            
            timestamps = [data.timestamp for data in battery_data]
            soc_values = [data.soc for data in battery_data if data.soc is not None]
            soh_values = [data.soh for data in battery_data if data.soh is not None]
            soc_timestamps = [data.timestamp for data in battery_data if data.soc is not None]
            soh_timestamps = [data.timestamp for data in battery_data if data.soh is not None]
            
            if soc_values:
                ax.plot(soc_timestamps, soc_values, color='#1a73e8', linewidth=2, label='SOC (%)')
            if soh_values:
                ax.plot(soh_timestamps, soh_values, color='#fbbc04', linewidth=2, label='SOH (%)')
            
            ax.set_ylabel('Percentage (%)', fontsize=10, fontweight='bold')
            ax.set_xlabel('Time', fontsize=10, fontweight='bold')
            ax.set_title('State of Charge & State of Health Trends', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='best', fontsize=9)
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
            
            plt.tight_layout()
            
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
            buffer.seek(0)
            plt.close()
            
            return buffer
        except Exception as e:
            print(f"Error generating SOC/SOH chart: {e}")
            return None
