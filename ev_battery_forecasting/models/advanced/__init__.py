"""
Advanced Models Package
Contains state-of-the-art battery forecasting models
"""

from .ensemble_forecaster import EnsembleBatteryForecaster, EnsembleLoss
from .diffusion_model import BatteryDiffusionUNet, BatteryDiffusionModel
from .gnn_pack_model import BatteryPackGNN, BatteryPackGraphBuilder
from .digital_twin import AdvancedDigitalTwin, BatteryPhysicsParams

__all__ = [
    'EnsembleBatteryForecaster',
    'EnsembleLoss',
    'BatteryDiffusionUNet',
    'BatteryDiffusionModel',
    'BatteryPackGNN',
    'BatteryPackGraphBuilder',
    'AdvancedDigitalTwin',
    'BatteryPhysicsParams'
]

__version__ = '2.0.0'
__author__ = 'Pugalarasan'
