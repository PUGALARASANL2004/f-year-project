"""
Advanced Digital Twin with Real-Time Physics Simulation
Combines electrochemical models with AI predictions for realistic battery behavior
Includes thermal runaway detection and multi-scenario simulation
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
from scipy.integrate import odeint
import warnings
warnings.filterwarnings('ignore')


@dataclass
class BatteryPhysicsParams:
    """Physical parameters for battery electrochemical model"""
    
    # Cell specifications
    nominal_capacity: float = 3.0  # Ah
    nominal_voltage: float = 3.7  # V
    max_voltage: float = 4.2  # V
    min_voltage: float = 2.5  # V
    
    # Electrochemical parameters
    internal_resistance: float = 0.05  # Ohms
    charge_transfer_resistance: float = 0.02  # Ohms
    diffusion_resistance: float = 0.03  # Ohms
    double_layer_capacitance: float = 1000.0  # F
    
    # Thermal parameters
    thermal_mass: float = 50.0  # J/K
    heat_transfer_coeff: float = 10.0  # W/K
    ambient_temperature: float = 25.0  # °C
    arrhenius_factor: float = 0.05  # 1/K
    
    # Aging parameters
    sei_growth_rate: float = 1e-8  # mol/s
    lithium_plating_threshold: float = 0.0  # V (vs Li/Li+)
    calendar_aging_rate: float = 1e-7  # per day
    cycle_aging_rate: float = 1e-5  # per cycle
    
    # State limits
    soc_min: float = 10.0  # %
    soc_max: float = 100.0  # %
    temp_min: float = -20.0  # °C
    temp_max: float = 60.0  # °C


class ElectrochemicalModel:
    """
    Simplified electrochemical model based on equivalent circuit
    Implements SPM (Single Particle Model) approximation
    """
    
    def __init__(self, params: BatteryPhysicsParams):
        self.params = params
        
    def compute_voltage(
        self, 
        soc: float, 
        current: float, 
        temperature: float,
        soh: float = 100.0
    ) -> float:
        """
        Compute cell voltage using OCV + overpotentials
        
        Args:
            soc: State of charge (0-100%)
            current: Applied current (A, positive = discharge)
            temperature: Cell temperature (°C)
            soh: State of health (0-100%)
            
        Returns:
            Cell voltage (V)
        """
        # Open Circuit Voltage (OCV) - empirical fit
        ocv = self._compute_ocv(soc / 100.0)
        
        # Aging effect on resistance
        resistance_multiplier = 1.0 + (1.0 - soh / 100.0) * 2.0
        
        # Temperature effect on resistance (Arrhenius)
        temp_factor = np.exp(
            -self.params.arrhenius_factor * (temperature - 25.0)
        )
        
        # Total resistance
        r_total = (
            self.params.internal_resistance + 
            self.params.charge_transfer_resistance
        ) * resistance_multiplier * temp_factor
        
        # Voltage = OCV - IR drop
        voltage = ocv - current * r_total
        
        # Clip to valid range
        return np.clip(voltage, self.params.min_voltage, self.params.max_voltage)
    
    def _compute_ocv(self, soc_normalized: float) -> float:
        """
        Compute Open Circuit Voltage from SOC
        Uses empirical polynomial fit
        
        Args:
            soc_normalized: SOC in range [0, 1]
            
        Returns:
            OCV in volts
        """
        # Polynomial coefficients (fitted to typical Li-ion OCV curve)
        coeffs = [
            3.80,   # Constant
            0.70,   # Linear
            -1.20,  # Quadratic
            1.50,   # Cubic
            -0.80   # Quartic
        ]
        
        soc = np.clip(soc_normalized, 0.0, 1.0)
        ocv = sum(c * (soc ** i) for i, c in enumerate(coeffs))
        
        return np.clip(ocv, self.params.min_voltage, self.params.max_voltage)
    
    def compute_heat_generation(
        self, 
        current: float, 
        voltage: float, 
        ocv: float
    ) -> float:
        """
        Compute heat generation rate
        
        Args:
            current: Applied current (A)
            voltage: Terminal voltage (V)
            ocv: Open circuit voltage (V)
            
        Returns:
            Heat generation rate (W)
        """
        # Joule heating (irreversible)
        q_joule = current ** 2 * self.params.internal_resistance
        
        # Electrochemical heating (reversible)
        q_electrochem = current * (ocv - voltage)
        
        return q_joule + q_electrochem


class ThermalModel:
    """Thermal dynamics model"""
    
    def __init__(self, params: BatteryPhysicsParams):
        self.params = params
    
    def compute_temperature_dynamics(
        self,
        state: np.ndarray,
        t: float,
        heat_gen: float
    ) -> np.ndarray:
        """
        Compute temperature derivative
        
        Args:
            state: [temperature]
            t: Time
            heat_gen: Heat generation rate (W)
            
        Returns:
            [dT/dt]
        """
        temp = state[0]
        
        # Heat loss to environment
        heat_loss = self.params.heat_transfer_coeff * (
            temp - self.params.ambient_temperature
        )
        
        # Temperature rate of change
        dT_dt = (heat_gen - heat_loss) / self.params.thermal_mass
        
        return np.array([dT_dt])


class AgingModel:
    """Battery aging and degradation model"""
    
    def __init__(self, params: BatteryPhysicsParams):
        self.params = params
        
    def compute_aging_rate(
        self,
        soc: float,
        temperature: float,
        current: float,
        cycle_count: int
    ) -> Tuple[float, float]:
        """
        Compute SOH degradation rate
        
        Args:
            soc: State of charge (%)
            temperature: Temperature (°C)
            current: Current (A)
            cycle_count: Number of cycles
            
        Returns:
            Tuple of (calendar_aging_rate, cycle_aging_rate)
        """
        # Calendar aging (time-based)
        temp_stress = np.exp(0.03 * (temperature - 25.0))
        soc_stress = abs(soc - 50.0) / 50.0  # Stress higher away from 50%
        
        calendar_rate = self.params.calendar_aging_rate * temp_stress * (1.0 + soc_stress)
        
        # Cycle aging (usage-based)
        c_rate = abs(current) / self.params.nominal_capacity
        depth_stress = 1.0 + 0.5 * (soc / 100.0)  # Higher stress at high SOC
        current_stress = 1.0 + 2.0 * c_rate  # Higher stress at high C-rates
        
        cycle_rate = self.params.cycle_aging_rate * temp_stress * depth_stress * current_stress
        
        return calendar_rate, cycle_rate
    
    def detect_thermal_runaway_risk(
        self,
        temperature: float,
        dT_dt: float,
        soc: float
    ) -> Dict[str, any]:
        """
        Detect thermal runaway conditions
        
        Args:
            temperature: Current temperature (°C)
            dT_dt: Temperature rate of change (°C/s)
            soc: State of charge (%)
            
        Returns:
            Risk assessment dictionary
        """
        # Critical thresholds
        CRITICAL_TEMP = 60.0  # °C
        CRITICAL_RATE = 5.0   # °C/s
        HIGH_SOC = 90.0       # %
        
        risk_level = "safe"
        risk_score = 0.0
        warnings_list = []
        
        # Temperature risk
        if temperature > CRITICAL_TEMP:
            risk_level = "critical"
            risk_score += 0.5
            warnings_list.append(f"Temperature {temperature:.1f}°C exceeds safe limit")
        elif temperature > 50.0:
            risk_level = "high" if risk_level != "critical" else risk_level
            risk_score += 0.3
            warnings_list.append(f"Elevated temperature {temperature:.1f}°C")
        
        # Temperature rate risk
        if dT_dt > CRITICAL_RATE:
            risk_level = "critical"
            risk_score += 0.4
            warnings_list.append(f"Rapid temperature rise {dT_dt:.2f}°C/s")
        elif dT_dt > 2.0:
            risk_level = "high" if risk_level == "safe" else risk_level
            risk_score += 0.2
            warnings_list.append(f"High temperature rise rate {dT_dt:.2f}°C/s")
        
        # SOC risk (higher energy = higher risk)
        if soc > HIGH_SOC and temperature > 45.0:
            risk_score += 0.1
            warnings_list.append(f"High SOC {soc:.1f}% combined with elevated temperature")
        
        risk_score = min(risk_score, 1.0)
        
        return {
            'risk_level': risk_level,
            'risk_score': risk_score,
            'warnings': warnings_list,
            'temperature': temperature,
            'temp_rate': dT_dt,
            'soc': soc
        }


class AdvancedDigitalTwin:
    """
    Complete digital twin combining physics and AI
    """
    
    def __init__(
        self,
        params: Optional[BatteryPhysicsParams] = None,
        ai_model: Optional[torch.nn.Module] = None
    ):
        if params is None:
            params = BatteryPhysicsParams()
        
        self.params = params
        self.ai_model = ai_model
        
        # Physics models
        self.electrochem = ElectrochemicalModel(params)
        self.thermal = ThermalModel(params)
        self.aging = AgingModel(params)
        
        # State variables
        self.reset_state()
    
    def reset_state(self):
        """Reset to initial conditions"""
        self.soc = 100.0  # %
        self.soh = 100.0  # %
        self.temperature = self.params.ambient_temperature  # °C
        self.voltage = self.params.nominal_voltage  # V
        self.cycle_count = 0
        self.time = 0.0  # s
        
        # History
        self.history = {
            'time': [],
            'soc': [],
            'soh': [],
            'voltage': [],
            'current': [],
            'temperature': [],
            'power': []
        }
    
    def simulate_step(
        self,
        current: float,
        dt: float = 1.0,
        use_ai_correction: bool = False
    ) -> Dict:
        """
        Simulate one time step
        
        Args:
            current: Applied current (A, positive = discharge)
            dt: Time step (s)
            use_ai_correction: Whether to use AI model for correction
            
        Returns:
            Dictionary with updated state
        """
        # Compute voltage using physics model
        voltage_physics = self.electrochem.compute_voltage(
            self.soc, current, self.temperature, self.soh
        )
        
        # Compute OCV for heat calculation
        ocv = self.electrochem._compute_ocv(self.soc / 100.0)
        
        # Heat generation
        heat_gen = self.electrochem.compute_heat_generation(
            current, voltage_physics, ocv
        )
        
        # Temperature dynamics
        temp_state = np.array([self.temperature])
        temp_derivative = self.thermal.compute_temperature_dynamics(
            temp_state, self.time, heat_gen
        )
        
        new_temperature = self.temperature + temp_derivative[0] * dt
        new_temperature = np.clip(
            new_temperature, 
            self.params.temp_min, 
            self.params.temp_max
        )
        
        # SOC dynamics (Coulomb counting)
        capacity_current = self.params.nominal_capacity * (self.soh / 100.0)
        dsoc = -(current * dt / 3600.0) / capacity_current * 100.0  # %
        new_soc = np.clip(self.soc + dsoc, self.params.soc_min, self.params.soc_max)
        
        # Aging dynamics
        cal_aging, cyc_aging = self.aging.compute_aging_rate(
            self.soc, self.temperature, current, self.cycle_count
        )
        
        dsoh = -(cal_aging + cyc_aging) * dt * 100.0  # Convert to %
        new_soh = max(self.soh + dsoh, 50.0)  # Minimum 50% SOH
        
        # AI correction (if model provided)
        voltage = voltage_physics
        
        if use_ai_correction and self.ai_model is not None:
            # Use AI model to refine predictions
            features = torch.tensor([[
                voltage_physics, current, new_temperature,
                new_soc, new_soh, self.cycle_count, self.time
            ]], dtype=torch.float).unsqueeze(0)
            
            self.ai_model.eval()
            with torch.no_grad():
                ai_output = self.ai_model(features)
                
                # Blend physics and AI predictions
                if 'soc' in ai_output:
                    new_soc = 0.7 * new_soc + 0.3 * ai_output['soc'].item()
                if 'soh' in ai_output:
                    new_soh = 0.7 * new_soh + 0.3 * ai_output['soh'].item()
        
        # Update state
        self.soc = new_soc
        self.soh = new_soh
        self.temperature = new_temperature
        self.voltage = voltage
        self.time += dt
        
        # Detect thermal runaway risk
        runaway_risk = self.aging.detect_thermal_runaway_risk(
            self.temperature,
            temp_derivative[0],
            self.soc
        )
        
        # Record history
        self.history['time'].append(self.time)
        self.history['soc'].append(self.soc)
        self.history['soh'].append(self.soh)
        self.history['voltage'].append(self.voltage)
        self.history['current'].append(current)
        self.history['temperature'].append(self.temperature)
        self.history['power'].append(voltage * current)
        
        return {
            'time': self.time,
            'soc': self.soc,
            'soh': self.soh,
            'voltage': self.voltage,
            'current': current,
            'temperature': self.temperature,
            'power': voltage * current,
            'heat_generation': heat_gen,
            'thermal_runaway_risk': runaway_risk
        }
    
    def simulate_scenario(
        self,
        current_profile: Callable[[float], float],
        duration: float,
        dt: float = 1.0,
        use_ai: bool = False
    ) -> Dict:
        """
        Run complete simulation scenario
        
        Args:
            current_profile: Function that returns current at time t
            duration: Total simulation time (s)
            dt: Time step (s)
            use_ai: Whether to use AI corrections
            
        Returns:
            Dictionary with simulation results
        """
        self.reset_state()
        
        num_steps = int(duration / dt)
        results = []
        
        for step in range(num_steps):
            current = current_profile(self.time)
            result = self.simulate_step(current, dt, use_ai)
            results.append(result)
        
        return {
            'results': results,
            'history': self.history,
            'final_state': {
                'soc': self.soc,
                'soh': self.soh,
                'temperature': self.temperature,
                'voltage': self.voltage
            }
        }


if __name__ == "__main__":
    print("🧪 Testing Advanced Digital Twin...")
    
    # Create digital twin
    twin = AdvancedDigitalTwin()
    
    # Define a discharge profile
    def discharge_profile(t):
        """1C discharge for 1 hour"""
        if t < 3600:
            return 3.0  # 3A discharge (1C for 3Ah battery)
        else:
            return 0.0
    
    # Run simulation
    print("🔄 Running discharge simulation...")
    results = twin.simulate_scenario(
        current_profile=discharge_profile,
        duration=7200,  # 2 hours
        dt=10.0,  # 10 second steps
        use_ai=False
    )
    
    print(f"\n✅ Simulation complete!")
    print(f"  Steps: {len(results['results'])}")
    print(f"  Final SOC: {results['final_state']['soc']:.2f}%")
    print(f"  Final SOH: {results['final_state']['soh']:.4f}%")
    print(f"  Final Temperature: {results['final_state']['temperature']:.2f}°C")
    
    # Check thermal runaway risk
    last_result = results['results'][-1]
    risk = last_result['thermal_runaway_risk']
    print(f"\n🔥 Thermal Runaway Risk:")
    print(f"  Level: {risk['risk_level']}")
    print(f"  Score: {risk['risk_score']:.3f}")
    
    print("\n✅ Advanced Digital Twin ready!")
