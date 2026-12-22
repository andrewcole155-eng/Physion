# app/simulator/physics.py
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class GeologicalModelConfig:
    """
    Configurable reservoir, caprock, aquifer, and fluid assumptions.
    Documented Limitations:
      1. Single-phase slightly compressible radial diffusivity (Theis superposition) approximates
         far-field pressure response; near-wellbore multiphase relative permeability effects are
         lumped into an effective mobility ratio.
      2. Vertical fault/caprock leakage is represented via a cascaded 3-compartment Darcy-conduit
         delay model (Reservoir -> Caprock -> Aquifer -> Surface) rather than full 3D finite-volume
         multiphase PDEs, preserving real-time (>100 Hz) deterministic execution.
    """
    # Target Saline Sandstone Reservoir (2100m)
    reservoir_depth_m: float = 2100.0
    reservoir_thickness_m: float = 85.0
    reservoir_porosity: float = 0.18
    reservoir_permeability_md: float = 150.0
    total_compressibility_pa_inv: float = 1.1e-9
    brine_viscosity_pa_s: float = 4.5e-4
    sc_co2_density_kg_m3: float = 685.0
    plume_co2_saturation: float = 0.55

    # Baseline hydrostatic & geothermal conditions
    hydrostatic_reservoir_psi: float = 1842.5
    hydrostatic_caprock_psi: float = 1582.0
    surface_temp_c: float = 22.0
    geothermal_gradient_c_per_km: float = 24.0

    # Fault F-01 Geometry
    fault_x_m: float = 650.0
    fault_y_m: float = 0.0
    wellbore_radius_m: float = 0.15

    # Shallow Aquifer Baseline (450m)
    baseline_dissolved_co2_mg_l: float = 18.5
    baseline_aquifer_ph: float = 7.35
    baseline_conductivity_us_cm: float = 415.0

    # Surface Atmosphere Baseline (0m)
    baseline_surface_co2_ppm: float = 424.0
    baseline_soil_flux_umol_m2_s: float = 1.45


def theis_well_function(u: float) -> float:
    """
    Abramowitz & Stegun (1964) Equations 5.1.53 & 5.1.56 approximation of the
    exponential integral W(u) = E1(u) for radial porous-media pressure diffusion.
    """
    if u <= 0.0:
        return 0.0
    if u > 40.0:
        return 0.0
    if u <= 1.0:
        return (
            -math.log(u)
            - 0.57721566
            + 0.99999193 * u
            - 0.24991055 * (u ** 2)
            + 0.05519968 * (u ** 3)
            - 0.00976004 * (u ** 4)
            + 0.00107857 * (u ** 5)
        )
    num = (u ** 2) + 2.334733 * u + 0.250621
    den = (u ** 2) + 3.330657 * u + 1.681534
    return (math.exp(-u) / u) * (num / den)


@dataclass
class RateStep:
    time_s: float
    delta_rate_tpd: float


class SubsurfacePhysicsEngine:
    """
    Deterministic, seed-isolated physical state solver for coupled CCS reservoir hydraulics,
    plume expansion, fault/caprock migration, aquifer geochemistry, surface flux,
    microseismicity, and wellbore DAS/DTS profiles.
    """

    def __init__(self, config: Optional[GeologicalModelConfig] = None, seed: int = 42):
        self.cfg = config or GeologicalModelConfig()
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # Convert md -> m^2 (1 mD = 9.869233e-16 m^2)
        self.k_m2 = self.cfg.reservoir_permeability_md * 9.869233e-16
        self.diffusivity_m2_s = self.k_m2 / (
            self.cfg.reservoir_porosity
            * self.cfg.brine_viscosity_pa_s
            * self.cfg.total_compressibility_pa_inv
        )

        self.sim_elapsed_s: float = 0.0
        self.commissioned_time_offset_s: float = 3600.0 * 24.0 * 15.0  # 15 days of established steady injection at t=0
        self.base_injection_rate_tpd: float = 1250.0
        self.target_injection_rate_tpd: float = 1250.0
        self.current_injection_rate_tpd: float = 1250.0
        self.cumulative_injected_tons: float = (1250.0 * 15.0)

        # Superposition history initialized at -15 days
        self.rate_history: List[RateStep] = [
            RateStep(time_s=-self.commissioned_time_offset_s, delta_rate_tpd=1250.0)
        ]
        self._last_recorded_rate_tpd: float = 1250.0

        # Multi-compartment migration state (0.0 -> 1.0 normalized saturation/intensity)
        self.plume_radius_m: float = self._compute_plume_radius(self.cumulative_injected_tons)
        self.plume_eastward_shift_m: float = 0.0
        self.fault_leak_severity: float = 0.0
        self.caprock_breach_severity: float = 0.0
        self.groundwater_source_severity: float = 0.0
        self.env_interference_severity: float = 0.0

        # Cascaded physical compartment states (enforces realistic propagation lag across strata)
        self.fault_conduit_state: float = 0.0       # Deep fault slip / pressure drawdown at 2100m
        self.caprock_invasion_state: float = 0.0    # Overpressured CO2 intrusion into 1800m caprock
        self.aquifer_plume_state: float = 0.0       # Dissolved CO2 invasion at 450m aquifer
        self.surface_seep_state: float = 0.0        # Vadose / surface CO2 outgassing at 0m

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.seed = seed
        self.__init__(config=self.cfg, seed=self.seed)

    def _compute_plume_radius(self, cumulative_tons: float) -> float:
        mass_kg = max(0.0, cumulative_tons * 1000.0)
        pore_vol = (
            math.pi
            * self.cfg.reservoir_thickness_m
            * self.cfg.reservoir_porosity
            * self.cfg.sc_co2_density_kg_m3
            * self.cfg.plume_co2_saturation
        )
        return math.sqrt(mass_kg / max(pore_vol, 1e-6))

    def set_target_injection_rate(self, rate_tpd: float):
        self.target_injection_rate_tpd = max(0.0, float(rate_tpd))

    def step(self, dt_s: float = 1.0):
        """Advances coupled reservoir, plume, and vertical migration physics by dt_s simulated seconds."""
        dt_s = max(0.01, float(dt_s))
        self.sim_elapsed_s += dt_s

        # 1. Smooth pump ramp + reciprocating pump harmonic ripple
        ramp_alpha = 1.0 - math.exp(-dt_s / 6.0)
        self.base_injection_rate_tpd += (self.target_injection_rate_tpd - self.base_injection_rate_tpd) * ramp_alpha

        if self.base_injection_rate_tpd > 5.0:
            harmonic = 12.0 * math.sin(2.0 * math.pi * self.sim_elapsed_s / 45.0)
            micro_jitter = float(self.rng.normal(0.0, 2.0))
            self.current_injection_rate_tpd = max(0.0, self.base_injection_rate_tpd + harmonic + micro_jitter)
        else:
            self.current_injection_rate_tpd = 0.0

        # Record discrete superposition step whenever mean rate shifts by > 18 tpd
        rate_diff = self.base_injection_rate_tpd - self._last_recorded_rate_tpd
        if abs(rate_diff) >= 18.0 or (self.base_injection_rate_tpd == 0.0 and self._last_recorded_rate_tpd > 0.0):
            self.rate_history.append(RateStep(time_s=self.sim_elapsed_s, delta_rate_tpd=rate_diff))
            self._last_recorded_rate_tpd = self.base_injection_rate_tpd
            # Bound history length for long endurance runs by merging oldest steady steps
            if len(self.rate_history) > 80:
                merged_delta = self.rate_history[0].delta_rate_tpd + self.rate_history[1].delta_rate_tpd
                self.rate_history = [RateStep(self.rate_history[0].time_s, merged_delta)] + self.rate_history[2:]

        # 2. Cumulative CO2 mass & radial Darcy plume front
        self.cumulative_injected_tons += (self.current_injection_rate_tpd / 86400.0) * dt_s
        self.plume_radius_m = self._compute_plume_radius(self.cumulative_injected_tons)

        # 3. Cascaded vertical migration kinetics (enforces physical transit delay upward through strata)
        #    Stage A: Deep reservoir fault conduit (tau ~ 10s onset, 15s recovery)
        tau_fault = 10.0 if self.fault_leak_severity > self.fault_conduit_state else 15.0
        self.fault_conduit_state += (self.fault_leak_severity - self.fault_conduit_state) * (1.0 - math.exp(-dt_s / tau_fault))

        #    Stage B: Caprock intrusion at 1800m driven either by direct caprock breach OR sustained deep fault conduit (>0.35)
        caprock_driver = max(
            self.caprock_breach_severity,
            max(0.0, (self.fault_conduit_state - 0.35) * 1.15),
        )
        tau_cap = 18.0 if caprock_driver > self.caprock_invasion_state else 28.0
        self.caprock_invasion_state += (caprock_driver - self.caprock_invasion_state) * (1.0 - math.exp(-dt_s / tau_cap))

        #    Stage C: Shallow aquifer (450m) CO2 dissolution driven by direct groundwater scenario OR sustained caprock/fault percolation (>0.55)
        aquifer_driver = max(
            self.groundwater_source_severity,
            max(0.0, (self.caprock_invasion_state - 0.50) * 1.1),
        )
        tau_aqf = 26.0 if aquifer_driver > self.aquifer_plume_state else 45.0
        self.aquifer_plume_state += (aquifer_driver - self.aquifer_plume_state) * (1.0 - math.exp(-dt_s / tau_aqf))

        #    Stage D: Surface vadose outgassing (0m) lags behind shallow aquifer invasion (>0.45)
        surface_driver = max(0.0, (self.aquifer_plume_state - 0.40) * 1.25)
        tau_surf = 34.0 if surface_driver > self.surface_seep_state else 50.0
        self.surface_seep_state += (surface_driver - self.surface_seep_state) * (1.0 - math.exp(-dt_s / tau_surf))

        # Clamp micro-residuals
        for attr in ("fault_conduit_state", "caprock_invasion_state", "aquifer_plume_state", "surface_seep_state"):
            if getattr(self, attr) < 1e-4:
                setattr(self, attr, 0.0)

    def theis_delta_pressure_psi(self, r_m: float) -> float:
        """
        Computes transient radial Darcy pressure buildup (psi) at radial distance r_m
        using temporal superposition of the Theis exponential integral W(u).
        Calibrated so 1250 tpd steady injection produces ~250 psi at INJ-01 wellbore
        and ~5.0 psi at r = 500m observation wells with realistic diffusive travel time.
        """
        r_eff = max(r_m, self.cfg.wellbore_radius_m)
        # Volumetric rate m^3/s per 1 tpd at scCO2 density
        vol_per_tpd = 1000.0 / (86400.0 * self.cfg.sc_co2_density_kg_m3)
        # Calibration mobility factor matching 2100m sandstone injectivity index
        hydraulic_gain = (self.cfg.brine_viscosity_pa_s / (4.0 * math.pi * self.k_m2 * self.cfg.reservoir_thickness_m)) * 0.34

        delta_pa = 0.0
        for step in self.rate_history:
            dt = self.sim_elapsed_s - step.time_s
            if dt <= 0.01:
                continue
            u = (r_eff ** 2) / (4.0 * self.diffusivity_m2_s * dt)
            w_u = theis_well_function(u)
            q_m3_s = step.delta_rate_tpd * vol_per_tpd
            delta_pa += q_m3_s * hydraulic_gain * w_u

        # Near-wellbore Darcy skin & perforation friction drop at active injector (r < 1.0m)
        if r_m < 1.0:
            wellbore_skin_psi = 0.155 * self.current_injection_rate_tpd
            delta_pa += wellbore_skin_psi * 6894.757

        return delta_pa / 6894.757

    def compute_reservoir_state(self, x: float, y: float) -> Tuple[float, float, float]:
        """Returns true (pressure_psi, temperature_c, seismic_noise_db) at z = 2100m."""
        r_inj = math.hypot(x, y)
        r_fault = math.hypot(x - self.cfg.fault_x_m, y - self.cfg.fault_y_m)

        base_temp = self.cfg.surface_temp_c + (self.cfg.reservoir_depth_m / 1000.0) * self.cfg.geothermal_gradient_c_per_km  # ~72.4 C
        pressure = self.cfg.hydrostatic_reservoir_psi + self.theis_delta_pressure_psi(r_inj)
        # Cool injected CO2 slightly cools near-injector zone
        temp = base_temp - (2.8 if r_inj < 5.0 and self.current_injection_rate_tpd > 100 else 0.0)
        seismic = -45.0 + (1.2 * (self.current_injection_rate_tpd / 1250.0) if r_inj < 10.0 else 0.0)

        # Eastward CO2 plume migration pressure front & thermal front
        if self.plume_eastward_shift_m > 0.0:
            plume_cx = self.plume_eastward_shift_m
            dist_plume = math.hypot(x - plume_cx, y)
            plume_coupling = math.exp(-((dist_plume / 260.0) ** 2))
            pressure += 9.5 * plume_coupling * (self.plume_eastward_shift_m / 450.0)
            temp -= 0.45 * plume_coupling * (self.plume_eastward_shift_m / 450.0)
            seismic += 5.5 * plume_coupling * (self.plume_eastward_shift_m / 450.0)

        # Fault F-01 leakage drawdown, Joule-Thomson expansion cooling & fault-slip acoustic emission
        if self.fault_conduit_state > 0.0:
            fault_coupling = math.exp(-((r_fault / 220.0) ** 2))
            if fault_coupling > 0.02:
                eff = self.fault_conduit_state * fault_coupling
                pressure -= 24.5 * eff
                temp -= 0.95 * eff  # Joule-Thomson CO2 decompression cooling
                burst = float(self.rng.uniform(1.5, 4.2)) if (eff > 0.45 and self.rng.random() < 0.25) else 0.0
                seismic += 35.0 * eff + burst

        return pressure, temp, seismic

    def compute_caprock_state(self, x: float, y: float) -> Tuple[float, float, float]:
        """
        Returns true (pressure_psi, temperature_c, seismic_noise_db) at z = 1800m Primary Caprock.
        Crucial physical distinction: When CO2 breaches upward from 2100m into 1800m caprock,
        reservoir pressure DROPS while caprock pore pressure RISES (+psi overpressure)!
        """
        r_fault = math.hypot(x - self.cfg.fault_x_m, y - self.cfg.fault_y_m)
        base_temp = self.cfg.surface_temp_c + (1800.0 / 1000.0) * self.cfg.geothermal_gradient_c_per_km  # ~65.2 C
        pressure = self.cfg.hydrostatic_caprock_psi
        temp = base_temp
        seismic = -47.5

        if self.caprock_invasion_state > 0.0:
            # Caprock breach concentrates near OW-03 / Fault F-01 corridor
            breach_coupling = math.exp(-((r_fault / 260.0) ** 2))
            eff = self.caprock_invasion_state * max(breach_coupling, 0.08 if math.hypot(x, y) < 50 else 0.0)
            pressure += 19.5 * eff      # Upward fluid invasion increases thief-zone / caprock pressure
            temp += 1.15 * eff          # Warmer 2100m fluid (72.4C) advecting upward into cooler 1800m zone (65.2C)
            seismic += 22.0 * eff

        return pressure, temp, seismic

    def compute_aquifer_state(self, x: float, y: float) -> Dict[str, float]:
        """
        Returns hydrogeochemical state at z = 450m protected groundwater aquifer:
        dissolved CO2 (mg/L), carbonic-acid buffered pH, conductivity (uS/cm), pressure, and temp.
        """
        r_fault = math.hypot(x - self.cfg.fault_x_m, y - self.cfg.fault_y_m)
        aqf_coupling = math.exp(-((r_fault / 250.0) ** 2))
        eff = self.aquifer_plume_state * aqf_coupling

        dissolved_co2 = self.cfg.baseline_dissolved_co2_mg_l + (165.0 * eff)
        # LogarithmicHenderson-Hasselbalch buffering approximation: doubling dissolved CO2 depresses pH
        co2_ratio = max(1.0, dissolved_co2 / self.cfg.baseline_dissolved_co2_mg_l)
        ph = max(5.4, self.cfg.baseline_aquifer_ph - 0.72 * math.log10(co2_ratio))
        # Bicarbonate dissolution mobilizes Ca/Mg ions, raising specific electrical conductivity
        conductivity = self.cfg.baseline_conductivity_us_cm + (290.0 * eff)

        pressure = 645.0 + (3.2 * eff)
        temp = self.cfg.surface_temp_c + (450.0 / 1000.0) * self.cfg.geothermal_gradient_c_per_km + (0.25 * eff)

        return {
            "pressure_psi": pressure,
            "temperature_c": temp,
            "dissolved_co2_mg_l": dissolved_co2,
            "aquifer_ph": ph,
            "conductivity_us_cm": conductivity,
        }

    def compute_surface_co2_state(self, x: float, y: float) -> Dict[str, float]:
        """
        Returns atmospheric/soil-gas NDIR CO2 (ppm), surface flux (umol/m2/s), and ambient temp at z = 0m.
        Includes natural diurnal biological respiration wave and optional environmental weather interference.
        """
        r_fault = math.hypot(x - self.cfg.fault_x_m, y - self.cfg.fault_y_m)
        diurnal_phase = 2.0 * math.pi * (self.sim_elapsed_s / 300.0)  # Compressed operational cycle
        diurnal_ppm = 9.5 * math.sin(diurnal_phase)
        diurnal_flux = 0.25 * math.sin(diurnal_phase)
        ambient_temp = self.cfg.surface_temp_c - 3.0 * math.sin(diurnal_phase)

        seep_coupling = math.exp(-((r_fault / 180.0) ** 2))
        eff = self.surface_seep_state * seep_coupling

        # Environmental interference (e.g., barometric pressure drop / biological soil respiration / exhaust)
        # affects surface stations broadly without any subsurface pressure/aquifer corroboration!
        env_ppm = 0.0
        env_flux = 0.0
        if self.env_interference_severity > 0.0:
            turbulence = 0.65 + 0.35 * math.sin(2.0 * math.pi * self.sim_elapsed_s / 19.0)
            env_ppm = 310.0 * self.env_interference_severity * turbulence
            env_flux = 4.2 * self.env_interference_severity * turbulence

        co2_ppm = self.cfg.baseline_surface_co2_ppm + diurnal_ppm + (920.0 * eff) + env_ppm
        co2_flux = max(0.05, self.cfg.baseline_soil_flux_umol_m2_s + diurnal_flux + (16.5 * eff) + env_flux)

        return {
            "co2_concentration_ppm": co2_ppm,
            "co2_flux_umol_m2_s": co2_flux,
            "temperature_c": ambient_temp,
        }

    def generate_microseismic_events(self, timestamp_iso: str) -> List[dict]:
        """
        Stochastic inhomogeneous Poisson + Gutenberg-Richter microseismic event generator.
        Generates discrete Mw events clustered along Fault F-01 or Caprock during elevated stress.
        """
        events = []
        stress_driver = max(self.fault_conduit_state, self.caprock_invasion_state * 0.85)
        # Background tectonic microseismicity is very rare (~0.8% per tick); active fault slip elevates rate
        event_prob = 0.008 + (0.58 * stress_driver)

        if self.rng.random() < event_prob:
            # Exponential Gutenberg-Richter magnitude distribution (b-value ~ 1.0, M_min = -1.8)
            u_rand = max(1e-4, float(self.rng.random()))
            mag_mw = -1.8 + (-math.log10(u_rand) * (0.45 + 0.45 * stress_driver))
            mag_mw = round(min(2.1, mag_mw), 2)

            is_caprock = self.caprock_invasion_state > self.fault_conduit_state
            base_z = 1800.0 if is_caprock else 2080.0 - (180.0 * self.fault_conduit_state)

            hx = round(self.cfg.fault_x_m + float(self.rng.normal(0.0, 35.0)), 1)
            hy = round(float(self.rng.normal(0.0, 75.0)), 1)
            hz = round(base_z + float(self.rng.normal(0.0, 30.0)), 1)

            events.append(
                {
                    "timestamp": timestamp_iso,
                    "magnitude_mw": mag_mw,
                    "hypocenter_x": hx,
                    "hypocenter_y": hy,
                    "hypocenter_z": hz,
                    "location_uncertainty_m": round(18.0 + float(self.rng.uniform(0.0, 14.0)), 1),
                    "associated_structure": "LAYER-CAP" if is_caprock else "F-01",
                    "event_cluster_rate_per_min": round(event_prob * 60.0, 2),
                }
            )
        return events

    def generate_distributed_fiber_profiles(self, well_id: str, timestamp_iso: str) -> List[dict]:
        """
        Generates spatially distributed DAS (acoustic strain energy dB) and DTS (temperature C)
        profiles from surface (0m) to reservoir TD (2100m) in 50m spatial channels (43 channels).
        """
        depths = [float(d) for d in range(0, 2150, 50)]
        das_vals = []
        dts_vals = []

        is_fault_well = well_id == "OW-03"
        is_injector = well_id == "INJ-01"

        max_das_dev = 0.0
        max_das_depth = None
        max_dts_dev = 0.0
        max_dts_depth = None

        for z in depths:
            geothermal_c = self.cfg.surface_temp_c + (z / 1000.0) * self.cfg.geothermal_gradient_c_per_km
            base_das = -52.0

            dts_c = geothermal_c + float(self.rng.normal(0.0, 0.06))
            das_db = base_das + float(self.rng.normal(0.0, 0.7))

            if is_injector and self.current_injection_rate_tpd > 50.0:
                # Cool injected CO2 thermal profile down tubing + perforation flow noise at 2100m
                flow_factor = self.current_injection_rate_tpd / 1250.0
                dts_c -= (2.6 * flow_factor) * (z / 2100.0)
                perf_prox = math.exp(-(((z - 2100.0) / 75.0) ** 2))
                das_db += 14.0 * flow_factor * perf_prox

            if is_fault_well:
                # Reservoir fault-slip acoustic anomaly & Joule-Thomson cooling at 2050-2100m
                if self.fault_conduit_state > 0.0:
                    res_prox = math.exp(-(((z - 2100.0) / 80.0) ** 2))
                    das_anom = 31.0 * self.fault_conduit_state * res_prox
                    dts_anom = -1.1 * self.fault_conduit_state * res_prox
                    das_db += das_anom
                    dts_c += dts_anom
                    if das_anom > max_das_dev:
                        max_das_dev = round(das_anom, 2)
                        max_das_depth = z
                    if abs(dts_anom) > max_dts_dev:
                        max_dts_dev = round(abs(dts_anom), 2)
                        max_dts_depth = z

                # Up-dip caprock breach warm fluid intrusion & acoustic hiss across 1750-1850m
                if self.caprock_invasion_state > 0.0:
                    cap_prox = math.exp(-(((z - 1800.0) / 90.0) ** 2))
                    das_cap = 24.0 * self.caprock_invasion_state * cap_prox
                    dts_cap = 1.45 * self.caprock_invasion_state * cap_prox
                    das_db += das_cap
                    dts_c += dts_cap
                    if das_cap > max_das_dev:
                        max_das_dev = round(das_cap, 2)
                        max_das_depth = z
                    if abs(dts_cap) > max_dts_dev:
                        max_dts_dev = round(abs(dts_cap), 2)
                        max_dts_depth = z

            das_vals.append(round(das_db, 2))
            dts_vals.append(round(dts_c, 2))

        return [
            {
                "timestamp": timestamp_iso,
                "fiber_id": f"DAS-{well_id}",
                "well_id": well_id,
                "modality": "DAS",
                "unit": "dB_rel_strain_rate",
                "spatial_resolution_m": 50.0,
                "depths_m": depths,
                "values": das_vals,
                "max_anomaly_depth_m": max_das_depth,
                "max_deviation": max_das_dev,
            },
            {
                "timestamp": timestamp_iso,
                "fiber_id": f"DTS-{well_id}",
                "well_id": well_id,
                "modality": "DTS",
                "unit": "C",
                "spatial_resolution_m": 50.0,
                "depths_m": depths,
                "values": dts_vals,
                "max_anomaly_depth_m": max_dts_depth,
                "max_deviation": max_dts_dev,
            },
        ]