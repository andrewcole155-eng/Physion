# app/simulator/generator.py
import math
import uuid
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple
import numpy as np

from app.models.telemetry import (
    DataOrigin,
    DistributedFiberPayload,
    MeasurementQuality,
    MeasurementType,
    MicroseismicEventPayload,
    SensorOperationalStatus,
    StandardizedObservation,
    TelemetryPayload,
)
from app.simulator.physics import GeologicalModelConfig, SubsurfacePhysicsEngine
from app.simulator.scenarios import ActiveScenario, SCENARIO_CATALOG, ScenarioType
from app.simulator.sensor_profiles import InstrumentProfile, build_default_instrument_catalog


class ReservoirSimulator:
    """
    Deterministic, seed-reproducible multi-zone CCS geological & instrumentation Digital Twin.
    Supports:
      - Distinct sensor technologies (Downhole Quartz P/T/Geophone, Caprock P/T, Groundwater
        Geochemical Sondes, Surface NDIR CO2 & Flux Chambers, Microseismic Array, DAS/DTS Fiber)
      - Virtual simulation clock (configurable start time, dt step, speed multiplier, pause/resume)
      - Simultaneous operational & fault scenarios with physical propagation lags
      - Exact historical replay from seed + scenario log
    """

    def __init__(
        self,
        seed: int = 42,
        start_time_utc: Optional[datetime] = None,
        speed_multiplier: float = 1.0,
        include_multi_zone_nodes: bool = True,
        tenant_id: str = "DEMO-ORG",
        project_id: str = "DEMO-PRJ-01",
    ):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.physics = SubsurfacePhysicsEngine(GeologicalModelConfig(), seed=self.seed)

        self.tenant_id = tenant_id
        self.project_id = project_id
        self.speed_multiplier = max(0.1, float(speed_multiplier))
        self.is_paused: bool = False
        self.include_multi_zone_nodes = include_multi_zone_nodes

        # Virtual simulation clock (decoupled from wall-clock sleep jitter for reproducibility)
        self.sim_start_time: datetime = start_time_utc or datetime.now(timezone.utc)
        if self.sim_start_time.tzinfo is None:
            self.sim_start_time = self.sim_start_time.replace(tzinfo=timezone.utc)
        self.sim_time: datetime = self.sim_start_time
        self.tick_count: int = 0

        # Legacy state attributes preserved for backward compatibility with existing scripts/tests
        self.state: str = "NORMAL"
        self.base_injection_rate: float = 1250.0
        self.injection_rate: float = 1250.0
        self.fault_x: float = 650.0
        self.fault_y: float = 0.0
        self.sensor_fault_type: Optional[str] = None
        self.target_fault_well: str = "OW-03"

        # Instrument catalog & per-sensor stateful hardware memory
        all_profiles = build_default_instrument_catalog()
        if include_multi_zone_nodes:
            self.profiles: List[InstrumentProfile] = all_profiles
        else:
            self.profiles = [p for p in all_profiles if p.zone == "RESERVOIR"]

        self.profile_by_node: Dict[str, InstrumentProfile] = {p.node_id: p for p in self.profiles}

        # Legacy self.nodes list preserved for callers inspecting geometry
        self.nodes = [
            {
                "well_id": p.well_id,
                "node_id": p.node_id,
                "sensor_id": p.sensor_id,
                "zone": p.zone,
                "x": p.x,
                "y": p.y,
                "z": p.z,
            }
            for p in self.profiles
        ]

        self.sensor_state: Dict[str, dict] = {}
        self._init_sensor_states()

        # Active superimposed scenarios & replay buffer
        self.active_scenarios: Dict[str, ActiveScenario] = {}
        self.scenario_event_log: List[dict] = []
        self.latest_microseismic_events: List[MicroseismicEventPayload] = []
        self.latest_fiber_frames: List[DistributedFiberPayload] = []
        self.latest_observations: List[StandardizedObservation] = []

    def _init_sensor_states(self):
        self.sensor_state = {
            p.node_id: {
                "ou_primary": 0.0,
                "ou_temp": 0.0,
                "ou_seismic": 0.0,
                "ema_pressure": None,
                "ema_temp": None,
                "ema_seismic": None,
                "ema_co2_ppm": None,
                "ema_co2_flux": None,
                "ema_dissolved_co2": None,
                "ema_ph": None,
                "ema_cond": None,
                "drift_offset": 0.0,
                "flatline_snapshot": None,
                "battery_pct": p.initial_battery_pct,
            }
            for p in self.profiles
        }

    # --- DETERMINISTIC REPLAY & SIMULATION CONTROLS ---

    def reset_simulation(self, seed: Optional[int] = None, start_time_utc: Optional[datetime] = None):
        """Resets virtual clock, RNG seed, physics compartments, and instrument states for exact replay."""
        if seed is not None:
            self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.physics.reset(seed=self.seed)
        if start_time_utc is not None:
            self.sim_start_time = (
                start_time_utc if start_time_utc.tzinfo else start_time_utc.replace(tzinfo=timezone.utc)
            )
        self.sim_time = self.sim_start_time
        self.tick_count = 0
        self.active_scenarios.clear()
        self.scenario_event_log.clear()
        self.state = "NORMAL"
        self.sensor_fault_type = None
        self._init_sensor_states()

    def pause(self):
        self.is_paused = True

    def resume(self):
        self.is_paused = False

    def set_speed(self, multiplier: float):
        self.speed_multiplier = max(0.1, min(300.0, float(multiplier)))

    # --- SCENARIO MANAGEMENT INTERFACE (SUPPORTS SIMULTANEOUS SUPERPOSITION) ---

    def activate_scenario(
        self,
        scenario_type: ScenarioType | str,
        severity: float = 1.0,
        target_node_id: Optional[str] = None,
        fault_mode: str = "FLATLINE",
        duration_s: Optional[float] = None,
        clear_existing: bool = False,
    ) -> str:
        if isinstance(scenario_type, str):
            scenario_type = ScenarioType(scenario_type)

        if clear_existing or scenario_type == ScenarioType.NORMAL_INJECTION:
            self.clear_scenarios()
            if scenario_type == ScenarioType.NORMAL_INJECTION:
                return "NORMAL_INJECTION"

        severity = max(0.1, min(2.0, float(severity)))

        # Compound scenario expands into 3 simultaneous sub-scenarios
        if scenario_type == ScenarioType.MULTIPLE_ANOMALIES:
            self.activate_scenario(ScenarioType.INJECTION_INCREASE, severity=0.9)
            self.activate_scenario(ScenarioType.CAPROCK_BREACH, severity=severity, target_node_id="OW-03-CAP-NODE")
            self.activate_scenario(ScenarioType.SENSOR_DRIFT, severity=severity, target_node_id="OW-02-RES-NODE")
            return "MULTIPLE_ANOMALIES"

        key = f"{scenario_type.value}:{target_node_id or 'GLOBAL'}"
        if target_node_id and target_node_id in self.sensor_state:
            self.sensor_state[target_node_id]["flatline_snapshot"] = None

        self.active_scenarios[key] = ActiveScenario(
            scenario_type=scenario_type,
            severity=severity,
            target_node_id=target_node_id,
            fault_mode=fault_mode.upper(),
            started_at_sim_s=self.physics.sim_elapsed_s,
            duration_s=duration_s,
        )

        self.scenario_event_log.append(
            {
                "tick": self.tick_count,
                "sim_time": self.sim_time.isoformat(),
                "action": "ACTIVATE",
                "scenario": scenario_type.value,
                "severity": severity,
                "target_node_id": target_node_id,
                "fault_mode": fault_mode,
            }
        )
        self._sync_physics_targets()
        return key

    def deactivate_scenario(self, key_or_type: str):
        to_remove = [
            k for k, v in self.active_scenarios.items()
            if k == key_or_type or v.scenario_type.value == key_or_type
        ]
        for k in to_remove:
            sc = self.active_scenarios.pop(k)
            if sc.target_node_id and sc.target_node_id in self.sensor_state:
                self.sensor_state[sc.target_node_id]["flatline_snapshot"] = None
                if sc.scenario_type == ScenarioType.SENSOR_DRIFT:
                    self.sensor_state[sc.target_node_id]["drift_offset"] = 0.0
        self._sync_physics_targets()

    def clear_scenarios(self):
        self.active_scenarios.clear()
        for st in self.sensor_state.values():
            st["flatline_snapshot"] = None
            st["drift_offset"] = 0.0
        self.state = "NORMAL"
        self.sensor_fault_type = None
        self._sync_physics_targets()

    def _sync_physics_targets(self):
        """Maps active scenario set onto deterministic physics boundary conditions."""
        target_rate = 1250.0
        fault_sev = 0.0
        caprock_sev = 0.0
        gw_sev = 0.0
        env_sev = 0.0
        plume_shift = 0.0

        for sc in self.active_scenarios.values():
            st = sc.scenario_type
            if st == ScenarioType.INJECTION_INCREASE:
                target_rate = 1250.0 + (750.0 * sc.severity)
            elif st == ScenarioType.INJECTION_DECREASE:
                target_rate = max(200.0, 1250.0 - (700.0 * sc.severity))
            elif st == ScenarioType.INJECTION_SHUTDOWN:
                target_rate = 0.0
            elif st == ScenarioType.CO2_PLUME_MIGRATION:
                plume_shift = max(plume_shift, 380.0 * min(sc.severity, 1.3))
            elif st == ScenarioType.FAULT_LEAKAGE:
                fault_sev = max(fault_sev, sc.severity)
            elif st == ScenarioType.CAPROCK_BREACH:
                caprock_sev = max(caprock_sev, sc.severity)
            elif st == ScenarioType.GROUNDWATER_ANOMALY:
                gw_sev = max(gw_sev, sc.severity)
            elif st == ScenarioType.ENVIRONMENTAL_INTERFERENCE:
                env_sev = max(env_sev, sc.severity)

        self.physics.set_target_injection_rate(target_rate)
        self.physics.fault_leak_severity = fault_sev
        self.physics.caprock_breach_severity = caprock_sev
        self.physics.groundwater_source_severity = gw_sev
        self.physics.env_interference_severity = env_sev
        self.physics.plume_eastward_shift_m = plume_shift

        # Update legacy summary flags
        if fault_sev > 0:
            self.state = "LEAK"
        elif caprock_sev > 0:
            self.state = "CAPROCK_BREACH"
        elif gw_sev > 0:
            self.state = "GROUNDWATER_ANOMALY"
        elif plume_shift > 0:
            self.state = "PLUME_MIGRATION"
        elif target_rate == 0.0:
            self.state = "INJECTION_SHUTDOWN"
        elif target_rate > 1300.0:
            self.state = "INJECTION_INCREASE"
        elif target_rate < 1200.0:
            self.state = "INJECTION_DECREASE"
        else:
            self.state = "NORMAL"

    # --- LEGACY CONVENIENCE TRIGGERS (100% BACKWARD COMPATIBLE) ---

    def trigger_leak(self):
        self.activate_scenario(ScenarioType.FAULT_LEAKAGE, severity=1.0, clear_existing=True)

    def trigger_sensor_flatline(self, target_well: Optional[str] = None):
        well = target_well or self.target_fault_well
        node_id = well if "-NODE" in well else f"{well}-RES-NODE"
        self.activate_scenario(
            ScenarioType.SENSOR_FAILURE,
            severity=1.0,
            target_node_id=node_id,
            fault_mode="FLATLINE",
            clear_existing=True,
        )
        self.sensor_fault_type = "FLATLINE"

    def trigger_sensor_noise(self, target_well: Optional[str] = None):
        well = target_well or self.target_fault_well
        node_id = well if "-NODE" in well else f"{well}-RES-NODE"
        self.activate_scenario(
            ScenarioType.SENSOR_FAILURE,
            severity=1.0,
            target_node_id=node_id,
            fault_mode="NOISE",
            clear_existing=True,
        )
        self.sensor_fault_type = "NOISE"

    def trigger_sensor_dropout(self, target_well: Optional[str] = None):
        well = target_well or self.target_fault_well
        node_id = well if "-NODE" in well else f"{well}-RES-NODE"
        self.activate_scenario(
            ScenarioType.COMMUNICATION_OUTAGE,
            severity=1.0,
            target_node_id=node_id,
            clear_existing=True,
        )
        self.sensor_fault_type = "DROPOUT"

    def reset_normal(self):
        self.clear_scenarios()

    # --- TRANSDUCER QUANTIZATION & INSTRUMENT FAULT APPLICATION ---

    @staticmethod
    def _quantize(value: float, resolution: float) -> float:
        if resolution <= 0:
            return round(value, 3)
        decimals = max(0, min(4, int(round(-math.log10(resolution))) + 1)) if resolution < 1.0 else 1
        return round(round(value / resolution) * resolution, decimals)

    def _ema(self, st: dict, key: str, target: float, alpha: float) -> float:
        if st[key] is None:
            st[key] = target
        else:
            st[key] = alpha * target + (1.0 - alpha) * st[key]
        return st[key]

    def _get_node_fault_scenarios(self, profile: InstrumentProfile) -> List[ActiveScenario]:
        matches = []
        for sc in self.active_scenarios.values():
            if sc.target_node_id in (profile.node_id, profile.well_id, profile.sensor_id):
                matches.append(sc)
        return matches

    def _expire_elapsed_scenarios(self):
        expired = [
            k for k, sc in self.active_scenarios.items()
            if sc.duration_s is not None and (self.physics.sim_elapsed_s - sc.started_at_sim_s) >= sc.duration_s
        ]
        for k in expired:
            self.deactivate_scenario(k)

    # --- CORE BATCH TELEMETRY & OBSERVATION GENERATION ---

    def generate_telemetry_batch(self, base_dt_seconds: float = 1.0) -> List[TelemetryPayload]:
        """
        Advances simulation by (base_dt_seconds * speed_multiplier) and emits synchronized
        TelemetryPayload packets, StandardizedObservation records, microseismic events,
        and DAS/DTS distributed fiber frames.
        """
        if self.is_paused:
            return []

        effective_dt = max(0.05, float(base_dt_seconds) * self.speed_multiplier)
        self.tick_count += 1
        self.sim_time = self.sim_time + timedelta(seconds=effective_dt)
        timestamp_iso = self.sim_time.isoformat()

        self._expire_elapsed_scenarios()
        self.physics.step(dt_s=effective_dt)
        self.injection_rate = round(self.physics.current_injection_rate_tpd, 2)

        batch: List[TelemetryPayload] = []
        observations: List[StandardizedObservation] = []

        for profile in self.profiles:
            node_faults = self._get_node_fault_scenarios(profile)

            # Check communication outage / dropout
            if any(sc.scenario_type == ScenarioType.COMMUNICATION_OUTAGE for sc in node_faults):
                continue

            st = self.sensor_state[profile.node_id]

            # Update Ornstein-Uhlenbeck pink-noise micro-wander
            st["ou_primary"] = 0.88 * st["ou_primary"] + float(self.rng.normal(0.0, profile.precision * 0.5))
            st["ou_temp"] = 0.93 * st["ou_temp"] + float(self.rng.normal(0.0, 0.02))
            st["ou_seismic"] = 0.82 * st["ou_seismic"] + float(self.rng.normal(0.0, 0.55))

            # Update solar battery discharge/charge cycle where applicable
            if st["battery_pct"] is not None:
                solar_delta = 0.02 * math.sin(2.0 * math.pi * self.physics.sim_elapsed_s / 300.0)
                st["battery_pct"] = round(max(15.0, min(100.0, st["battery_pct"] + solar_delta)), 2)

            quality_flag = MeasurementQuality.VALID
            sensor_status = SensorOperationalStatus.ONLINE
            sim_state_tag = self.state

            # Update monotonic calibration drift if active on this sensor
            for sc in node_faults:
                if sc.scenario_type == ScenarioType.SENSOR_DRIFT:
                    drift_step = (profile.detection_threshold * 0.14 * sc.severity) * (effective_dt / 1.0)
                    st["drift_offset"] += drift_step
                    quality_flag = MeasurementQuality.DRIFTING
                    sensor_status = SensorOperationalStatus.DEGRADED
                    sim_state_tag = "DRIFT"

            p_out = t_out = s_out = co2_ppm_out = co2_flux_out = dco2_out = ph_out = cond_out = None

            # --- ZONE-SPECIFIC INSTRUMENT MEASUREMENT MODELS ---
            if profile.zone == "RESERVOIR":
                true_p, true_t, true_s = self.physics.compute_reservoir_state(profile.x, profile.y)
                filt_p = self._ema(st, "ema_pressure", true_p + st["ou_primary"] + st["drift_offset"], profile.ema_alpha)
                filt_t = self._ema(st, "ema_temp", true_t + st["ou_temp"], 0.28)
                filt_s = self._ema(st, "ema_seismic", true_s + st["ou_seismic"], 0.75)

                p_out = self._quantize(filt_p + float(self.rng.normal(0.0, profile.precision)), profile.resolution)
                t_out = self._quantize(filt_t + float(self.rng.normal(0.0, 0.015)), 0.02)
                s_out = self._quantize(filt_s + float(self.rng.normal(0.0, 0.30)), 0.10)

            elif profile.zone == "CAPROCK":
                true_p, true_t, true_s = self.physics.compute_caprock_state(profile.x, profile.y)
                filt_p = self._ema(st, "ema_pressure", true_p + st["ou_primary"] + st["drift_offset"], profile.ema_alpha)
                filt_t = self._ema(st, "ema_temp", true_t + st["ou_temp"], 0.30)
                filt_s = self._ema(st, "ema_seismic", true_s + st["ou_seismic"], 0.70)

                p_out = self._quantize(filt_p + float(self.rng.normal(0.0, profile.precision)), profile.resolution)
                t_out = self._quantize(filt_t + float(self.rng.normal(0.0, 0.02)), 0.02)
                s_out = self._quantize(filt_s + float(self.rng.normal(0.0, 0.35)), 0.10)

            elif profile.zone == "AQUIFER":
                aqf = self.physics.compute_aquifer_state(profile.x, profile.y)
                filt_dco2 = self._ema(st, "ema_dissolved_co2", aqf["dissolved_co2_mg_l"] + st["ou_primary"] + st["drift_offset"], profile.ema_alpha)
                filt_ph = self._ema(st, "ema_ph", aqf["aquifer_ph"], 0.35)
                filt_cond = self._ema(st, "ema_cond", aqf["conductivity_us_cm"], 0.35)
                filt_p = self._ema(st, "ema_pressure", aqf["pressure_psi"], 0.55)
                filt_t = self._ema(st, "ema_temp", aqf["temperature_c"] + st["ou_temp"], 0.30)

                dco2_out = max(0.0, self._quantize(filt_dco2 + float(self.rng.normal(0.0, profile.precision)), profile.resolution))
                ph_out = self._quantize(filt_ph + float(self.rng.normal(0.0, 0.015)), 0.01)
                cond_out = self._quantize(filt_cond + float(self.rng.normal(0.0, 1.2)), 0.5)
                p_out = self._quantize(filt_p + float(self.rng.normal(0.0, 0.15)), 0.1)
                t_out = self._quantize(filt_t, 0.02)

            elif profile.zone == "SURFACE":
                surf = self.physics.compute_surface_co2_state(profile.x, profile.y)
                filt_co2 = self._ema(st, "ema_co2_ppm", surf["co2_concentration_ppm"] + st["ou_primary"] + st["drift_offset"], profile.ema_alpha)
                filt_t = self._ema(st, "ema_temp", surf["temperature_c"] + st["ou_temp"], 0.25)

                co2_ppm_out = max(350.0, self._quantize(filt_co2 + float(self.rng.normal(0.0, profile.precision)), profile.resolution))
                t_out = self._quantize(filt_t + float(self.rng.normal(0.0, 0.05)), 0.1)
                if "FLUX" in profile.sensor_technology:
                    filt_flux = self._ema(st, "ema_co2_flux", surf["co2_flux_umol_m2_s"], 0.35)
                    co2_flux_out = max(0.0, self._quantize(filt_flux + float(self.rng.normal(0.0, 0.08)), 0.05))
                if self.physics.env_interference_severity > 0.0 and self.physics.surface_seep_state == 0.0:
                    quality_flag = MeasurementQuality.INTERFERENCE
                    sim_state_tag = "ENVIRONMENTAL_INTERFERENCE"

            # --- HARDWARE FAILURE OVERRIDES (FLATLINE / NOISE / OUT_OF_RANGE) ---
            for sc in node_faults:
                if sc.scenario_type == ScenarioType.SENSOR_FAILURE:
                    sensor_status = SensorOperationalStatus.FAULT
                    if sc.fault_mode == "FLATLINE":
                        quality_flag = MeasurementQuality.STUCK
                        sim_state_tag = "FLATLINE"
                        if st["flatline_snapshot"] is None:
                            st["flatline_snapshot"] = (p_out, t_out, s_out, co2_ppm_out, co2_flux_out, dco2_out, ph_out, cond_out)
                        else:
                            p_out, t_out, s_out, co2_ppm_out, co2_flux_out, dco2_out, ph_out, cond_out = st["flatline_snapshot"]
                    elif sc.fault_mode == "NOISE":
                        quality_flag = MeasurementQuality.SUSPECT
                        sim_state_tag = "NOISE"
                        if p_out is not None:
                            p_out = round(p_out + float(self.rng.normal(0.0, 55.0 * sc.severity)), 2)
                        if s_out is not None:
                            s_out = round(s_out + float(self.rng.normal(0.0, 28.0 * sc.severity)), 2)
                        if co2_ppm_out is not None:
                            co2_ppm_out = round(co2_ppm_out + float(self.rng.normal(0.0, 420.0 * sc.severity)), 1)
                    elif sc.fault_mode == "OUT_OF_RANGE":
                        quality_flag = MeasurementQuality.OUT_OF_RANGE
                        sim_state_tag = "NOISE"
                        if p_out is not None:
                            p_out = profile.range_max + 350.0
                        if co2_ppm_out is not None:
                            co2_ppm_out = profile.range_max + 900.0

            inj_tpd = self.injection_rate if profile.node_id == "INJ-01-RES-NODE" else 0.0

            payload = TelemetryPayload(
                timestamp=timestamp_iso,
                well_id=profile.well_id,
                node_id=profile.node_id,
                sensor_id=profile.sensor_id,
                sensor_type=profile.sensor_technology,
                zone=profile.zone,
                pressure_psi=p_out,
                temperature_c=t_out,
                seismic_noise_db=s_out,
                injection_rate_tpd=inj_tpd,
                co2_concentration_ppm=co2_ppm_out,
                co2_flux_umol_m2_s=co2_flux_out,
                dissolved_co2_mg_l=dco2_out,
                aquifer_ph=ph_out,
                conductivity_us_cm=cond_out,
                depth_m=profile.z,
                x=profile.x,
                y=profile.y,
                z=profile.z,
                measurement_uncertainty=profile.accuracy,
                quality_flag=quality_flag,
                sensor_status=sensor_status,
                data_origin=DataOrigin.SIMULATED,
                source_id=f"SIM-TWIN-SEED-{self.seed}",
                tenant_id=self.tenant_id,
                project_id=self.project_id,
                simulation_state=sim_state_tag,
            )
            batch.append(payload)

            # Emit normalized single-channel StandardizedObservation records
            observations.extend(self._decompose_to_observations(payload, profile))

        # Generate discrete microseismic event catalog & wellbore DAS/DTS fiber frames
        raw_ms = self.physics.generate_microseismic_events(timestamp_iso)
        self.latest_microseismic_events = [
            MicroseismicEventPayload(
                event_uid=f"MS-{self.tick_count:06d}-{uuid.uuid5(uuid.NAMESPACE_DNS, f'{self.seed}-{self.tick_count}-{idx}').hex[:6].upper()}",
                tenant_id=self.tenant_id,
                project_id=self.project_id,
                data_origin=DataOrigin.SIMULATED,
                **ev,
            )
            for idx, ev in enumerate(raw_ms)
        ]

        fiber_frames = []
        for fiber_well in ("INJ-01", "OW-03"):
            for fr in self.physics.generate_distributed_fiber_profiles(fiber_well, timestamp_iso):
                fiber_frames.append(
                    DistributedFiberPayload(
                        tenant_id=self.tenant_id,
                        project_id=self.project_id,
                        data_origin=DataOrigin.SIMULATED,
                        **fr,
                    )
                )
        self.latest_fiber_frames = fiber_frames
        self.latest_observations = observations

        return batch

    def _decompose_to_observations(
        self, payload: TelemetryPayload, profile: InstrumentProfile
    ) -> List[StandardizedObservation]:
        """Decomposes a node frame into immutable single-phenomenon StandardizedObservation records."""
        channel_map: List[Tuple[Optional[float], MeasurementType, str, float]] = [
            (payload.pressure_psi, MeasurementType.PRESSURE, "psi", profile.accuracy),
            (payload.temperature_c, MeasurementType.TEMPERATURE, "C", 0.10),
            (payload.seismic_noise_db, MeasurementType.SEISMIC_NOISE, "dB", 0.80),
            (payload.co2_concentration_ppm, MeasurementType.CO2_CONCENTRATION, "ppm", profile.accuracy),
            (payload.co2_flux_umol_m2_s, MeasurementType.CO2_FLUX, "umol/m2/s", 0.20),
            (payload.dissolved_co2_mg_l, MeasurementType.DISSOLVED_CO2, "mg/L", profile.accuracy),
            (payload.aquifer_ph, MeasurementType.PH, "pH", 0.03),
            (payload.conductivity_us_cm, MeasurementType.CONDUCTIVITY, "uS/cm", 3.0),
        ]
        if payload.node_id == "INJ-01-RES-NODE":
            channel_map.append((payload.injection_rate_tpd, MeasurementType.INJECTION_RATE, "tpd", 4.0))

        obs_list = []
        for val, m_type, unit, unc in channel_map:
            if val is None:
                continue
            obs_list.append(
                StandardizedObservation(
                    sensor_id=profile.sensor_id,
                    node_id=payload.node_id,
                    well_id=payload.well_id,
                    zone=payload.zone,
                    timestamp=payload.timestamp,
                    measurement_type=m_type,
                    value=float(val),
                    unit=unit,
                    uncertainty=unc,
                    quality=payload.quality_flag,
                    sensor_status=payload.sensor_status,
                    source_id=payload.source_id,
                    data_origin=DataOrigin.SIMULATED,
                    tenant_id=self.tenant_id,
                    project_id=self.project_id,
                    scenario_tag=payload.simulation_state,
                )
            )
        return obs_list

    def get_simulation_status(self) -> dict:
        return {
            "seed": self.seed,
            "tick_count": self.tick_count,
            "sim_start_time": self.sim_start_time.isoformat(),
            "sim_current_time": self.sim_time.isoformat(),
            "sim_elapsed_seconds": round(self.physics.sim_elapsed_s, 2),
            "is_paused": self.is_paused,
            "speed_multiplier": self.speed_multiplier,
            "state": self.state,
            "injection_rate_tpd": self.injection_rate,
            "cumulative_injected_tons": round(self.physics.cumulative_injected_tons, 2),
            "estimated_plume_radius_m": round(self.physics.plume_radius_m, 2),
            "compartments": {
                "fault_conduit": round(self.physics.fault_conduit_state, 3),
                "caprock_invasion": round(self.physics.caprock_invasion_state, 3),
                "aquifer_plume": round(self.physics.aquifer_plume_state, 3),
                "surface_seep": round(self.physics.surface_seep_state, 3),
            },
            "active_scenarios": [
                {
                    "key": k,
                    "scenario_type": v.scenario_type.value,
                    "severity": v.severity,
                    "target_node_id": v.target_node_id,
                    "fault_mode": v.fault_mode,
                }
                for k, v in self.active_scenarios.items()
            ],
            "available_scenarios": SCENARIO_CATALOG,
        }