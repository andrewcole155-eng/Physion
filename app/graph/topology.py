# app/graph/topology.py
from neo4j import Driver, ManagedTransaction
from app.graph import schema
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.graph.topology")

PSI_TO_MPA = 0.006894757


def _clear_database(tx: ManagedTransaction):
    """Clears existing Neo4j nodes and relationships for deterministic topology initialization."""
    tx.run("MATCH (n) DETACH DELETE n")
    logger.info("Cleared existing Neo4j database.")


def _seed_layers_faults_and_boundary(tx: ManagedTransaction):
    """
    Creates realistic stratified CCS geological architecture:
    Target Saline Reservoir (2100m) -> Primary Shale Caprock (1800m) ->
    Overburden Seal (1100m) -> Protected Groundwater Aquifer / USDW (450m) ->
    Surface / Soil-Gas Boundary (0m), cut by Eastern Boundary Fault F-01.
    """
    query = f"""
    CREATE (res:{schema.NODE_LAYER} {{
        id: 'LAYER-RES', name: 'Target Saline Sandstone Reservoir', depth_m: 2100.0,
        thickness_m: 85.0, porosity: 0.18, type: 'Reservoir', baseline_permeability_md: 150.0
    }})
    CREATE (cap:{schema.NODE_LAYER} {{
        id: 'LAYER-CAP', name: 'Primary Marine Shale Caprock', depth_m: 1800.0,
        thickness_m: 180.0, porosity: 0.03, type: 'Caprock', baseline_permeability_md: 0.0005
    }})
    CREATE (ovb:{schema.NODE_LAYER} {{
        id: 'LAYER-OVB', name: 'Intermediate Overburden Siltstone', depth_m: 1100.0,
        thickness_m: 500.0, porosity: 0.10, type: 'Overburden', baseline_permeability_md: 2.5
    }})
    CREATE (aqf:{schema.NODE_LAYER} {{
        id: 'LAYER-AQUIFER', name: 'Shallow Protected Groundwater Aquifer', depth_m: 450.0,
        thickness_m: 60.0, porosity: 0.24, type: 'GroundwaterAquifer', baseline_permeability_md: 320.0
    }})
    CREATE (surf:{schema.NODE_LAYER} {{
        id: 'LAYER-SURFACE', name: 'Vadose Soil & Surface Atmosphere', depth_m: 0.0,
        thickness_m: 10.0, porosity: 0.35, type: 'SurfaceZone', baseline_permeability_md: 1000.0
    }})

    CREATE (cap)-[:{schema.REL_OVERLIES} {{vertical_distance_m: 300.0}}]->(res)
    CREATE (ovb)-[:{schema.REL_OVERLIES} {{vertical_distance_m: 700.0}}]->(cap)
    CREATE (aqf)-[:{schema.REL_OVERLIES} {{vertical_distance_m: 650.0}}]->(ovb)
    CREATE (surf)-[:{schema.REL_OVERLIES} {{vertical_distance_m: 450.0}}]->(aqf)

    CREATE (f1:{schema.NODE_FAULT} {{
        id: 'F-01', name: 'Eastern Sub-Vertical Boundary Fault',
        x: 650.0, y: 0.0, z: 2100.0, top_depth_m: 350.0, dip_deg: 78.0,
        friction_coeff: 0.60, total_normal_stress_mpa: 38.0, biot_alpha: 0.85,
        baseline_transmissibility: 0.05
    }})

    CREATE (bnd:{schema.NODE_BOUNDARY} {{
        id: 'MRV-BOUNDARY-01', name: 'EPA Class VI / ISO 27914 Area of Review (AoR)',
        radius_m: 1200.0
    }})

    CREATE (res)-[:{schema.REL_MIGRATION_PATHWAY} {{mechanism: 'Fault Valve Conduit', resistance: 0.35}}]->(f1)
    CREATE (f1)-[:{schema.REL_MIGRATION_PATHWAY} {{mechanism: 'Up-Dip Fault Percolation', resistance: 0.45}}]->(cap)
    CREATE (f1)-[:{schema.REL_MIGRATION_PATHWAY} {{mechanism: 'Shallow Fault Fracture Seepage', resistance: 0.65}}]->(aqf)
    CREATE (aqf)-[:{schema.REL_MIGRATION_PATHWAY} {{mechanism: 'Vadose Outgassing', resistance: 0.75}}]->(surf)
    """
    tx.run(query)
    logger.info("Seeded stratified geological layers, fault conduit F-01, and MRV boundary.")


def _seed_wells_and_nodes(tx: ManagedTransaction):
    """
    Seeds deep injection/observation wells (reservoir + caprock nodes + distributed fiber),
    shallow groundwater wells (450m), and surface CO2 monitoring stations (0m).
    """
    deep_wells = [
        {"id": "INJ-01", "type": "Injection", "x": 0.0, "y": 0.0},
        {"id": "OW-01", "type": "Observation", "x": 0.0, "y": 500.0},
        {"id": "OW-02", "type": "Observation", "x": -500.0, "y": 0.0},
        {"id": "OW-03", "type": "Observation", "x": 500.0, "y": 0.0},   # 150m from Fault F-01
        {"id": "OW-04", "type": "Observation", "x": 0.0, "y": -500.0},
    ]

    query_deep = f"""
    UNWIND $wells AS w
    CREATE (well:{schema.NODE_WELL} {{id: w.id, type: w.type, x: w.x, y: w.y}})

    CREATE (node_res:{schema.NODE_NODE} {{
        id: w.id + '-RES-NODE',
        well_id: w.id,
        zone: 'RESERVOIR',
        sensor_type: 'DOWNHOLE_PT_SEISMIC',
        x: w.x, y: w.y, z: 2100.0
    }})
    CREATE (well)-[:{schema.REL_MONITORS}]->(node_res)

    CREATE (node_cap:{schema.NODE_NODE} {{
        id: w.id + '-CAP-NODE',
        well_id: w.id,
        zone: 'CAPROCK',
        sensor_type: 'CAPROCK_PT',
        x: w.x, y: w.y, z: 1800.0
    }})
    CREATE (well)-[:{schema.REL_MONITORS}]->(node_cap)
    """
    tx.run(query_deep, wells=deep_wells)

    groundwater_wells = [
        {"id": "GW-01", "node_id": "GW-01-AQF-NODE", "x": 580.0, "y": 60.0, "z": 450.0},   # Down-gradient near Fault F-01 subcrop
        {"id": "GW-02", "node_id": "GW-02-AQF-NODE", "x": -350.0, "y": 300.0, "z": 450.0}, # Background control aquifer well
    ]
    query_gw = f"""
    UNWIND $gw_wells AS gw
    CREATE (well:{schema.NODE_WELL} {{id: gw.id, type: 'Groundwater', x: gw.x, y: gw.y}})
    CREATE (node:{schema.NODE_NODE} {{
        id: gw.node_id,
        well_id: gw.id,
        zone: 'AQUIFER',
        sensor_type: 'GROUNDWATER_GEOCHEM',
        x: gw.x, y: gw.y, z: gw.z
    }})
    CREATE (well)-[:{schema.REL_MONITORS}]->(node)
    """
    tx.run(query_gw, gw_wells=groundwater_wells)

    surface_stations = [
        {"id": "SURF-01", "node_id": "SURF-01-CO2-NODE", "sensor_type": "SURFACE_CO2_NDIR_FLUX", "x": 635.0, "y": 20.0, "z": 0.0},   # Fault surface trace
        {"id": "SURF-02", "node_id": "SURF-02-CO2-NODE", "sensor_type": "SURFACE_CO2_NDIR_FLUX", "x": 30.0, "y": -25.0, "z": 0.0},   # Wellhead pad INJ-01
        {"id": "SURF-03", "node_id": "SURF-03-CO2-NODE", "sensor_type": "SURFACE_CO2_NDIR",      "x": -850.0, "y": -600.0, "z": 0.0}, # Upwind MRV boundary background
    ]
    query_surf = f"""
    UNWIND $stations AS s
    CREATE (well:{schema.NODE_WELL} {{id: s.id, type: 'SurfaceStation', x: s.x, y: s.y}})
    CREATE (node:{schema.NODE_NODE} {{
        id: s.node_id,
        well_id: s.id,
        zone: 'SURFACE',
        sensor_type: s.sensor_type,
        x: s.x, y: s.y, z: s.z
    }})
    CREATE (well)-[:{schema.REL_MONITORS}]->(node)
    """
    tx.run(query_surf, stations=surface_stations)
    logger.info("Seeded deep wells, caprock gauges, groundwater wells, and surface CO2 stations.")


def _seed_relationships(tx: ManagedTransaction):
    """Binds monitoring nodes to geological strata, Fault F-01 plane, and MRV boundary."""
    query_layers = f"""
    MATCH (n:{schema.NODE_NODE}), (l:{schema.NODE_LAYER})
    WHERE n.z = l.depth_m
    CREATE (n)-[:{schema.REL_LOCATED_IN} {{
        permeability_md: l.baseline_permeability_md
    }}]->(l)
    """
    tx.run(query_layers)

    # Connect nodes within 220m horizontal distance of sub-vertical Fault F-01 (x=650, y=0, z_top=350..2100)
    query_fault = f"""
    MATCH (n:{schema.NODE_NODE}), (f:{schema.NODE_FAULT} {{id: 'F-01'}})
    WITH n, f, sqrt((n.x - f.x)^2 + (n.y - f.y)^2) AS lateral_dist
    WHERE lateral_dist < 220.0
    CREATE (n)-[:{schema.REL_NEAR} {{
        distance_m: round(lateral_dist, 2),
        effective_stress_mpa: 25.2,
        slip_tendency: 0.22
    }}]->(f)
    """
    tx.run(query_fault)

    query_boundary = f"""
    MATCH (w:{schema.NODE_WELL}), (b:{schema.NODE_BOUNDARY} {{id: 'MRV-BOUNDARY-01'}})
    WHERE sqrt(w.x^2 + w.y^2) <= b.radius_m
    CREATE (w)-[:{schema.REL_WITHIN_BOUNDARY}]->(b)
    """
    tx.run(query_boundary)
    logger.info("Seeded stratified LOCATED_IN, Fault NEAR, and AoR boundary relationships.")


def update_dynamic_stresses(driver: Driver, node_id: str, current_pressure_psi: float):
    """
    Updates dynamic geomechanical edge weights on fault relationships using
    Terzaghi's effective normal stress principle:
        sigma'_n = sigma_n - alpha * P_pore
    Higher pore pressure reduces effective clamping stress and elevates fault slip tendency
    tau / sigma'_n (Mohr-Coulomb reactivation criterion).
    """
    pore_pressure_mpa = max(0.0, float(current_pressure_psi) * PSI_TO_MPA)
    query = f"""
    MATCH (n:{schema.NODE_NODE} {{id: $node_id}})-[r:{schema.REL_NEAR}]->(f:{schema.NODE_FAULT})
    WITH r, f,
         COALESCE(f.total_normal_stress_mpa, 38.0) AS sigma_n,
         COALESCE(f.biot_alpha, 0.85) AS alpha
    WITH r, CASE WHEN (sigma_n - (alpha * $pore_mpa)) < 4.0 THEN 4.0 ELSE (sigma_n - (alpha * $pore_mpa)) END AS eff_stress
    // Shear stress on 78-deg fault ~ 5.5 MPa; slip tendency Ts = tau / sigma'_n
    SET r.effective_stress_mpa = round(eff_stress, 3),
        r.slip_tendency = round(5.5 / eff_stress, 3)
    """
    with driver.session() as session:
        session.run(query, node_id=node_id, pore_mpa=pore_pressure_mpa)


def initialize_subsurface_graph(driver: Driver):
    """Executes the full stratified CCS topology seeding transaction."""
    with driver.session() as session:
        session.execute_write(_clear_database)
        session.execute_write(_seed_layers_faults_and_boundary)
        session.execute_write(_seed_wells_and_nodes)
        session.execute_write(_seed_relationships)
        logger.info("Stratified subsurface & surface CCS topology initialization complete.")