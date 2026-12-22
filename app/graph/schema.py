# app/graph/schema.py

# Node Labels
NODE_WELL = "Well"
NODE_NODE = "MonitoringNode"
NODE_LAYER = "GeologicalLayer"
NODE_FAULT = "Fault"
NODE_BOUNDARY = "MonitoringBoundary"

# Relationship Types
REL_MONITORS = "MONITORS"
REL_LOCATED_IN = "LOCATED_IN"
REL_NEAR = "NEAR"
REL_OVERLIES = "OVERLIES"
REL_MIGRATION_PATHWAY = "MIGRATION_PATHWAY"
REL_WITHIN_BOUNDARY = "WITHIN_BOUNDARY"