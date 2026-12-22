# app/mrv/pdf_report.py
import os
import re
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.mrv.pdf")


class ReportGenerator:
    def __init__(self, output_dir: str = "reports/generated"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def _format_timestamp(self, ts_str: str) -> str:
        if not ts_str or ts_str in ["N/A", "UNKNOWN"]:
            return "N/A"
        try:
            dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            return dt.strftime("%Y-%m-%d %H:%M:%S UTC")
        except ValueError:
            return ts_str.split(".")[0].replace("T", " ") + " UTC"

    def _format_path(self, path_str: str) -> str:
        nodes = [node.strip() for node in re.split(r"→|->", path_str)]
        formatted_nodes = [f"<font name='Courier'><b>{node}</b></font>" for node in nodes]
        return " <font color='gray'>&rarr;</font> ".join(formatted_nodes)

    def generate_compliance_report(self, evidence: dict) -> str:
        event_id = evidence.get("event_id", "UNKNOWN_EVENT")
        data_origin = evidence.get("data_origin", "SIMULATED")
        filepath = os.path.join(self.output_dir, f"CCS_MRV_Report_{event_id}.pdf")

        doc = SimpleDocTemplate(filepath, pagesize=A4)
        styles = getSampleStyleSheet()
        elements = []

        risk = evidence.get("risk_assessment", {})
        clean_timestamp = self._format_timestamp(evidence.get("timestamp"))

        origin_banner = (
            "SIMULATED DIGITAL TWIN TELEMETRY (NOT FIELD MEASUREMENTS)"
            if data_origin == "SIMULATED"
            else f"VERIFIED {data_origin} OBSERVATION RECORD"
        )

        elements.append(Paragraph("CCS MRV Containment & Integrity Audit Report", styles["Title"]))
        elements.append(Paragraph(f"<b>DATA PROVENANCE DESIGNATION:</b> {origin_banner}", styles["Normal"]))
        elements.append(Spacer(1, 12))

        # 1. Executive Summary
        elements.append(Paragraph("1. Executive Summary", styles["Heading2"]))
        elements.append(Paragraph(f"<b>Event ID:</b> {event_id}", styles["Normal"]))
        elements.append(Paragraph(f"<b>Report Timestamp:</b> {clean_timestamp}", styles["Normal"]))
        elements.append(Paragraph(f"<b>Workflow Status:</b> {evidence.get('workflow_status', 'OPEN')} (Step {evidence.get('workflow_step', 1)}/13)", styles["Normal"]))
        elements.append(Paragraph(f"<b>System Risk Score:</b> {risk.get('score', 0)}/100 ({risk.get('classification', 'UNKNOWN')})", styles["Normal"]))
        elements.append(Paragraph(f"<b>Primary Node / Source:</b> {risk.get('suspected_source', 'N/A')}", styles["Normal"]))
        elements.append(Paragraph(f"<b>Sensor Health Status:</b> {risk.get('sensor_health', 'UNKNOWN')}", styles["Normal"]))
        if risk.get("correlation_summary"):
            elements.append(Paragraph(f"<b>Cross-Sensor Correlation:</b> {risk['correlation_summary']}", styles["Normal"]))
        elements.append(Spacer(1, 12))

        # 2. Detected Anomalies Table
        elements.append(Paragraph("2. Correlated Sensor Observations & Anomalies", styles["Heading2"]))
        if risk.get("active_anomalies"):
            data = [["Node ID", "Zone", "Severity", "Triggered Signals"]]
            for anomaly in risk["active_anomalies"]:
                signals = ", ".join([s["type"] for s in anomaly.get("signals", [])])
                data.append([
                    anomaly.get("node_id", "N/A"),
                    anomaly.get("zone", "RESERVOIR"),
                    str(anomaly.get("severity", 1)),
                    signals,
                ])
            t = Table(data, colWidths=[120, 80, 60, 220])
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.darkslategrey),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
                ("BACKGROUND", (0, 1), (-1, -1), colors.beige),
                ("GRID", (0, 0), (-1, -1), 0.75, colors.black),
            ]))
            elements.append(t)
        else:
            elements.append(Paragraph("No physical reservoir anomalies active.", styles["Normal"]))
        elements.append(Spacer(1, 14))

        # 3. Spatial Propagation
        elements.append(Paragraph("3. Spatial Geological Propagation Paths", styles["Heading2"]))
        paths = risk.get("propagation_paths", [])
        if paths:
            for p in paths[:10]:
                elements.append(Paragraph(f"&nbsp;&nbsp;&bull;&nbsp;&nbsp;{self._format_path(p)}", styles["Normal"]))
        else:
            elements.append(Paragraph("No structural propagation pathways implicated.", styles["Normal"]))
        elements.append(Spacer(1, 14))

        # 4. Operator Findings & Corrective Actions
        elements.append(Paragraph("4. Operator Findings & Corrective Actions", styles["Heading2"]))
        elements.append(Paragraph(f"<b>Assigned Operator:</b> {evidence.get('assigned_operator', 'Unassigned')}", styles["Normal"]))
        elements.append(Paragraph(f"<b>Root Cause Findings:</b> {evidence.get('root_cause_findings', 'Pending')}", styles["Normal"]))
        elements.append(Paragraph(f"<b>Corrective Actions:</b> {evidence.get('corrective_actions', 'Pending')}", styles["Normal"]))
        elements.append(Spacer(1, 14))

        # 5. Model Governance & Provenance
        elements.append(Paragraph("5. Deterministic Engine & Model Governance", styles["Heading2"]))
        gov = risk.get("model_governance", {})
        if gov:
            gov_data = [
                ["Governance Parameter", "Logged Value"],
                ["Data Origin Provenance", data_origin],
                ["Baseline & Detection Engine", gov.get("baseline_version", "N/A")],
                ["GNN XAI Model Version", gov.get("gnn_version", "N/A")],
                ["Commissioning Window", gov.get("training_window", "N/A")],
                ["Detection Config Hash", gov.get("config_hash", "N/A")],
                ["Execution Environment", gov.get("execution_environment", "N/A")],
                ["Timestamp", self._format_timestamp(gov.get("timestamp_utc"))],
            ]
            t_gov = Table(gov_data, colWidths=[180, 300])
            t_gov.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.darkslategray),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke),
                ("GRID", (0, 0), (-1, -1), 0.75, colors.black),
            ]))
            elements.append(t_gov)
        else:
            audit = evidence.get("audit_info", {})
            elements.append(Paragraph(f"<b>Legacy Detection Model:</b> {audit.get('model_version', 'N/A')}", styles["Normal"]))
            elements.append(Paragraph(f"<b>Application Version:</b> {audit.get('app_version', 'N/A')}", styles["Normal"]))

        elements.append(Spacer(1, 20))
        elements.append(
            Paragraph(
                "<i>Disclaimer: Prototype operational MRV evidence package. Simulated telemetry records are explicitly designated above and must not be submitted as statutory EPA Class VI or ISO 27914 field measurements.</i>",
                styles["Italic"],
            )
        )

        doc.build(elements)
        logger.info(f"Generated MRV PDF compliance report: {filepath}")
        return filepath