"""Generate professional PDF tearsheet for the Quant-Lab Tactical Allocation Model v1.0.

Usage:
    python reports/generate_tearsheet.py

Outputs: reports/pdf/allocation_model_v1.pdf
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── reportlab imports ──────────────────────────────────────────────────────────
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, HRFlowable,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

# ── colour palette ─────────────────────────────────────────────────────────────
NAVY   = colors.HexColor("#1a3a5c")
GOLD   = colors.HexColor("#c9a84c")
LGRAY  = colors.HexColor("#f5f5f5")
DGRAY  = colors.HexColor("#cccccc")
GREEN  = colors.HexColor("#d6f0da")
RED    = colors.HexColor("#fad6d6")
WHITE  = colors.white
BLACK  = colors.black

# ── load Task 1 results ────────────────────────────────────────────────────────
RESULTS_PATH = ROOT / "reports" / "csv" / "frequency_comparison_results.json"
with open(RESULTS_PATH) as f:
    results = json.load(f)

annual_model = {int(k): v for k, v in results["annual_model"].items()}
annual_nifty = {int(k): v for k, v in results["annual_nifty"].items()}
freq_table   = results["freq_table"]
mm           = results["monthly_metrics"]
real_cagr    = mm["real_cagr"]

# ── paths ──────────────────────────────────────────────────────────────────────
PDF_DIR = ROOT / "reports" / "pdf"
PDF_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF = PDF_DIR / "allocation_model_v1.pdf"


def _hr():
    return HRFlowable(width="100%", thickness=1, color=GOLD, spaceAfter=6, spaceBefore=6)


def _sp(h=0.15):
    return Spacer(1, h * cm)


def build_styles():
    styles = getSampleStyleSheet()
    style_map = {}

    style_map["title"] = ParagraphStyle(
        "title", parent=styles["Title"],
        fontSize=18, textColor=NAVY, fontName="Helvetica-Bold",
        alignment=TA_CENTER, spaceAfter=2,
    )
    style_map["subtitle"] = ParagraphStyle(
        "subtitle", parent=styles["Normal"],
        fontSize=9, textColor=colors.HexColor("#555555"),
        alignment=TA_CENTER, spaceAfter=8,
    )
    style_map["section"] = ParagraphStyle(
        "section", parent=styles["Heading2"],
        fontSize=11, textColor=NAVY, fontName="Helvetica-Bold",
        spaceBefore=8, spaceAfter=4,
    )
    style_map["note"] = ParagraphStyle(
        "note", parent=styles["Normal"],
        fontSize=7, textColor=colors.HexColor("#666666"),
        spaceAfter=3,
    )
    style_map["normal"] = styles["Normal"]
    return style_map


def _tbl_style(header_bg=NAVY, alt=True):
    """Base table style with navy header."""
    cmds = [
        ("BACKGROUND",    (0, 0), (-1, 0),  header_bg),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  WHITE),
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, 0),  8),
        ("BOTTOMPADDING", (0, 0), (-1, 0),  5),
        ("TOPPADDING",    (0, 0), (-1, 0),  5),
        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",      (0, 1), (-1, -1), 8),
        ("TOPPADDING",    (0, 1), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 3),
        ("GRID",          (0, 0), (-1, -1), 0.4, DGRAY),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]
    if alt:
        # alternate row shading — use (-1, i) only; reportlab clips to actual rows
        cmds.append(("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LGRAY]))
    return cmds


def section_1_header(styles):
    return [
        Paragraph("Quant-Lab Tactical Allocation Model v1.0", styles["title"]),
        Paragraph(
            "India Multi-Asset | Jan 2015 – Mar 2026 | ₹10 Lakh Initial Capital",
            styles["subtitle"],
        ),
        _hr(),
    ]


def section_2_architecture(styles):
    elems = [Paragraph("1. Signal Architecture", styles["section"])]
    data = [
        ["Signal", "Weight", "Basis"],
        ["Dual Momentum (200d SMA)", "45%", "Strongest predictor"],
        ["ERP z-score (60m rolling)", "35%", "Valuation signal"],
        ["DY_GSec Spread z-score", "15%", "Income vs bond spread"],
        ["VIX direction", "10%", "Fear regime filter"],
        ["PE percentile", "5%", "Near-zero standalone"],
    ]
    col_widths = [7 * cm, 2.5 * cm, 8 * cm]
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle(_tbl_style()))
    elems += [t, _sp()]
    return elems


def section_3_regime(styles):
    elems = [Paragraph("2. Macro Regime Logic", styles["section"])]
    data = [
        ["Regime", "Base Allocation", "India History"],
        ["GOLDILOCKS (earnings↑, CPI↓)", "Eq 20% / Gold 50% / Debt 30%", "28.8% of months"],
        ["REFLATION (earnings↑, CPI↑)", "Eq 70% / Gold 15% / Debt 15%", "71.2% of months"],
        ["STAGFLATION (earnings↓, CPI↑)", "Eq 20% / Gold 45% / Debt 35%", "0.0% of months"],
        ["DEFLATION (earnings↓, CPI↓)", "Eq 30% / Gold 20% / Debt 50%", "0.0% of months"],
    ]
    col_widths = [6.5 * cm, 5.5 * cm, 5.5 * cm]
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle(_tbl_style()))
    elems += [t, _sp()]
    return elems


def section_4_performance(styles):
    elems = [Paragraph("3. Performance Metrics", styles["section"])]
    data = [
        ["Metric", "Upgraded Model", "Simple Model", "Nifty B&H"],
        ["CAGR (nominal %)",  f"{mm['cagr']:.2f}%",        "14.32%",  "10.85%"],
        ["CAGR (real %)",     f"{real_cagr:.2f}%",          "9.56%",   "6.23%"],
        ["Sharpe ratio",      f"{mm['sharpe']:.3f}",         "0.810",   "0.352"],
        ["Max drawdown",      f"{mm['max_dd']:.2f}%",       "-13.31%", "-29.34%"],
        ["Best year",         "50.81%",                     "28.78%",  "28.65%"],
        ["Worst year",        "-1.49%",                     "-3.64%",  "-9.75%"],
        ["Final value (₹10L)", f"₹{mm['final_value']:,.0f}", "₹40,30,000", "₹29,24,000"],
    ]
    col_widths = [5 * cm, 4 * cm, 4 * cm, 4.5 * cm]
    t = Table(data, colWidths=col_widths, repeatRows=1)
    style_cmds = _tbl_style()
    # highlight upgraded model column
    style_cmds += [
        ("FONTNAME",   (1, 1), (1, -1), "Helvetica-Bold"),
        ("TEXTCOLOR",  (1, 1), (1, -1), NAVY),
    ]
    t.setStyle(TableStyle(style_cmds))
    elems += [t, _sp()]
    return elems


def section_5_annual(styles):
    elems = [Paragraph("4. Year-by-Year Returns", styles["section"])]
    header = ["Year", "Model %", "Nifty %", "Edge (pp)"]
    rows = [header]
    all_years = sorted(set(list(annual_model.keys()) + list(annual_nifty.keys())))
    row_colors: list[tuple] = []  # (row_idx, color)
    for i, yr in enumerate(all_years, start=1):
        m   = annual_model.get(yr, float("nan"))
        b   = annual_nifty.get(yr, float("nan"))
        edge = m - b
        label = "2026 YTD" if yr == 2026 else str(yr)
        rows.append([label, f"{m:.2f}%", f"{b:.2f}%", f"{edge:+.2f}pp"])
        if edge >= 0:
            row_colors.append((i, GREEN))
        else:
            row_colors.append((i, RED))

    col_widths = [3 * cm, 3.5 * cm, 3.5 * cm, 3.5 * cm]
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    cmds = _tbl_style(alt=False)
    n_rows = len(rows)
    for row_idx, bg in row_colors:
        if row_idx < n_rows:
            cmds.append(("BACKGROUND", (0, row_idx), (-1, row_idx), bg))
    t.setStyle(TableStyle(cmds))
    elems += [t, _sp()]
    return elems


def section_6_frequency(styles):
    elems = [Paragraph("5. Frequency Comparison (Upgraded Model)", styles["section"])]
    header = ["Frequency", "CAGR (%)", "Real %", "Sharpe", "Max DD%", "Rebals", "Costs", "Final ₹"]
    rows = [header]
    for rec in freq_table:
        rows.append([
            rec["Frequency"].title(),
            f"{rec['CAGR (%)']:.2f}%",
            f"{rec['Real CAGR (%)']:.2f}%",
            f"{rec['Sharpe']:.3f}",
            f"{rec['Max DD (%)']:.2f}%",
            str(rec["Rebalances"]),
            rec["Costs (₹)"],
            rec["Final Value (₹)"],
        ])
    col_widths = [2.5 * cm, 2 * cm, 1.8 * cm, 1.8 * cm, 2 * cm, 1.7 * cm, 2.2 * cm, 3.5 * cm]
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    cmds = _tbl_style()
    cmds += [("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#e8f4ea"))]  # highlight monthly
    t.setStyle(TableStyle(cmds))
    elems += [t, _sp()]
    return elems


def section_7_current(styles):
    elems = [Paragraph("6. Current Allocation — Mar 2026", styles["section"])]
    data = [
        ["Parameter", "Value"],
        ["Macro Regime", "GOLDILOCKS"],
        ["Gold Momentum", "BULLISH (3/3 signals firing)"],
        ["Equity allocation", "15.3%  (JUNIORBEES.NS + MOM100.NS blend)"],
        ["Gold allocation", "52.0%  (FULL — momentum BULLISH, all 3 signals)"],
        ["Debt allocation", "32.7%  (all Liquid)"],
    ]
    col_widths = [4.5 * cm, 13 * cm]
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle(_tbl_style()))
    elems += [t, _sp()]
    return elems


def section_8_stress(styles):
    elems = [Paragraph("7. Gold Sensitivity / Stress Test", styles["section"])]
    data = [
        ["Scenario", "Gold Return (ann)", "Model CAGR", "CAGR Drop"],
        ["A — Historical", "+40.1%", "23.14%", "base"],
        ["B — Gold halved", "+18.9%", "19.79%", "-3.35 pp"],
        ["C — Gold = Nifty", "-4.5%",  "15.46%", "-7.68 pp"],
    ]
    col_widths = [4.5 * cm, 4 * cm, 4 * cm, 4 * cm]
    t = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = _tbl_style(alt=False)
    cmds += [
        ("BACKGROUND", (0, 1), (-1, 1), GREEN),
        ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#fff8e1")),
        ("BACKGROUND", (0, 3), (-1, 3), colors.HexColor("#fce8e8")),
    ]
    t.setStyle(TableStyle(cmds))
    note = Paragraph(
        "Note: Gold momentum filter adds protection vs real-time trend reversals.",
        styles["note"],
    )
    elems += [t, _sp(0.1), note, _sp()]
    return elems


def section_9_limitations(styles):
    elems = [Paragraph("8. Known Limitations", styles["section"])]
    items = [
        "GOLDILOCKS gold dependency: Scenario C CAGR −7.68 pp vs base",
        "No STAGFLATION/DEFLATION history in backtest period (0% of months)",
        "LOWVOLIETF.NS data only from Jun 2018 (94 months); pre-2018 bearish-REFLATION uses JUNIORBEES fallback",
        "GDP (annual) used as earnings proxy — 1-year lag in regime detection",
        "Live allocation requires manual macro data entry (no automated FRED pull in production)",
    ]
    for item in items:
        elems.append(Paragraph(f"• {item}", styles["note"]))
    elems.append(_sp(0.1))
    return elems


def section_10_footer(styles):
    footer_style = ParagraphStyle(
        "footer", parent=styles["normal"],
        fontSize=7, textColor=colors.HexColor("#888888"),
        alignment=TA_CENTER,
    )
    return [
        _hr(),
        Paragraph(
            "Generated by quant-lab v1.0 | March 2026 | github.com/user/quant-lab",
            footer_style,
        ),
    ]


def build_pdf():
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )

    styles = build_styles()
    story = []

    story += section_1_header(styles)
    story += section_2_architecture(styles)
    story += [_hr()]
    story += section_3_regime(styles)
    story += [_hr()]
    story += section_4_performance(styles)
    story += [_hr()]
    story += section_5_annual(styles)
    story += [_hr()]
    story += section_6_frequency(styles)
    story += [_hr()]
    story += section_7_current(styles)
    story += [_hr()]
    story += section_8_stress(styles)
    story += [_hr()]
    story += section_9_limitations(styles)
    story += section_10_footer(styles)

    doc.build(story)
    print(f"PDF generated: reports/pdf/allocation_model_v1.pdf")


if __name__ == "__main__":
    build_pdf()
