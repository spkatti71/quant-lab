"""Generate professional PDF tearsheet for the Quant-Lab Tactical Allocation Model v2.0.

Usage:
    python reports/generate_tearsheet.py

Outputs: reports/pdf/allocation_model_v2.pdf
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── reportlab imports ──────────────────────────────────────────────────────────
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer,
    HRFlowable, PageBreak,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.graphics.shapes import Drawing, Line, PolyLine, String, Rect
from reportlab.graphics import renderPDF
from reportlab.platypus.flowables import Flowable

# ── colour palette ─────────────────────────────────────────────────────────────
NAVY   = colors.HexColor("#1a3a5c")
GOLD   = colors.HexColor("#c9a84c")
LGRAY  = colors.HexColor("#f5f5f5")
DGRAY  = colors.HexColor("#cccccc")
GREEN  = colors.HexColor("#d6f0da")
RED    = colors.HexColor("#fad6d6")
DGREEN = colors.HexColor("#1a7a30")
DRED   = colors.HexColor("#9b1c1c")
WHITE  = colors.white
BLACK  = colors.black
BLUE   = colors.HexColor("#1a6faf")
ORANGE = colors.HexColor("#e07b00")
YELLOW = colors.HexColor("#b8900a")

# ── data ───────────────────────────────────────────────────────────────────────
MONTHLY_CSV = ROOT / "reports" / "csv" / "v2_monthly_allocation_returns.csv"
ANNUAL_CSV  = ROOT / "reports" / "csv" / "v2_annual_summary.csv"

monthly_df = pd.read_csv(MONTHLY_CSV, index_col=0, parse_dates=True)
annual_df  = pd.read_csv(ANNUAL_CSV)

# ── paths ──────────────────────────────────────────────────────────────────────
PDF_DIR = ROOT / "reports" / "pdf"
PDF_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF = PDF_DIR / "allocation_model_v2.pdf"


def _hr():
    return HRFlowable(width="100%", thickness=1, color=GOLD, spaceAfter=4, spaceBefore=4)


def _sp(h=0.15):
    return Spacer(1, h * cm)


def build_styles():
    styles = getSampleStyleSheet()
    m = {}
    m["title"] = ParagraphStyle(
        "title", parent=styles["Title"],
        fontSize=16, textColor=NAVY, fontName="Helvetica-Bold",
        alignment=TA_CENTER, spaceAfter=2,
    )
    m["subtitle"] = ParagraphStyle(
        "subtitle", parent=styles["Normal"],
        fontSize=8, textColor=colors.HexColor("#555555"),
        alignment=TA_CENTER, spaceAfter=6,
    )
    m["section"] = ParagraphStyle(
        "section", parent=styles["Heading2"],
        fontSize=10, textColor=NAVY, fontName="Helvetica-Bold",
        spaceBefore=4, spaceAfter=2,
    )
    m["note"] = ParagraphStyle(
        "note", parent=styles["Normal"],
        fontSize=7, textColor=colors.HexColor("#444444"),
        spaceAfter=2, leading=10,
    )
    m["footer"] = ParagraphStyle(
        "footer", parent=styles["Normal"],
        fontSize=7, textColor=colors.HexColor("#888888"),
        alignment=TA_CENTER,
    )
    m["normal"] = styles["Normal"]
    return m


def _tbl_style(header_bg=NAVY, alt=True):
    cmds = [
        ("BACKGROUND",    (0, 0), (-1, 0),  header_bg),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  WHITE),
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, 0),  7),
        ("BOTTOMPADDING", (0, 0), (-1, 0),  3),
        ("TOPPADDING",    (0, 0), (-1, 0),  3),
        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",      (0, 1), (-1, -1), 7),
        ("TOPPADDING",    (0, 1), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 2),
        ("GRID",          (0, 0), (-1, -1), 0.4, DGRAY),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]
    if alt:
        cmds.append(("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LGRAY]))
    return cmds


# ══════════════════════════════════════════════════════════════════════════════
# EQUITY CURVE CHART — drawn manually using reportlab Drawing
# ══════════════════════════════════════════════════════════════════════════════

class EquityCurveChart(Flowable):
    """Three-line equity curve: Portfolio v2, Nifty 50, Gold (GOLDBEES)."""

    def __init__(self, width=17 * cm, height=5.2 * cm):
        super().__init__()
        self.width  = width
        self.height = height

    def draw(self):
        df   = monthly_df.copy()
        w, h = self.width, self.height

        # Data series — index to 100
        port  = 100 + df["Cumulative_Return%"].values
        nifty = 100 + df["Cumulative_Nifty%"].values

        # Gold cumulative from raw returns
        gold_ret = df["Gold_Return%_Raw"].fillna(0).values / 100
        gold_cum = 100 * np.cumprod(1 + gold_ret)

        n = len(port)

        # Layout
        pad_l, pad_r, pad_t, pad_b = 1.0 * cm, 0.3 * cm, 0.2 * cm, 0.8 * cm
        cw = w - pad_l - pad_r   # chart width
        ch = h - pad_t - pad_b   # chart height

        all_vals = np.concatenate([port, nifty, gold_cum])
        ymin = max(0, all_vals.min() * 0.95)
        ymax = all_vals.max() * 1.05

        def x_coord(i):
            return pad_l + (i / (n - 1)) * cw

        def y_coord(v):
            return pad_b + (v - ymin) / (ymax - ymin) * ch

        # ── grid lines (horizontal) ──
        for ytick in np.linspace(ymin, ymax, 5):
            y = y_coord(ytick)
            self.canv.setStrokeColorRGB(0.85, 0.85, 0.85)
            self.canv.setLineWidth(0.3)
            self.canv.line(pad_l, y, pad_l + cw, y)
            self.canv.setFont("Helvetica", 6)
            self.canv.setFillColorRGB(0.4, 0.4, 0.4)
            self.canv.drawRightString(pad_l - 3, y - 3, f"{ytick:.0f}")

        # ── x-axis year labels ──
        dates = df.index
        years_seen = set()
        for i, dt in enumerate(dates):
            if dt.month == 1 and dt.year not in years_seen:
                years_seen.add(dt.year)
                xp = x_coord(i)
                self.canv.setStrokeColorRGB(0.7, 0.7, 0.7)
                self.canv.setLineWidth(0.3)
                self.canv.line(xp, pad_b, xp, pad_b - 3)
                self.canv.setFont("Helvetica", 5.5)
                self.canv.setFillColorRGB(0.4, 0.4, 0.4)
                self.canv.drawCentredString(xp, pad_b - 9, str(dt.year))

        # ── draw lines ──
        def draw_line(series, r, g, b, dash=None):
            xs = [x_coord(i) for i in range(n)]
            ys = [y_coord(v) for v in series]
            self.canv.setStrokeColorRGB(r, g, b)
            self.canv.setLineWidth(1.2)
            if dash:
                self.canv.setDash(dash)
            else:
                self.canv.setDash([])
            p = self.canv.beginPath()
            p.moveTo(xs[0], ys[0])
            for xp, yp in zip(xs[1:], ys[1:]):
                p.lineTo(xp, yp)
            self.canv.drawPath(p, stroke=1, fill=0)
            self.canv.setDash([])

        draw_line(gold_cum, 0.72, 0.56, 0.04, dash=[3, 2])  # gold dashed
        draw_line(nifty,    0.88, 0.35, 0.00, dash=[5, 2])  # orange dashed
        draw_line(port,     0.10, 0.42, 0.69)               # blue solid

        # ── legend ──
        lx, ly = pad_l + cw - 5.5 * cm, pad_b + ch - 0.8 * cm
        for label, r, g, b, dash in [
            ("Portfolio v2",  0.10, 0.42, 0.69, None),
            ("Nifty 50 B&H",  0.88, 0.35, 0.00, [5, 2]),
            ("Gold (GOLDBEES)", 0.72, 0.56, 0.04, [3, 2]),
        ]:
            self.canv.setStrokeColorRGB(r, g, b)
            self.canv.setLineWidth(1.2)
            if dash:
                self.canv.setDash(dash)
            else:
                self.canv.setDash([])
            self.canv.line(lx, ly + 2, lx + 14, ly + 2)
            self.canv.setDash([])
            self.canv.setFont("Helvetica", 6.5)
            self.canv.setFillColorRGB(0.2, 0.2, 0.2)
            self.canv.drawString(lx + 17, ly - 1, label)
            ly -= 10

        # ── axes ──
        self.canv.setStrokeColorRGB(0.5, 0.5, 0.5)
        self.canv.setLineWidth(0.5)
        self.canv.line(pad_l, pad_b, pad_l, pad_b + ch)
        self.canv.line(pad_l, pad_b, pad_l + cw, pad_b)


# ══════════════════════════════════════════════════════════════════════════════
# MONTHLY HEATMAP — colour-coded table
# ══════════════════════════════════════════════════════════════════════════════

def _heatmap_color(val: float) -> colors.Color:
    """Green for positive, red for negative, intensity proportional to |val|."""
    if pd.isna(val):
        return WHITE
    intensity = min(abs(val) / 10.0, 1.0)  # saturates at ±10%
    if val > 0:
        r = 1.0 - 0.45 * intensity
        g = 1.0 - 0.10 * intensity
        b = 1.0 - 0.45 * intensity
    else:
        r = 1.0 - 0.10 * intensity
        g = 1.0 - 0.45 * intensity
        b = 1.0 - 0.45 * intensity
    return colors.Color(r, g, b)


def build_heatmap_table():
    """Build a year × month heatmap table from monthly_df."""
    df  = monthly_df.copy()
    df.index = pd.to_datetime(df.index)

    months_abbr = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    years = sorted(df.index.year.unique())

    # pivot
    pivot = {}
    for _, row in df.iterrows():
        y, m = row.name.year, row.name.month
        pivot[(y, m)] = row["Portfolio_Return%"]

    header = ["Year"] + months_abbr
    data   = [header]
    color_cmds = []

    for row_i, yr in enumerate(years, start=1):
        label = "2026" if yr < 2026 else "2026"
        row_data = [str(yr)]
        for mo in range(1, 13):
            val = pivot.get((yr, mo), float("nan"))
            row_data.append(f"{val:.1f}" if not pd.isna(val) else "")
        data.append(row_data)
        for col_i, mo in enumerate(range(1, 13), start=1):
            val = pivot.get((yr, mo), float("nan"))
            bg  = _heatmap_color(val)
            color_cmds.append(
                ("BACKGROUND", (col_i, row_i), (col_i, row_i), bg)
            )
            if not pd.isna(val) and abs(val) >= 4:
                fc = DGREEN if val > 0 else DRED
                color_cmds.append(
                    ("TEXTCOLOR", (col_i, row_i), (col_i, row_i), fc)
                )

    year_col_w = 1.2 * cm
    mo_col_w   = (17 * cm - year_col_w) / 12
    col_widths  = [year_col_w] + [mo_col_w] * 12

    t = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND",    (0, 0), (-1, 0),  NAVY),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  WHITE),
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 6.5),
        ("TOPPADDING",    (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("GRID",          (0, 0), (-1, -1), 0.3, DGRAY),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN",         (1, 0), (-1, -1), "CENTER"),
        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
        ("BACKGROUND",    (0, 1), (0, -1),  LGRAY),
        ("FONTNAME",      (0, 1), (0, -1),  "Helvetica-Bold"),
    ] + color_cmds
    t.setStyle(TableStyle(cmds))
    return t


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1
# ══════════════════════════════════════════════════════════════════════════════

def page1_header(styles):
    return [
        Paragraph("Quant-Lab Tactical Allocation Model v2.0", styles["title"]),
        Paragraph(
            "India Multi-Asset (Equity / Gold / Debt) | Jan 2015 – Mar 2026 | "
            "₹10 Lakh Initial Capital | Monthly Rebalancing",
            styles["subtitle"],
        ),
        _hr(),
    ]


def page1_metrics(styles):
    elems = [Paragraph("1. Headline Performance Metrics", styles["section"])]
    data = [
        ["Metric", "v1 (60m, GLD, Qtly)", "v2 Capped (8%/mo)", "v2 Uncapped"],
        ["CAGR",          "23.14%", "21.85%", "23.11%"],
        ["Sharpe",        "1.494",  "1.594",  "1.626"],
        ["Max Drawdown",  "−8.73%", "−6.08%", "−6.08%"],
        ["Calmar",        "2.65",   "3.59",   "3.80"],
        ["Wealth (₹10L→)", "₹87.45L", "₹77.05L", "₹87.22L"],
        ["Rebalancing",   "Quarterly", "Monthly", "Monthly"],
        ["Total Cost",    "—",      "₹61,808", "₹61,808"],
        ["Cost % Capital","—",      "6.18%",  "6.18%"],
        ["Nifty B&H",     "₹29.24L", "₹31.92L", "₹31.92L"],
    ]
    col_widths = [4.0 * cm, 4.5 * cm, 4.5 * cm, 4.5 * cm]
    t = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = _tbl_style(alt=False)
    # highlight v2 capped column (col 2)
    cmds += [
        ("FONTNAME",  (2, 1), (2, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (2, 1), (2, -1), NAVY),
    ]
    # alternate rows manually
    for i in range(1, len(data)):
        bg = WHITE if i % 2 == 1 else LGRAY
        cmds.append(("BACKGROUND", (0, i), (-1, i), bg))
    t.setStyle(TableStyle(cmds))
    elems += [t, _sp(0.1)]
    elems.append(Paragraph(
        "v2 capped headline uses gold returns clipped at +8%/month (6 months affected). "
        "Uncapped CAGR 23.11% shown for full disclosure.",
        styles["note"],
    ))
    return elems


def page1_chart(styles):
    elems = [
        _sp(0.1),
        Paragraph("2. Equity Curve — Cumulative Return (Jan 2015 = 100)", styles["section"]),
    ]
    elems.append(EquityCurveChart(width=17 * cm, height=5.2 * cm))
    elems.append(_sp(0.1))
    return elems


def page1_annual(styles):
    elems = [Paragraph("3. Annual Returns", styles["section"])]
    header = ["Year", "Portfolio %", "Nifty %", "Alpha (pp)", "Dominant Regime"]
    rows   = [header]
    color_cmds = []

    for i, row in annual_df.iterrows():
        port_r = float(row["Portfolio_CAGR%"])
        nifty_r = float(row["Nifty_Return%"])
        alpha   = float(row["Alpha_pp"])
        regime  = str(row["Dominant_Regime"])
        label   = str(row["Year"])
        rows.append([
            label,
            f"{port_r:+.2f}%",
            f"{nifty_r:+.2f}%",
            f"{alpha:+.2f}",
            regime,
        ])
        row_idx = i + 1
        bg = GREEN if alpha >= 0 else RED
        color_cmds.append(("BACKGROUND", (0, row_idx), (-1, row_idx), bg))
        fc = DGREEN if alpha >= 0 else DRED
        color_cmds.append(("TEXTCOLOR", (3, row_idx), (3, row_idx), fc))

    col_widths = [2.2 * cm, 3.0 * cm, 3.0 * cm, 3.0 * cm, 5.8 * cm]
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    cmds = _tbl_style(alt=False) + color_cmds
    t.setStyle(TableStyle(cmds))
    elems += [t, _sp(0.1)]
    elems.append(Paragraph(
        "Green = portfolio beat Nifty. Red = underperformed. "
        f"Model beat Nifty in "
        f"{int((annual_df['Alpha_pp'] > 0).sum())}/{len(annual_df)} years.",
        styles["note"],
    ))
    return elems


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2
# ══════════════════════════════════════════════════════════════════════════════

def page2_signals(styles):
    elems = [Paragraph("4. Signal Architecture (v2)", styles["section"])]
    data = [
        ["Signal", "Weight", "Logic", "Lookback"],
        ["Dual Momentum",     "45%", "Price > 200d SMA → +1; below → −1",    "Daily"],
        ["ERP z-score",       "38%", "Earnings yield − G-Sec yield, z-score", "36m rolling"],
        ["VIX z-score",        "8%", "z > 1.5 fear / z < −0.5 complacency",  "12m rolling"],
        ["Yield Curve",        "9%", "10Y − Repo > 150 bps → +1; else 0",     "Monthly"],
        ["USDINR overlay",     "—",  "z > 1.5: equity × 0.65 (REFLATION only)", "12m rolling"],
    ]
    col_widths = [3.5 * cm, 1.6 * cm, 8.0 * cm, 3.4 * cm]
    t = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = _tbl_style()
    cmds += [("BACKGROUND", (0, 5), (-1, 5), colors.HexColor("#fffbe6"))]
    t.setStyle(TableStyle(cmds))
    elems += [t, _sp(0.1)]
    return elems


def page2_regime(styles):
    elems = [Paragraph("5. Regime Allocation + Observed History", styles["section"])]

    # Compute actual stats from monthly CSV
    df = monthly_df.copy()
    regime_stats = {}
    for regime, grp in df.groupby("Regime"):
        rets = grp["Portfolio_Return%"].dropna()
        regime_stats[regime] = {
            "months": len(grp),
            "avg_ret": rets.mean() if len(rets) else 0.0,
        }
    total_m = len(df)

    alloc_map = {
        "GOLDILOCKS":  "Eq 20% / Gold 50% / Debt 30%",
        "REFLATION":   "Eq 70% / Gold 15% / Debt 15%",
        "STAGFLATION": "Eq 20% / Gold 45% / Debt 35%",
        "DEFLATION":   "Eq 30% / Gold 20% / Debt 50%",
    }
    header = ["Regime", "Base Allocation", "Months", "% of period", "Avg Portfolio Return"]
    rows = [header]
    for regime in ["GOLDILOCKS", "REFLATION", "STAGFLATION", "DEFLATION"]:
        s    = regime_stats.get(regime, {"months": 0, "avg_ret": float("nan")})
        pct  = f"{s['months'] / total_m * 100:.1f}%" if total_m else "—"
        avg  = f"{s['avg_ret']:+.2f}%/mo" if not pd.isna(s["avg_ret"]) else "0 months"
        rows.append([regime, alloc_map[regime], str(s["months"]), pct, avg])

    col_widths = [3.0 * cm, 4.5 * cm, 1.8 * cm, 2.5 * cm, 5.2 * cm]
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle(_tbl_style()))
    elems += [t, _sp(0.1)]
    return elems


def page2_heatmap(styles):
    elems = [Paragraph(
        "6. Monthly Returns Heatmap — Portfolio v2 (%, green=positive, red=negative)",
        styles["section"],
    )]
    elems.append(build_heatmap_table())
    elems.append(_sp(0.1))
    elems.append(Paragraph(
        f"Source: v2_monthly_allocation_returns.csv ({len(monthly_df)} months). "
        "Gold returns capped at +8%/month throughout.",
        styles["note"],
    ))
    return elems


def page2_limitations(styles):
    elems = [Paragraph("7. Known Limitations", styles["section"])]
    items = [
        "GOLDILOCKS gold dependency: model contributed +61.1pp across 35 GOLDILOCKS months — concentrated gold exposure in secular bull.",
        "STAGFLATION/DEFLATION empirically untested: 0% occurrence 2015–2026; stress test validates drawdown protection but not return generation.",
        "GDP annual lag: up to 12-month regime delay; mitigated by 4-signal composite providing earlier warning.",
        "Trailing PE: uses NSE trailing PE; forward PE (paid data) would be more accurate in earnings upgrade cycles.",
        "LTGILTBEES splice: gilt proxy used Jan 2015 − Jun 2016 (18 months) before real ETF available.",
        "Pre-2018 LOWVOLIETF: fallback to JUNIORBEES+LIQUIDBEES blend slightly overstates defensive option availability.",
        "Gold cap: 6 tail-event months capped at 8%. Uncapped CAGR 23.11% is 1.26pp above headline figure.",
    ]
    for item in items:
        elems.append(Paragraph(f"• {item}", styles["note"]))
    elems.append(_sp(0.1))
    return elems


def page2_footer(styles):
    today = date.today().strftime("%d %B %Y")
    return [
        _hr(),
        Paragraph(
            "Built with: Python 3.12 · yfinance · pandas · reportlab  |  "
            "Data: NSE (1-min master CSV) · FRED · RBI",
            styles["footer"],
        ),
        Paragraph(
            "Gold returns capped at 8%/month.  Uncapped CAGR: 23.11%  |  "
            f"Backtest period: Jan 2015 – Mar 2026  |  Generated: {today}",
            styles["footer"],
        ),
    ]


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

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
    story  = []

    # ── Page 1 ──────────────────────────────────────────────────────────────
    story += page1_header(styles)
    story += page1_metrics(styles)
    story += [_hr()]
    story += page1_chart(styles)
    story += [_hr()]
    story += page1_annual(styles)

    # ── Page 2 ──────────────────────────────────────────────────────────────
    story += [PageBreak()]
    story += page1_header(styles)   # repeat title on p2
    story += page2_signals(styles)
    story += [_hr()]
    story += page2_regime(styles)
    story += [_hr()]
    story += page2_heatmap(styles)
    story += [_hr()]
    story += page2_limitations(styles)
    story += page2_footer(styles)

    doc.build(story)
    print(f"v2 tearsheet saved to reports/pdf/allocation_model_v2.pdf")


if __name__ == "__main__":
    build_pdf()
