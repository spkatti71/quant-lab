"""Rebalancing report generator for tactical allocation output."""

from __future__ import annotations

from datetime import date as Date


def generate_report(
    alloc: dict[str, float],
    portfolio_value: float,
    date: Date | str,
) -> None:
    """Print a formatted rebalancing report to stdout.

    Args:
        alloc:           Dict with keys 'equity', 'debt', 'gold' and float weights.
        portfolio_value: Current total portfolio value in INR.
        date:            Rebalancing date (date object or 'YYYY-MM-DD' string).

    # TODO: add PDF export via reportlab
    #   - use reportlab.platypus (SimpleDocTemplate, Table, Paragraph)
    #   - embed a Plotly pie chart as an image
    #   - save to reports/pdf/rebal_<date>.pdf
    """
    separator = "─" * 44

    print(separator)
    print(f"  REBALANCING REPORT  —  {date}")
    print(separator)
    print(f"  Portfolio value : ₹{portfolio_value:,.2f}")
    print(separator)
    print(f"  {'Asset':<10}  {'Weight':>7}  {'Target ₹':>13}")
    print(separator)

    for asset, weight in alloc.items():
        target_inr = portfolio_value * weight
        print(f"  {asset.capitalize():<10}  {weight:>6.1%}  ₹{target_inr:>12,.2f}")

    print(separator)
    total_weight = sum(alloc.values())
    print(f"  {'TOTAL':<10}  {total_weight:>6.1%}  ₹{portfolio_value:>12,.2f}")
    print(separator)
