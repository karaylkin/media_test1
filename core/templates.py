"""Jinja2 templates engine — initialised once and reused."""
from __future__ import annotations

from fastapi.templating import Jinja2Templates

templates = Jinja2Templates(directory="app/templates")


def _format_date(value):
    if value is None:
        return ""
    try:
        return value.strftime("%d.%m.%Y")
    except Exception:  # noqa: BLE001
        return str(value)


def _format_month(value):
    if value is None:
        return ""
    months = (
        "Январь Февраль Март Апрель Май Июнь "
        "Июль Август Сентябрь Октябрь Ноябрь Декабрь"
    ).split()
    try:
        return f"{months[value.month - 1]} {value.year}"
    except Exception:  # noqa: BLE001
        return ""


def _format_duration(value):
    if value is None:
        return ""
    try:
        total = int(value)
        m, s = divmod(total, 60)
        return f"{m}:{s:02d}"
    except Exception:  # noqa: BLE001
        return ""


def _format_size(value):
    if value is None:
        return ""
    try:
        v = float(value)
    except (ValueError, TypeError):
        return ""
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if v < 1024:
            return f"{v:.1f} {unit}"
        v /= 1024
    return f"{v:.1f} ТБ"


templates.env.filters["date_fmt"] = _format_date
templates.env.filters["month_fmt"] = _format_month
templates.env.filters["duration_fmt"] = _format_duration
templates.env.filters["size_fmt"] = _format_size
