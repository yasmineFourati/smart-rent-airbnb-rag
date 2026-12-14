"""Formatage à la française et composants d'honnêteté scientifique."""

from __future__ import annotations

import html

from . import config


def format_price(value: float) -> str:
    """Prix en euros, 2 décimales, séparateur français : « 214,50 € »."""
    return f"{value:,.2f}".replace(",", " ").replace(".", ",") + " €"


def format_price_plain(value: float) -> str:
    """Prix pour un affichage compact (ex. infobulle)."""
    return f"{value:,.2f} €".replace(",", " ").replace(".", ",")


def format_number(value: float, decimals: int = 2) -> str:
    """Nombre au format français (espace milliers, virgule décimale)."""
    return f"{value:,.{decimals}f}".replace(",", " ").replace(".", ",")


def format_count(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def experimental_badge() -> str:
    """Pastille discrète de statut expérimental (HTML sanitizable)."""
    return (
        '<div class="sr-badge" title="'
        + html.escape(config.EXPERIMENTAL_DETAIL)
        + '">'
        "<span class='sr-badge-dot'></span>"
        + html.escape(config.EXPERIMENTAL_SHORT)
        + "</div>"
    )


def scientific_limits_html() -> str:
    """Liste des limites scientifiques (page À propos)."""
    items = "".join(
        f"<li>{html.escape(limit)}</li>" for limit in config.SCIENTIFIC_LIMITS
    )
    return f"<ul class='sr-limits'>{items}</ul>"


def model_card_html() -> str:
    """Tableau « fiche du modèle » (page À propos)."""
    rows = "".join(
        f"<tr><th>{html.escape(key)}</th><td>{html.escape(str(value))}</td></tr>"
        for key, value in config.MODEL_CARD.items()
    )
    return f"<table class='sr-card'>{rows}</table>"
