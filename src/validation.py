"""Validation de saisie : plages numériques, coordonnées, cohérence géographique.

Toutes les bornes proviennent de ``config`` et ont été mesurées sur le jeu de
données (40 326 annonces Paris). La validation ne bloque que ce qui rendrait
l'estimation invalide ; elle avertit lorsqu'on s'écarte des valeurs observées.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import config


@dataclass
class ValidationResult:
    """Issues de la validation : ``errors`` bloque, ``warnings`` avertit."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _check_range(
    result: ValidationResult,
    label: str,
    value: float,
    minimum: float,
    maximum: float,
    integer: bool = False,
) -> None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        result.errors.append(f"« {label} » est obligatoire.")
        return
    if value < minimum or value > maximum:
        suffix = " (nombre entier)" if integer else ""
        result.errors.append(
            f"« {label} » doit être compris entre {minimum:g} et {maximum:g}"
            f"{suffix} — valeur saisie : {value:g}."
        )


def validate_coordinates(latitude: float, longitude: float) -> ValidationResult:
    """Contrôle des coordonnées : existantes, finies, à Paris."""
    result = ValidationResult()

    if latitude is None or longitude is None:
        result.errors.append("La latitude et la longitude sont obligatoires.")
        return result

    for label, value in (("latitude", latitude), ("longitude", longitude)):
        try:
            value = float(value)
        except (TypeError, ValueError):
            result.errors.append(f"« {label} » doit être un nombre décimal.")
            return result
        if not math.isfinite(value):
            result.errors.append(f"« {label} » doit être un nombre fini.")
            return result

    latitude, longitude = float(latitude), float(longitude)

    # Blocage : hors d'un cadre raisonnable autour de Paris.
    if not (
        config.LAT_SOFT_MIN <= latitude <= config.LAT_SOFT_MAX
        and config.LON_SOFT_MIN <= longitude <= config.LON_SOFT_MAX
    ):
        result.errors.append(
            f"Coordonnées hors de Paris : latitude {latitude:g}, "
            f"longitude {longitude:g}. Le modèle n'est entraîné que sur Paris "
            f"(latitude {config.LAT_MIN}–{config.LAT_MAX}, "
            f"longitude {config.LON_MIN}–{config.LON_MAX})."
        )
        return result

    # Avertissement : hors des bornes exactes observées.
    if not (
        config.LAT_MIN <= latitude <= config.LAT_MAX
        and config.LON_MIN <= longitude <= config.LON_MAX
    ):
        result.warnings.append(
            "Coordonnées en marge du jeu d'entraînement : l'extrapolation "
            "n'a pas été validée."
        )

    return result


def validate_listing(
    item: config.ListingInput,
    known_quartiers: list[str] | None = None,
    known_property_types: list[str] | None = None,
    known_room_types: list[str] | None = None,
) -> ValidationResult:
    """Validation complète de l'annonce saisie."""
    result = ValidationResult()

    # --- coordonnées ---
    coords = validate_coordinates(item.latitude, item.longitude)
    result.errors.extend(coords.errors)
    result.warnings.extend(coords.warnings)

    # --- capacité et caractéristiques ---
    try:
        accommodates = int(item.accommodates)
        if accommodates != item.accommodates:
            raise ValueError
    except (TypeError, ValueError):
        result.errors.append("« Nombre de voyageurs » doit être un nombre entier.")
    else:
        _check_range(
            result, "Nombre de voyageurs", accommodates,
            config.ACCOMMODATES_MIN, config.ACCOMMODATES_MAX, integer=True,
        )

    _check_range(result, "Chambres", float(item.bedrooms),
                 config.BEDROOMS_MIN, config.BEDROOMS_MAX)
    _check_range(result, "Lits", float(item.beds),
                 config.BEDS_MIN, config.BEDS_MAX)
    _check_range(result, "Séjours minimum (nuits)", float(item.minimum_nights),
                 config.MIN_NIGHTS_MIN, config.MIN_NIGHTS_MAX)
    _check_range(result, "Séjours maximum (nuits)", float(item.maximum_nights),
                 config.MAX_NIGHTS_MIN, config.MAX_NIGHTS_MAX)

    if item.bathroom_count is not None:
        try:
            bathroom = float(item.bathroom_count)
        except (TypeError, ValueError):
            result.errors.append("« Salles de bain » doit être un nombre.")
        else:
            if math.isnan(bathroom):
                pass  # valeur absente : imputée par la médiane, comme à l'entraînement
            else:
                _check_range(result, "Salles de bain", bathroom,
                             config.BATHROOM_MIN, config.BATHROOM_MAX)

    # --- conditions de réservation cohérentes ---
    try:
        if float(item.minimum_nights) > float(item.maximum_nights):
            result.errors.append(
                "Le séjour minimum ne peut pas dépasser le séjour maximum."
            )
    except (TypeError, ValueError):
        pass

    # --- variables catégorielles connues du modèle ---
    checks = [
        ("Quartier", item.neighbourhood_cleansed, known_quartiers),
        ("Type de bien", item.property_type, known_property_types),
        ("Type de chambre", item.room_type, known_room_types),
    ]
    for label, value, known in checks:
        if not value or not str(value).strip():
            result.errors.append(f"« {label} » est obligatoire.")
        elif known is not None and value not in known:
            result.warnings.append(
                f"« {label} » : « {value} » n'est pas une catégorie observée à "
                "l'entraînement, elle sera ignorée par le modèle."
            )

    # --- description ---
    if item.description is None or not str(item.description).strip():
        result.warnings.append(
            "Aucune description saisie : le modèle n'utilisera alors que les "
            "74 caractéristiques tabulaires. L'apport global du texte est "
            "modeste (MAE 111,77 € → 110,55 €), mais il n'est pas nul."
        )
    elif len(str(item.description).strip()) < 30:
        result.warnings.append(
            "Description très courte : son information textuelle sera faible."
        )

    return result
