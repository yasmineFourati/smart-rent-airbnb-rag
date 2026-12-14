"""Validation de saisie : coordonnées, plages numériques, catégories, description."""

from __future__ import annotations

from src import config
from src.validation import validate_coordinates, validate_listing


def _item(**overrides):
    values = dict(config.TEST_ENTRY)
    values.update(overrides)
    return config.ListingInput(**values)


def _lists():
    return (
        ["Popincourt", "Louvre", "Temple"],          # quartiers (extrait)
        ["Entire rental unit", "Private room in rental unit"],
        ["Entire home/apt", "Private room", "Shared room"],
    )


def test_valid_listing_has_no_error():
    quartiers, property_types, room_types = _lists()
    result = validate_listing(_item(), quartiers, property_types, room_types)
    assert result.ok
    assert result.errors == []
    assert result.warnings == []


def test_coordinates_in_paris_are_accepted():
    result = validate_coordinates(48.8566, 2.3522)
    assert result.ok
    assert result.warnings == []


def test_coordinates_outside_paris_are_rejected():
    result = validate_coordinates(0.0, 0.0)
    assert not result.ok
    assert any("hors de Paris" in error for error in result.errors)

    result = validate_coordinates(40.7128, -74.0060)  # New York
    assert not result.ok


def test_coordinates_near_but_outside_training_bounds_warn():
    result = validate_coordinates(48.9150, 2.3600)  # hors bornes, mais à Paris
    assert result.ok
    assert any("extrapolation" in warning for warning in result.warnings)


def test_missing_coordinates_are_rejected():
    result = validate_coordinates(None, None)
    assert not result.ok


def test_non_numeric_coordinates_are_rejected():
    result = validate_coordinates("abc", 2.35)
    assert not result.ok


def test_accommodates_out_of_range_is_rejected():
    quartiers, property_types, room_types = _lists()
    result = validate_listing(
        _item(accommodates=99), quartiers, property_types, room_types
    )
    assert not result.ok
    assert any("Nombre de voyageurs" in error for error in result.errors)


def test_negative_nights_are_rejected():
    quartiers, property_types, room_types = _lists()
    result = validate_listing(
        _item(minimum_nights=0.0), quartiers, property_types, room_types
    )
    assert not result.ok


def test_minimum_greater_than_maximum_is_rejected():
    quartiers, property_types, room_types = _lists()
    result = validate_listing(
        _item(minimum_nights=30.0, maximum_nights=7.0),
        quartiers,
        property_types,
        room_types,
    )
    assert not result.ok
    assert any("séjour minimum" in error for error in result.errors)


def test_unknown_quartier_warns_but_does_not_block():
    quartiers, property_types, room_types = _lists()
    result = validate_listing(
        _item(neighbourhood_cleansed="QuartierInconnu"),
        quartiers,
        property_types,
        room_types,
    )
    assert result.ok
    assert any("pas une catégorie observée" in w for w in result.warnings)


def test_missing_description_warns():
    quartiers, property_types, room_types = _lists()
    result = validate_listing(
        _item(description=""), quartiers, property_types, room_types
    )
    assert result.ok
    assert any("Aucune description" in w for w in result.warnings)


def test_short_description_warns():
    quartiers, property_types, room_types = _lists()
    result = validate_listing(
        _item(description="Studio"), quartiers, property_types, room_types
    )
    assert result.ok
    assert any("très courte" in w for w in result.warnings)


def test_missing_bathroom_is_allowed():
    quartiers, property_types, room_types = _lists()
    result = validate_listing(
        _item(bathroom_count=None), quartiers, property_types, room_types
    )
    assert result.ok


def test_required_categorical_missing_is_an_error():
    quartiers, property_types, room_types = _lists()
    result = validate_listing(
        _item(room_type=""), quartiers, property_types, room_types
    )
    assert not result.ok
    assert any("Type de chambre" in error for error in result.errors)


def test_validation_lists_are_not_required():
    """La validation fonctionne aussi sans les listes de catégories connues."""
    result = validate_listing(_item())
    assert result.ok
