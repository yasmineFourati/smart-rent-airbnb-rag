"""Paquet de logique métier de l'application SmartRent Cold-Start.

Modules :
- ``config``         : constantes, schéma, bornes, mentions scientifiques
- ``artifacts``      : chargement en lecture seule des 4 artefacts (cache Streamlit)
- ``text``           : nettoyage textuel reproductible (Notebooks 02 et 05)
- ``tabular``        : construction de la ligne tabulaire dans l'ordre exact
- ``inference``      : chaîne d'inférence 74 + 200 = 274 → prédiction
- ``validation``     : contrôles de saisie
- ``geo``            : centroïdes réels, quartier le plus proche, GeoJSON
- ``map``            : cartes Folium
- ``formatting``     : formatage français et composants d'honnêteté
"""

__all__ = [
    "artifacts",
    "config",
    "formatting",
    "geo",
    "inference",
    "map",
    "tabular",
    "text",
    "validation",
]
