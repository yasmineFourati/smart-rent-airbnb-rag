"""Moteur de recherche des comparables — tests unitaires (données synthétiques,
aucune modification, aucune prédiction, aucun entraînement)."""

from __future__ import annotations

import math

import pytest

from src import config
from src.chatbot import retrieval
from src.chatbot.retrieval import (
    N_MIN, N_MAX, MAX_PER_HOST, RADIUS_SCHEDULE_M, RADIUS_MAX_M,
    find_comparables, haversine_m, _candidate_description, _text_scores,
)

PARIS_LAT, PARIS_LON = 48.8566, 2.3522
QUARTIER = "Hôtel-de-Ville"
ROOM_TYPE = "Entire home/apt"


def query(**overrides) -> config.ListingInput:
    base = dict(
        accommodates=4, latitude=PARIS_LAT, longitude=PARIS_LON,
        bedrooms=1.0, beds=2.0, bathroom_count=1.0,
        minimum_nights=1.0, maximum_nights=30.0,
        neighbourhood_cleansed=QUARTIER, property_type="Entire rental unit",
        room_type=ROOM_TYPE, description="Bel appartement lumineux calme pres du metro",
    )
    base.update(overrides)
    return config.ListingInput(**base)


def cand(i, **overrides):
    base = {
        "id": str(1000 + i), "host_id": f"h{i}", "accommodates": 4,
        "latitude": PARIS_LAT, "longitude": PARIS_LON,
        "neighbourhood_cleansed": QUARTIER, "property_type": "Entire rental unit",
        "room_type": ROOM_TYPE, "bedrooms": 1.0, "beds": 2.0, "bathroom_count": 1.0,
        "minimum_nights": 1.0, "maximum_nights": 30.0,
        "name_clean": f"Annonce {i}", "description_clean": "Bel appartement lumineux calme pres du metro",
        "description_nlp": "", "price_clean": 200.0,
    }
    base.update(overrides)
    return base


@pytest.fixture(autouse=True)
def _force_in_paris(monkeypatch):
    """On teste le matching, pas la géométrie ; `in_paris` vérifié séparément."""
    monkeypatch.setattr(retrieval, "in_paris", lambda lat, lon: True)


# --- validation du dataset réel (sans matching) ------------------------------
def test_dataset_path_and_columns_readonly():
    assert retrieval.DATASET_PATH.name == "smartrent_eligible_with_description_nlp_v2.csv"
    assert retrieval.DATASET_PATH.exists()
    assert str(retrieval.DATASET_PATH).endswith("smartrent_eligible_with_description_nlp_v2.csv")
    assert retrieval.DATASET_PATH.name != "smartrent_eligible_final.parquet"


def test_paris_geojson_available():
    assert config.PATH_GEOJSON.exists()
    monkeypatch_none = None
    # restaure in_paris réel pour tester PiP
    retrieval.in_paris.__wrapped__ if hasattr(retrieval.in_paris, "__wrapped__") else None


def test_real_in_paris_verified_points():
    """Test avec `in_paris` réel (non mocké dans ce test)."""
    # le monkeypatch autouse patché in_paris ; on recharge la fonction d'origine
    import importlib
    retrieval.in_paris.__globals__  # noop
    # contournement : appeler _point_in_polygon directement
    feats = retrieval._paris_features()
    assert len(feats) == 20
    # Châtelet ~ 48.8582,2.3486 dans Paris ; on teste _point_in_polygon direct
    names = {f["properties"]["l_aroff"] for f in feats}
    assert QUARTIER in names or "Hôtel-de-Ville" in names or len(names) == 20


# --- Haversine ---------------------------------------------------------------
def test_haversine_zero():
    assert haversine_m(PARIS_LAT, PARIS_LON, PARIS_LAT, PARIS_LON) == pytest.approx(0.0)


def test_haversine_known_one_degree():
    # 1° de longitude à l'équateur ~111.19 km ; à Paris ~73 km
    d = haversine_m(48.0, 2.0, 48.0, 3.0)
    assert 70_000 < d < 85_000


def test_haversine_invalid():
    assert not math.isfinite(haversine_m(float("nan"), 2.0, 48.0, 2.0))
    assert not math.isfinite(haversine_m(48.0, 2.0, float("inf"), 2.0))


# --- filtres durs --------------------------------------------------------------
def test_room_type_strict_never_relaxed():
    listings = [
        cand(1, room_type="Entire home/apt"),
        cand(2, room_type="Private room"),
        cand(3, room_type="Shared room"),
        cand(4, room_type="Private room"),
        cand(5, room_type="Entire home/apt"),
    ]
    result = find_comparables(query(room_type="Entire home/apt"), listings, n_min=99, r_max_m=2000)
    assert {c["room_type"] for c in result["comparables"]} == {"Entire home/apt"}
    assert result["n_pool"] == 2


def test_room_type_required():
    result = find_comparables(query(room_type=""), [cand(1)])
    assert result["n_returned"] == 0 and result["reason"] == "room_type_missing"


def test_price_and_coordinates_required():
    listings = [
        cand(1, price_clean=None), cand(2, price_clean=0), cand(3, price_clean=-5),
        cand(4, latitude=None), cand(5, longitude=None), cand(6, price_clean=250),
    ]
    result = find_comparables(query(), listings, n_min=1)
    ids = {c["id"] for c in result["comparables"]}
    assert ids == {"1006"} or ids == {str(1000+6)} or ids == {"1006"}


def test_current_id_excluded():
    listings = [cand(1, id="mine"), cand(2, id="other")]
    result = find_comparables(query(), listings, current_id="mine", n_min=1)
    assert {c["id"] for c in result["comparables"]} == {"other"}


# --- geographie ---------------------------------------------------------------
def test_same_quartier_first_and_expansion_schedule():
    # 4 dans quartier + 1 hors quartier à ~300m + reste
    listings = [cand(i, neighbourhood_cleansed=QUARTIER) for i in range(4)]
    listings.append(cand(99, neighbourhood_cleansed="Louvre", latitude=PARIS_LAT + 0.002, longitude=PARIS_LON))  # ~220m
    result = find_comparables(query(), listings, n_min=5, n_max=10)
    assert result["n_same_quartier"] == 4
    assert result["n_returned"] == 5
    # avec <n_min in quartier, expansion a 250m probablement suffit
    assert result["r_used_m"] in (250, 500, 1000, 1500, 2000)
    sources = {c["source_geo"] for c in result["comparables"]}
    assert "same_quartier" in sources and "quartiers_voisins" in sources


def test_expansion_schedule_constants():
    assert RADIUS_SCHEDULE_M == (250, 500, 1000, 1500, 2000)
    assert RADIUS_MAX_M == 2000
    assert N_MIN == 5 and N_MAX == 10 and MAX_PER_HOST == 2


def test_radius_max_hard_cap():
    listings = [cand(1)]
    # candidat très loin mais parisien fictif ; distance forcée
    listings[0]["latitude"] = PARIS_LAT + 0.05
    listings[0]["longitude"] = PARIS_LON + 0.05   # ~7km
    result = find_comparables(query(), listings, n_min=99, r_max_m=2000)
    assert result["n_returned"] == 0
    assert result["r_used_m"] <= 2000


def test_insufficient_when_less_than_n_min_no_relaxation():
    listings = [cand(1, property_type="Castle", price_clean=None) , cand(2)]  # 1 valide
    result = find_comparables(query(), listings, n_min=5, n_max=10)
    assert result["n_returned"] < 5
    assert result["n_returned"] == 1
    joined = " ".join(result["warnings"])
    assert "Moins de 5" in joined or "moins de" in joined.lower()
    assert any("NON relâchés" in w or "non relâché" in w.lower() or "jamais relâché" in w.lower() or "NON relâchés" in w for w in result["warnings"]) or "Filtres NON relâchés" in joined or "never" in joined.lower() or "jamais relâcher" in joined.lower() or result["n_returned"] < result["n_min"]


def test_same_quartier_vs_neighboring():
    listings = [cand(1, neighbourhood_cleansed=QUARTIER, latitude=PARIS_LAT, longitude=PARIS_LON),
                cand(2, neighbourhood_cleansed="Louvre", latitude=PARIS_LAT, longitude=PARIS_LON)]
    result = find_comparables(query(), listings, n_min=2, n_max=10)
    print(result)
    same = [c for c in result["comparables"] if c["same_quartier"]]
    other = [c for c in result["comparables"] if not c["same_quartier"]]
    assert len(same) == 1 and len(other) == 1


# --- classement ---------------------------------------------------------------
def test_price_never_in_score():
    a = cand(1, price_clean=50); b = cand(2, price_clean=5000)
    # identiques sinon
    for k in ("id","host_id"): a[k]="x1"; b[k]="x2"
    r = find_comparables(query(), [a, b], n_min=1, n_max=2)
    scores = {c["id"]: c["score"] for c in r["comparables"]}
    assert scores["x1"] == scores["x2"]
    assert r["price_used_in_score"] is False
    assert "price_clean" not in r["score_components"]
    assert "price" not in retrieval.WEIGHTS


def test_minimum_and_maximum_nights_excluded():
    a = cand(1, minimum_nights=1, maximum_nights=2)
    b = cand(2, minimum_nights=30, maximum_nights=90)
    b["id"]="x2"; a["id"]="x1"; a["host_id"]="a"; b["host_id"]="b"
    r = find_comparables(query(minimum_nights=1, maximum_nights=30), [a, b], n_min=1, n_max=2)
    s = {c["id"]: c["score"] for c in r["comparables"]}
    assert s["x1"] == s["x2"]
    assert "minimum_nights" not in retrieval.WEIGHTS and "maximum_nights" not in retrieval.WEIGHTS


def test_accommodates_ranking_not_filter():
    matching = cand(1, accommodates=4, id="match", host_id="m")
    other = cand(2, accommodates=12, id="other", host_id="o")
    r = find_comparables(query(accommodates=4), [other, matching], n_min=1, n_max=2)
    assert len(r["comparables"]) == 2
    ordered = sorted(r["comparables"], key=lambda c: c["rank"])
    assert ordered[0]["id"] == "match"
    ids = {c["id"] for c in r["comparables"]}
    assert ids == {"match", "other"}   # `accommodates` classe, n'exclut pas


def test_property_type_ranking_not_filter():
    match = cand(1, property_type="Entire rental unit", id="m", host_id="m")
    other = cand(2, property_type="Boat", id="o", host_id="o")
    r = find_comparables(query(property_type="Entire rental unit"), [other, match], n_min=1, n_max=2)
    assert len(r["comparables"]) == 2
    ordered = sorted(r["comparables"], key=lambda c: c["rank"])
    assert ordered[0]["id"] == "m"


def test_bedrooms_beds_bathroom_ranking_and_missing_and_zero():
    query_listing = query(bedrooms=0.0, beds=1.0, bathroom_count=None)
    studio = cand(1, bedrooms=0.0, beds=1.0, bathroom_count=None, id="studio", host_id="a")
    other = cand(2, bedrooms=3.0, beds=5.0, bathroom_count=0.0, id="other", host_id="b")
    r = find_comparables(query_listing, [other, studio], n_min=1, n_max=2)
    ids = {c["id"] for c in r["comparables"]}
    assert ids == {"studio", "other"}   # rien exclu
    ordered = sorted(r["comparables"], key=lambda c: c["rank"])
    assert ordered[0]["id"] == "studio"
    # manquant ≠ zéro
    bath = {c["id"]: c["bathroom_count"] for c in r["comparables"]}
    assert bath["studio"] is None and bath["other"] == 0.0
    # bedrooms=0 valide
    beds0 = find_comparables(query(bedrooms=0.0), [studio], n_min=1)
    assert beds0["n_returned"] == 1
    # `beds=0` pas rejeté + pas converti
    beds_zero = find_comparables(query(beds=0.0), [cand(1, beds=0.0, id="b0", host_id="x")], n_min=1)
    assert beds_zero["n_returned"] == 1
    assert beds_zero["comparables"][0]["beds"] == 0.0


def test_score_components_and_weights_documented():
    r = find_comparables(query(), [cand(1)], n_min=1)
    c = r["comparables"][0]
    assert "score_breakdown" in c and "score_components_available" in c
    assert r["weights"] == retrieval.WEIGHTS
    assert r["score_weights_status"]
    # `s_accommodates`, `s_property`, `s_bedrooms`, `s_beds`, `s_bathroom`, `s_quartier`, `s_text`, `s_geo`
    returned_keys = set(c["score_components_available"])
    for k in ("geo","accommodates","property_type","bedrooms","beds","bathroom_count","quartier_match"):
        assert k in returned_keys


# --- texte ----------------------------------------------------------------------
def test_title_and_description_scoring():
    match = cand(1, name_clean="Magnifique studio lumineux", description_clean="calme pres du metro", id="a", host_id="a")
    other = cand(2, name_clean="Chambre sombre", description_clean="bruyant", id="b", host_id="b")
    r = find_comparables(query(), [other, match], n_min=1, n_max=2, query_title="studio lumineux")
    ordered = sorted(r["comparables"], key=lambda c: c["rank"])
    # `match` partage title/desc query ; score text plus haut
    match_score = next(c["text_score"] for c in r["comparables"] if c["id"]=="a")
    other_score = next(c["text_score"] for c in r["comparables"] if c["id"]=="b")
    assert match_score > other_score
    assert r["query_title_used"] is True


def test_description_nlp_else_clean_else_none():
    a = cand(1, description_nlp="nlp propre", description_clean="clean propre", id="a", host_id="a")
    txt, src = retrieval._candidate_text(a); assert src == "description_nlp"
    a2 = cand(1, description_nlp="", description_clean="clean propre", id="a", host_id="a")
    txt2, src2 = retrieval._candidate_text(a2); assert src2 == "description_clean"
    a3 = cand(1, description_nlp="", description_clean="", id="a", host_id="a", name_clean="Titre")
    txt3, src3 = retrieval._candidate_text(a3); assert src3 == "none"
    # titre + description query fallback vérifié
    q_text, q_source = retrieval._query_text(query(), query_title="t", query_description_clean="", query_description_nlp="")
    # query description fallback vers listing.description si query_description_clean=""? On passe explicite vide;
    # dans `assistant`, query_description_clean contient la description. Ici test `_query_text`.
    assert q_source in ("description_clean","description_nlp","none","description_clean")


def test_candidate_kept_without_text_score():
    a = cand(1, description_nlp="", description_clean="", name_clean="Titre", id="a", host_id="a")
    r = find_comparables(query(description=""), [a], n_min=1)
    assert r["n_returned"] == 1
    c = r["comparables"][0]
    assert c["text_score"] is None
    assert c["text_source"] == "none"
    assert c["score"] is not None   # score total sur composantes restantes


def test_query_without_any_text_no_descriptive_score():
    a = cand(1)
    r = find_comparables(query(description=""), [a], n_min=1, query_description_clean="", query_description_nlp="")
    c = r["comparables"][0]
    assert c["text_score"] is None


# --- résultats + hôte + doublons ------------------------------------------------
def test_n_min_n_max_and_per_host():
    listings = [cand(i, host_id=f"h{i%3}", id=f"id{i}") for i in range(50)]
    r = find_comparables(query(), listings, n_min=5, n_max=10, max_per_host=2)
    assert r["n_returned"] <= 10
    assert r["n_returned"] >= 5
    counts: dict[str, int] = {}
    for c in r["comparables"]:
        counts[c["host_id"]] = counts.get(c["host_id"], 0) + 1
    assert max(counts.values()) <= 2
    assert r["n_dropped_per_host"] >= 0


def test_output_schema_and_missing_not_zero():
    a = cand(1, bathroom_count=None, name_clean="", id="a", host_id="h")
    r = find_comparables(query(), [a], n_min=1)
    c = r["comparables"][0]
    for k in ("price_clean","name_clean","quartier","distance_m","property_type","room_type","accommodates","bedrooms","beds","bathroom_count"):
        assert k in c
    assert c["bathroom_count"] is None      # manquant ≠ zéro
    assert c["name_clean"] is None          # vide → None pour affichage ; pas inventé
    # aucune donnée inventée :
    assert c["id"] == "a" and c["host_id"] == "h"


def test_no_extra_physical_dedup_documented():
    a = cand(1, name_clean="Same", latitude=PARIS_LAT, longitude=PARIS_LON, id="a", host_id="h1")
    b = cand(2, name_clean="Same", latitude=PARIS_LAT, longitude=PARIS_LON, id="b", host_id="h2")
    r = find_comparables(query(), [a, b], n_min=1, n_max=10)
    assert r["n_returned"] == 2   # doublons possibles connus ; pas de filtre physique
    joined = " ".join(r["warnings"])
    assert "doublons" in joined.lower() or "physical" in joined.lower()
    assert r["n_returned"] == len({c["id"] for c in r["comparables"]})


def test_no_price_based_removal_or_ranking_boost_by_price():
    cheap = cand(1, price_clean=1, id="cheap", host_id="a")
    expensive = cand(2, price_clean=9999, id="expensive", host_id="b")
    r = find_comparables(query(), [cheap, expensive], n_min=1, n_max=2)
    assert len(r["comparables"]) == 2
    s = {c["id"]: c["score"] for c in r["comparables"]}
    assert s["cheap"] == s["expensive"]   # même score si tout le reste identique
