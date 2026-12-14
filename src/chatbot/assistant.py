"""Orchestration SmartRent AI Assistant.

Flux par question :
1. contexte de la **dernière prédiction du logement actif** (jamais mélangé
   avec un autre logement) ;
2. recherche des comparables (moteur déterministe) ;
3. statistiques de marché sur les comparables sélectionnés ;
4. fiabilité + avertissements ;
5. RAG documentaire interne ;
6. formulation LLM (Ollama local CPU) avec faits vérifiés ;
7. repli déterministe si Ollama indisponible / réponse invalide ;
8. traçabilité source + limites.

Aucune recherche vectorielle pour remplacer filtres/calculs exacts. Aucun
`fit()` du modèle D200. Aucun recalcul de prédiction.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from . import context, docs_rag, llm, prompts, retrieval, stats


def _fold(text: str) -> str:
    lowered = (text or "").lower()
    nfkd = unicodedata.normalize("NFKD", lowered)
    ascii_folded = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return ascii_folded


def _has(query_raw: str, query_folded: str, *keywords: str) -> bool:
    for kw in keywords:
        kw_lower = kw.lower()
        if kw_lower in query_raw or kw_lower in query_folded:
            return True
        kw_folded = _fold(kw_lower)
        if kw_folded and kw_folded in query_folded:
            return True
    return False


def _money(value: Any, lang: str = "fr") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if lang == "en":
        return f"{number:,.2f}" + " €"
    if lang == "ar":
        return f"{number:.2f}" + " €"
    return f"{number:,.2f}".replace(",", " ").replace(".", ",") + " €"


def _n(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _requested_top_n(query: str, default: int = 5) -> int:
    # Number requested by user (top 5 / 10 comparables...). bounded 1..10.
    raw = (query or "").lower()
    patterns = [
        r"\btop\s*(\d{1,2})\b",
        r"\b(\d{1,2})\s*(?:meilleures?|meilleurs?|best|top)?\s*(?:annonces?|listings?|comparables?)\b",
        r"\b(?:montre|montrer|show|affiche|afficher|list|liste|lister|cite|citer|donne|donner|give)\s*(?:moi\s*)?(?:les\s*)?(\d{1,2})\b",
    ]
    for pat in patterns:
        m = re.search(pat, raw)
        if m:
            try:
                n = int(m.group(1))
            except (TypeError, ValueError):
                continue
            if 1 <= n <= 20:
                return max(1, min(10, n))
    return default


def _is_sql_request(query_raw: str, query_folded: str) -> bool:
    return _has(
        query_raw, query_folded,
        "sql", "select ", "requete sql", "requ\u00eate sql", "query sql",
        "\u0627\u0633\u062a\u0639\u0644\u0627\u0645 sql",
    )


def _is_comparable_list_query(query_raw: str, query_folded: str) -> bool:
    asks_list_action = _has(
        query_raw, query_folded,
        "top ", "meilleures annonces", "meilleurs annonces", "best listings",
        "montre", "montrer", "show me", "list ", "liste", "lister",
        "cite", "citer", "affiche", "afficher", "donne moi", "donne-moi",
        "give me", "recommend", "recommande", "\u0623\u0639\u0637\u0646\u064a", "\u0639\u0631\u0636",
    )
    asks_annonces = _has(
        query_raw, query_folded,
        "annonce", "annonces", "listing", "listings", "logement", "logements",
        "comparable", "comparables", "\u0634\u0642\u0629", "\u0639\u0642\u0627\u0631",
    )
    asks_same_quartier = _has(
        query_raw, query_folded,
        "meme quartier", "m\u00eame quartier", "same neighborhood", "same quartier", "same area",
        "dans le quartier", "in the same quartier",
    )
    asks_why = _has(
        query_raw, query_folded,
        "pourquoi", "why", "comment expliquer", "explain why", "explique pourquoi",
    )
    # List requests are deterministic. Exclude pure "why/explain" questions.
    return (asks_list_action and asks_annonces) or (asks_same_quartier and asks_annonces and not asks_why)


def _contains_sql(text: str) -> bool:
    if not text:
        return False
    t = text.lower()
    markers = ["select ", " from ", " where ", " order by ", " group by ", " limit ", " join "]
    score = sum(1 for m in markers if m in t)
    return score >= 2 and "select" in t


def _render_comparables_list(
    query: str,
    prediction_context: dict[str, Any],
    retrieval_result: dict[str, Any],
    market_stats: dict[str, Any],
    reliability: dict[str, Any],
    lang: str = "fr",
    sql_refused: bool = False,
) -> str:
    comps = list(retrieval_result.get("comparables") or [])
    requested = _requested_top_n(query, default=5)
    shown = comps[:requested]
    n = len(comps)
    quartier = (prediction_context.get("quartier")
                or (prediction_context.get("caracteristiques") or {}).get("neighbourhood_cleansed")
                or "-")
    reason = retrieval_result.get("reason") or ""

    if lang == "en":
        lines = []
        if sql_refused:
            lines.append("I can't generate or run SQL queries. SmartRent uses a read-only CSV dataset and a deterministic Python retrieval engine; the results below are the real comparables already retrieved by Python.")
            lines.append("")
        if not shown:
            lines.append(f"No verified comparable is currently available for {quartier} with the same room type (strict filter).")
            if reason:
                lines.append(f"Reason: {reason}.")
        else:
            lines.append(f"Verified comparables actually retrieved by Python (requested {requested}, available {n}, shown {len(shown)}) for quartier {quartier}:")
            for c in shown:
                title = c.get("name_clean") or c.get("title") or "(title unavailable)"
                price = c.get("price_clean")
                price_s = _money(price, 'en') if price is not None else "-"
                dist = c.get("distance_m")
                dist_s = f"{dist:.0f} m" if isinstance(dist, (int, float)) else "-"
                lines.append(
                    f"- #{c.get('rank')} | id {c.get('id')} | {title} | {price_s}/night | "
                    f"quartier {c.get('quartier') or c.get('neighbourhood_cleansed') or '-'} | "
                    f"{c.get('room_type') or '-'} | {c.get('property_type') or '-'} | "
                    f"accommodates {c.get('accommodates')} | bedrooms {c.get('bedrooms')} | beds {c.get('beds')} | "
                    f"bathroom_count {c.get('bathroom_count')} | distance {dist_s} | score {c.get('score')}"
                )
            if n < requested:
                lines.append("")
                lines.append(f"Only {n} verified comparable(s) are available; I do not invent additional listings.")
        if market_stats.get("n"):
            lines.append("")
            lines.append(f"Market stats (computed by Python on these comparables): median {_money(market_stats.get('median'),'en')}, Q1-Q3 {_money(market_stats.get('q1'),'en')}-{_money(market_stats.get('q3'),'en')}, min-max {_money(market_stats.get('min'),'en')}-{_money(market_stats.get('max'),'en')}.")
        lines.append("")
        lines.append("Note: listed prices (`price_clean`) are observed Airbnb prices, not reserved prices. `price_clean` was not used for similarity scoring.")
        return "\n".join(lines)

    if lang == "ar":
        lines = []
        if sql_refused:
            lines.append("\u0644\u0627 \u064a\u0645\u0643\u0646\u0646\u064a \u0625\u0646\u0634\u0627\u0621 \u0623\u0648 \u062a\u0646\u0641\u064a\u0630 \u0627\u0633\u062a\u0639\u0644\u0627\u0645 SQL. \u064a\u0633\u062a\u062e\u062f\u0645 SmartRent \u0645\u0644\u0641 CSV \u0648\u0645\u062d\u0631\u0643 Python \u062d\u062a\u0645\u064a\u061b \u0647\u0630\u0647 \u0647\u064a \u0627\u0644\u0646\u062a\u0627\u0626\u062c \u0627\u0644\u0641\u0639\u0644\u064a\u0629 \u0627\u0644\u0645\u0633\u062a\u0631\u062c\u0639\u0629.")
            lines.append("")
        if not shown:
            lines.append(f"\u0644\u0627 \u062a\u0648\u062c\u062f \u0625\u0639\u0644\u0627\u0646\u0627\u062a \u0645\u0642\u0627\u0631\u0646\u0629 \u0645\u062d\u0642\u0642\u0629 \u0645\u062a\u0627\u062d\u0629 \u0644\u0644\u062d\u064a {quartier} \u0645\u0639 \u0646\u0641\u0633 \u0646\u0648\u0639 \u0627\u0644\u063a\u0631\u0641\u0629.")
        else:
            lines.append(f"\u0625\u0639\u0644\u0627\u0646\u0627\u062a \u0645\u0642\u0627\u0631\u0646\u0629 \u0645\u062d\u0642\u0642\u0629 \u0645\u0633\u062a\u0631\u062c\u0639\u0629 \u0628\u0648\u0627\u0633\u0637\u0629 Python (\u0645\u0637\u0644\u0648\u0628 {requested}\u060c \u0645\u062a\u0627\u062d {n}\u060c \u0645\u0639\u0631\u0648\u0636 {len(shown)}) \u0644\u0644\u062d\u064a {quartier}:")
            for c in shown:
                title = c.get("name_clean") or c.get("title") or "(\u0639\u0646\u0648\u0627\u0646 \u063a\u064a\u0631 \u0645\u062a\u0627\u062d)"
                price = c.get("price_clean")
                price_s = _money(price, 'ar') if price is not None else "-"
                lines.append(
                    f"- #{c.get('rank')} | id {c.get('id')} | {title} | {price_s}/\u0644\u064a\u0644\u0629 | "
                    f"\u0627\u0644\u062d\u064a {c.get('quartier') or c.get('neighbourhood_cleansed') or '-'} | "
                    f"{c.get('room_type') or '-'} | \u0633\u0639\u0629 {c.get('accommodates')} | \u063a\u0631\u0641 {c.get('bedrooms')} | \u0623\u0633\u0631\u0629 {c.get('beds')} | \u0646\u0642\u0627\u0637 {c.get('score')}"
                )
            if n < requested:
                lines.append("")
                lines.append(f"\u0645\u062a\u0627\u062d \u0641\u0642\u0637 {n} \u0625\u0639\u0644\u0627\u0646/\u0625\u0639\u0644\u0627\u0646\u0627\u062a \u0645\u062d\u0642\u0642\u0629\u061b \u0644\u0627 \u0623\u062e\u062a\u0631\u0639 \u0625\u0639\u0644\u0627\u0646\u0627\u062a \u0625\u0636\u0627\u0641\u064a\u0629.")
        lines.append("")
        lines.append("\u0645\u0644\u0627\u062d\u0638\u0629: \u0627\u0644\u0623\u0633\u0639\u0627\u0631 `price_clean` \u0647\u064a \u0623\u0633\u0639\u0627\u0631 \u0645\u0639\u0631\u0648\u0636\u0629 \u0639\u0644\u0649 Airbnb \u0648\u0644\u064a\u0633\u062a \u0623\u0633\u0639\u0627\u0631 \u062d\u062c\u0632 \u0641\u0639\u0644\u064a\u0629.")
        return "\n".join(lines)

    # fr
    lines = []
    if sql_refused:
        lines.append("Je ne peux pas g\u00e9n\u00e9rer ni ex\u00e9cuter de requ\u00eate SQL. SmartRent n'utilise pas de base SQL : les comparables sont r\u00e9cup\u00e9r\u00e9s depuis le CSV `smartrent_eligible_with_description_nlp_v2.csv` par un moteur Python d\u00e9terministe. Voici les annonces r\u00e9ellement r\u00e9cup\u00e9r\u00e9es.")
        lines.append("")
    if not shown:
        lines.append(f"Aucune annonce comparable v\u00e9rifi\u00e9e n'est disponible pour le quartier {quartier} avec le m\u00eame `room_type` (filtre strict).")
        if reason:
            lines.append(f"Raison : {reason}.")
    else:
        lines.append(f"Annonces comparables v\u00e9rifi\u00e9es r\u00e9cup\u00e9r\u00e9es par Python (demand\u00e9es : {requested} ; disponibles : {n} ; affich\u00e9es : {len(shown)}) pour le quartier {quartier} :")
        for c in shown:
            title = c.get("name_clean") or c.get("title") or "(titre non disponible)"
            price = c.get("price_clean")
            price_s = _money(price, 'fr') if price is not None else "-"
            dist = c.get("distance_m")
            dist_s = f"{dist:.0f} m" if isinstance(dist, (int, float)) else "-"
            bath = c.get("bathroom_count")
            bath_s = "non renseign\u00e9e" if bath is None else str(bath)
            lines.append(
                f"- #{c.get('rank')} | id {c.get('id')} | {title} | {price_s}/nuit | "
                f"quartier {c.get('quartier') or c.get('neighbourhood_cleansed') or '-'} | "
                f"{c.get('room_type') or '-'} | {c.get('property_type') or '-'} | "
                f"capacit\u00e9 {c.get('accommodates')} | chambres {c.get('bedrooms')} | lits {c.get('beds')} | "
                f"sdb {bath_s} | distance {dist_s} | score {c.get('score')}"
            )
        if n < requested:
            lines.append("")
            lines.append(f"Seulement {n} annonce(s) comparable(s) v\u00e9rifi\u00e9e(s) sont disponibles ; je n'invente pas d'autres annonces.")
    if market_stats.get("n"):
        lines.append("")
        lines.append(f"Statistiques de march\u00e9 (calcul\u00e9es par Python sur ces comparables) : m\u00e9diane {_money(market_stats.get('median'),'fr')}, Q1-Q3 {_money(market_stats.get('q1'),'fr')}-{_money(market_stats.get('q3'),'fr')}, min-max {_money(market_stats.get('min'),'fr')}-{_money(market_stats.get('max'),'fr')}.")
    lines.append("")
    lines.append("Note : les prix affich\u00e9s (`price_clean`) sont des prix observ\u00e9s sur Airbnb, pas des prix r\u00e9serv\u00e9s. `price_clean` n'est pas utilis\u00e9 pour le score de similarit\u00e9.")
    return "\n".join(lines)


INSUFFICIENT_MSG = {
    "fr": "Informations insuffisantes ; aucun comparable vérifié pour établir cette statistique.",
    "en": "Insufficient verified comparables to establish this statistic.",
    "ar": "المعلومات غير كافية؛ لا توجد عقارات مماثلة موثّقة لإثبات هذه الإحصاءات.",
}


def _render_price_explanation(
    prediction_context: dict[str, Any],
    market_stats: dict[str, Any],
    reliability: dict[str, Any],
    retrieval_result: dict[str, Any],
    lang: str = "fr",
) -> str:
    """Explication **déterministe** du prix prédit à partir des faits vérifiés.
    Pas SHAP / pas causalité inventée. Distingue prix prédit, prix affiché,
    prix réservé. Pas de détail non transmis (salle de bain avec douche,
    baignoire, matelas, etc.)."""
    pred_price = prediction_context.get("prix_predit")
    item = prediction_context.get("caracteristiques") or {}
    quartier = prediction_context.get("quartier") or item.get("neighbourhood_cleansed") or "—"
    n = _n(market_stats.get("n"))
    median = market_stats.get("median")
    q1 = market_stats.get("q1"); q3 = market_stats.get("q3")
    vmin = market_stats.get("min"); vmax = market_stats.get("max")
    proximity_key = market_stats.get("proximity")
    reliability_level = reliability.get("level")

    proximity_map = {
        "fr": {"inférieur": "inférieur au marché", "proche": "proche du marché", "supérieur": "supérieur au marché"},
        "en": {"inférieur": "inferior to market", "proche": "close to market", "supérieur": "superior to market"},
        "ar": {"inférieur": "أقل من السوق", "proche": "قريب من السوق", "supérieur": "أعلى من السوق"},
    }
    proximity = proximity_map.get(lang, proximity_map["fr"]).get(str(proximity_key or ""), market_stats.get("proximity_label") or "")

    bathroom = item.get("bathroom_count")
    if bathroom is None:
        bathroom_str_fr = "non renseignée (manquant, pas zéro)"
        bathroom_str_en = "not renseigned (missing, not zero)"
        bathroom_str_ar = "غير معلومة (ناقصة، وليست صفراً)"
    else:
        bathroom_str_fr = str(bathroom); bathroom_str_en = str(bathroom); bathroom_str_ar = str(bathroom)

    if lang == "en":
        return (
            f"**Predicted price:** {_money(pred_price,'en')} per night. This is SmartRent D200__HGB "
            "model estimate, not a listed price of a comparable, not actual reserved price, not guaranteed.\n\n"
            f"**Listing characteristics:** {quartier}; {item.get('property_type') or '—'}; "
            f"{item.get('room_type') or '—'}; accommodates {item.get('accommodates','—')}; "
            f"bedrooms {item.get('bedrooms','—')}; beds {item.get('beds','—')}; "
            f"bathroom_count {bathroom_str_en}; min/max nights excluded from matching; title `name_clean` not transmitted.\n\n"
            f"**Verified observed comparables (n={n}):** median {_money(median,'en')}; "
            f"Q1–Q3 {_money(q1,'en')}–{_money(q3,'en')}; min–max {_money(vmin,'en')}–{_money(vmax,'en')}; "
            f"predicted vs market: {proximity or 'insufficient'}.\n\n"
            f"**Reliability:** {reliability_level or 'Faible'}. **Filters:** `room_type` strict; same quartier first; "
            f"progressive Haversine expansion ≤ 2 km; max2 per host; n_min=5/n_max=10; `price_clean` not in similarity.\n\n"
            "**Causal explanation:** the model does not provide individual causal contributions (no SHAP); "
            "we cannot say which internal feature pushed the prediction up or down. Observed comparables and market "
            "statistics describe associations, not proof of cause. No extra details invented.\n\n"
            "**Model context:** D200__HGB Early Fusion 74+200=274, price_clean; NB09 validation vs NB11 historical test; "
            "final independent test pending; cold-start no host history / reviews / images."
        )
    if lang == "ar":
        return (
            f"**السعر المتوقع:** {_money(pred_price,'ar')} لكل ليلة. هذا تقدير نموذج SmartRent D200__HGB، "
            "وليس سعر عقار مماثل معروض، وليس سعر حجز فعلي، وليس مضموناً.\n\n"
            f"**خصائص العقار:** {quartier}; {item.get('property_type') or '—'}; "
            f"{item.get('room_type') or '—'}; السعة {item.get('accommodates','—')}; "
            f"الغرف {item.get('bedrooms','—')}; الأسرة {item.get('beds','—')}; "
            f"الحمامات {bathroom_str_ar}.\n\n"
            f"**عقارات مماثلة موثّقة (n={n}):** الوسيط {_money(median,'ar')}; "
            f"Q1–Q3 {_money(q1,'ar')}–{_money(q3,'ar')}; الحد الأدنى–الأقصى {_money(vmin,'ar')}–{_money(vmax,'ar')}; "
            f"مقابل السوق: {proximity or 'غير كافٍ'}.\n\n"
            f"**الموثوقية:** {reliability_level or 'Faible'}. **الفلاتر:** `room_type` صارم؛ نفس الحي أولاً؛ "
            "توسيع Haversine تدريجي ≤ 2 كم؛ الحد الأقصى 2 لكل مضيف؛ `price_clean` ليس في التشابه.\n\n"
            "**التفسير السببي:** النموذج لا يوفر مساهمات سببية فردية (لا SHAP)؛ "
            "لا يمكن معرفة أي خاصية دفعت السعر لأعلى أو لأسفل. العقارات المماثلة والإحصاءات وصفية ولا تثبت السبب. "
            "لم يتم اختراع تفاصيل إضافية.\n\n"
            "**سياق النموذج:** D200__HGB Early Fusion 74+200=274، `price_clean`؛ NB09 تحقق؛ NB11 اختبار تاريخي؛ "
            "اختبار نهائي مستقل قيد الانتظار."
        )
    # français
    return (
        f"**Prix prédit :** {_money(pred_price,'fr')} par nuitée. C'est une estimation SmartRent D200__HGB, "
        "pas le prix affiché d'un comparable, pas un prix réellement réservé, pas une garantie.\n\n"
        f"**Caractéristiques du logement :** {quartier} ; {item.get('property_type') or '—'} ; "
        f"{item.get('room_type') or '—'} ; capacité {item.get('accommodates','—')} ; "
        f"chambres {item.get('bedrooms','—')} ; lits {item.get('beds','—')} ; "
        f"salles de bain {bathroom_str_fr} ; `bedrooms = 0` valide ; séjour min/max non utilisés au classement.\n\n"
        f"**Comparables observés vérifiés (n={n}) :** médiane {_money(median,'fr')} ; "
        f"Q1–Q3 {_money(q1,'fr')}–{_money(q3,'fr')} ; min–max {_money(vmin,'fr')}–{_money(vmax,'fr')} ; "
        f"prix prédit vs marché : {proximity or 'information insuffisante'}.\n\n"
        f"**Fiabilité :** {reliability_level or 'Faible'}. **Filtres :** `room_type` strictement identique ; "
        "même quartier prioritaire ; élargissement Haversine progressif 250 m→500 m→1 km→1,5 km→2 km ; "
        "max 2 par `host_id` ; n_min=5 ; n_max=10 ; **`price_clean` non utilisé dans le score.**\n\n"
        "**Explication causale :** le modèle ne fournit aucune contribution causale individuelle (**pas SHAP**) ; "
        "on ne peut pas dire quelle caractéristique interne a augmenté ou baissé la prédiction. Les comparables et "
        "statistiques observés décrivent des associations, pas une preuve de cause. Aucun détail inventé.\n\n"
        "**Contexte modèle :** D200__HGB Early Fusion 74 + 200 = 274 ; cible `price_clean` ; NB09 validation ; "
        "NB11 test historique ; test final indépendant en attente ; cold-start sans historique hôte / avis / images."
    )


def deterministic_answer(
    query: str,
    retrieval_result: dict[str, Any],
    market_stats: dict[str, Any],
    prediction_context: dict[str, Any],
    reliability: dict[str, Any],
    lang: str = "fr",
) -> str | None:
    """Réponses **déterministes** pour questions numériques / statistiques
    claires, construites uniquement depuis `market_stats` vérifiés. Évite les
    hallucinations numériques d'un LLM petit. `None` → laisser le LLM
    formuler. Rien n'est inventé."""
    if not query or not query.strip():
        return None
    raw = query.lower()
    folded = _fold(query)

    price_explanation_q = _has(
        raw, folded,
        "pourquoi", "why", "explique", "explain", "explication", "explanation",
        "interpréter", "interpreter", "interpret", "comment interpréter",
        "price explanation", "reason", "motivation",
        "لماذا", "تفسير", "اشرح", "توضيح", "السعر المتوقع", "سعر التقدير",
    ) or (
        _has(raw, folded, "price", "prix", "score", "estimation", "estimé", "estime", "السعر", "التقدير")
        and _has(raw, folded, "pourquoi", "why", "explique", "explain", "interpréter", "interpret", "لماذا", "تفسير", "اشرح", "comment")
    )

    stat_q = (
        _has(raw, folded, "médiane", "mediane", "median", "الوسيط", "mediana")
        or _has(raw, folded, "q1", "q3", "quartile", "quartiles", "plage q1-q3", "plage q1–q3", "range", "الربيع")
        or _has(raw, folded, "iqr", "écart interquartile", "ecart interquartile", "interquartile range", "الانحراف الربيعي")
        or _has(raw, folded, "minimum observé", "maximum observé", "minimum observed", "maximum observed", "min-max", "min max", "prix minimum", "prix maximum", "lowest", "highest", "الحد الأدنى", "الحد الأقصى", "min", "max", "minimum price", "maximum price", "minimum listed", "maximum listed")
        or _has(raw, folded, "combien de comparables", "nombre de comparables", "nombre d'annonces", "nombre annonces", "how many comparables", "number of comparables", "كم عدد", "عدد العقارات المماثلة", "n_returned", "n=", "n =")
        or _has(raw, folded, "inférieur", "inferieur", "supérieur", "superieur", "proche du marché", "proche au marché", "compared to market", "above market", "below market", "proximity", "compare my price", "comparer mon prix", "mon prix est-il", "السعر المتوقع", "مقارنة بالسوق", "أعلى من السوق", "أقل من السوق", "السعر مقابل السوق")
    )
    if not (stat_q or price_explanation_q):
        return None

    n = _n(market_stats.get("n") or len(retrieval_result.get("comparables") or []))
    insufficient = INSUFFICIENT_MSG.get(lang, INSUFFICIENT_MSG["fr"])

    if n == 0:
        return insufficient

    if price_explanation_q:
        return _render_price_explanation(
            prediction_context, market_stats, reliability, retrieval_result, lang
        )

    median = market_stats.get("median")
    q1 = market_stats.get("q1"); q3 = market_stats.get("q3"); iqr = market_stats.get("iqr")
    vmin = market_stats.get("min"); vmax = market_stats.get("max")

    not_prediction = {
        "fr": "(plage descriptive, pas intervalle de prédiction ; prix observés, pas prix réservés.)",
        "en": "(descriptive range, not a model prediction interval; listed prices, not reserved prices.)",
        "ar": "(مدى وصفي، وليس فاصل تنبؤ النموذج؛ أسعار معروضة وليست أسعار حجز.)",
    }.get(lang, "")

    # n
    if _has(raw, folded, "combien de comparables", "nombre de comparables", "nombre d'annonces", "nombre annonces", "how many comparables", "number of comparables", "كم عدد", "عدد العقارات المماثلة", "n_returned", "n=", "n ="):
        if lang == "en":
            return f"n={n} verified comparables were selected. Filters were not relaxed; maximum n_max={retrieval_result.get('n_max', retrieval.N_MAX)}."
        if lang == "ar":
            return f"تم اختيار n={n} عقارات مماثلة موثّقة. لم يتم تخفيف المعايير."
        return f"n={n} comparables vérifiés ont été sélectionnés. Filtres non relâchés ; maximum n_max={retrieval_result.get('n_max', retrieval.N_MAX)}."

    # proximity
    if _has(raw, folded, "inférieur", "inferieur", "supérieur", "superieur", "proche du marché", "proche au marché", "compared to market", "above market", "below market", "proximity", "compare my price", "comparer mon prix", "mon prix est-il", "السعر المتوقع", "مقارنة بالسوق", "أعلى من السوق", "أقل من السوق", "السعر مقابل السوق"):
        pred = prediction_context.get("prix_predit")
        proximity_key = market_stats.get("proximity")      # inférieur / proche / supérieur
        proximity_map = {
            "fr": {"inférieur": "inférieur au marché", "proche": "proche du marché", "supérieur": "supérieur au marché"},
            "en": {"inférieur": "inferior to market", "proche": "close to market", "supérieur": "superior to market"},
            "ar": {"inférieur": "أقل من السوق", "proche": "قريب من السوق", "supérieur": "أعلى من السوق"},
        }
        proximity_display = proximity_map.get(lang, proximity_map["fr"]).get(
            str(proximity_key or ""), proximity_key or market_stats.get("proximity_label") or ""
        )
        if lang == "en":
            return (
                f"Predicted price {_money(pred,'en')} vs observed comparables Q1–Q3 {_money(q1,'en')}–{_money(q3,'en')} "
                f"(median {_money(median,'en')}): **{proximity_display or 'insufficient'}**. "
                "inferior if prix < Q1; close if Q1 ≤ prix ≤ Q3; superior if prix > Q3. "
                "Descriptive only; no causality."
            )
        if lang == "ar":
            return (
                f"السعر المتوقع {_money(pred,'ar')} مقابل Q1–Q3 {_money(q1,'ar')}–{_money(q3,'ar')} "
                f"(الوسيط {_money(median,'ar')}): {proximity_display or 'غير كافٍ'}. وصفي فقط؛ لا سببية."
            )
        return (
            f"Prix prédit {_money(pred,'fr')} vs comparables Q1–Q3 {_money(q1,'fr')}–{_money(q3,'fr')} "
            f"(médiane {_money(median,'fr')}) : **{proximity_display or 'information insuffisante'}**. "
            "inférieur si prix < Q1 ; proche si Q1 ≤ prix ≤ Q3 ; supérieur si prix > Q3. "
            "Descriptif ; pas causalité."
        )

    # quartiles + iqr + range + minmax + median combos
    parts: list[str] = []
    if lang == "en":
        if median is not None: parts.append(f"median **{_money(median,'en')}**")
        if q1 is not None and q3 is not None: parts.append(f"Q1–Q3 **{_money(q1,'en')}–{_money(q3,'en')}**")
        if iqr is not None: parts.append(f"IQR **{_money(iqr,'en')}**")
        if vmin is not None and vmax is not None: parts.append(f"min–max **{_money(vmin,'en')}–{_money(vmax,'en')}**")
        lead = f"Across n={n} verified comparables, " + "; ".join(parts) + "."
    elif lang == "ar":
        if median is not None: parts.append(f"الوسيط {_money(median,'ar')}")
        if q1 is not None and q3 is not None: parts.append(f"Q1–Q3 {_money(q1,'ar')}–{_money(q3,'ar')}")
        if iqr is not None: parts.append(f"IQR {_money(iqr,'ar')}")
        if vmin is not None and vmax is not None: parts.append(f"الحد الأدنى–الأقصى {_money(vmin,'ar')}–{_money(vmax,'ar')}")
        lead = f"عبر n={n} عقارات مماثلة موثّقة: " + " ; ".join(parts) + "."
    else:
        if median is not None: parts.append(f"médiane **{_money(median,'fr')}**")
        if q1 is not None and q3 is not None: parts.append(f"Q1–Q3 **{_money(q1,'fr')}–{_money(q3,'fr')}**")
        if iqr is not None: parts.append(f"IQR **{_money(iqr,'fr')}**")
        if vmin is not None and vmax is not None: parts.append(f"min–max **{_money(vmin,'fr')}–{_money(vmax,'fr')}**")
        lead = f"Sur n={n} comparables vérifiés, " + " ; ".join(parts) + "."

    return lead + " " + not_prediction


def process_query(
    user_query: str,
    active_prediction: dict[str, Any],
    conversation_history: list[dict[str, Any]] | None = None,
    *,
    listings: list[dict[str, Any]] | None = None,
    doc_chunks: list[dict[str, str]] | None = None,
    lang: str | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Répond à `user_query` pour le logement actif. `active_prediction` =
    snapshot `context.snapshot_prediction`. Ne lit pas `sr_prediction` global
    ici (le choix du contexte appartient à la page / session, sans mélange)."""
    query = (user_query or "").strip()
    language = lang or prompts.detect_language(query)
    history = list(conversation_history or [])

    prediction_context = context.prediction_summary(active_prediction)
    listing = context.listing_from_prediction(active_prediction)

    query_title = _query_title(active_prediction)
    query_description_clean = _query_description_clean(active_prediction, listing)
    query_description_nlp = _query_description_nlp(active_prediction)

    retrieval_result = retrieval.find_comparables(
        listing,
        listings,            # None → dataset read-only chargé + caché par la page
        query_title=query_title,
        query_description_clean=query_description_clean,
        query_description_nlp=query_description_nlp,
        current_id=(active_prediction.get("id") or None) if isinstance(active_prediction, dict) else None,
    )

    market_stats = stats.market_stats(
        retrieval_result.get("comparables") or [],
        predicted_price=prediction_context.get("prix_predit"),
    )
    reliability_result = stats.reliability(retrieval_result, market_stats)
    prediction_warnings = list(prediction_context.get("avertissements_prediction") or [])
    warnings = stats.build_warnings(retrieval_result, market_stats, prediction_warnings)

    documentation = docs_rag.retrieve_documents(query, k=docs_rag.DOC_K, chunks=doc_chunks)

    base_result = {
        "lang": language,
        "query": query,
        "prediction_context": prediction_context,
        "retrieval": retrieval_result,
        "comparables": retrieval_result.get("comparables") or [],
        "market_stats": market_stats,
        "reliability": reliability_result,
        "warnings": warnings,
        "documentation": documentation,
        "source_basis": {
            "calculated_dataset": str(retrieval.DATASET_PATH),
            "documentation_sources": sorted({d.get("source", "") for d in documentation if d.get("source")}),
            "model_artifacts_readonly": "D200__HGB (not modified); no inference re-run",
        },
        "limitations": [
            "estimation expérimentale indicative ; pas conseil tarifaire",
            "pas intervalle de confiance ; pas prix réservé ; pas prix réel",
            "pas SHAP ; pas causalité ; pas historique hôte ; pas images",
            "NB09 validation vs NB11 test historique ; test final indépendant en attente",
        ],
    }

    answer = ""
    llm_status = "not_attempted"
    error_reason = ""
    if query:
        raw_q = query.lower()
        folded_q = _fold(query)
        sql_requested = _is_sql_request(raw_q, folded_q)
        comparable_list_requested = _is_comparable_list_query(raw_q, folded_q)

        deterministic = deterministic_answer(
            query, retrieval_result, market_stats, prediction_context,
            reliability_result, lang=language,
        )

        if sql_requested or comparable_list_requested:
            # Architecture rule: SQL never generated; comparable lists come from
            # deterministic Python retrieval results only.
            answer = _render_comparables_list(
                query, prediction_context, retrieval_result, market_stats,
                reliability_result, lang=language, sql_refused=sql_requested,
            )
            llm_status = "deterministic_verified"
        elif deterministic is not None:
            answer = deterministic
            llm_status = "deterministic_verified"
        elif use_llm:
            messages = prompts.build_messages(
                query,
                prediction_context,
                retrieval_result,
                market_stats,
                reliability_result,
                warnings,
                documentation,
                history,
                lang=language,
            )
            try:
                answer = llm.chat(messages)
                llm_status = "ok"
                # Defense-in-depth: never expose SQL-shaped LLM output.
                if _contains_sql(answer):
                    answer = _render_comparables_list(
                        query, prediction_context, retrieval_result, market_stats,
                        reliability_result, lang=language, sql_refused=True,
                    )
                    llm_status = "deterministic_verified"
                    error_reason = "llm_sql_blocked"
            except llm.OllamaError as exc:
                answer = prompts.fallback_answer(
                    query, prediction_context, retrieval_result, market_stats,
                    reliability_result, warnings, lang=language, error_reason="ollama",
                )
                llm_status = "fallback_ollama"
                error_reason = str(exc)
            except Exception as exc:   # jamais planter l'app ; message clair
                answer = prompts.fallback_answer(
                    query, prediction_context, retrieval_result, market_stats,
                    reliability_result, warnings, lang=language, error_reason="error",
                )
                llm_status = "fallback_error"
                error_reason = f"{type(exc).__name__}: {exc}"
        else:
            answer = prompts.fallback_answer(
                query, prediction_context, retrieval_result, market_stats,
                reliability_result, warnings, lang=language, error_reason="",
            )
            llm_status = "fallback_no_llm"
    else:
        answer = prompts.tr(language, "insufficient")
        llm_status = "empty_query"

    base_result["answer"] = answer
    base_result["llm_status"] = llm_status
    base_result["error_reason"] = error_reason     # informatif, pas affiché brut utilisateur
    base_result["answer_source"] = (
        "LLM formulation over verified facts" if llm_status == "ok"
        else "deterministic verified facts" if llm_status == "deterministic_verified"
        else "deterministic verified facts fallback"
    )
    return base_result


def _query_title(active_prediction: dict[str, Any]) -> str:
    """Titre query `name_clean` **uniquement si transmis**. L'app SmartRent
    actuelle ne le transmet pas ; jamais inventé."""
    if not isinstance(active_prediction, dict):
        return ""
    item = active_prediction.get("item") or {}
    return str(
        active_prediction.get("name_clean")
        or (item.get("name_clean") if isinstance(item, dict) else "")
        or ""
    )


def _query_description_clean(active_prediction: dict[str, Any], listing: Any) -> str:
    if isinstance(active_prediction, dict):
        explicit = active_prediction.get("description_clean")
        if explicit:
            return str(explicit)
    return str(getattr(listing, "description", "") or "")


def _query_description_nlp(active_prediction: dict[str, Any]) -> str:
    if isinstance(active_prediction, dict):
        return str(active_prediction.get("description_nlp") or "")
    return ""
