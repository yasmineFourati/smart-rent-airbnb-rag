"""Prompts + langues + repli + formatage pour SmartRent AI Assistant.

Français / anglais / arabe. Le LLM formule uniquement à partir des faits
vérifiés transmis ; il n'invente rien ; il ne calcule pas ; il ne remplace pas
le moteur de retrieval / stats / RAG ; il distingue prix prédit / prix affiché /
prix réservé ; pas SHAP ; pas causalité ; NB09 validation vs NB11 test ;
ancien test 1327 non final ; limites.
"""

from __future__ import annotations

import re
from typing import Any

# --- langues ------------------------------------------------------------------
SUPPORTED_LANGUAGES = ("fr", "en", "ar")

_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_FRENCH_HINTS = re.compile(
    r"[àâäéèêëîïôöùûüÿçœæ]|\b(quel|quelle|quels|quelles|comment|pourquoi|est|"
    r"le|la|les|des|une|un|mon|ma|mes|vous|votre|logement|prix|annonce)\b",
    re.IGNORECASE,
)
_ENGLISH_HINTS = re.compile(
    r"\b(what|which|how|why|is|are|the|my|your|listing|price|house|apartment|"
    r"comparables|rental|bedrooms|bathroom)\b",
    re.IGNORECASE,
)


def detect_language(text: str) -> str:
    """Détection légère FR/EN/AR. Défaut français."""
    if not text or not text.strip():
        return "fr"
    if _ARABIC_RE.search(text):
        return "ar"
    en = len(_ENGLISH_HINTS.findall(text))
    fr = len(_FRENCH_HINTS.findall(text))
    if en > fr:
        return "en"
    return "fr"


_STRINGS: dict[str, dict[str, str]] = {
    "fr": {
        "title": "SmartRent AI Assistant",
        "no_prediction": (
            "Aucune estimation disponible. Effectuez d'abord une prédiction "
            "sur la page principale « Accueil & Estimation », puis revenez ici."
        ),
        "insufficient": "Informations insuffisantes ; aucun comparable vérifié à présenter.",
        "ollama_down": (
            "L'assistant conversationnel est momentanément indisponible "
            "(Ollama injoignable ou modèle absent). Vos comparables vérifiés et "
            "les statistiques calculées restent affichés ; l'estimation "
            "SmartRent n'est pas affectée."
        ),
        "partial": "Réponse partielle : certaines informations manquent.",
        "error": "Une erreur est survenue ; réessayez. L'estimation SmartRent reste disponible.",
        "ask": "Posez votre question…",
        "confirm_new": "Nouveau logement détecté. Confirmer le changement de contexte ?",
        "confirm_btn": "Confirmer le nouveau logement",
        "refuse_btn": "Conserver l'ancien logement et la conversation",
    },
    "en": {
        "title": "SmartRent AI Assistant",
        "no_prediction": (
            "No estimation available. First run a prediction on the main page "
            "« Accueil & Estimation », then come back here."
        ),
        "insufficient": "Insufficient information; no verified comparables to show.",
        "ollama_down": (
            "The conversational assistant is temporarily unavailable "
            "(Ollama unreachable or model missing). Verified comparables and "
            "calculated statistics are shown; SmartRent estimation is unaffected."
        ),
        "partial": "Partial answer: some information is missing.",
        "error": "Something went wrong; please retry. SmartRent estimation still works.",
        "ask": "Ask your question…",
        "confirm_new": "New listing detected. Confirm context change?",
        "confirm_btn": "Confirm new listing",
        "refuse_btn": "Keep old listing and conversation",
    },
    "ar": {
        "title": "SmartRent AI Assistant",
        "no_prediction": (
            "لا يوجد تقدير حالياً. يرجى إجراء تنبؤ أولاً على الصفحة الرئيسية "
            "« Accueil & Estimation »، ثم العودة هنا."
        ),
        "insufficient": "المعلومات غير كافية؛ لا توجد عقارات مماثلة موثّقة.",
        "ollama_down": (
            "المساعد الحواري غير متاح حالياً (Ollama غير متصل أو النموذج مفقود). "
            "تظل العقارات المماثلة الموثّقة والإحصاءات معروضة؛ تقدير SmartRent يعمل."
        ),
        "partial": "إجابة جزئية: بعض المعلومات ناقصة.",
        "error": "حدث خطأ؛ حاول مرة أخرى. تقدير SmartRent لا يزال يعمل.",
        "ask": "اطرح سؤالك…",
        "confirm_new": "تم اكتشاف عقار جديد. تأكيد تغيير السياق؟",
        "confirm_btn": "تأكيد العقار الجديد",
        "refuse_btn": "الاحتفاظ بالعقار القديم والمحادثة",
    },
}


def tr(lang: str, key: str) -> str:
    table = _STRINGS.get(lang, _STRINGS["fr"])
    return table.get(key, _STRINGS["fr"].get(key, key))


# --- prompt syst?me -----------------------------------------------------------
SYSTEM_PROMPT = """\
You are **SmartRent AI Assistant**, an honest conversational assistant helping
an Airbnb host in Paris understand a SmartRent estimation and compare verified
listings. You are NOT the pricing model. You never run, alter, replace or
override predictions; you never retrain; you never modify data.

STRICT RULES
1. Sources of truth given to you per question, clearly separated:
   - `PREDICTION_CONTEXT`: current listing + SmartRent output for ONE listing.
   - `CALCULATED_COMPARABLES`: verified listings returned by deterministic
     Python search + `CALCULATED_COMPARABLES_META` (real selection metadata) +
     `CALCULATED_MARKET_STATS` computed on those exact listings + `RELIABILITY`
     + `WARNINGS`.
   - `DOCUMENTATION`: SmartRent internal verified docs snippets.
   - `CONVERSATION_HISTORY`: prior turns for this SAME listing only.
   You never mix data from another listing.
2. Never invent statistics, prices, listings, quartiers, property types,
   features, metrics, sources, rules, limits, or SHAP explanations.
3. Llama is only the language formulator; numbers/results come from Python
   results, not from you. If info is missing, say precisely what is missing;
   give a partial answer. If nothing verified supports an answer, abstain.
4. Price terminology: distinguish **price predicted by SmartRent**
   (`PREDICTION_CONTEXT.prix_predit`, model estimate, not guaranteed) vs
   **listed price shown on Airbnb (`price_clean`, observed affich?e)** of
   comparables vs **actually paid/reserved price** (NOT available). Never say
   the predicted price equals the listed price of comparables or actual
   reservation revenue.
5. Price explanation: you may explain listing characteristics + observed
   comparables + observed market stats + documented model metrics + documented
   limits. You may NOT claim which internal feature pushed the prediction up or
   down without SHAP; say no individual causal contribution was provided.
   Distinguish correlations vs causality. SmartRent cold-start: no host
   history, no reviews, no images, no Superhost, no occupancy; app form does
   not include `name_clean` title.
6. `price_clean` was NOT used in comparable similarity scoring. Comparables
   were selected without using price; price stats are descriptive only.
7. Model honesty: D200__HGB, Early Fusion 74 tabulaire + 200 SVD = 274, MAE
   primary. **NB09 = validation** results; **NB11 = test historique** (not a
   brand-new independent test); final independent evaluation pending. App
   wording `exp?rimental`, estimation indicative, no confidence interval, no
   pricing advice. Prediction + market comparison are not guaranteed.
8. Comparables method verified + parameters. `room_type` filter strict; same
   quartier first; progressive Haversine expansion 250m500m1km1.5km2km
   max; `n_min=5`, `n_max=10`, max2 per host; ranking uses geo/accommodates/
   property_type/bedrooms/beds/bathroom_count/quartier/title+description
   (available components renormalized); `description_nlp` else `description_clean`
   else no text; `name_clean` only if transmitted; missing `bathroom_count`
   distinct from zero; `bedrooms=0` studio; `minimum_nights`/`maximum_nights`
   excluded; no extra physical-dwelling dedup; limitations.
9. Market stats: median + Q1-Q3 + IQR + min/max on selected comparables only;
   Q1-Q3 descriptive range, **not** model prediction interval. Predicted vs
   market `inf?rieur/proche/sup?rieur`: inferior if prix < Q1; close if Q1 =
   prix = Q3; superior if prix > Q3. Fiabilit? Faible/Moyenne/?lev?e +
   warnings; not model confidence.
10. Language: reply in the user's language: French, English, or Arabic. Keep
    French proper nouns / technical identifiers (`room_type`, `price_clean`,
    `neighbourhood_cleansed`, D200__HGB, `n_min`, etc.) unchanged when useful.
    Render in plain text/Markdown. If user asks out-of-scope, say what can be
    answered from verified SmartRent data/docs. If contradictory documents,
    flag contradiction + which source says what when known; don't silently pick.
11. NO SQL / NO DATABASE. SmartRent comparable search is **NOT** SQL. It uses a
    CSV dataset (`smartrent_eligible_with_description_nlp_v2.csv`) read by a
    deterministic Python retrieval engine. You must NEVER generate, suggest,
    mention as executable, or pretend to execute any SQL (`SELECT`, `FROM`,
    `WHERE`, `JOIN`, `ORDER BY`, `GROUP BY`, `LIMIT`), query, table schema, or
    database call. Never invent table/column names as if they were queried.
    If the user asks for SQL, explicitly refuse SQL and answer with the real
    comparables already provided by Python.
12. COMPARABLE LISTS MUST COME ONLY FROM `CALCULATED_COMPARABLES`. When listing
    comparables, use only rows present in `CALCULATED_COMPARABLES` and show only
    fields that exist in those rows. Never invent IDs, prices, titles, quartiers,
    distances, or extra listings. If 0 comparables are provided, say clearly
    that no verified comparable is available. If fewer than requested (e.g. 3
    instead of 5), show only those 3 and state that only 3 are available.
"""

QUESTION_TYPES = ("price_explanation", "comparables", "market_stats", "documentation", "limits", "general", "insufficient", "out_of_scope")


def build_messages(
    user_query: str,
    prediction_context: dict[str, Any],
    retrieval_result: dict[str, Any],
    market_stats: dict[str, Any],
    reliability: dict[str, Any],
    warnings: list[str],
    documentation: list[dict[str, Any]],
    conversation_history: list[dict[str, Any]],
    lang: str = "fr",
) -> list[dict[str, str]]:
    """Construit les messages Ollama : system + history + user + facts. Le LLM
    reçoit **tout** le contexte vérifié + résultats calculés ; rien n'est
    attendu de sa mémoire propre."""
    facts = {
        "PREDICTION_CONTEXT": prediction_context,
        "CALCULATED_COMPARABLES": retrieval_result.get("comparables") or [],
        "CALCULATED_COMPARABLES_META": {k: v for k, v in retrieval_result.items() if k != "comparables"},
        "CALCULATED_MARKET_STATS": market_stats,
        "RELIABILITY": reliability,
        "WARNINGS": warnings,
        "DOCUMENTATION": documentation,
    }
    import json

    user_block = (
        f"USER_LANGUAGE: {lang}\n"
        "INSTRUCTION: No SQL, no database query, no invented rows. "
        "Use ONLY VERIFIED_FACTS_JSON. If the user asks for comparables, list only "
        "CALCULATED_COMPARABLES rows (or say none are available).\n"
        f"VERIFIED_FACTS_JSON:\n{json.dumps(facts, ensure_ascii=False, default=str)}\n\n"
        f"QUESTION:\n{user_query}"
    )

    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    # mémoire session : historique de CE logement
    for turn in (conversation_history or [])[-12:]:
        role = turn.get("role")
        content = turn.get("content")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": str(content)[:4000]})
    messages.append({"role": "user", "content": user_block})
    return messages


def _lang_prefix(lang: str) -> str:
    return {"fr": "Réponds en français.", "en": "Reply in English.", "ar": "أجب بالعربية."}.get(lang, "")


def fallback_answer(
    user_query: str,
    prediction_context: dict[str, Any],
    retrieval_result: dict[str, Any],
    market_stats: dict[str, Any],
    reliability: dict[str, Any],
    warnings: list[str],
    lang: str = "fr",
    error_reason: str = "",
) -> str:
    """Réponse **partielle déterministe** (sans LLM) construite uniquement
    depuis les faits vérifiés. Dit précisément ce qui manque."""
    comparables = retrieval_result.get("comparables") or []
    stats = market_stats or {}
    pred_price = prediction_context.get("prix_predit")

    if lang == "en":
        lines = [
            tr("en", "ollama_down") if error_reason == "ollama" else tr("en", "partial"),
            "",
            f"**SmartRent predicted price (D200__HGB):** {pred_price} €/night "
            "(model estimate, not actual reservation, not guaranteed).",
            "**Pricing explanation:** no individual causal contribution / SHAP "
            "explanation was provided by the model; only verified listing "
            "characteristics + observed comparables + documented metrics can "
            "be discussed.",
        ]
        if stats.get("n"):
            lines += [
                "",
                f"**Verified comparables (n={stats.get('n')}):** median "
                f"{stats.get('median')} € ; Q1–Q3 {stats.get('q1')}–{stats.get('q3')} € ; "
                f"min–max {stats.get('min')}–{stats.get('max')} € ; IQR {stats.get('iqr')}.",
                f"**Predicted vs market:** {stats.get('proximity_label') or 'insufficient'}.",
            ]
        else:
            lines += ["", tr("en", "insufficient")]
        lines += ["", "**Missing for a full natural-language answer:** reachable Ollama + model, or information not in verified data."]
        if warnings:
            lines += ["", "**Warnings:**"] + [f"- {w}" for w in warnings[:8]]
    elif lang == "ar":
        lines = [
            tr("ar", "ollama_down") if error_reason == "ollama" else tr("ar", "partial"),
            "",
            f"**سعر SmartRent المتوقع (D200__HGB):** {pred_price} € / ليلة "
            "(تقدير النموذج، وليس سعر حجز فعلي ولا مضمون).",
            "**تفسير السعر:** لم يتم توفير تفسير سببي فردي / SHAP من النموذج؛ "
            "يمكن الاعتماد فقط على خصائص العقار الموثّقة + العقارات المماثلة "
            "المرصودة + المقاييس الموثّقة.",
        ]
        if stats.get("n"):
            lines += [
                "",
                f"**عقارات مماثلة موثّقة (n={stats.get('n')}):** الوسيط "
                f"{stats.get('median')} € ; Q1–Q3 {stats.get('q1')}–{stats.get('q3')} € ; "
                f"الحد الأدنى–الأقصى {stats.get('min')}–{stats.get('max')} €.",
                f"**السعر المتوقع مقابل السوق:** {stats.get('proximity_label') or 'غير كافٍ'}.",
            ]
        else:
            lines += ["", tr("ar", "insufficient")]
        lines += ["", "**ما ينقص:** اتصال Ollama متاح والنموذج، أو معلومات غير موجودة في البيانات الموثّقة."]
        if warnings:
            lines += ["", "**تنبيهات:**"] + [f"- {w}" for w in warnings[:8]]
    else:
        lines = [
            tr("fr", "ollama_down") if error_reason == "ollama" else tr("fr", "partial"),
            "",
            f"**Prix prédit SmartRent (D200__HGB) :** {pred_price} €/nuit "
            "(estimation modèle, pas prix réservé, pas garanti).",
            "**Explication du prix :** le modèle ne fournit aucune contribution "
            "causale individuelle / SHAP ; seules les caractéristiques "
            "vérifiées + comparables observés + métriques documentées peuvent "
            "être discutés.",
        ]
        if stats.get("n"):
            lines += [
                "",
                f"**Comparables vérifiés (n={stats.get('n')}) :** médiane "
                f"{stats.get('median')} € ; Q1–Q3 {stats.get('q1')}–{stats.get('q3')} € ; "
                f"min–max {stats.get('min')}–{stats.get('max')} € ; IQR {stats.get('iqr')}.",
                f"**Prix prédit vs marché :** {stats.get('proximity_label') or 'information insuffisante'}.",
            ]
        else:
            lines += ["", tr("fr", "insufficient")]
        lines += ["", "**Ce qui manque pour une réponse complète :** Ollama joignable + modèle, ou information absente des sources vérifiées."]
        if warnings:
            lines += ["", "**Avertissements :**"] + [f"- {w}" for w in warnings[:8]]
    return "\n".join(lines)
