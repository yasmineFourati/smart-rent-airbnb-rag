"""SmartRent AI Assistant — Assistant conversationnel d'explication et
d'analyse du marché locatif Airbnb parisien.

Page indépendante. La page de prédiction reste fonctionnelle. Consomme la
dernière prédiction `sr_prediction`, sans relancer le modèle, sans modifier
ni le modèle ni les données ni le pipeline. Session-only. FR / EN / AR.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config, formatting, ui  # noqa: E402
from src.chatbot import assistant, context, docs_rag, llm, prompts, retrieval  # noqa: E402


# --- cache --------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _listings_cache():
    """Dataset éligible chargé en lecture seule, mis en cache une seule fois."""
    return retrieval.load_listings()


@st.cache_resource(show_spinner=False)
def _doc_chunks_cache():
    """Documentation interne découpée, cache une seule fois. Pas d'index disque."""
    return docs_rag.load_document_chunks()


def _goto(page_key: str) -> None:
    pages = st.session_state.get("_sr_pages") or {}
    target = pages.get(page_key)
    try:
        st.switch_page(target if target is not None else f"pages/{page_key}.py")
    except Exception:
        st.page_link(f"pages/{page_key}.py", label="Accueil & Estimation", icon="🏠")


# --- formatage ----------------------------------------------------------------
def _money(value, suffix=" €") -> str:
    if value is None:
        return "—"
    try:
        return formatting.format_price(float(value))
    except (TypeError, ValueError):
        return "—"


def _num(value, digits=1, suffix="") -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if number == int(number):
        return f"{int(number)}{suffix}"
    return f"{number:.{digits}f}{suffix}"


def _int(value) -> str:
    if value is None:
        return "—"
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return "—"


# --- rendu --------------------------------------------------------------------
def render_prediction_context(snapshot: dict) -> None:
    """Résumé du contexte de prédiction transmis automatiquement. Lecture
    seule ; aucune ressaisie. Ne montre pas `name_clean` s'il n'est pas
    transmis."""
    summary = context.prediction_summary(snapshot)
    item = summary["caracteristiques"]
    quartier = summary.get("quartier") or item.get("neighbourhood_cleansed") or "—"

    price = summary.get("prix_predit")
    price_display = summary.get("prix_predit_formatte") or (_money(price) if price is not None else "—")

    st.markdown(
        "<div class='sr-section-title'>"
        "<span class='sr-section-index'>1</span>Contexte du logement</div>",
        unsafe_allow_html=True,
    )
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown(
            "<div class='sr-kpi'><div class='sr-kpi-label'>Prix prédit SmartRent</div>"
            f"<div class='sr-kpi-value'>{price_display}</div></div>",
            unsafe_allow_html=True,
        )
        st.caption("Estimation D200__HGB par nuitée ; pas prix réservé ; pas prix réel.")

        rows = [
            ("Quartier", quartier),
            ("Localisation", f"{item.get('latitude'):.5f}, {item.get('longitude'):.5f}" if item.get("latitude") is not None and item.get("longitude") is not None else "—"),
            ("Type de bien", item.get("property_type") or "—"),
            ("Type de chambre", item.get("room_type") or "—"),
            ("Voyageurs", _int(item.get("accommodates"))),
        ]
        body = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
        st.markdown(f"<table class='sr-card'>{body}</table>", unsafe_allow_html=True)

    with right:
        rows = [
            ("Chambres", _num(item.get("bedrooms"), 1)),
            ("Lits", _num(item.get("beds"), 1)),
            ("Salles de bain",
             "non renseignée (manquant, pas zéro)" if item.get("bathroom_count") is None else _num(item.get("bathroom_count"), 1)),
            ("Séjour minimum", _num(item.get("minimum_nights"), 0, " nuit(s)")),
            ("Séjour maximum", _num(item.get("maximum_nights"), 0, " nuit(s)")),
            ("Description", "fournie" if (item.get("description") or "").strip() else "aucune description"),
        ]
        body = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
        st.markdown(f"<table class='sr-card'>{body}</table>", unsafe_allow_html=True)

    note_bits = []
    if snapshot.get("quartier_saisi") and snapshot.get("quartier_saisi") != snapshot.get("quartier_effectif"):
        note_bits.append(f"Quartier saisi : {snapshot['quartier_saisi']} ; quartier effectivement utilisé : {snapshot['quartier_effectif']}.")
    if snapshot.get("total_dim"):
        note_bits.append(f"Vecteur modèle {snapshot.get('tabular_dim', 74)} + {snapshot.get('svd_dim', 200)} = {snapshot.get('total_dim', 274)} caractéristiques.")
    if note_bits:
        st.caption(" ".join(note_bits))

    # limites prédiction
    for w in snapshot.get("warnings") or []:
        st.caption("⚠ " + str(w))


def render_comparables(result: dict) -> None:
    retrieval_result = result.get("retrieval") or {}
    comparables = result.get("comparables") or []
    stats = result.get("market_stats") or {}
    reliability = result.get("reliability") or {}

    st.markdown(
        "<div class='sr-section-title'>"
        "<span class='sr-section-index'>2</span>Annonces comparables vérifiées</div>",
        unsafe_allow_html=True,
    )

    if not comparables:
        st.info(prompts.tr(result.get("lang", "fr"), "insufficient"))
    else:
        meta = retrieval_result
        st.caption(
            f"n={stats.get('n')} comparables · type de chambre strictement « {meta.get('room_type')} » · "
            f"quartier {meta.get('query_quartier') or '—'} · rayon {meta.get('r_used_m', 0)} m · "
            f"même quartier {meta.get('n_same_quartier_selected', '—')} · quartiers voisins {meta.get('n_neighboring_quartier', '—')} · "
            f"source `{retrieval.DATASET_PATH.name}`"
        )

        # statistiques
        st.markdown(
            "<div class='sr-section-title' style='margin-top:0.5rem'>"
            "<span class='sr-section-index'>▦</span>Statistiques du marché observé</div>",
            unsafe_allow_html=True,
        )
        kpi = st.columns(4)
        with kpi[0]:
            st.metric("Médiane", _money(stats.get("median")))
        with kpi[1]:
            if stats.get("q1") is not None and stats.get("q3") is not None:
                st.metric("Plage Q1–Q3", f"{stats['q1']:.0f}–{stats['q3']:.0f} €")
            else:
                st.metric("Plage Q1–Q3", "—")
        with kpi[2]:
            st.metric("Min–max", f"{stats.get('min')}–{stats.get('max')} €" if stats.get("min") is not None else "—")
        with kpi[3]:
            st.metric("Proximité du prix prédit", stats.get("proximity_label") or "—")

        st.caption(
            "Médiane + plage descriptive Q1–Q3 des comparables sélectionnés ; **pas intervalle de prédiction** ; "
            "prix observé `price_clean` affiché, pas prix réservé. Proximité : inférieur si prix prédit < Q1 ; "
            "proche si Q1 ≤ prix prédit ≤ Q3 ; supérieur si prix prédit > Q3. Prix non utilisé pour la sélection."
        )

        # cartes
        st.markdown(
            "<div class='sr-section-title' style='margin-top:0.5rem'>"
            "<span class='sr-section-index'>▣</span>Cartes conversationnelles</div>",
            unsafe_allow_html=True,
        )
        for c in comparables:
            with st.container(border=True):
                title = c.get("name_clean") or c.get("title") or "(titre non disponible)"
                st.markdown(f"**{title}**")
                line1 = (
                    f"**{_money(c.get('price_clean'))}** / nuit · "
                    f"{c.get('quartier') or '—'} · "
                    + (f"{(c['distance_m']/1000):.2f} km" if c.get("distance_m") is not None else "distance —")
                )
                st.markdown(line1)
                details = (
                    f"Type de logement : {c.get('property_type') or '—'} · "
                    f"Type de chambre : {c.get('room_type') or '—'} · "
                    f"Capacité : {_int(c.get('accommodates'))} · "
                    f"Chambres : {_num(c.get('bedrooms'),1)} · "
                    f"Lits : {_num(c.get('beds'),1)} · "
                    f"Salles de bain : " + ("non renseignée (≠ zéro)" if c.get("bathroom_count") is None else _num(c.get("bathroom_count"),1))
                )
                st.caption(details)
                if c.get("score") is not None:
                    st.caption(
                        f"Score de compatibilité {c['score']:.3f} · "
                        f"source géo : {c.get('source_geo')} · "
                        f"texte : {c.get('text_source')} · "
                        f"`price_clean` exclu du score."
                    )

        # tableau
        st.markdown(
            "<div class='sr-section-title' style='margin-top:0.5rem'>"
            "<span class='sr-section-index'>▤</span>Tableau comparatif</div>",
            unsafe_allow_html=True,
        )
        table = pd.DataFrame([
            {
                "Rang": c.get("rank"),
                "Prix affiché (€)": c.get("price_clean"),
                "Titre": c.get("name_clean"),
                "Quartier": c.get("quartier"),
                "Distance (m)": c.get("distance_m"),
                "Type de logement": c.get("property_type"),
                "Type de chambre": c.get("room_type"),
                "Capacité": c.get("accommodates"),
                "Chambres": c.get("bedrooms"),
                "Lits": c.get("beds"),
                "Salles de bain": c.get("bathroom_count"),   # NA = manquant, pas zéro
                "Même quartier": c.get("same_quartier"),
                "Score": c.get("score"),
                "ID annonce": c.get("id"),
                "host_id": c.get("host_id"),
            }
            for c in comparables
        ])
        st.dataframe(table, use_container_width=True, hide_index=True)

    # fiabilité
    level = reliability.get("level", "Faible")
    badge_class = {"Faible": "sr-red-dark", "Moyenne": "", "Élevée": ""}.get(level, "")
    st.markdown(
        "<div class='sr-quote'>"
        f"<b>Fiabilité des comparables : {level}</b> "
        f"(n={reliability.get('n_returned', 0)}/{reliability.get('n_min', retrieval.N_MIN)} · "
        f"géo {reliability.get('dimensions',{}).get('geo','—')} · "
        f"similarité {reliability.get('dimensions',{}).get('similarite','—')} · "
        f"nombre {reliability.get('dimensions',{}).get('nombre','—')}). "
        "Indicateur qualitatif proposé + documenté ; **pas** confiance du modèle D200 ; "
        "seuils à valider scientifiquement."
        "</div>",
        unsafe_allow_html=True,
    )

    warnings = result.get("warnings") or []
    if warnings:
        st.markdown("**Avertissements contextuels**")
        for w in warnings[:20]:
            st.warning(str(w))

    docs = result.get("documentation") or []
    if docs:
        with st.expander("Sources documentaires RAG internes (provenance)"):
            for d in docs:
                st.markdown(
                    f"- `{d.get('source')}`"
                    + (f" · section : {d.get('section')}" if d.get("section") else "")
                    + (f" · score {d.get('score')}" if d.get("score") is not None else "")
                )
                excerpt = (d.get("extrait") or d.get("text") or "")[:400].replace("\n", " ")
                st.caption(excerpt + ("…" if len(excerpt) >= 400 else ""))


def render_chat_history() -> None:
    history = st.session_state.get(context.CHAT_HISTORY_KEY) or []
    if not history:
        return
    st.markdown(
        "<div class='sr-section-title'>"
        "<span class='sr-section-index'>3</span>Conversation</div>",
        unsafe_allow_html=True,
    )
    for msg in history:
        role = msg.get("role", "user")
        with st.chat_message(role, avatar="🏠" if role == "user" else "🏠"):
            content = str(msg.get("content") or "")
            st.markdown(content)   # rendu Markdown ; pas d'injection HTML brute
            result = msg.get("result")
            if result:
                render_comparables(result)


# --- page ----------------------------------------------------------------------

ui.render_header(
    "SmartRent AI Assistant",
    "Assistant conversationnel d'explication et d'analyse du marché locatif "
    "Airbnb parisien. Fondé sur votre estimation <b>D200__HGB</b> + annonces "
    "comparables vérifiées + documentation SmartRent. <b>Français · anglais · arabe.</b>",
)

context.init_chat_session(st.session_state)

# --- sans prédiction -----------------------------------------------------------
current_raw = st.session_state.get(context.PREDICTION_KEY)
if not current_raw:
    st.markdown(
        "<div class='sr-note'><strong>Aucune estimation disponible.</strong> "
        "Effectuez d'abord une prédiction sur la page principale, puis revenez ici. "
        "Rien n'est inventé ni recalculé.</div>",
        unsafe_allow_html=True,
    )
    if st.button("Accéder au formulaire d'estimation", type="primary"):
        _goto("estimation")
    st.stop()

current_snapshot = context.snapshot_prediction(current_raw)
current_signature = context.listing_signature(current_snapshot)

history = st.session_state[context.CHAT_HISTORY_KEY]
active_signature = st.session_state[context.CHAT_ACTIVE_SIGNATURE_KEY]
active_prediction = st.session_state[context.CHAT_ACTIVE_PREDICTION_KEY]

# --- changement de logement ----------------------------------------------------
if active_signature is None:
    context.start_new_listing(st.session_state, current_snapshot, current_signature)
    active_prediction = current_snapshot
    active_signature = current_signature
    history = st.session_state[context.CHAT_HISTORY_KEY]
elif current_signature != active_signature:
    if history:
        # nouvelle prédiction pendant une conversation : CONFIRMATION
        pending_snapshot = current_snapshot
        st.session_state[context.CHAT_PENDING_NEW_PREDICTION_KEY] = pending_snapshot
        st.session_state[context.CHAT_PENDING_NEW_SIGNATURE_KEY] = current_signature

        st.markdown(
            "<div class='sr-note' style='border-left-color:#FF385C'>"
            "<strong>Nouveau logement détecté.</strong> Une nouvelle estimation a "
            "été calculée. L'historique actuel concerne un autre logement. "
            "Confirmer le changement de contexte ?"
            "</div>",
            unsafe_allow_html=True,
        )
        col_confirm, col_refuse = st.columns(2)
        with col_confirm:
            if st.button("Confirmer le nouveau logement", type="primary", key="sr_chat_confirm_new"):
                context.start_new_listing(
                    st.session_state,
                    pending_snapshot,
                    current_signature,
                )
                st.rerun()
        with col_refuse:
            if st.button("Conserver l'ancien logement et la conversation", key="sr_chat_refuse_new"):
                context.refuse_new_listing(st.session_state)
                st.rerun()
        # tant qu'il n'y a pas choix, on reste sur l'ANCIEN contexte + conversation
        st.caption(
            "Tant qu'aucune décision n'est prise, les questions portent sur "
            "l'ancien logement (contexte précédent conservé) ; le nouveau "
            "n'est pas mélangé."
        )
    else:
        # aucune conversation existante : pas besoin de confirmation
        context.start_new_listing(st.session_state, current_snapshot, current_signature)
        active_prediction = current_snapshot
        active_signature = current_signature

# récupération APRÈS mutation
active_prediction = st.session_state[context.CHAT_ACTIVE_PREDICTION_KEY] or current_snapshot
active_signature = st.session_state[context.CHAT_ACTIVE_SIGNATURE_KEY] or current_signature
history = st.session_state[context.CHAT_HISTORY_KEY]

# --- contexte actif -------------------------------------------------------------
render_prediction_context(active_prediction)

# --- conversation + entrée ------------------------------------------------------
render_chat_history()

# reset
if history:
    if st.button("Réinitialiser la conversation (même logement)", key="sr_chat_reset"):
        context.clear_chat(st.session_state, active_prediction=active_prediction, active_signature=active_signature)
        st.rerun()

# statut LLM
_ollama_ok = llm.is_ollama_available()
_model_ok = llm.model_available() if _ollama_ok else False
if _ollama_ok and _model_ok:
    st.caption("Assistant conversationnel local prêt (CPU). Réponses en français, anglais ou arabe.")
else:
    st.caption(
        "Assistant conversationnel local indisponible pour l'instant ; "
        "le fonctionnement normal de SmartRent et les résultats vérifiés "
        "(comparables / statistiques) restent disponibles."
    )

prompt = st.chat_input("Posez votre question… (français, anglais, arabe)")
if prompt:
    question = str(prompt).strip()
    if question:
        conversation_for_llm = list(st.session_state[context.CHAT_HISTORY_KEY])
        with st.spinner("Analyse des comparables + sources + rédaction…"):
            result = assistant.process_query(
                question,
                active_prediction,
                conversation_for_llm,
                listings=_listings_cache(),
                doc_chunks=_doc_chunks_cache(),
            )
        st.session_state[context.CHAT_HISTORY_KEY].append(
            {"role": "user", "content": question}
        )
        st.session_state[context.CHAT_HISTORY_KEY].append(
            {
                "role": "assistant",
                "content": result.get("answer") or prompts.tr(result.get("lang", "fr"), "insufficient"),
                "result": result,
                "lang": result.get("lang", "fr"),
                "llm_status": result.get("llm_status"),
            }
        )
        st.session_state[context.CHAT_LAST_RESULT_KEY] = result
        st.rerun()

# discrétion scientifique
st.markdown(
    "<div class='sr-legal' style='margin-top:1rem'>"
    + config.EXPERIMENTAL_SHORT
    + " SmartRent AI Assistant formule des réponses à partir des données "
    "vérifiées + documentation ; il peut se tromper ; aucune donnée saisie "
    "n'est envoyée à un serveur externe. Aucun SHAP. Aucun intervalle de "
    "confiance. NB09 = validation ; NB11 = test historique ; test final "
    "indépendant en attente."
    + "</div>",
    unsafe_allow_html=True,
)
