"""SmartRent AI Assistant — Assistant conversationnel d'explication et
d'analyse du marché locatif Airbnb parisien.

Module complémentaire du modèle SmartRent D200__HGB. **Aucun** ré-entraînement,
**aucune** modification du pipeline d'inférence, du dataset ou des artefacts ;
**aucune** statistique inventée ; **aucun** SHAP.

Responsabilités séparées :
- ``context``   : contexte de prédiction + session + détection changement.
- ``retrieval`` : moteur de recherche des annonces comparables.
- ``stats``     : statistiques de marché + fiabilité + proximité.
- ``docs_rag``  : RAG documentaire (sources internes SmartRent).
- ``llm``       : client LLM (Ollama local CPU, num_gpu=0).
- ``prompts``   : construction des prompts, langues, repli.
- ``assistant`` : orchestration.
"""
