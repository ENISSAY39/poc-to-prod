"""Interface Streamlit de suggestion de tags.

Lancement : `uv run streamlit run tag_suggest/ui/app.py`. L'interface n'appelle que l'API HTTP
(adresse dans `TAG_SUGGEST_API_URL`, `http://localhost:8000` par défaut) et n'importe jamais les
modèles (ADR-0006). Les appels réseau sont dans `client.py`, la logique pure dans `results.py`.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from tag_suggest.ui.client import ApiError, TagSuggestClient
from tag_suggest.ui.results import merge_batch_results, metrics_table

MODEL_LABELS = {"classic": "Classique (TF-IDF + régression logistique)", "bert": "BERT (fine-tuné)"}
SAMPLE_PATH = Path(__file__).parent / "sample_titles.csv"


@st.cache_resource
def get_client() -> TagSuggestClient:
    return TagSuggestClient()


def suggestion_controls(prefix: str) -> dict:
    """Réglages communs aux deux onglets : modèle, k et seuil de score."""
    params = {}
    params["model"] = st.radio(
        "Modèle",
        list(MODEL_LABELS),
        format_func=MODEL_LABELS.get,
        key=f"{prefix}_model",
        horizontal=True,
    )
    params["k"] = st.slider("Nombre de tags (k)", 1, 10, 3, key=f"{prefix}_k")
    params["min_score"] = st.slider(
        "Score minimum", 0.0, 1.0, 0.0, 0.01, key=f"{prefix}_min_score",
        help="Les tags dont le score est inférieur à ce seuil sont masqués.",
    )  # fmt: skip
    return params


def show_api_error(error: ApiError) -> None:
    st.error(str(error))


def show_suggestion(result: dict) -> None:
    tags = result["tags"]
    if tags:
        table = pd.DataFrame(tags).rename(columns={"tag": "Tag", "score": "Score"})
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "Score": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f")
            },
        )
    else:
        st.info("Aucun tag ne dépasse le score minimum. Baisse le seuil pour en voir.")
    st.caption(f"Révision des poids : {result['model_revision']}")


def show_test_metrics() -> None:
    with st.expander("Métriques de test des modèles"):
        try:
            table = metrics_table(get_client().models())
        except ApiError as error:
            show_api_error(error)
            return
        if table.empty:
            st.info("L'API ne fournit pas de métriques.")
            return
        table.index = [MODEL_LABELS.get(name, name) for name in table.index]
        st.dataframe(table.style.format("{:.3f}"), width="stretch")
        st.caption("Mesurées sur le même test set pour les deux modèles.")


def single_title_tab() -> None:
    with st.form("single_title"):
        title = st.text_input(
            "Titre d'une question Stack Overflow", placeholder="How to declare a variable in python"
        )
        params = suggestion_controls("single")
        compare = st.checkbox("Comparer les deux modèles", help="Ignore le choix du modèle ci-dessus.")
        submitted = st.form_submit_button("Suggérer des tags", type="primary")

    if submitted:
        models = list(MODEL_LABELS) if compare else [params["model"]]
        columns = st.columns(len(models))
        try:
            for column, model in zip(columns, models, strict=True):
                result = get_client().suggest(title, **{**params, "model": model})
                with column:
                    st.subheader(MODEL_LABELS[model] if compare else "Suggestion")
                    show_suggestion(result)
        except ApiError as error:
            show_api_error(error)

    show_test_metrics()


def file_tab() -> None:
    st.write(
        "Envoie un fichier CSV avec une colonne `title` (UTF-8, séparateur `,` ou `;`, "
        "1 Mo et 1 000 lignes au plus). Les autres colonnes sont conservées dans le fichier de résultats."
    )
    st.download_button(
        "Télécharger un fichier d'exemple (titres du test set)",
        SAMPLE_PATH.read_bytes(),
        file_name="sample_titles.csv",
        mime="text/csv",
    )
    uploaded = st.file_uploader("Fichier CSV", type=["csv"])
    params = suggestion_controls("file")

    if st.button("Suggérer des tags pour le fichier", type="primary", disabled=uploaded is None):
        content = uploaded.getvalue()
        with st.spinner("Suggestion en cours..."):
            try:
                response = get_client().suggest_batch(content, filename=uploaded.name, **params)
                merged = merge_batch_results(content, response["rows"])
            except ApiError as error:
                st.session_state.pop("batch_result", None)
                show_api_error(error)
            except (UnicodeDecodeError, pd.errors.ParserError) as error:
                st.session_state.pop("batch_result", None)
                st.error(f"Impossible de relire le fichier pour le rattacher aux résultats : {error}")
            else:
                st.session_state["batch_result"] = {
                    "merged": merged,
                    "model": response["model"],
                    "revision": response["model_revision"],
                    "source": uploaded.name,
                }

    result = st.session_state.get("batch_result")
    if result is None:
        return
    merged = result["merged"]
    failed = int((merged["error"] != "").sum())
    st.success(f"{len(merged) - failed} ligne(s) traitée(s) avec le modèle {result['model']}.")
    if failed:
        st.warning(f"{failed} ligne(s) en erreur : voir la colonne `error`.")
    st.dataframe(merged, hide_index=True, width="stretch")
    st.caption(f"Révision des poids : {result['revision']}")
    # BOM : Excel reconnaît ainsi l'UTF-8 ; l'API accepte aussi un BOM en entrée.
    st.download_button(
        "Télécharger les résultats (CSV)",
        merged.to_csv(index=False, lineterminator="\n").encode("utf-8-sig"),
        file_name=f"suggestions_{result['source']}",
        mime="text/csv",
    )


st.set_page_config(page_title="Suggestion de tags Stack Overflow", page_icon=":label:")
st.title("Suggestion de tags Stack Overflow")
st.write("Propose les tags les plus probables pour le titre d'une question.")

tab_single, tab_file = st.tabs(["Un titre", "Fichier"])
with tab_single:
    single_title_tab()
with tab_file:
    file_tab()
