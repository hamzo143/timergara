import json
import os
import pandas as pd
import streamlit as st
from google import genai
from google.genai import errors
from timergara_dataset import build_timergara_dataset

st.set_page_config(page_title="Timergara Dataset & Gemini Explorer", layout="wide")


def get_api_key() -> str | None:
    if "GEMINI_API_KEY" in st.secrets:
        return st.secrets["GEMINI_API_KEY"].strip()
    env_key = os.getenv("GEMINI_API_KEY")
    return env_key.strip() if env_key else None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_available_gemini_models(api_key: str) -> list[str]:
    """Fetch all Gemini models supporting generateContent for this API key."""
    temp_client = genai.Client(api_key=api_key)
    models: list[str] = []
    for m in temp_client.models.list():
        name = (m.name or "").removeprefix("models/")
        actions = m.supported_actions or []
        if (
            name.startswith("gemini-")
            and "generateContent" in actions
            and not any(x in name for x in ("embedding", "tts", "image", "native-audio"))
        ):
            models.append(name)
    return sorted(set(models), reverse=True)


def pick_default_index(models: list[str]) -> int:
    """Prefer the latest general-purpose Flash model as the default selection."""
    for i, name in enumerate(models):
        if "flash" in name and "lite" not in name and "preview" not in name:
            return i
    for i, name in enumerate(models):
        if "flash" in name:
            return i
    return 0


api_key = get_api_key()
if not api_key:
    st.warning(
        "Add `GEMINI_API_KEY` to `.streamlit/secrets.toml` locally or to **App settings -> Secrets** on Streamlit Community Cloud."
    )
    st.stop()

client = genai.Client(api_key=api_key)
profile, climate_df = build_timergara_dataset()

# Keep months in calendar order (Jan -> Dec) instead of alphabetical order
month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
climate_df["month"] = pd.Categorical(climate_df["month"], categories=month_order, ordered=True)
climate_df = climate_df.sort_values("month")

st.title(f"{profile['name']} — {profile['district']} ({profile['province']})")
st.caption(
    f"Elevation: {profile['elevation_m']} m ({profile['elevation_ft']} ft) | "
    f"City Pop. (2023): {profile['city_population_2023_census']:,} | "
    f"Tehsil Pop. (2023): {profile['tehsil_population_2023_census']:,}"
)

col1, col2 = st.columns([1.15, 1])

with col1:
    st.subheader("Monthly Temperature Profile (°C)")
    st.line_chart(climate_df.set_index("month")[["avg_low_c", "mean_temp_c", "avg_high_c"]])
    st.dataframe(climate_df, use_container_width=True, hide_index=True)

with col2:
    st.subheader("Ask Gemini About Timergara")

    try:
        available_models = fetch_available_gemini_models(api_key)
    except errors.ClientError as e:
        st.error(f"Could not authenticate or list Gemini models ({e.code}): {e.message}")
        st.stop()

    if not available_models:
        st.error("No text-generation Gemini models were returned for this API key.")
        st.stop()

    model_name = st.selectbox(
        "Model (Auto-detected for your API key)",
        available_models,
        index=pick_default_index(available_models),
    )

    prompt = st.text_area(
        "Ask a question or request a summary based on this dataset:",
        placeholder="e.g., Where is Timergara located, and how does its climate change across the year?",
        height=110,
    )

    if st.button("Generate Response", type="primary") and prompt.strip():
        context_payload = json.dumps(
            {
                "profile": profile,
                "monthly_climate": climate_df.to_dict(orient="records"),
            },
            indent=2,
        )
        full_prompt = (
            "Use the following structured dataset for Timergara to answer accurately. "
            "If something is not in the dataset, state that clearly.\n\n"
            f"DATASET:\n{context_payload}\n\n"
            f"USER QUESTION:\n{prompt}"
        )
        with st.spinner(f"Querying {model_name}..."):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=full_prompt,
                )
                st.markdown(response.text)
            except errors.ClientError as e:
                st.error(f"Gemini API error ({e.code}) on `{model_name}`: {e.message}")
