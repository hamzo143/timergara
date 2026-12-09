import json
import os
import streamlit as st
from google import genai
from timergara_dataset import build_timergara_dataset

st.set_page_config(page_title="Timergara Dataset & Gemini Explorer", layout="wide")


def get_api_key() -> str | None:
    if "GEMINI_API_KEY" in st.secrets:
        return st.secrets["GEMINI_API_KEY"]
    return os.getenv("GEMINI_API_KEY")


api_key = get_api_key()
if not api_key:
    st.warning(
        "Add `GEMINI_API_KEY` to `.streamlit/secrets.toml` locally or to **App settings -> Secrets** on Streamlit Community Cloud."
    )
    st.stop()

client = genai.Client(api_key=api_key)
profile, climate_df = build_timergara_dataset()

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
    prompt = st.text_area(
        "Ask a question or request a summary based on this dataset:",
        placeholder="e.g., Compare July and January temperatures and summarize Timergara's economy and institutions.",
        height=110,
    )
    model_name = st.selectbox("Model", ["gemini-2.5-flash", "gemini-2.5-pro"], index=0)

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
        with st.spinner("Querying Gemini..."):
            response = client.models.generate_content(
                model=model_name,
                contents=full_prompt,
            )
        st.markdown(response.text)
