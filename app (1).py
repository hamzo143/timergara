import json
import os
import pandas as pd
import streamlit as st
from google import genai
from google.genai import errors
from google.genai import types
from timergara_dataset import build_timergara_dataset

MODEL_ID = "gemini-3.5-flash-lite"

st.set_page_config(
    page_title="Timergara AI",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ChatGPT-inspired clean, centered dark/light-adaptive styling
st.markdown(
    """
    <style>
        .block-container {
            max-width: 780px;
            padding-top: 2.2rem;
            padding-bottom: 6rem;
        }
        header[data-testid="stHeader"] {
            background: transparent;
        }
        .chat-header {
            text-align: center;
            margin-bottom: 1.5rem;
        }
        .chat-header h1 {
            font-size: 1.75rem;
            font-weight: 600;
            margin-bottom: 0.25rem;
        }
        .chat-header p {
            color: #8e8ea0;
            font-size: 0.92rem;
            margin: 0;
        }
        div[data-testid="stChatMessage"] {
            padding: 1rem 1.15rem;
            border-radius: 14px;
            margin-bottom: 0.65rem;
        }
        .stButton > button {
            border-radius: 12px;
            text-align: left;
            padding: 0.65rem 0.9rem;
            font-size: 0.88rem;
            border: 1px solid rgba(142, 142, 160, 0.25);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_api_key() -> str | None:
    if "GEMINI_API_KEY" in st.secrets:
        return st.secrets["GEMINI_API_KEY"].strip()
    env_key = os.getenv("GEMINI_API_KEY")
    return env_key.strip() if env_key else None


@st.cache_data
def load_timergara_data():
    profile, climate_df = build_timergara_dataset()
    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    climate_df["month"] = pd.Categorical(climate_df["month"], categories=month_order, ordered=True)
    climate_df = climate_df.sort_values("month").reset_index(drop=True)
    return profile, climate_df


api_key = get_api_key()
if not api_key:
    st.warning(
        "Add `GEMINI_API_KEY` to `.streamlit/secrets.toml` locally or to **App settings -> Secrets** on Streamlit Community Cloud."
    )
    st.stop()

client = genai.Client(api_key=api_key)
profile, climate_df = load_timergara_data()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# Minimal sidebar for dataset viewer & new chat reset (keeps main canvas uncluttered like ChatGPT)
with st.sidebar:
    st.markdown(f"### {profile['name']} Explorer")
    st.caption(f"Model: `{MODEL_ID}`")
    if st.button("＋ New chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

    st.divider()
    with st.expander("View Timergara Dataset", expanded=False):
        st.metric("City Pop. (2023)", f"{profile['city_population_2023_census']:,}")
        st.metric("Tehsil Pop. (2023)", f"{profile['tehsil_population_2023_census']:,}")
        st.metric("Elevation", f"{profile['elevation_m']} m ({profile['elevation_ft']} ft)")
        st.line_chart(climate_df.set_index("month")[["avg_low_c", "mean_temp_c", "avg_high_c"]])
        st.dataframe(climate_df, use_container_width=True, hide_index=True)

# Top model pill + centered welcome screen when chat is empty
st.caption(f"Timergara Assistant · `{MODEL_ID}`")

if not st.session_state.messages:
    st.markdown(
        """
        <div class="chat-header">
            <h1>What can I help you explore about Timergara?</h1>
            <p>Grounded in Lower Dir census, geography, institutions, cuisine, and monthly climate data</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    suggestions = [
        "Where is Timergara located and what is its population?",
        "Compare peak summer (July) and winter (January) temperatures.",
        "List the major educational and medical institutions in Timergara.",
        "What traditional dishes and tribes are associated with Timergara?",
    ]
    col1, col2 = st.columns(2)
    for idx, suggestion in enumerate(suggestions):
        target_col = col1 if idx % 2 == 0 else col2
        if target_col.button(suggestion, key=f"sug_{idx}", use_container_width=True):
            st.session_state.pending_prompt = suggestion
            st.rerun()

# Render conversation history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input pinned at bottom (ChatGPT style)
typed_prompt = st.chat_input("Message Timergara AI...")
prompt = typed_prompt or st.session_state.pending_prompt

if prompt:
    st.session_state.pending_prompt = None
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    dataset_context = json.dumps(
        {
            "profile": profile,
            "monthly_climate": climate_df.to_dict(orient="records"),
        },
        indent=2,
    )
    system_instruction = (
        "You are a helpful, concise AI assistant for Timergara (Lower Dir, Khyber Pakhtunkhwa, Pakistan). "
        "Ground your answers in the provided dataset whenever relevant, and clearly state if a requested "
        "detail is outside the dataset.

"
        f"TIMERGARA DATASET:
{dataset_context}"
    )

    # Build multi-turn conversation contents
    conversation_contents = [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part.from_text(text=m["content"])],
        )
        for m in st.session_state.messages
    ]

    with st.chat_message("assistant"):
        with st.spinner(""):
            try:
                response = client.models.generate_content(
                    model=MODEL_ID,
                    contents=conversation_contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                    ),
                )
                reply_text = response.text or "_No text returned._"
                st.markdown(reply_text)
                st.session_state.messages.append({"role": "assistant", "content": reply_text})
            except errors.ClientError as e:
                st.error(f"Gemini API error ({e.code}) on `{MODEL_ID}`: {e.message}")
