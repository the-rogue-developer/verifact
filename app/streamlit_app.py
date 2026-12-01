"""VeriFact demo UI.

    streamlit run app/streamlit_app.py

On Colab, expose it with a tunnel (see the notebook), or deploy to
Hugging Face Spaces.
"""

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from verifact.config import load_config  # noqa: E402
from verifact.io import read_jsonl  # noqa: E402
from verifact.pipeline.build import build_pipeline  # noqa: E402
from verifact.retrieval.corpus import source_url  # noqa: E402

VERDICT_STYLE = {
    "FALSE": ("❌", "error"),
    "TRUE": ("✅", "success"),
    "PARTLY VERIFIED": ("⚠️", "warning"),
    "UNVERIFIED": ("❔", "info"),
}
CLAIM_BADGE = {"REFUTES": "🔴 Refuted", "SUPPORTS": "🟢 Supported", "NOT ENOUGH INFO": "⚪ Not enough info"}
LANG_NAMES = {"en": "English", "hi": "Hindi", "hi-Latn": "Hinglish"}
EXAMPLES_FILE = ROOT / "data" / "sample" / "demo_forwards.jsonl"
OWN_TEXT = "(type or paste your own)"


def load_examples(path: Path = EXAMPLES_FILE) -> dict[str, str]:
    """Dropdown label -> message, from the sample forwards. Saves typing Hindi
    live during a demo. The expected verdict in the file is deliberately not shown."""
    try:
        rows = read_jsonl(path)
    except FileNotFoundError:
        return {}
    examples = {}
    for r in rows:
        msg = " ".join(r["message"].split())
        short = msg if len(msg) <= 70 else msg[:69] + "…"
        examples[f"{LANG_NAMES.get(r.get('lang'), r.get('lang', '?'))}: {short}"] = r["message"]
    return examples


@st.cache_resource(show_spinner="Loading models...")
def get_pipeline(config_path: str):
    return build_pipeline(load_config(config_path))


st.set_page_config(page_title="VeriFact", page_icon="🔎", layout="centered")
st.title("🔎 VeriFact")
st.caption("Evidence-based fact-checking for English, Hindi and Hinglish messages")

# VERIFACT_CONFIG lets a launcher (e.g. the Colab notebook) pick the config
# without editing configs/pipeline.yaml.
default_config = os.environ.get("VERIFACT_CONFIG") or str(ROOT / "configs" / "pipeline.yaml")
config_path = st.sidebar.text_input("Pipeline config", default_config)
show_all = st.sidebar.checkbox("Show all retrieved evidence", value=False)

examples = load_examples()
choice = st.selectbox("Try an example forward", [OWN_TEXT, *examples]) if examples else OWN_TEXT
# No key on the text area: when the chosen example changes, its default value
# changes, so Streamlit treats it as a new widget and shows the new text.
# Typed edits survive reruns (e.g. pressing Check) because the default stays the same.
message = st.text_area("Paste a message, forward or headline", value=examples.get(choice, ""), height=150,
                       placeholder="e.g. सरकार 1 दिसंबर से सभी 500 के नोट बंद कर रही है")

if st.button("Check", type="primary") and message.strip():
    with st.spinner("Extracting claims, searching evidence, verifying..."):
        result = get_pipeline(config_path).verify(message)

    icon, kind = VERDICT_STYLE.get(result.verdict, ("", "info"))
    conf = f" ({result.confidence:.0%} confidence)" if result.confidence else ""
    getattr(st, kind)(f"{icon} **{result.verdict}**{conf}")
    st.caption(f"Detected language: {LANG_NAMES.get(result.language, result.language)}")
    if result.note:
        st.write(result.note)

    for i, c in enumerate(result.claims, 1):
        with st.expander(f"Claim {i}: {c.claim}", expanded=True):
            st.markdown(f"**{CLAIM_BADGE.get(c.label, c.label)}** · {c.confidence:.0%}")
            if c.reason and c.reason != result.note:
                st.caption(c.reason)
            if c.best_evidence:
                st.markdown("**Key evidence**")
                st.write(c.best_evidence["text"])
                url = source_url(c.best_evidence)
                if url:
                    st.markdown(f"[Source]({url})")
                else:
                    # No real URL: say so instead of linking a placeholder page.
                    st.caption("Demo evidence (written for this prototype)")
            if show_all:
                for j in c.evidence:
                    probs = ", ".join(f"{k}: {v:.2f}" for k, v in j.probs.items())
                    score = j.passage.get("rerank_score")
                    score_text = f" · re-ranker {score:.3f}" if score is not None else ""
                    st.markdown(f"- {j.passage['text'][:300]}{score_text}  \n  `{probs}`")

st.sidebar.markdown("---")
st.sidebar.caption("Verdicts are model predictions, not professional fact-checks. "
                   "Always check the linked sources.")
