"""
MediBot AI - Symptom Checker
Streamlit app demonstrating a Naive Bayes classifier built from scratch for
medical symptom -> disease classification (educational/demo use only).

Run: streamlit run medibot_streamlit_app.py

Features:
- Small sample dataset included (you can upload your own CSV with columns: disease,symptoms)
- Custom Naive Bayes (multinomial-style with Laplace smoothing)
- Natural language symptom extraction (simple tokenization + mapping/synonyms)
- Multi-class disease prediction with normalized confidence scores
- Chat-like UI and explainability (which symptoms contributed most)
- Option to retrain using uploaded dataset

Note: This is an educational demo. Do NOT use for real medical diagnosis.
"""

import streamlit as st
import pandas as pd
import numpy as np
import math
import json
from collections import defaultdict, Counter

# ----------------------------
# Helper / Preprocessing
# ----------------------------

DEFAULT_DATA = [
    # disease, symptoms (comma separated string)
    ("Common Cold", "cough, sneezing, runny nose, sore throat, congestion"),
    ("Influenza", "fever, cough, body ache, chills, fatigue, sore throat"),
    ("Migraine", "headache, nausea, sensitivity to light, vomiting"),
    ("Gastroenteritis", "nausea, vomiting, diarrhea, abdominal pain, fever"),
    ("Allergic Rhinitis", "sneezing, runny nose, itchy eyes, congestion"),
    ("COVID-19", "fever, cough, loss of taste, loss of smell, fatigue, sore throat"),
    ("Strep Throat", "sore throat, fever, swollen lymph nodes, headache"),
    ("Urinary Tract Infection", "burning urination, frequent urination, pelvic pain, fever"),
]

# simple synonyms map to normalize input
SYNONYMS = {
    "cold": "common cold",
    "stomach flu": "gastroenteritis",
    "flu": "influenza",
    "feverish": "fever",
    "tummy": "abdominal",
    "throwing up": "vomiting",
    "throw up": "vomiting",
    "high temperature": "fever",
    "runny": "runny nose",
}

# tokenization / symptom extraction

def normalize_text(text: str) -> str:
    text = text.lower()
    # replace some punctuation
    for ch in [";", ".", "/", "\\", "(", ")", "-", "_"]:
        text = text.replace(ch, " ")
    return text


def apply_synonyms(token: str) -> str:
    token = token.strip()
    return SYNONYMS.get(token, token)


def extract_symptoms_from_text(text: str) -> list:
    """Very simple extraction: split on commas and spaces, keep known symptom tokens.
    For demo purposes only.
    """
    text = normalize_text(text)
    # break on commas first to capture multiword symptoms
    parts = []
    for chunk in text.split(','):
        # also split on ' and '
        subparts = []
        for p in chunk.split(' and '):
            subparts.extend(p.split())
        parts.append(chunk.strip())
    # candidate symptoms: the original comma parts + unigram tokens
    candidates = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        candidates.append(apply_synonyms(p))
    # also include unigram tokens for finer matching
    tokens = [apply_synonyms(t) for t in text.split() if len(t) > 2]
    candidates.extend(tokens)
    # dedupe preserving order
    seen = set()
    out = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out

# ----------------------------
# Naive Bayes from scratch
# ----------------------------
class SimpleNaiveBayes:
    def __init__(self, laplace=1.0):
        self.laplace = laplace
        self.prior = {}  # P(disease)
        self.likelihood = {}  # P(symptom|disease)
        self.vocab = set()
        self.disease_counts = Counter()
        self.symptom_counts_by_disease = defaultdict(Counter)
        self.trained = False

    def fit(self, X_symptoms, y_disease):
        """
        X_symptoms: list of lists of symptom tokens
        y_disease: list of disease labels
        """
        self.vocab = set()
        self.disease_counts = Counter(y_disease)
        self.symptom_counts_by_disease = defaultdict(Counter)

        for symptoms, disease in zip(X_symptoms, y_disease):
            for s in symptoms:
                token = s.lower().strip()
                if not token:
                    continue
                self.symptom_counts_by_disease[disease][token] += 1
                self.vocab.add(token)

        # compute priors
        total = sum(self.disease_counts.values())
        self.prior = {d: self.disease_counts[d] / total for d in self.disease_counts}

        # compute likelihoods with Laplace smoothing
        self.likelihood = {}
        V = len(self.vocab)
        for d in self.disease_counts:
            total_symptoms_for_d = sum(self.symptom_counts_by_disease[d].values())
            self.likelihood[d] = {}
            for token in self.vocab:
                count = self.symptom_counts_by_disease[d].get(token, 0)
                # multinomial NB: P(token|d) = (count + alpha) / (total_tokens_in_d + alpha*V)
                self.likelihood[d][token] = (count + self.laplace) / (total_symptoms_for_d + self.laplace * V)

        self.trained = True

    def predict_proba(self, symptoms: list) -> dict:
        """Return normalized posterior probabilities for each disease given symptoms.
        Uses log-probabilities to avoid underflow.
        """
        if not self.trained:
            raise ValueError("Model not trained")

        # build token counts from input
        tokens = [s.lower().strip() for s in symptoms if s]
        token_counts = Counter(tokens)

        log_posteriors = {}
        for d in self.prior:
            # start with log prior
            logp = math.log(self.prior[d]) if self.prior[d] > 0 else -1e9
            for token, cnt in token_counts.items():
                # if token unseen in training vocab, we will apply unknown token smoothing
                if token in self.vocab:
                    prob = self.likelihood[d].get(token, self.laplace / (sum(self.symptom_counts_by_disease[d].values()) + self.laplace * len(self.vocab)))
                else:
                    # unseen token: assume uniform tiny probability
                    prob = self.laplace / (sum(self.symptom_counts_by_disease[d].values()) + self.laplace * len(self.vocab))
                logp += cnt * math.log(prob)
            log_posteriors[d] = logp

        # convert log-posteriors to probabilities (softmax)
        max_log = max(log_posteriors.values())
        exps = {d: math.exp(log_posteriors[d] - max_log) for d in log_posteriors}
        s = sum(exps.values())
        probs = {d: exps[d] / s for d in exps}
        return probs

    def top_contributors(self, symptoms: list, topk=5):
        """Return for each disease the top symptom tokens from the input that increased likelihood.
        This is a heuristic: rank tokens by ratio P(token|d)/P(token|other average).
        """
        if not self.trained:
            raise ValueError("Model not trained")
        tokens = [s.lower().strip() for s in symptoms if s]
        contributions = {}
        for d in self.prior:
            ratios = []
            for t in tokens:
                p_td = self.likelihood[d].get(t, None)
                if p_td is None:
                    p_td = self.laplace / (sum(self.symptom_counts_by_disease[d].values()) + self.laplace * len(self.vocab))
                # compute average p(t|other)
                others = [self.likelihood[o].get(t, self.laplace / (sum(self.symptom_counts_by_disease[o].values()) + self.laplace * len(self.vocab))) for o in self.prior if o != d]
                avg_others = sum(others) / max(1, len(others))
                ratio = (p_td / avg_others) if avg_others > 0 else p_td
                ratios.append((t, ratio, p_td, avg_others))
            ratios.sort(key=lambda x: x[1], reverse=True)
            contributions[d] = ratios[:topk]
        return contributions

# ----------------------------
# UI / Streamlit app
# ----------------------------

st.set_page_config(page_title="MediBot AI - Symptom Checker", layout="wide")
st.title("MediBot AI — Symptom Checker (Naive Bayes demo)")
st.caption("Educational demo — not a medical diagnosis tool. Built-from-scratch Naive Bayes.")

# sidebar: dataset / training
st.sidebar.header("Dataset & Training")

use_default = st.sidebar.checkbox("Use built-in demo dataset", value=True)
uploaded = st.sidebar.file_uploader("Upload CSV (columns: disease,symptoms)", type=["csv"] )
alpha = st.sidebar.slider("Laplace smoothing (alpha)", 0.1, 5.0, 1.0, step=0.1)

@st.cache_data
def load_default_df():
    df = pd.DataFrame(DEFAULT_DATA, columns=["disease","symptoms"])
    return df

@st.cache_data
def load_uploaded_df(uploaded_file):
    df = pd.read_csv(uploaded_file)
    # expected columns: disease, symptoms
    if 'disease' not in df.columns or 'symptoms' not in df.columns:
        st.error("CSV must contain columns: disease, symptoms")
        return None
    return df

if use_default:
    df = load_default_df()
else:
    df = None

if uploaded is not None:
    user_df = load_uploaded_df(uploaded)
    if user_df is not None:
        df = user_df

# show small dataset preview
with st.expander("Dataset preview (click to expand)"):
    if df is None:
        st.write("No dataset loaded.")
    else:
        st.dataframe(df)

# prepare training data
X = []
Y = []
if df is not None:
    for _, row in df.iterrows():
        disease = str(row['disease'])
        symptoms_text = str(row['symptoms'])
        tokens = [t.strip() for t in symptoms_text.lower().split(',') if t.strip()]
        # keep tokens as multiword phrases too
        X.append(tokens)
        Y.append(disease)

# instantiate & train model
model = SimpleNaiveBayes(laplace=alpha)
if X and Y:
    model.fit(X, Y)
    st.sidebar.success(f"Trained on {len(Y)} examples across {len(set(Y))} diseases")
else:
    st.sidebar.warning("No training data available — use the built-in dataset or upload a CSV")

# ----------------------------
# Main interaction area
# ----------------------------

st.subheader("Describe your symptoms (natural language)")
col1, col2 = st.columns([2,1])
with col1:
    user_text = st.text_area("Type your symptoms (comma separated or sentence). Example: 'fever and cough for 2 days, sore throat'", height=120)
    submitted = st.button("Check Possible Diseases")
with col2:
    st.markdown("**Tips:**\n- Mention obvious symptoms: fever, cough, headache.\n- Use commas to separate multiword symptoms when possible.\n- You can upload a CSV to retrain the model on your own examples.")

# small conversation log stored in session_state
if 'conversations' not in st.session_state:
    st.session_state['conversations'] = []

if submitted:
    if not user_text.strip():
        st.warning("Please enter symptoms to continue.")
    else:
        # extract symptoms
        extracted = extract_symptoms_from_text(user_text)
        st.session_state['conversations'].append((user_text, extracted))

# show conversation / chat-like view
st.markdown("---")
st.subheader("Conversation")
for i, (text, extracted) in enumerate(reversed(st.session_state['conversations'])):
    st.markdown(f"**You:** {text}")
    st.markdown(f"**Extracted symptoms:** {', '.join(extracted) if extracted else '—'}")

    if model.trained:
        probs = model.predict_proba(extracted)
        sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        top_disease, top_score = sorted_probs[0]

        st.markdown(f"**Top prediction:** {top_disease} — confidence: {top_score:.2%}")

        # show bar chart
        probs_df = pd.DataFrame(sorted_probs, columns=['disease','prob']).set_index('disease')
        st.bar_chart(probs_df)

        # show explainability
        contrib = model.top_contributors(extracted, topk=4)
        st.markdown("**Top contributing symptoms per disease (heuristic):**")
        for d, items in contrib.items():
            rows = []
            for t, ratio, ptd, avg_o in items:
                rows.append(f"{t} (ratio={ratio:.2f}, p(t|d)={ptd:.4f})")
            st.write(f"- {d}: " + ", ".join(rows))

        st.markdown("---")
    else:
        st.info("Model not trained yet — cannot predict.")

# ----------------------------
# Utilities: allow user to test examples quickly
# ----------------------------
st.sidebar.header("Quick test examples")
if st.sidebar.button("Example: Flu-like"):
    st.session_state['example_text'] = "High fever, body ache, chills, sore throat, cough"
if st.sidebar.button("Example: Allergic"):
    st.session_state['example_text'] = "Sneezing, runny nose, itchy eyes"
if st.sidebar.button("Example: Stomach"):
    st.session_state['example_text'] = "Nausea, vomiting, diarrhea, abdominal pain"

if 'example_text' in st.session_state:
    st.info(f"Loaded example: {st.session_state['example_text']}")
    if not user_text:
        user_text = st.session_state['example_text']

# ----------------------------
# Export / Save model (simple JSON of counts)
# ----------------------------
st.sidebar.header("Export / Save")
if st.sidebar.button("Download model as JSON"):
    if not model.trained:
        st.sidebar.warning("Train model first")
    else:
        export = {
            'prior': model.prior,
            'vocab': list(model.vocab),
            'symptom_counts_by_disease': {d: dict(c) for d, c in model.symptom_counts_by_disease.items()},
            'disease_counts': dict(model.disease_counts)
        }
        st.sidebar.download_button("Download JSON", data=json.dumps(export, indent=2), file_name="medibot_model.json", mime="application/json")

# ----------------------------
# Footer / notes
# ----------------------------
st.markdown("---")
st.caption("MediBot AI — educational demo. For learning Naive Bayes, tokenization and simple explainability.")
st.caption("If you want, I can: provide a larger example dataset, add cross-validation, or show an alternate model (logistic regression). Just ask!")
