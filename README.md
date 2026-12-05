<p align="center">
  <img src="assets/readme/hero.svg" alt="MediBot AI — From-Scratch Naive Bayes Symptom Checker" width="100%" />
</p>

<p align="center">
  <strong>Educational Streamlit symptom-to-condition classifier powered by a custom Multinomial Naive Bayes model implemented from scratch.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit" />
  <a href="https://medibot123.streamlit.app/"><img src="https://img.shields.io/badge/Live-Streamlit%20Cloud-FF4B4B" alt="Live Demo" /></a>
  <img src="https://img.shields.io/github/last-commit/aswinkj2006/MediBot" alt="Last Commit" />
</p>

---

> **Disclaimer:** MediBot AI is an **educational demo** and must **not** be used for real medical diagnosis or clinical decision-making.

## Overview

**MediBot AI** demonstrates how a Multinomial Naive Bayes classifier with Laplace smoothing works under the hood without external ML libraries. Given free-text symptoms, it normalizes tokens and synonyms, computes normalized confidence scores across 8 built-in sample conditions, highlights which symptoms contributed most, and supports uploading a custom CSV (`disease,symptoms`) to retrain live.

> **Live Demo:** [medibot123.streamlit.app](https://medibot123.streamlit.app/)

## Features

- **From-Scratch Naive Bayes (`app.py`)**: Pure-Python multinomial Naive Bayes with Laplace smoothing.
- **Symptom Normalization & Synonym Mapping**: Tokenizes comma/`and`-delimited text and maps common colloquialisms (`flu` → `influenza`, `high temperature` → `fever`, etc.).
- **Confidence Scores & Explainability**: Displays ranked predictions with normalized probabilities and top contributing symptom tokens.
- **Custom CSV Retraining**: Upload your own `disease,symptoms` CSV dataset in the UI to retrain the model on the fly.

## Tech Stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| Data & Math | Python 3 (`math`, `collections`), `pandas`, `numpy` |

## Getting Started

```bash
git clone https://github.com/aswinkj2006/MediBot.git
cd MediBot
pip install streamlit pandas numpy
streamlit run app.py
```

## Project Structure

```text
├── assets/readme/       # README hero SVG
└── app.py               # Streamlit UI, Naive Bayes classifier & symptom extractor
```

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Aswin K J** — [@aswinkj2006](https://github.com/aswinkj2006)
