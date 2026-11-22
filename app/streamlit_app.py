"""Streamlit demo (FR-12, NFR-6). Phase 5.

Run: .venv/Scripts/python.exe -m streamlit run app/streamlit_app.py
     (or: python -m src.pipeline app)

What you write:
    - Pick a record and a model; show score, alert (score > tau), and the heatmap.
    - Load PRECOMPUTED scores, errors and tau from disk so it is fast.
    - "Not a medical device" disclaimer visible on screen.
"""
