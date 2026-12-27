"""Demo app. Run from the project root:

streamlit run app/app.py --server.address localhost
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw without a window: Streamlit runs this script outside the main thread

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import plots
from src.data import LEADS, RAW_DIR, load_metadata, load_record
from src.predict import SAMPLES, SAMPLES_DIR, Detector, read_ecg_csv
from src.preprocess import quality_flags

UNITS = {"hr": "bpm", **dict.fromkeys(("sdnn", "rmssd", "qrs", "pr", "qt", "qtc"), "ms")}
LABELS = {
    "hr": "Heart rate",
    "sdnn": "Beat-to-beat variation (SDNN)",
    "rmssd": "Beat-to-beat variation (RMSSD)",
    "qrs": "QRS duration (measures short)",
    "pr": "PR interval",
    "qt": "QT interval",
    "qtc": "QTc (Bazett)",
}


@st.cache_resource
def detector() -> Detector:
    return Detector.load()


@st.cache_data
def metadata() -> pd.DataFrame:
    return load_metadata()[["filename_lr", "strat_fold", "group"]]


def label(name: str) -> str:
    if name in LABELS:
        return LABELS[name]
    lead, kind = name.split("_")
    return f"Lead {lead}: {'height, peak to peak' if kind == 'range' else 'overall size (SD)'}"


def choose_ecg():
    """Return (signal in mV, title), or None while there is nothing to score."""
    sources = ["Example", "Upload a CSV"]
    if (RAW_DIR / "ptbxl_database.csv").exists():
        sources.insert(1, "PTB-XL test record")
    source = st.sidebar.radio("ECG", sources)

    if source == "Example":
        ecg_id = st.sidebar.selectbox("Example", list(SAMPLES), format_func=SAMPLES.get)
        return read_ecg_csv(SAMPLES_DIR / f"{ecg_id}.csv"), f"{SAMPLES[ecg_id]} (ecg_id {ecg_id})"

    if source == "PTB-XL test record":
        records = metadata()
        records = records[records["strat_fold"] == 10]
        ecg_id = st.sidebar.selectbox("ecg_id", records.index)
        signal = load_record(records.loc[ecg_id, "filename_lr"])
        if quality_flags(signal[None])["bad_quality"].item():
            raise ValueError("At least one lead is flat or saturated, so it cannot be scored.")
        return signal, f"ecg_id {ecg_id}, labelled {records.loc[ecg_id, 'group']}"

    st.sidebar.caption(
        f"1,000 rows (10 s at 100 Hz) in mV, with columns {', '.join(LEADS)}. "
        "**Do not upload real patient data:** on a hosted copy, the file is sent to that server."
    )
    file = st.sidebar.file_uploader("CSV file", type="csv")
    return None if file is None else (read_ecg_csv(file), file.name)


st.set_page_config(page_title="ECG anomaly detection", layout="wide")
plots.set_style()
st.title("ECG anomaly detection")
st.warning("Research demonstration only. Not a medical device. Do not use it for patient care.")

try:
    chosen = choose_ecg()
except ValueError as error:
    st.error(str(error))
    st.stop()
if chosen is None:
    st.info("Upload a CSV file in the sidebar to score it.")
    st.stop()

signal, title = chosen
result = detector().predict(signal)

st.subheader(title)
left, middle, right = st.columns(3)
left.metric("Anomaly score", f"{result.score:.2f}")
middle.metric("Alert threshold", f"{result.threshold:.2f}")
right.metric("Result", "Flagged" if result.flagged else "Not flagged")
if result.flagged:
    st.markdown("The score is above the threshold. About 5% of normal ECGs are flagged too.")
else:
    st.markdown(
        "The score is below the threshold. **This does not mean the ECG is normal:** "
        "the model misses more than half of abnormal ECGs."
    )

ecg_tab, features_tab, about_tab = st.tabs(["ECG and error", "Measurements", "About"])

with ecg_tab:
    seconds = st.radio("Show", [5, 10], format_func=lambda s: f"{s} seconds", horizontal=True)
    figure = plots.plot_heatmap(
        result.signal, result.reconstruction, detector().error_scale, "", seconds
    )
    st.pyplot(figure)
    plt.close(figure)
    st.caption(
        "Colour marks where the model's idea of a normal ECG (blue) differs from the recording "
        "(black). It is not a diagnosis. The sharp QRS wave often lights up in normal ECGs, ST "
        "changes are often missed, and the first and last half second should be ignored."
    )

with features_tab:
    found = result.out_of_range
    if found.empty:
        st.write("All measurements are within the range of the central 95% of normal ECGs.")
    else:
        st.write("Measurements outside the central 95% of the normal ECGs used for training:")
        rows = []
        for name, row in found.iterrows():
            digits = 0 if name in UNITS else 2
            rows.append(
                {
                    "Measurement": label(name),
                    "Value": f"{row['value']:.{digits}f}",
                    "Normal range": f"{row['low']:.{digits}f} to {row['high']:.{digits}f}",
                    "Unit": UNITS.get(name, "mV"),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        "Measured automatically. These values are shown for context and do not affect the score."
    )

with about_tab:
    st.markdown(
        """
The model is an autoencoder trained only on normal ECGs. It rebuilds each recording from 32
numbers, and the score is the average squared error.

On 2,107 unseen test recordings it reached an AUROC of 0.78, the same as the patient's age alone.
It caught 41% of abnormal ECGs, with 5.4% false alarms. See `MODEL_CARD.md` for details.

The examples come from PTB-XL (Wagner et al., 2020, CC BY 4.0).
        """
    )
