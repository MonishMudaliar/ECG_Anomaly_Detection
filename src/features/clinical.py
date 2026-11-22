"""Clinical features for the Isolation Forest baseline (FR-4).

What you write:
    - Use neurokit2 on lead II (index 1): nk.ecg_peaks for R-peaks, nk.ecg_delineate for waves.
    - Per record: mean HR, SDNN, RMSSD, QRS duration, PR interval, QT interval,
      plus mean / std / range for each of the 12 leads.
    - Only ~10 beats per record, so delineation sometimes fails. Wrap each record in try/except.
    - Missing values: fill with the TRAIN median and add a <feature>_missing indicator column.

Run once and cache; it is slow.
Inputs:  cleaned signals
Outputs: data/processed/features.parquet
"""
