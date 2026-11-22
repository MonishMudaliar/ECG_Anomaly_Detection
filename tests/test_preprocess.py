"""Tests for src/data/preprocess.py (Phase 1).

- Output shape equals input shape.
- No NaNs in the output.
- After normalization: train mean ~ 0 and std ~ 1 per lead.
- A pure 0.1 Hz sine wave is strongly attenuated by the band-pass filter.
"""
