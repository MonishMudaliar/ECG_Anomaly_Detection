"""Tests for src/data/labels.py (Phase 1).

- No patient_id appears in more than one split (train / val / test).
- Strict normals have exactly the superclass set {"NORM"}.
- Fold 10 cannot be loaded without final=True.
"""
