"""Anomaly localization heatmaps (FR-10, OBJ-4).

What you write:
    - For AE, VAE, MOMENT: 12 leads stacked, squared error as a colour overlay
      (imshow behind the trace, or pcolormesh).
    - Gallery of 20 abnormal test cases across superclasses for the qualitative review:
      does the high-error region match ST/T (STTC), QRS (CD), Q waves/ST (MI),
      QRS amplitude (HYP)? Target >= 12/20.

Outputs: reports/figures/
"""
