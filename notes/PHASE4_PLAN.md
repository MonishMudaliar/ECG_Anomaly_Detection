# Phase 4 analysis plan

Written on 2026-12-27, **before** any test-fold signal was scored. Nothing below changes after that.

**Models (frozen):** autoencoder seed 0 (bottleneck 32, no noise) and the Isolation Forest, as saved in Phases 2 and 3.

**Main score:** autoencoder MSE. **Secondary:** relative error, Isolation Forest. **Comparator:** age alone.

**Main result:** AUROC, any abnormal vs. strict normal, on fold 10, with a 95% CI from 1,000 resamples of patients.

**Threshold:** split conformal on fold-9 strict normals, alpha = 0.05, one threshold per score. Flag when score > threshold. Report the false-alarm rate on test normals and the sensitivity per class.

**Subgroups:** age bands < 40, 40-59, 60-74, 75+; sex. AUROC, false-alarm rate and sensitivity in each.

**Age as a confounder:** correlation of score and age within normals; AUROC counting only pairs from the same 5-year age band.

**Errors:** missed abnormals by class and by diagnosis; false alarms against noise notes, rhythm and signal size.

**Heatmap review:** 5 single-class test records per class, drawn at random with seed 42. Rule: split each beat into P, QRS and ST-T, divide the error in each part by its median in validation normals, and take the part with the highest ratio. Expected: STTC in ST-T; CD in QRS; HYP in QRS; MI in QRS or ST-T. The same rule is also applied to every single-class test record. A person should still review the 20 heatmaps by eye.

**NORM + another class:** not in the main comparison. Reported separately.

**Known weakness of the calibration set:** fold-9 normals were also used for early stopping and for choosing the bottleneck, so the 5% guarantee is approximate.
