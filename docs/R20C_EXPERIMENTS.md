# R20C count-matched supervision extension

This extension documents the later five-arm experiment, distinct from the historical 2.5D/3D benchmark and original marginal-PU training code.

- Original RF supervision (M0): 800 positive, 543 negative, 50 masked.
- Semantic retention (M1): 91 retained old positives and 7 newly activated positives.
- Count-matched controls (M2): select 91 of 800 old positives using SHA-256 ranking with seeds 73101, 73102, 73103; add the same seven newly activated positives. All 543 negatives and other 16 outputs stay fixed.
- Each reduced arm has 98 positive, 543 negative and 752 masked RF labels. A masked control is artificial training supervision, not a new report assertion.
- Five models share the initialisation, training seed and schedule; epoch 12 is fixed.
- The auxiliary PU loss uses a disjoint residual unlabelled pool. The working prior is min(0.95, r/0.75), with r the Laplace-smoothed labelled-positive fraction. The residual risk is distinct from the original marginal-PU formula.
- M1 is compared with the arithmetic mean of three M2 metric values, not an ensemble. Thresholds are model-specific and validation-derived.
- The code in src/hrct_public/r20c_supervision.py is a portable extraction of the objective and selection rule, not a replacement for the complete historical training workflow. Full reruns require authorised local clinical inputs and the original experiment contracts.
- Report agreement and recorded image assessments are distinct references. The targeted sample and development sample are not independent population-representative clinical validation.
- No medical data, private linkage, individual predictions or model weights are distributed by this extension.
