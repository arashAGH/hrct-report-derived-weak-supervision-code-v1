"""Locked 19-schema / 17-active target contract used in the final study."""

TARGET_ORDER_17 = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
    "parenchymal_abnormality",
    "airway_abnormality",
    "attenuation_abnormality",
    "nodular_abnormality",
    "pleural_or_mediastinal_abnormality",
    "extra_pulmonary_report_abnormality",
    "honeycombing",
    "consolidation",
    "bronchiectasis",
    "emphysema",
    "nodule_or_mass",
    "pleural_effusion",
    "lymphadenopathy",
    "atelectasis",
    "mosaic_attenuation",
]

EXCLUDED_SCHEMA_TARGETS = ["traction_bronchiectasis", "tree_in_bud"]
PRIMARY_TARGETS = ["ground_glass_opacity", "reticulation_or_fibrosis"]
CHECKPOINT_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
    "parenchymal_abnormality",
    "bronchiectasis",
]
MASKED_BCE_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
    "parenchymal_abnormality",
    "honeycombing",
    "consolidation",
    "bronchiectasis",
    "emphysema",
    "nodule_or_mass",
    "pleural_effusion",
    "atelectasis",
]
NNPU_TARGETS = [
    "airway_abnormality",
    "attenuation_abnormality",
    "nodular_abnormality",
    "pleural_or_mediastinal_abnormality",
    "extra_pulmonary_report_abnormality",
    "lymphadenopathy",
    "mosaic_attenuation",
]

assert len(TARGET_ORDER_17) == 17
assert len(MASKED_BCE_TARGETS) == 10
assert len(NNPU_TARGETS) == 7
assert not set(MASKED_BCE_TARGETS) & set(NNPU_TARGETS)
assert set(MASKED_BCE_TARGETS) | set(NNPU_TARGETS) == set(TARGET_ORDER_17)
