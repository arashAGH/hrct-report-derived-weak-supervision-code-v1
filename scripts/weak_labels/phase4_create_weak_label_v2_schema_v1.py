#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
from datetime import datetime, timezone
import json
import re

import pandas as pd


PHASE4 = Path(
    str(phase4_root())
)

WEAK_ROOT = (
    PHASE4
    / "03_weak_label_v2"
)

CONFIG_DIR = (
    WEAK_ROOT
    / "configs"
)

AUDIT_DIR = (
    WEAK_ROOT
    / "audits"
)

CONFIG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

AUDIT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


SCHEMA_OUTPUT = (
    CONFIG_DIR
    / "weak_label_v2_schema_17_v1.json"
)

TERM_INVENTORY_OUTPUT = (
    AUDIT_DIR
    / "weak_label_v2_term_inventory_v1.csv"
)

SUMMARY_OUTPUT = (
    AUDIT_DIR
    / "weak_label_v2_schema_summary_v1.json"
)


ACTIVE_TARGETS = [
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


EXCLUDED_TARGETS = [
    "traction_bronchiectasis",
    "tree_in_bud",
]


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def normalize_term(term):
    term = str(term).strip().lower()

    term = term.replace(
        "–",
        "-",
    ).replace(
        "—",
        "-",
    )

    term = re.sub(
        r"\s+",
        " ",
        term,
    )

    return term


def target(
    display_name,
    target_type,
    direct_terms,
    parent_groups=None,
    description="",
):
    return {
        "display_name": display_name,
        "target_type": target_type,
        "description": description,
        "direct_terms": direct_terms,
        "parent_groups": (
            parent_groups
            if parent_groups
            else []
        ),
    }


def main():
    print()
    print("=" * 78)
    print(
        " Phase 4 Weak Label v2 Schema Builder v1"
    )
    print("=" * 78)

    targets = {
        "ground_glass_opacity": target(
            display_name=(
                "Ground-glass opacity"
            ),
            target_type="finding",
            parent_groups=[
                "parenchymal_abnormality",
            ],
            description=(
                "Explicit ground-glass opacity "
                "or accepted spelling variants."
            ),
            direct_terms=[
                "ggo",
                "ground glass",
                "ground-glass",
                "ground glass opacity",
                "ground-glass opacity",
                "ground glass opacities",
                "ground-glass opacities",
                "groundglass opacity",
                "groundglass opacities",
                "ground glass density",
                "ground-glass density",
                "شیشه مات",
                "نمای شیشه مات",
                "کدورت شیشه مات",
                "گراند گلس",
                "گراندگلس",
                "گراند گلاس",
            ],
        ),

        "reticulation_or_fibrosis": target(
            display_name=(
                "Reticulation or fibrosis"
            ),
            target_type="finding",
            parent_groups=[
                "parenchymal_abnormality",
            ],
            description=(
                "Reticular, septal-thickening "
                "or fibrotic parenchymal findings."
            ),
            direct_terms=[
                "reticulation",
                "reticulations",
                "reticular opacity",
                "reticular opacities",
                "reticular pattern",
                "fibrosis",
                "fibrotic",
                "fibrotic change",
                "fibrotic changes",
                "pulmonary fibrosis",
                "interstitial fibrosis",
                "subpleural fibrosis",
                "subpleural fibrotic changes",
                "fibrotic band",
                "fibrotic bands",
                "fibrotic streak",
                "fibrotic streaks",
                "interstitial thickening",
                "septal thickening",
                "interlobular septal thickening",
                "intralobular septal thickening",
                "subpleural reticulation",
                "architectural distortion",
                "فیبروز",
                "فیبروتیک",
                "تغییرات فیبروتیک",
                "رتیکولاسیون",
                "رتیکولار",
                "ضخیم شدگی سپتا",
                "ضخیم شدن سپتا",
                "درگیری بینابینی",
            ],
        ),

        "honeycombing": target(
            display_name="Honeycombing",
            target_type="finding",
            parent_groups=[
                "parenchymal_abnormality",
            ],
            description=(
                "Explicit honeycombing pattern."
            ),
            direct_terms=[
                "honeycombing",
                "honey-combing",
                "honey combing",
                "honeycomb",
                "honeycomb cyst",
                "honeycomb cysts",
                "لانه زنبوری",
                "نمای لانه زنبوری",
                "هانیکامب",
                "هانی کامب",
            ],
        ),

        "consolidation": target(
            display_name="Consolidation",
            target_type="finding",
            parent_groups=[
                "parenchymal_abnormality",
            ],
            description=(
                "Explicit consolidation or "
                "air-space/alveolar opacity."
            ),
            direct_terms=[
                "consolidation",
                "consolidations",
                "consolidative",
                "consolidative opacity",
                "consolidative opacities",
                "air space opacity",
                "air-space opacity",
                "airspace opacity",
                "air space opacities",
                "air-space opacities",
                "airspace opacities",
                "alveolar opacity",
                "alveolar opacities",
                "کانسالیدیشن",
                "کنسالیدیشن",
                "کدورت آلوئولار",
                "کدورت تراکمی",
                "تراکم ریوی",
            ],
        ),

        "bronchiectasis": target(
            display_name="Bronchiectasis",
            target_type="finding",
            parent_groups=[
                "airway_abnormality",
            ],
            description=(
                "Only explicit bronchiectasis or "
                "bronchiolectasis terminology. "
                "Generic bronchial dilatation alone "
                "does not activate this target."
            ),
            direct_terms=[
                "bronchiectasis",
                "bronchiectasia",
                "bronchiolectasis",
                "traction bronchiectasis",
                "traction bronchiolectasis",
                "cylindrical bronchiectasis",
                "cystic bronchiectasis",
                "varicose bronchiectasis",
                "برونشکتازی",
                "برونکوکتازی",
                "برونشکتازی کششی",
                "برونکوکتازی کششی",
            ],
        ),

        "emphysema": target(
            display_name="Emphysema",
            target_type="finding",
            parent_groups=[
                "attenuation_abnormality",
            ],
            description=(
                "Only explicit emphysema terminology. "
                "Hyperlucency, overinflation or "
                "hyperinflation alone do not activate "
                "the emphysema target."
            ),
            direct_terms=[
                "emphysema",
                "emphysematous",
                "emphysematous change",
                "emphysematous changes",
                "centrilobular emphysema",
                "paraseptal emphysema",
                "panlobular emphysema",
                "bullous emphysema",
                "امفیزم",
                "آمفیزم",
                "امفیزماتوز",
            ],
        ),

        "nodule_or_mass": target(
            display_name="Nodule or mass",
            target_type="finding",
            parent_groups=[
                "nodular_abnormality",
            ],
            description=(
                "Pulmonary nodule, nodularity, "
                "mass or mass lesion."
            ),
            direct_terms=[
                "nodule",
                "nodules",
                "nodular",
                "nodularity",
                "pulmonary nodule",
                "pulmonary nodules",
                "lung nodule",
                "lung nodules",
                "nodular opacity",
                "nodular opacities",
                "mass",
                "masses",
                "mass lesion",
                "mass lesions",
                "pulmonary mass",
                "lung mass",
                "ندول",
                "ندولار",
                "نودول",
                "توده",
                "ماس",
                "ضایعه ندولار",
                "ضایعه توده ای",
            ],
        ),

        "pleural_effusion": target(
            display_name="Pleural effusion",
            target_type="finding",
            parent_groups=[
                "pleural_or_mediastinal_abnormality",
            ],
            description=(
                "Explicit pleural fluid or effusion."
            ),
            direct_terms=[
                "pleural effusion",
                "pleural effusions",
                "pleural fluid",
                "fluid in pleural space",
                "fluid in the pleural space",
                "افیوژن پلور",
                "افیوژن پلورال",
                "مایع پلور",
                "مایع پلورال",
                "تجمع مایع پلور",
            ],
        ),

        "lymphadenopathy": target(
            display_name="Lymphadenopathy",
            target_type="finding",
            parent_groups=[
                "pleural_or_mediastinal_abnormality",
            ],
            description=(
                "Explicit lymphadenopathy or "
                "pathologic/enlarged lymph nodes."
            ),
            direct_terms=[
                "lymphadenopathy",
                "adenopathy",
                "mediastinal lymphadenopathy",
                "hilar lymphadenopathy",
                "enlarged lymph node",
                "enlarged lymph nodes",
                "pathologic lymph node",
                "pathological lymph node",
                "pathologic lymph nodes",
                "pathological lymph nodes",
                "لنفادنوپاتی",
                "غدد لنفاوی بزرگ شده",
                "لنف نود بزرگ شده",
                "لنف‌نود بزرگ شده",
            ],
        ),

        "atelectasis": target(
            display_name="Atelectasis",
            target_type="finding",
            parent_groups=[
                "parenchymal_abnormality",
            ],
            description=(
                "Explicit atelectasis, collapse "
                "or volume-loss finding."
            ),
            direct_terms=[
                "atelectasis",
                "subsegmental atelectasis",
                "segmental atelectasis",
                "linear atelectasis",
                "plate-like atelectasis",
                "discoid atelectasis",
                "lung collapse",
                "lobar collapse",
                "segmental collapse",
                "volume loss",
                "آتِلکتازی",
                "اتلکتازی",
                "کلاپس ریوی",
                "کاهش حجم",
            ],
        ),

        "mosaic_attenuation": target(
            display_name="Mosaic attenuation",
            target_type="finding",
            parent_groups=[
                "attenuation_abnormality",
            ],
            description=(
                "Explicit mosaic attenuation, "
                "mosaic perfusion or air trapping."
            ),
            direct_terms=[
                "mosaic attenuation",
                "mosaic attenuations",
                "mosaic perfusion",
                "mosaic pattern",
                "air trapping",
                "air-trapping",
                "air trap",
                "موزاییک",
                "موزائیک",
                "الگوی موزاییک",
                "ایر ترپینگ",
                "گیر افتادن هوا",
            ],
        ),

        "parenchymal_abnormality": target(
            display_name=(
                "Parenchymal abnormality"
            ),
            target_type="group",
            description=(
                "Derived from child parenchymal "
                "findings or direct broader "
                "parenchymal abnormality terms."
            ),
            direct_terms=[
                "parenchymal abnormality",
                "parenchymal abnormalities",
                "parenchymal disease",
                "lung parenchymal disease",
                "interstitial lung disease",
                "interstitial pulmonary disease",
                "air space disease",
                "air-space disease",
                "pulmonary infiltrate",
                "pulmonary infiltrates",
                "lung infiltrate",
                "lung infiltrates",
                "pulmonary edema",
                "pulmonary oedema",
                "cystic lung disease",
                "بیماری پارانشیم ریه",
                "درگیری پارانشیم",
                "بیماری بینابینی ریه",
                "ادم ریوی",
            ],
        ),

        "airway_abnormality": target(
            display_name="Airway abnormality",
            target_type="group",
            description=(
                "Derived from bronchiectasis or "
                "direct airway/bronchiolar findings."
            ),
            direct_terms=[
                "airway abnormality",
                "airway disease",
                "small airway disease",
                "small air way disease",
                "large airway disease",
                "bronchial wall thickening",
                "bronchial walls thickening",
                "bronchiolar wall thickening",
                "bronchiolitis",
                "bronchiolar disease",
                "bronchial dilatation",
                "bronchial dilation",
                "dilatation of small bronchi",
                "dilatation nearby bronchial tree",
                "dilatation of nearby bronchial tree",
                "bronchial tree dilatation",
                "bronchial tree dilation",
                "بیماری راه هوایی",
                "ضخیم شدگی دیواره برونش",
                "برونشیولیت",
                "اتساع برونش",
                "اتساع برونشی",
            ],
        ),

        "attenuation_abnormality": target(
            display_name=(
                "Attenuation abnormality"
            ),
            target_type="group",
            description=(
                "Derived from emphysema or mosaic "
                "attenuation, or direct abnormal "
                "attenuation/hyperlucency findings."
            ),
            direct_terms=[
                "attenuation abnormality",
                "abnormal attenuation",
                "hyperlucency",
                "hyperlucent",
                "diffuse hyperlucency",
                "diffused hyperlucency",
                "overinflation",
                "hyperinflation",
                "hyperinflated lung",
                "hyperinflated lungs",
                "کاهش دانسیته ریه",
                "هایپرلوسنسی",
                "پرهوایی ریه",
            ],
        ),

        "nodular_abnormality": target(
            display_name="Nodular abnormality",
            target_type="group",
            description=(
                "Derived primarily from "
                "nodule_or_mass."
            ),
            direct_terms=[
                "nodular abnormality",
                "nodular abnormalities",
                "nodular disease",
                "multiple pulmonary nodules",
                "multiple lung nodules",
                "درگیری ندولار",
                "ضایعات ندولار",
            ],
        ),

        "pleural_or_mediastinal_abnormality": target(
            display_name=(
                "Pleural or mediastinal abnormality"
            ),
            target_type="group",
            description=(
                "Derived from pleural effusion or "
                "lymphadenopathy, or broader pleural "
                "and mediastinal findings."
            ),
            direct_terms=[
                "pleural abnormality",
                "pleural abnormalities",
                "pleural thickening",
                "pleural plaque",
                "pleural plaques",
                "pneumothorax",
                "hydropneumothorax",
                "mediastinal abnormality",
                "mediastinal mass",
                "hilar mass",
                "pericardial effusion",
                "pericardial thickening",
                "ضخیم شدگی پلور",
                "پلاک پلور",
                "پنوموتوراکس",
                "توده مدیاستن",
                "افیوژن پریکارد",
            ],
        ),

        "extra_pulmonary_report_abnormality": target(
            display_name=(
                "Extra-pulmonary report abnormality"
            ),
            target_type="group",
            description=(
                "Incidental or extra-pulmonary "
                "abnormality documented in the report."
            ),
            direct_terms=[
                "cardiomegaly",
                "enlarged heart",
                "increased cardiothoracic ratio",
                "coronary artery calcification",
                "coronary calcification",
                "aortic calcification",
                "aortic aneurysm",
                "hiatal hernia",
                "thyroid nodule",
                "thyroid lesion",
                "liver lesion",
                "hepatic lesion",
                "hypodense liver lesion",
                "hypodense lesions of liver",
                "splenomegaly",
                "hepatomegaly",
                "renal cyst",
                "kidney cyst",
                "adrenal mass",
                "adrenal lesion",
                "vertebral fracture",
                "rib fracture",
                "bone lesion",
                "skeletal lesion",
                "lipomatosis",
                "کاردیومگالی",
                "کلسیفیکاسیون کرونر",
                "فتق هیاتال",
                "ندول تیروئید",
                "ضایعه کبد",
                "اسپلنومگالی",
                "هپاتومگالی",
                "کیست کلیه",
            ],
        ),
    }

    hierarchy = {
        "parenchymal_abnormality": [
            "ground_glass_opacity",
            "reticulation_or_fibrosis",
            "honeycombing",
            "consolidation",
            "atelectasis",
        ],
        "airway_abnormality": [
            "bronchiectasis",
        ],
        "attenuation_abnormality": [
            "emphysema",
            "mosaic_attenuation",
        ],
        "nodular_abnormality": [
            "nodule_or_mass",
        ],
        "pleural_or_mediastinal_abnormality": [
            "pleural_effusion",
            "lymphadenopathy",
        ],
        "extra_pulmonary_report_abnormality": [],
    }

    status_policy = {
        "status_values": [
            "present",
            "absent",
            "uncertain",
            "not_mentioned",
            "conflict",
        ],
        "present": (
            "The finding is explicitly described."
        ),
        "absent": (
            "The finding is explicitly negated."
        ),
        "uncertain": (
            "The existence of the finding itself "
            "is uncertain."
        ),
        "not_mentioned": (
            "No usable evidence was found."
        ),
        "conflict": (
            "Positive and negative evidence remain "
            "unresolved after scoped analysis."
        ),
        "not_mentioned_target_mask": 0,
        "uncertain_default_target_mask": 0,
        "conflict_default_target_mask": 0,
        "calibrated_probability": (
            "Not assigned in the deterministic "
            "evidence-extraction stage."
        ),
    }

    negation_cues = [
        "no",
        "no evidence of",
        "without",
        "absent",
        "absence of",
        "not seen",
        "not identified",
        "not detected",
        "was not seen",
        "were not seen",
        "is not seen",
        "are not seen",
        "negative for",
        "free of",
        "neither",
        "nor",
        "lack of",
        "there is not",
        "there are no",
        "rule out",
        "ruled out",
    ]

    uncertainty_cues = [
        "possible",
        "possibly",
        "may represent",
        "may be",
        "might represent",
        "might be",
        "could represent",
        "could be",
        "suggestive of",
        "suspicious for",
        "cannot exclude",
        "cannot be excluded",
        "indeterminate",
        "questionable",
        "probable",
        "likely",
    ]

    diagnostic_boilerplate_patterns = [
        "no evidence of covid-19 pneumonia",
        "no characteristic sign of covid-19 pneumonia",
        "findings are typical for covid-19 pneumonia",
        "findings may be due to early stage",
        "correlation with clinical and other lab tests",
        "correlation with clinical and laboratory tests",
        "pcr is recommended",
        "based on the dutch association for radiology",
        "radiological society of north america",
        "radiological society of the north america",
        "co-rads",
        "stage : progressive",
        "stage :progressive",
        "stage : early-initial",
        "stage :early-initial",
        "stage : absorptive",
        "stage :absorptive",
    ]

    semantic_safeguards = {
        "hyperlucency_or_overinflation": {
            "maps_to": [
                "attenuation_abnormality",
            ],
            "does_not_map_to_without_explicit_term": [
                "emphysema",
            ],
            "reason": (
                "Hyperlucency and overinflation can "
                "reflect small-airway disease and do "
                "not independently prove emphysema."
            ),
        },
        "generic_bronchial_dilatation": {
            "maps_to": [
                "airway_abnormality",
            ],
            "does_not_map_to_without_explicit_term": [
                "bronchiectasis",
            ],
            "reason": (
                "Generic bronchial dilatation is not "
                "treated as explicit bronchiectasis."
            ),
        },
        "covid_diagnostic_negation": {
            "does_not_negate": [
                "ground_glass_opacity",
                "reticulation_or_fibrosis",
                "consolidation",
                "parenchymal_abnormality",
            ],
            "reason": (
                "Negation of COVID diagnosis is not "
                "negation of individual imaging findings."
            ),
        },
        "diagnostic_uncertainty": {
            "policy": (
                "Uncertainty about disease etiology "
                "does not make an explicitly described "
                "imaging finding uncertain."
            ),
            "example": (
                "GGO may be due to COVID: "
                "GGO is present; COVID etiology is uncertain."
            ),
        },
    }

    schema = {
        "schema_name": (
            "phase4_weak_label_v2_schema_17"
        ),
        "version": "v1",
        "generated_utc": utc_now(),
        "purpose": (
            "Auditable extraction of 17 structured "
            "report-derived targets from expert-approved "
            "HRCT radiology reports."
        ),
        "ground_truth_definition": (
            "The radiology report is expert-approved. "
            "This pipeline validates the deterministic "
            "conversion from report text to structured labels."
        ),
        "active_target_order": (
            ACTIVE_TARGETS
        ),
        "excluded_targets": (
            EXCLUDED_TARGETS
        ),
        "targets": targets,
        "hierarchy": hierarchy,
        "status_policy": status_policy,
        "negation_cues": negation_cues,
        "uncertainty_cues": uncertainty_cues,
        "diagnostic_boilerplate_patterns": (
            diagnostic_boilerplate_patterns
        ),
        "semantic_safeguards": (
            semantic_safeguards
        ),
    }

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    issues = []

    if len(
        ACTIVE_TARGETS
    ) != 17:
        issues.append(
            f"active_target_count={len(ACTIVE_TARGETS)}"
        )

    if len(
        set(
            ACTIVE_TARGETS
        )
    ) != len(
        ACTIVE_TARGETS
    ):
        issues.append(
            "duplicate_active_targets"
        )

    if set(
        ACTIVE_TARGETS
    ) != set(
        targets.keys()
    ):
        missing = sorted(
            set(
                ACTIVE_TARGETS
            )
            - set(
                targets.keys()
            )
        )

        extra = sorted(
            set(
                targets.keys()
            )
            - set(
                ACTIVE_TARGETS
            )
        )

        issues.append(
            f"target_key_mismatch:"
            f"missing={missing},extra={extra}"
        )

    for excluded_target in (
        EXCLUDED_TARGETS
    ):
        if excluded_target in targets:
            issues.append(
                f"excluded_target_present:"
                f"{excluded_target}"
            )

    for parent, children in (
        hierarchy.items()
    ):
        if parent not in targets:
            issues.append(
                f"unknown_parent:{parent}"
            )

        for child in children:
            if child not in targets:
                issues.append(
                    f"unknown_child:{parent}->{child}"
                )

    term_rows = []
    global_term_map = {}

    for target_name in (
        ACTIVE_TARGETS
    ):
        target_data = targets[
            target_name
        ]

        terms = target_data[
            "direct_terms"
        ]

        normalized_terms = [
            normalize_term(
                term
            )
            for term in terms
        ]

        if not normalized_terms:
            issues.append(
                f"no_terms:{target_name}"
            )

        if len(
            normalized_terms
        ) != len(
            set(
                normalized_terms
            )
        ):
            issues.append(
                f"duplicate_terms_within_target:"
                f"{target_name}"
            )

        for term, normalized_term in zip(
            terms,
            normalized_terms,
        ):
            term_rows.append(
                {
                    "target": target_name,
                    "target_type": (
                        target_data[
                            "target_type"
                        ]
                    ),
                    "term": term,
                    "normalized_term": (
                        normalized_term
                    ),
                }
            )

            global_term_map.setdefault(
                normalized_term,
                [],
            ).append(
                target_name
            )

    cross_target_collisions = {
        term: sorted(
            set(
                target_names
            )
        )
        for term, target_names
        in global_term_map.items()
        if len(
            set(
                target_names
            )
        ) > 1
    }

    # Parent/child overlap is not automatically an error,
    # but is recorded for review.
    term_inventory_df = pd.DataFrame(
        term_rows
    )

    term_inventory_df[
        "cross_target_collision"
    ] = term_inventory_df[
        "normalized_term"
    ].map(
        lambda value: (
            "|".join(
                cross_target_collisions.get(
                    value,
                    [],
                )
            )
        )
    )

    term_inventory_df.to_csv(
        TERM_INVENTORY_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    status = (
        "PASSED"
        if not issues
        else "FAILED"
    )

    schema[
        "validation"
    ] = {
        "status": status,
        "issues": issues,
        "active_target_count": len(
            ACTIVE_TARGETS
        ),
        "term_count": int(
            len(
                term_inventory_df
            )
        ),
        "cross_target_term_collision_count": int(
            len(
                cross_target_collisions
            )
        ),
        "cross_target_term_collisions": (
            cross_target_collisions
        ),
    }

    SCHEMA_OUTPUT.write_text(
        json.dumps(
            schema,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = {
        "version": "v1",
        "generated_utc": utc_now(),
        "status": status,
        "active_targets": (
            ACTIVE_TARGETS
        ),
        "active_target_count": int(
            len(
                ACTIVE_TARGETS
            )
        ),
        "excluded_targets": (
            EXCLUDED_TARGETS
        ),
        "finding_targets": int(
            sum(
                targets[target_name][
                    "target_type"
                ]
                == "finding"
                for target_name
                in ACTIVE_TARGETS
            )
        ),
        "group_targets": int(
            sum(
                targets[target_name][
                    "target_type"
                ]
                == "group"
                for target_name
                in ACTIVE_TARGETS
            )
        ),
        "term_count": int(
            len(
                term_inventory_df
            )
        ),
        "cross_target_term_collision_count": int(
            len(
                cross_target_collisions
            )
        ),
        "issues": issues,
        "outputs": {
            "schema": str(
                SCHEMA_OUTPUT
            ),
            "term_inventory": str(
                TERM_INVENTORY_OUTPUT
            ),
        },
    }

    SUMMARY_OUTPUT.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 78)
    print(
        " Phase 4 Weak Label v2 Schema Summary"
    )
    print("=" * 78)
    print(
        f"Validation status             : "
        f"{status}"
    )
    print(
        f"Active targets                : "
        f"{len(ACTIVE_TARGETS)}"
    )
    print(
        f"Finding-level targets         : "
        f"{summary['finding_targets']}"
    )
    print(
        f"Group-level targets           : "
        f"{summary['group_targets']}"
    )
    print(
        f"Excluded targets              : "
        f"{EXCLUDED_TARGETS}"
    )
    print(
        f"Total direct terms            : "
        f"{len(term_inventory_df)}"
    )
    print(
        f"Cross-target term collisions  : "
        f"{len(cross_target_collisions)}"
    )

    if issues:
        print()
        print(
            "Schema issues:"
        )

        for issue in issues:
            print(
                f"  - {issue}"
            )

    print()
    print(
        f"Schema        : "
        f"{SCHEMA_OUTPUT}"
    )
    print(
        f"Term inventory: "
        f"{TERM_INVENTORY_OUTPUT}"
    )
    print(
        f"Summary       : "
        f"{SUMMARY_OUTPUT}"
    )
    print("=" * 78)

    if status != "PASSED":
        raise RuntimeError(
            "Weak Label v2 schema validation failed."
        )

    print()
    print(
        "Phase 4 Weak Label v2 schema "
        "was created successfully."
    )


if __name__ == "__main__":
    main()
