"""
Curated biological registry mapping user-friendly (hormone, phenotype, sex)
queries to:
  - Hormone Cell Atlas (HCA / hormone2cell) canonical identifiers
  - Biosynthesis, carrier, and receptor gene panels
  - Phenotype-relevant target organs & cell-type filters
  - Built-in GWAS / cached MR cohort mappings
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd


@dataclass(frozen=True)
class HormoneSpec:
    """Canonical specification for a hormone or endocrine fraction."""

    key: str                         # CLI canonical key (e.g., "bioavailable_testosterone")
    display_name: str                # Human-readable label (British English)
    short_name: str                  # Compact plot label
    htc_hormone: str                 # Exact `Hormone` string in Hormone Cell Atlas HTC table
    receptor_genes: Tuple[str, ...]  # Primary nuclear / GPCR receptor gene(s)
    synthesis_genes: Tuple[str, ...] # Core biosynthetic pathway genes
    primary_source_tissues: Tuple[str, ...]
    mr_exposure_names: Dict[str, str] = field(default_factory=dict)  # sex -> exposure label in MR cache
    mr_exp_tag: Optional[str] = None                                 # tag in MRlap cache
    comparator_hormones: Tuple[str, ...] = ()                        # related fractions for forest panel
    aliases: Tuple[str, ...] = ()


@dataclass(frozen=True)
class PhenotypeSpec:
    """Canonical specification for a clinical phenotype / trait."""

    key: str
    display_name: str
    short_name: str
    target_tissues: Tuple[str, ...]       # Primary anatomical target organs in HCA
    neuron_only_brain: bool = False       # Restrict brain cell-type ranking to neurons
    outcome_cache_names: Tuple[str, ...] = ()
    ukb_out_tag_by_sex: Dict[str, str] = field(default_factory=dict)
    finngen_prevalence: Optional[float] = None
    ag2_trait_group: Optional[str] = None
    aliases: Tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Built-in hormone specifications (153 HCA hormones are also dynamically
# supported even if not listed in this curated enriched table!)
# ---------------------------------------------------------------------------
HORMONE_CATALOG: Dict[str, HormoneSpec] = {
    "bioavailable_testosterone": HormoneSpec(
        key="bioavailable_testosterone",
        display_name="Bioavailable testosterone",
        short_name="Bioavailable T",
        htc_hormone="testosterone",
        receptor_genes=("AR",),
        synthesis_genes=("STAR", "CYP11A1", "CYP17A1", "CYB5A", "HSD3B2", "SULT2A1"),
        primary_source_tissues=("Ovary", "AdrenalGland"),
        mr_exposure_names={
            "female": "Bioavailable T (F)",
            "male": "Bioavailable T (M)",
            "both": "Bioavailable T (Combined)",
        },
        mr_exp_tag="BioT",
        comparator_hormones=("total_testosterone", "shbg"),
        aliases=("bio_t", "biot", "bioavailable_t", "free_testosterone", "testosterone", "t"),
    ),
    "total_testosterone": HormoneSpec(
        key="total_testosterone",
        display_name="Total testosterone",
        short_name="Total T",
        htc_hormone="testosterone",
        receptor_genes=("AR",),
        synthesis_genes=("STAR", "CYP11A1", "CYP17A1", "CYB5A", "HSD3B2", "SULT2A1"),
        primary_source_tissues=("Ovary", "AdrenalGland"),
        mr_exposure_names={
            "female": "Total T (F)",
            "male": "Total T (M)",
            "both": "Total T (Combined)",
        },
        mr_exp_tag="TotalT",
        comparator_hormones=("bioavailable_testosterone", "shbg"),
        aliases=("total_t", "totalt", "tt"),
    ),
    "shbg": HormoneSpec(
        key="shbg",
        display_name="SHBG",
        short_name="SHBG",
        htc_hormone="testosterone",
        receptor_genes=("AR", "ESR1"),
        synthesis_genes=("SHBG", "HNF4A", "STAR", "CYP17A1"),
        primary_source_tissues=("Liver", "Ovary", "AdrenalGland"),
        mr_exposure_names={"female": "SHBG (F)"},
        mr_exp_tag="SHBG",
        comparator_hormones=("bioavailable_testosterone", "total_testosterone"),
        aliases=("sex_hormone_binding_globulin",),
    ),
    "estradiol": HormoneSpec(
        key="estradiol",
        display_name="Oestradiol (17\u03b2-E2)",
        short_name="Oestradiol",
        htc_hormone="estradiol_17beta",
        receptor_genes=("ESR1", "ESR2", "GPER1"),
        synthesis_genes=("STAR", "CYP11A1", "CYP17A1", "HSD3B2", "CYP19A1", "HSD17B1"),
        primary_source_tissues=("Ovary", "Adipose", "AdrenalGland"),
        aliases=("oestradiol", "e2", "estradiol_17beta", "estrogen", "oestrogen", "estrogens"),
    ),
    "progesterone": HormoneSpec(
        key="progesterone",
        display_name="Progesterone",
        short_name="Progesterone",
        htc_hormone="progesterone",
        receptor_genes=("PGR", "PAQR7", "PAQR8"),
        synthesis_genes=("STAR", "CYP11A1", "HSD3B2"),
        primary_source_tissues=("Ovary", "AdrenalGland"),
        aliases=("p4", "progestogen"),
    ),
    "cortisol": HormoneSpec(
        key="cortisol",
        display_name="Cortisol",
        short_name="Cortisol",
        htc_hormone="cortisol",
        receptor_genes=("NR3C1", "NR3C2"),
        synthesis_genes=("STAR", "CYP11A1", "CYP17A1", "HSD3B2", "CYP21A2", "CYP11B1"),
        primary_source_tissues=("AdrenalGland",),
        aliases=("glucocorticoid", "hydrocortisone"),
    ),
    "aldosterone": HormoneSpec(
        key="aldosterone",
        display_name="Aldosterone",
        short_name="Aldosterone",
        htc_hormone="aldosterone",
        receptor_genes=("NR3C2",),
        synthesis_genes=("STAR", "CYP11A1", "HSD3B2", "CYP21A2", "CYP11B2"),
        primary_source_tissues=("AdrenalGland",),
        aliases=("mineralocorticoid",),
    ),
    "vitamin_d": HormoneSpec(
        key="vitamin_d",
        display_name="Vitamin D (calcitriol)",
        short_name="Vitamin D",
        htc_hormone="vitamin_d",
        receptor_genes=("VDR",),
        synthesis_genes=("CYP2R1", "CYP27B1", "CYP24A1", "GC"),
        primary_source_tissues=("Skin", "Liver", "Kidney"),
        aliases=("vit_d", "vitamind", "calcitriol", "25ohd"),
    ),
    "thyroid_hormone": HormoneSpec(
        key="thyroid_hormone",
        display_name="Thyroid hormone (T3/T4)",
        short_name="Thyroid (T3/T4)",
        htc_hormone="thyroid_hormone",
        receptor_genes=("THRA", "THRB"),
        synthesis_genes=("TG", "TPO", "TSHR", "DIO1", "DIO2", "SLC5A5"),
        primary_source_tissues=("Thyroid",),
        aliases=("thyroid", "t3", "t4", "ft4", "thyroxine"),
    ),
    "melatonin": HormoneSpec(
        key="melatonin",
        display_name="Melatonin",
        short_name="Melatonin",
        htc_hormone="melatonin",
        receptor_genes=("MTNR1A", "MTNR1B"),
        synthesis_genes=("TPH1", "AANAT", "ASMT"),
        primary_source_tissues=("Hypothalamus", "Retina"),
        aliases=("mel",),
    ),
    "prolactin": HormoneSpec(
        key="prolactin",
        display_name="Prolactin",
        short_name="Prolactin",
        htc_hormone="prolactin",
        receptor_genes=("PRLR",),
        synthesis_genes=("PRL", "POU1F1"),
        primary_source_tissues=("Pituitary",),
        aliases=("prl",),
    ),
    "insulin": HormoneSpec(
        key="insulin",
        display_name="Insulin",
        short_name="Insulin",
        htc_hormone="insulin",
        receptor_genes=("INSR",),
        synthesis_genes=("INS", "PCSK1", "PCSK2", "SLC30A8"),
        primary_source_tissues=("Pancreas",),
        aliases=("ins",),
    ),
    "leptin": HormoneSpec(
        key="leptin",
        display_name="Leptin",
        short_name="Leptin",
        htc_hormone="leptin",
        receptor_genes=("LEPR",),
        synthesis_genes=("LEP",),
        primary_source_tissues=("Adipose",),
        aliases=("lep",),
    ),
    "oxytocin": HormoneSpec(
        key="oxytocin",
        display_name="Oxytocin",
        short_name="Oxytocin",
        htc_hormone="oxytocin",
        receptor_genes=("OXTR",),
        synthesis_genes=("OXT", "PCSK1"),
        primary_source_tissues=("Hypothalamus", "Pituitary"),
        aliases=("oxt",),
    ),
}

PHENOTYPE_CATALOG: Dict[str, PhenotypeSpec] = {
    "insomnia": PhenotypeSpec(
        key="insomnia",
        display_name="Insomnia / sleep continuity",
        short_name="Insomnia",
        target_tissues=("Hypothalamus", "CerebralCortex"),
        neuron_only_brain=True,
        outcome_cache_names=("FinnGen R13 Insomnia", "FinnGen R12 Insomnia"),
        ukb_out_tag_by_sex={"female": "UKB_Female", "male": "UKB_Male", "both": "UKB_Both"},
        finngen_prevalence=0.103719,
        ag2_trait_group="insomnia",
        aliases=("sleep", "sleep_deficit", "sleep_continuity", "sleep_latency", "menopausal_insomnia"),
    ),
    "sleep_disorders": PhenotypeSpec(
        key="sleep_disorders",
        display_name="Clinical sleep disorders",
        short_name="Sleep disorders",
        target_tissues=("Hypothalamus", "CerebralCortex"),
        neuron_only_brain=True,
        outcome_cache_names=("FinnGen R12 Sleep Dis.", "FinnGen R13 Insomnia"),
        ukb_out_tag_by_sex={"female": "UKB_Female", "male": "UKB_Male", "both": "UKB_Both"},
        finngen_prevalence=0.103719,
        ag2_trait_group="insomnia",
        aliases=("sleep_disorder", "f5_sleep", "g6_sleepapno"),
    ),
    "mood_depression": PhenotypeSpec(
        key="mood_depression",
        display_name="Mood and depression",
        short_name="Depression",
        target_tissues=("Hypothalamus", "CerebralCortex", "Pituitary"),
        neuron_only_brain=True,
        aliases=("depression", "mood", "mdd", "anxiety"),
    ),
    "metabolic_bmi": PhenotypeSpec(
        key="metabolic_bmi",
        display_name="Adiposity / metabolic syndrome",
        short_name="Metabolic / BMI",
        target_tissues=("Adipose", "Liver", "Pancreas", "Muscle", "Hypothalamus"),
        neuron_only_brain=False,
        aliases=("bmi", "obesity", "metabolic", "diabetes", "t2d"),
    ),
    "cardiovascular": PhenotypeSpec(
        key="cardiovascular",
        display_name="Cardiovascular / blood pressure",
        short_name="Cardiovascular",
        target_tissues=("Heart", "Vasculature", "Kidney"),
        neuron_only_brain=False,
        aliases=("cvd", "hypertension", "blood_pressure", "atrial_fibrillation", "afib"),
    ),
    "bone_density": PhenotypeSpec(
        key="bone_density",
        display_name="Bone mineral density / osteoporosis",
        short_name="Bone density",
        target_tissues=("BoneMarrow", "Kidney", "ParathyroidGland", "Muscle"),
        neuron_only_brain=False,
        aliases=("bmd", "osteoporosis", "fracture", "bone"),
    ),
    "reproductive_endometrium": PhenotypeSpec(
        key="reproductive_endometrium",
        display_name="Reproductive / endometrial health",
        short_name="Reproductive",
        target_tissues=("Ovary", "Endometrium", "FallopianTube", "Pituitary"),
        neuron_only_brain=False,
        aliases=("pcos", "endometriosis", "fertility", "menopause"),
    ),
}


def _norm(s: str) -> str:
    return s.strip().lower().replace("-", "_").replace(" ", "_")


def resolve_sex(sex: str) -> str:
    s = _norm(sex)
    mapping = {
        "f": "female",
        "female": "female",
        "women": "female",
        "woman": "female",
        "m": "male",
        "male": "male",
        "men": "male",
        "man": "male",
        "both": "both",
        "all": "both",
        "combined": "both",
        "sex_combined": "both",
    }
    if s not in mapping:
        raise ValueError(f"Unsupported sex '{sex}'. Use 'female', 'male', or 'both'.")
    return mapping[s]


def resolve_hormone(name: str, htc_csv: Optional[Path] = None) -> HormoneSpec:
    """Resolve any hormone query to a HormoneSpec (curated OR any of 153 HCA hormones)."""
    q = _norm(name)
    if q in HORMONE_CATALOG:
        return HORMONE_CATALOG[q]
    for spec in HORMONE_CATALOG.values():
        if q == _norm(spec.htc_hormone) or q in {_norm(a) for a in spec.aliases}:
            return spec

    # Dynamic fallback: check all 153 hormones in the Hormone Cell Atlas HTC table
    if htc_csv and htc_csv.exists():
        htc_hormones = pd.read_csv(htc_csv, usecols=["Hormone", "hormone_display", "hormone_short"]).drop_duplicates()
        for _, r in htc_hormones.iterrows():
            h_raw = str(r["Hormone"])
            if q in {_norm(h_raw), _norm(str(r.get("hormone_short", ""))), _norm(str(r.get("hormone_display", "")))}:
                disp = str(r.get("hormone_display") or h_raw.replace("_", " ").title())
                short = str(r.get("hormone_short") or disp)
                return HormoneSpec(
                    key=_norm(h_raw),
                    display_name=disp,
                    short_name=short,
                    htc_hormone=h_raw,
                    receptor_genes=(),
                    synthesis_genes=(),
                    primary_source_tissues=(),
                )

    # Graceful generic fallback so arbitrary custom GWAS hormones still run
    pretty = name.replace("_", " ").strip().capitalize()
    return HormoneSpec(
        key=q,
        display_name=pretty,
        short_name=pretty,
        htc_hormone=q,
        receptor_genes=(),
        synthesis_genes=(),
        primary_source_tissues=(),
    )


def resolve_phenotype(name: str, target_tissues: Optional[Tuple[str, ...]] = None) -> PhenotypeSpec:
    """Resolve a phenotype query to a PhenotypeSpec (curated OR custom)."""
    q = _norm(name)
    if q in PHENOTYPE_CATALOG:
        spec = PHENOTYPE_CATALOG[q]
        if target_tissues:
            return PhenotypeSpec(
                key=spec.key,
                display_name=spec.display_name,
                short_name=spec.short_name,
                target_tissues=target_tissues,
                neuron_only_brain=spec.neuron_only_brain,
                outcome_cache_names=spec.outcome_cache_names,
                ukb_out_tag_by_sex=spec.ukb_out_tag_by_sex,
                finngen_prevalence=spec.finngen_prevalence,
                ag2_trait_group=spec.ag2_trait_group,
                aliases=spec.aliases,
            )
        return spec
    for spec in PHENOTYPE_CATALOG.values():
        if q in {_norm(a) for a in spec.aliases}:
            return spec

    pretty = name.replace("_", " ").strip().capitalize()
    return PhenotypeSpec(
        key=q,
        display_name=pretty,
        short_name=pretty,
        target_tissues=target_tissues or ("Hypothalamus", "CerebralCortex"),
        neuron_only_brain=False,
    )


def list_supported_hormones(htc_csv: Optional[Path] = None) -> List[str]:
    names = sorted(HORMONE_CATALOG.keys())
    if htc_csv and htc_csv.exists():
        extra = sorted(set(pd.read_csv(htc_csv, usecols=["Hormone"])["Hormone"].dropna().astype(str)))
        return sorted(set(names) | set(extra))
    return names


def list_supported_phenotypes() -> List[str]:
    return sorted(PHENOTYPE_CATALOG.keys())
