"""
hormone2phenotype
=================
End-to-end framework mapping a clinical (hormone, phenotype, sex) hypothesis
to a causal multi-organ endocrine circuit:

  1. Causal human genetics      (sex-stratified & zero-overlap Mendelian randomisation)
  2. Multi-organ single-cell    (Hormone Cell Atlas source/target & donor-level ageing)
  3. Regulatory genomics        (cell-conditioned AlphaGenome 2 variant-to-gene mapping)
  4. Publication-grade figures  (MR forest/scatter, scRNA-seq axis, AG2 circuit, graphical abstract)

Named in direct continuation of `hormone2cell` (Hormone Cell Atlas).
"""

__version__ = "0.1.0"

from .config import RunConfig, DataPaths
from .pipeline import PipelineResult, run_pipeline
from .registry import (
    resolve_hormone,
    resolve_phenotype,
    resolve_sex,
    list_supported_hormones,
    list_supported_phenotypes,
)

__all__ = [
    "__version__",
    "RunConfig",
    "DataPaths",
    "PipelineResult",
    "run_pipeline",
    "resolve_hormone",
    "resolve_phenotype",
    "resolve_sex",
    "list_supported_hormones",
    "list_supported_phenotypes",
]
