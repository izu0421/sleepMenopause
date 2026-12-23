#!/usr/bin/env bash
set -euo pipefail

# Primary menopausal testosterone -> insomnia circuit (female)
hormone2phenotype run \
  --hormone bioavailable_testosterone \
  --phenotype insomnia \
  --sex female \
  --out outputs/bioavailable_t_insomnia_female

# Generalisation demo: oestradiol -> insomnia across 37 human tissues
hormone2phenotype run \
  --hormone estradiol \
  --phenotype insomnia \
  --sex female \
  --out outputs/estradiol_insomnia_female
