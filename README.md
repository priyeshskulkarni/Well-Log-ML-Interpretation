<div align="center">
  <img src="./docs/banner.svg" alt="Well-Log-ML-Interpretation — Petrophysical &amp; Lithofacies Classifier" width="100%">

  <br><br>

  <img src="https://img.shields.io/badge/Python-3.11%2B%20Stdlib-A855F7?style=for-the-badge&logo=python&logoColor=FFFFFF" alt="Python">
  <img src="https://img.shields.io/badge/Domain-Petrophysics%20%26%20ML-00D4FF?style=for-the-badge" alt="Petrophysics">
  <img src="https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge" alt="MIT License">
</div>

---

## Overview

**Well-Log-ML-Interpretation** automates core petrophysical log evaluation and multi-class lithofacies classification from wireline logs (`GR`, `RHOB`, `NPHI`, `RT`, `DT`) with zero third-party runtime dependencies.

### Implemented Petrophysics & ML Modules
- **Shale Volume ($V_{sh}$):** Linear Gamma-Ray index with **Larionov** Tertiary and Older-Rock non-linear corrections.
- **Porosity & Water Saturation:** Density–Neutron RMS effective porosity ($\phi_e$) and **Archie's Equation** ($S_w$) with net hydrocarbon pay cutoff screening (`Vsh <= 0.35`, `phi_e >= 0.10`, `Sw <= 0.50`).
- **5-Class Lithofacies Classifier:** Gaussian Naive Bayes with log-space resistivity modeling classifying *Hydrocarbon Pay Sand*, *Wet Sandstone*, *Shale*, *Limestone*, and *Dolomite*.

## Quickstart

```bash
python -m unittest discover -s tests -v
python -m well_log_ml.cli --intervals 350 --json
```

## Author
**Priyesh Shailesh Kulkarni** — Ph.D. Scholar (CS), MIT-WPU Pune · [Portfolio](https://priyeshskulkarni.github.io/) · [ORCID](https://orcid.org/0009-0008-4571-3844)
