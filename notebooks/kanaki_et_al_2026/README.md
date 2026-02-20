# Notebooks
- Kanaki, R., et al. (2026), *[Add arXiv or DOI link here later]*.# Notebooks

This directory contains the Jupyter notebooks accompanying  
**Kanaki, R., et al. (2026)**, *[Add arXiv or DOI link later]*.

The notebooks are organised to mirror the structure of the paper and provide
transparent, step-by-step documentation of the data preparation, spatial
modelling, and inference procedures. Each notebook corresponds to a specific
section of the manuscript or appendix.

These notebooks are intended to:

- Document the analysis workflow used in the paper
- Provide reproducible demonstrations of key results
- Offer additional visualisation and diagnostic material
- Serve as an explanatory companion to the implementation in `src/`

---

## Notebook Overview

### 03_section_3_data.ipynb  
**Purpose:** Data acquisition and preprocessing  

This notebook documents:
- Loading of the MICECAT mock galaxy catalogue
- Column selection and basic data validation
- Magnitude cuts and edge masking
- Construction of pixelised density maps
- Exploratory visualisations (e.g., colour–colour diagrams, redshift distributions)

It corresponds to the *Data* section of the paper and establishes the cleaned
dataset used for all subsequent analyses.

---

### 04_section_4_results.ipynb  
**Purpose:** Spatial redshift inference and main results  

This notebook:
- Executes the hierarchical spatial inference pipeline
- Evaluates posterior distributions across pixels using the variational inference for redshift fractions
- Predicts the posterior distribution of the redshift distribution using one step EM-Inference for spatial modelling
- Produces the main figures appearing in the Results section

It documents the core scientific outputs of the analysis on paper.

---

### a1_appendix.ipynb  
**Purpose:** Spatial selection effect stress test  

This notebook:
- Investigates whether calibration fields (e.g., COSMOS-like regions) are overdense relative to the full survey footprint  
- Constructs high-density, low-density, and random spatial subsamples  
- Evaluates the impact of spatial selection on photometric redshift calibration using MICE-GC mocks  

It corresponds to Appendix A and provides a controlled experiment assessing the robustness of redshift calibration under extreme spatial inhomogeneity.

---

### a2_appendix.ipynb  
**Purpose:** Pixel-wise independence validation  

This notebook includes:
- Pearson correlation analysis between neighbouring HEALPix pixels  
- Quantification of angular-scale correlations relevant to the likelihood factorisation assumption  

It corresponds to Appendix A and tests whether treating pixels as conditionally independent is a valid approximation at the adopted resolution.

---
### a3_appendix.ipynb  
**Purpose:** Sub-pixel clustering diagnostics  

This notebook includes:
- Ripley’s K-function analysis of galaxy positions  
- Diagnostics of clustering below the HEALPix pixel scale  

It corresponds to Appendix A and complements the pixel-level correlation tests by probing sub-pixel spatial structure.

---

## Reproducibility Notes

- The notebooks rely on configuration files in `configs/`.
- Large simulation outputs are **not stored in this repository**.
- Ensure that the MICECAT catalogue is downloaded and the paths in the
  configuration files are correctly set before execution.
- For full reproducibility, execute notebooks from top to bottom.

---

## Recommended Usage

For production runs and full reproducibility, prefer executing the
corresponding scripts in the `scripts/` directory.  
The notebooks are primarily intended for documentation, visualisation,
and exploratory validation of the results.

---

## Reference

Kanaki, R., et al. (2026), *[Add arXiv or DOI link later]*.