# Notebooks
- Kanaki, R., et al. (2026), *[Add arXiv or DOI link here later]*.# Notebooks

This directory contains the Jupyter notebooks accompanying  
**Kanaki, R., et al. (2026)**, *[Add arXiv or DOI link here when available]*.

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

### 01_section_2_data.ipynb  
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

### 02_section_4_results.ipynb  
**Purpose:** Spatial redshift inference and main results  

This notebook:
- Executes the hierarchical spatial inference pipeline
- Evaluates posterior distributions across pixels using the variational inference for redshift fractions
- Predicts the global posterior distribution by estimating LGCP hyperparameter using one step EM-Inference.
- Produces the main figures appearing in the Results section

It documents the core scientific outputs of the analysis.

---

### a1_appendix.ipynb  
**Purpose:** Log-Gaussian Cox process (LGCP) modelling details  

This notebook:
- 

It complements the theoretical description provided in Appendix A.

---

### a2_appendix.ipynb  
**Purpose:** Correlation diagnostics and robustness checks  

This notebook includes:
- Pearson correlation analysis between neighbouring pixels

It corresponds to supplementary analyses presented in Appendix A.
---
### a3_appendix.ipynb  
**Purpose:** Correlation diagnostics and robustness checks  

- Ripley’s K-function diagnostics

It corresponds to supplementary analyses presented in Appendix A.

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

Kanaki, R., et al. (2026), *[Add arXiv or DOI link here when available]*.