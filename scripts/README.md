# scripts

This directory contains the executable scripts accompanying  
**Kanaki, R., et al. (2026)**, *[Add arXiv or DOI link here when available]*.

These scripts reproduce the main inference results presented in  
`02_section_4_results.ipynb`.  
They can be executed locally (e.g., on a MacBook) and do not require HPC resources.

---

## Scripts Overview

### run_pixel_inference_micegc.py  
**Purpose:** Runs variational inference for a single pixel.

### run_global_inference_micegc.py  
**Purpose:** Runs variational inference across all pixels.  
The resulting outputs are used for subsequent spatial fitting with the LGCP model.
