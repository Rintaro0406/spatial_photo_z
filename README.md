# Bayesian Spatial Modelling of Photometric Redshift Distributions

This repository contains the code accompanying the paper:

**Kanaki et al. (2026)**  
*Bayesian Spatial Modelling of Photometric Redshift Distributions*  

The project develops and validates a hierarchical Bayesian framework for modelling spatial selection effects in photometric redshift calibration for Stage IV weak-lensing surveys (e.g., LSST-like surveys).

---

## Scientific Context

Photometric redshift calibration in wide-field surveys is sensitive to spatial inhomogeneities in galaxy density and spectroscopic coverage. This repository implements:

- A joint mnodelling of galaxy counts field and photometric redshifts distribution
- One-step EM optimization for hyperparameters in spatial modelling
- Stress tests of spatial selection effects and validation of assumptions
- Comparisson with LSST year 10 requirements.

The pipeline is designed to evaluate the impact of spatial calibration strategies on redshift accuracy requirements.

---

## Repository Structure

```
spatial_photo_z/
│
├── src/                # Core modelling and inference modules
├── scripts/            # Executable pipelines (bootstrap, simulations, diagnostics)
├── configs/            # YAML configuration files
├── notebooks/          # Reproducible analysis notebooks (paper appendices)
├── plots/              # Generated figures (not tracked)
└── README.md
```

---

## Installation

We recommend using a dedicated Conda environment.

### 1. Create environment

If an `environment.yml` file is provided:

```
conda env create -f environment.yml
conda activate spatial_photo_z
```

---

## Running the Code

1. Configure parameters in the appropriate YAML file under `configs/`
2. Set output paths inside the configuration file
3. Run the desired pipeline script, e.g.:

```
python scripts/run_1nn_rf_bootstrap.py --config configs/kanaki_et_al_2026.yml
```

Appendix-related analyses are reproducible via the notebooks in:

```
notebooks/kanaki_et_al_2026/
```

---

## Outputs

Simulation outputs and large intermediate data products are not tracked in this repository.

Output directories are specified in the YAML configuration files.  
Users should ensure that output paths are set to writable locations.

---

## Reproducibility

- All inference parameters are controlled via YAML configuration files  
- Bootstrap summaries are stored as JSON for post-processing without rerunning inference  
- Figures can be regenerated from stored summary statistics  

---

## Citation

If you use this code in academic work, please cite:

Kanaki et al. (2026), *Bayesian Spatial Modelling of Photometric Redshift Distributions*

(Full journal reference to be added upon publication.)

---

## License

This software is released under the MIT License.
See the [LICENSE](LICENSE) file for details.