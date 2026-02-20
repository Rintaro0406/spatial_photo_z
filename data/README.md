# Data 

This repository uses the data which is used in *Kanaki et al. (2026)*.

Due to file size and distribution policies, the catalogue is **not included in this repository**.  
Please follow the steps below to obtain the required data.

---

## How to Download MICECAT
The **MICECAT mock galaxy catalogue** from the MICE Grand Challenge simulatio is publicly available via **CosmoHub**:
https://cosmohub.pic.es/

### 1. Access CosmoHub
- Visit: https://cosmohub.pic.es/catalogs/4  
- Create an account and log in (if required).

### 2. Query and Export Data
- Select the **MICECAT** catalogue.
- Use the CosmoHub interface to construct an SQL query.
- Export the selected data in `csv.bz2` format.
- Download the file to the local `data/` directory of this repository.

The analysis in *Kanaki et al. (2026)* requires:
- Right ascension (`ra`)
- Declination (`dec`)
- Redshift (`z`)
- Photometric magnitudes (DES filters)
- Photometric redshift estimates (if used)

Ensure that your export includes all required columns for the scripts and notebooks.

---
## Data Acquisition of HSC and COSMOS Data

For details on the data retrieval and preprocessing steps, see the corresponding notebook:

`../notebooks/kanaki_et_al_2026/a1_appendix.ipynb`

---


## References

- Fosalba, P., et al. (2015), *The MICE Grand Challenge lightcone simulation – I. Dark matter clustering*,  
  https://ui.adsabs.harvard.edu/abs/2015MNRAS.448.2987F

- Crocce, M., et al. (2015), *The MICE Grand Challenge lightcone simulation – II. Galaxy catalogues*,  
  https://ui.adsabs.harvard.edu/abs/2015MNRAS.453.1513C

- CosmoHub: https://cosmohub.pic.es/

- Tanaka et al. (2017), *Photometric Redshifts for Hyper Suprime-Cam Subaru Strategic Program Data Release 1*,
  https://ui.adsabs.harvard.edu/abs/2018PASJ...70S...9T/abstract

- Weaver et al. (2022), *COSMOS 2020: A Panchromatic View of the Universe to z~10 from Two Complementary Catalogs*,
  https://iopscience.iop.org/article/10.3847/1538-4365/ac3078

- Kanaki, R., et al. (2026), *[Add arXiv or DOI link here later]*.