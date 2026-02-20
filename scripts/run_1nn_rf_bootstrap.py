import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import healpy as hp
import src.data_prep as data_prep
import src.utils as utils
import src.inference_models as inference_models
from copy import deepcopy
import json

from astropy.io import fits

def main(config_path):
    """
    Main function to run 1NN and RF bootstrap inference on MICE galaxy catalog.

    Parameters:
        config_path (str): Path to the YAML configuration file.
    Returns:
        None
    """
    ## Read the configuration file
    config = utils.read_yaml_config(config_path)
    print("Configuration Loaded Successfully!")

    ## Read the catalog
    catalog_path = config["catalog_params"]["catalog_path"]
    print("Processing catalog: ", catalog_path)
    catalog = utils.read_catalog(catalog_path, config["catalog_params"]["catalog_dtype"])
    print("Catalog Loaded Successfully!")
    #print(catalog.head())

    ## Create a Healpix map
    data_prep_params = config["data_prep_params"]
    #print("Data Preparation Parameters: ", data_prep_params)
    magnitude_realization = data_prep_params["magnitude_realization"]
    # Parameters for appendix A1 Spatial Selection Evaluation
    appendix_a1_params = config["appendix_a1_params"]
    magnitude_error = appendix_a1_params["magnitude_error_realization"]
    abs_mag = data_prep_params["abs_mag"]  # absolute magnitude
    sed_type = data_prep_params["sed_type"]  # spectral energy distribution type

    ## Perform data preparation
    data_prep_result = data_prep.DataPreparation_High_Low_Random(catalog, data_prep_params, magnitude_realization, magnitude_error, abs_mag, sed_type)

    ## Save the datasets
    output_paths = appendix_a1_params["output_path"]
    high_path = os.path.join(output_paths, appendix_a1_params["stratified_data_names"]['high_density'])
    low_path = os.path.join(output_paths, appendix_a1_params["stratified_data_names"]['low_density'])
    random_path = os.path.join(output_paths, appendix_a1_params["stratified_data_names"]['random_sample'])
    data_prep_result.save_datasets(high_path, low_path, random_path)
    print("Data Preparation Complete!")
    
    datasets = utils.load_datasets({key: os.path.join(output_paths, path) for key, path in appendix_a1_params["stratified_data_names"].items()})
    print("Datasets Loaded: ", datasets.keys())

    # Load the data preparation parameters, inference model parameters, features, and target
    features = data_prep_params["magnitude_realization"] + appendix_a1_params["magnitude_error_realization"]
    target = appendix_a1_params["target"]

    # Split again datasets into training and testing sets
    train_datasets_raw, test_datasets_raw = data_prep.train_test_split_datasets(datasets, test_size=appendix_a1_params["test_size"], random_state=appendix_a1_params["seed"])
    n_bootstrap = appendix_a1_params["n_bootstrap"]
    all_summary = []
    ## This cells takes a long time to run
    ## Loop over the bootstrap iterations
    for b in range(n_bootstrap):
        print(f"\n=== Bootstrap iteration {b+1}/{n_bootstrap} ===")
        ## Bootstrap resampling
        train_datasets = data_prep.resample_datasets(train_datasets_raw, seed=b)
        test_datasets = data_prep.resample_datasets(test_datasets_raw, seed=b)

        ## Run spatial selection evaluation
        model_eval = inference_models.Spatial_Selection_Evaluation(deepcopy(train_datasets), deepcopy(test_datasets), features, target, appendix_a1_params, data_prep_params)
        delta_sigma_summary = model_eval.spatial_selection_evaluation_single_realization()

        ## Save the results
        all_summary.append(delta_sigma_summary)
        output_dir = os.path.join(output_paths, f"bootstrap_{b}")
        os.makedirs(output_dir, exist_ok=True)
        model_eval.save_results(output_dir)
        model_eval.save_results_per_bin(output_dir)
        model_eval.save_pvalue_results_per_bin(output_dir)
        print(f"Results saved for bootstrap iteration {b+1}")

    # ----------------------------------------------------------
    # Save aggregated bootstrap summaries for later plotting
    # ----------------------------------------------------------
    aggregated_path = os.path.join(output_paths, "all_summary_bootstrap.json")
    with open(aggregated_path, "w") as f:
        json.dump(utils.convert_np(all_summary), f, indent=4)

    print(f"All bootstrap summaries saved to: {aggregated_path}")

if __name__ == "__main__":
    main(config_path = "/Users/r.kanaki/code/spatial_photo_z/configs/kanaki_et_al_2026.yml")   