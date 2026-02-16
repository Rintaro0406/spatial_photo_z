import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
import src.utils as utils
import src.data_prep as data_prep
import src.inference_models as inference_models
import jax.numpy as jnp
from pathlib import Path

def main(config_path):
    """
    Main function to run spatial inference on MICE galaxy catalog.

    Parameters:
        config_path (str): Path to the YAML configuration file.

    Returns:
        None
    """
    # Load the data
    config = utils.read_yaml_config(config_path)
    # Read the catalog
    catalog_path = config["catalog_params"]["catalog_path"]
    catalog = utils.read_catalog(catalog_path, config["catalog_params"]["catalog_dtype"])
    # Get data preparation parameters
    data_prep_params = config["data_prep_params"]
    magnitude_realization = data_prep_params["magnitude_realization"]
    nside = data_prep_params["nside"]
    ra_col = data_prep_params["ra_col"]
    dec_col = data_prep_params["dec_col"]
    # Create the healpix map and filter the data
    data =catalog[data_prep.ra_dec_mask(catalog, data_prep_params['ra_col'], data_prep_params['dec_col'])]
    data_magcut = data_prep.magcut_i_band(data, magnitude_realization[2], data_prep_params['magcut_i_band'])
    density_map, data_updated = data_prep.create_healpix_map(data_magcut, nside, ra_col, dec_col, edge_cut=True)
    pixel_indices = data_updated["pixel_index"].values
    pixel_indices = jnp.array(pixel_indices)
    # Run spatial inference over all pixels
    model_params = config["inference_params"]
    pixel_infer = inference_models.PixelRedshiftInference(
        data_filtered=data_updated,
        pixel_indices=pixel_indices,
        key_seed=int(model_params["key_seed"]),
        gal_sig_noisy=model_params["gal_sig_noisy"],
        gal_bin_num=model_params["gal_bin_num"],
        sample_num=model_params["sample_num"]
    )
    pixel_result = pixel_infer.run_inference()
    save_path = Path(model_params["output_path"])/"pixel_inference_results"
    utils.save_spatial_result(str(save_path), pixel_result)
    print("All pixel inferences completed and results saved.")

if __name__ == "__main__":
    main(config_path = "/Users/r.kanaki/code/spatial_photo_z/configs/kanaki_et_al_2026.yml")