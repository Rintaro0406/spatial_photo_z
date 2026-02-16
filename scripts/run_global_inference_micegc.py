import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
import src.utils as utils
import src.data_prep as data_prep
import src.inference_models as inference_models
import jax
import pickle

def save_spatial_result(save_path, result):
    """
    Save spatial inference results in a compressed .npz + metadata pickle.

    Arrays → np.savez_compressed
    Non-arrays → pickle
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    arrays = {}
    metadata = {}

    for key, value in result.items():
        if isinstance(value, (np.ndarray,)):
            arrays[key] = value
        else:
            # Convert JAX arrays to numpy
            try:
                arrays[key] = np.asarray(value)
            except Exception:
                metadata[key] = value

    # Save arrays in .npz
    npz_path = save_path + ".npz"
    np.savez_compressed(npz_path, **arrays)

    # Save metadata in pickle
    pkl_path = save_path + ".pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(metadata, f)

    print(f"Saved arrays → {npz_path}")
    print(f"Saved metadata → {pkl_path}")

def load_spatial_result(load_path):
    """
    Load spatial inference results saved with save_spatial_result().
    """

    npz_path = load_path + ".npz"
    pkl_path = load_path + ".pkl"

    arrays = np.load(npz_path, allow_pickle=True)
    arrays = {k: arrays[k] for k in arrays.files}

    with open(pkl_path, "rb") as f:
        metadata = pickle.load(f)

    result = {}
    result.update(arrays)
    result.update(metadata)

    print(f"Loaded from {npz_path} and {pkl_path}")
    return result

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
    # Run spatial inference over all pixels
    model_params = config["inference_params"]
    spatial_inference = inference_models.SpatialRedshiftInference(
        data_filtered=data_updated,     
        gal_sig_noisy=model_params["gal_sig_noisy"],
        gal_bin_num=model_params["gal_bin_num"],
        sample_num=model_params["sample_num"],
        gal_bin_min=model_params["gal_bin_min"],
        gal_bin_max=model_params["gal_bin_max"],
        seed=int(model_params["key_seed"])
    )
    spatial_result = spatial_inference.run_inference()
    save_spatial_result(config["output_path"]["inference_output"], spatial_result)
    print("All spatial inferences completed and results saved.")

if __name__ == "__main__":
    main(config_path = "/Users/r.kanaki/code/spatial_photo_z/configs/kanaki_et_al_2026.yml")