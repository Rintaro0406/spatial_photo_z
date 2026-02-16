import time
import psutil
import gc
import sys
import os
import yaml
import jax
import pickle
import numpy as np
import pandas as pd
from functools import wraps

"""
Utility functions for data processing and analysis.
This module contains utility functions for data processing and analysis.

Functions:
    measure_time: A decorator to measure the execution time of a function.
    check_memory: A decorator to check the memory usage of a function.
    read_yaml_config: Read a YAML configuration file.
    ensure_directory_exists: Ensure that the directory of the file path exists.
    read_catalog: Read a large CSV file in chunks and concatenate the chunks into a single DataFrame.
    load_datasets: Load datasets from CSV files.
"""
def measure_time(func):
    """
    A decorator to measure the execution time of a function.

    Parameters:
        func (function): The function to be measured.

    Returns:
        wrapper (function): The wrapped function with time measurement.
    """

    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(
            f"Function '{func.__name__}' executed in {end_time - start_time:.4f} seconds."
        )
        return result

    return wrapper


def check_memory(threshold=0.8):
    """""
    A decorator to check the memory usage of a function."
    If the memory usage exceeds the threshold, the program will exit."

    Parameters:
        threshold (float): The memory usage threshold (default: 0.8).


    Returns:
        decorator (function): The decorator function.
    """""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            process = psutil.Process()
            total_memory = psutil.virtual_memory().total / (
                1024**2
            )  # Total system memory in MB

            print(f"Total system memory: {total_memory:.2f} MB")

            # Memory usage before function execution
            memory_before = process.memory_info().rss / (1024**2)  # Memory in MB
            print(f"[{func.__name__}] Memory before execution: {memory_before:.2f} MB")

            result = func(*args, **kwargs)

            # Memory usage after function execution
            memory_after = process.memory_info().rss / (1024**2)  # Memory in MB
            print(f"[{func.__name__}] Memory after execution: {memory_after:.2f} MB")

            # Force garbage collection
            gc.collect()
            memory_after_gc = process.memory_info().rss / (1024**2)  # Memory in MB
            print(
                f"[{func.__name__}] Memory after garbage collection: {memory_after_gc:.2f} MB"
            )

            if psutil.virtual_memory().percent / 100.0 > threshold:
                print(
                    f"[{func.__name__}] Memory usage exceeded {threshold * 100}%. Exiting."
                )
                sys.exit(1)

            return result

        return wrapper

    return decorator

#### File I/O
def read_yaml_config(file_path):
    """
    Read a YAML configuration file.

    Parameters:
        file_path (str): The file path of the YAML configuration file.
        
    Returns:
        dict: The configuration data loaded from the YAML file.
    """
    with open(file_path, "r") as file:
        config = yaml.safe_load(file)
    return config

def ensure_directory_exists(file_path):
    """
    Ensure that the directory of the file path exists. If not, create the directory."
    
    Parameters:
        file_path (str): The file path

    Returns:
        None
    """
    directory = os.path.dirname(file_path)
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created directory: {directory}")


@check_memory(threshold=0.8)
def read_catalog(file_path, dtype_dict, index_col=None, chunksize=10000):
    """
    Read a large CSV file in chunks and concatenate the chunks into a single DataFrame.

    Parameters:
        file_path (str): The file path of the CSV file.
        dtype_dict (dict): A dictionary of column names and their data types.
        index_col (str): The column name to be used as the index.
        chunksize (int): The number of rows to read in each chunk.

    Returns:
        pd.DataFrame: A concatenated DataFrame of all chunks read from the CSV file.
    """ 
    chunks = []
    for chunk in pd.read_csv(
        file_path,
        sep=",",
        index_col=index_col,
        comment="#",
        na_values=r"\N",
        compression="bz2",
        chunksize=chunksize,
        dtype=dtype_dict,
    ):

        chunks.append(chunk)
    return pd.concat(chunks, ignore_index=True)

@check_memory()
@measure_time
def load_datasets(input_paths):
    """
    Load datasets from CSV files.
    
    Parameters:
        input_paths (dict): A dictionary of dataset names and their corresponding file paths.
        
    Returns:
        dict: A dictionary of loaded DataFrames.
    """
    print("Loading datasets...")
    return {key: pd.read_csv(path) for key, path in input_paths.items()}


def convert_np(obj):
    if isinstance(obj, dict):
        return {k: convert_np(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_np(x) for x in obj]
    elif hasattr(obj, "tolist"):
        return convert_np(obj.tolist())
    else:
        return obj
    

def restructure_catalogue_to_df(catalogue: np.ndarray, dtype_map: dict) -> pd.DataFrame:
    """
    Convert a NumPy structured array to a pandas DataFrame and apply dtype transformations.
    Attention to British english and american english.

    Parameters:
    -----------
    catalogue : np.ndarray
        A NumPy structured array (e.g. with fields like 'RA', 'DEC', etc.)
    dtype_map : dict
        Dictionary mapping field names to target dtypes (e.g., {'RA': 'float32', 'ZBIN': 'int32'})

    Returns:
    --------
    pd.DataFrame
        A DataFrame with specified column dtypes.
    """
    # Convert structured array to DataFrame
    df = pd.DataFrame.from_records(catalogue)
    
    # Apply type conversions where applicable
    for col, dtype in dtype_map.items():
        if col in df.columns:
            df[col] = df[col].astype(dtype)
    
    return df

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