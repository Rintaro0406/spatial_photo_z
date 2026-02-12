import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from sympy import fraction
import numpy as np
import healpy as hp
import src.utils as utils
from sklearn.model_selection import train_test_split
from astropy.io import fits
from scipy.spatial import cKDTree
import camb
from cosmology import Cosmology
import glass
import glass.ext.camb

"""
--------------------------------
Data Preparation functions
--------------------------------
The following functions are used to prepare the input data for further analysis by filtering, stratifying, and creating
necessary data subsets.

    density_map_edge_cut: Set the density of pixels with at least one zero neighbor to zero.
    ra_dec_mask: Create a mask for valid RA and Dec values.
    magcut_i_band: Apply a magnitude cut to the input data.
    healpix_map_in_deg2: Convert a Healpix map to galaxies per square degree.
    high_density_threshold: Calculate the threshold for high-density.
    pixel_indices: Calculate the pixel indices for the input data.
    create_healpix_map: Create a Healpix map of galaxy density.
    create_healpix_map_in_deg2: Create a Healpix map of galaxy density in galaxies per square degree.
    resample_datasets: Resample the datasets for bootstrapping.
    DataPreparation_High_Low_Random: Data Preparation class for high-density, low-density, and random subsets of the data.
    train_test_split_datasets: Split the datasets into training and testing datasets
"""

def density_map_edge_cut(density_map, nside, npix, nest=True):
    """
    Set the density of pixels with at least one zero neighbor to zero.

    This function sets the density of pixels with at least one zero neighbor to zero. This is to avoid
    any issues that may arise due to the invalidity of the density values of these pixels.

    Args:
        density_map (np.ndarray): The density map of the pixels.
        nside (int): The nside parameter of the Healpix map.
        npix (int): The number of pixels in the Healpix map.
    """
    # Find all neighbor pixels
    neighbors = np.array([hp.get_all_neighbours(nside, pix, nest=nest) for pix in range(npix)]) # Default is nest=False

    # Replace -1 (invalid neighbor index) with a valid index (e.g., itself) to avoid IndexError
    neighbors[neighbors == -1] = npix  # Assign an out-of-bounds index

    # Pad density_map with an extra zero to safely handle out-of-bounds indices
    padded_density_map = np.zeros(npix + 1, dtype=density_map.dtype)
    padded_density_map[:npix] = density_map

    # Identify pixels with at least one zero neighbor
    has_zero_neighbor = np.any(padded_density_map[neighbors] == 0, axis=1)
    # Assign 0 to these pixels
    density_map[has_zero_neighbor] = 0
    pixel_index_filtered = np.where(density_map > 0)[0]
    # Return the filtered density map
    return density_map, pixel_index_filtered

def ra_dec_mask(data, ra_col="ra", dec_col="dec"):
    """
    Create a mask for valid RA and Dec values.

    This function checks whether the values of RA and Dec are within the valid range (0 to 90 degrees).
    Args:
        data (_type_): _description_
        ra_col (str, optional): _description_. Defaults to "ra".
        dec_col (str, optional): _description_. Defaults to "dec".

    Returns:
        np.ndarray: A boolean array indicating valid RA and Dec values.
    """
    return ((data[ra_col] >= 0) & (data[ra_col] <= 90) & (data[dec_col] >= 0) & (data[dec_col] <= 90))

def magcut_i_band(data, mag_col="i_des_realization", mag_cut=23.5):
    """
    Apply a magnitude cut to the input data.
    This function applies a magnitude cut to the input data based on the specified magnitude column
    and magnitude threshold.

    Args:
        data (_type_): _description_
        mag_col (str, optional): _description_. Defaults to "i_des_realization".
        mag_cut (float, optional): _description_. Defaults to 23.5.
    """
    magnitude_cut_mask = data[mag_col] < mag_cut
    print(f"magnitude cut mask: {mag_col} < {mag_cut}")
    data_magcut = data[magnitude_cut_mask]
    return data_magcut
        
def healpix_map_in_deg2(healpix_map, nside, sampling_rate=64):
    """
    Convert a Healpix map to galaxies per square degree.
    This function converts a Healpix map of galaxy density to galaxies per square degree based on the
    sampling rate and the area of each pixel.

    Args:
        healpix_map (np.ndarray): The Healpix map of galaxy density.
        nside (int): The nside parameter of the Healpix map.
        sampling_rate (int, optional): The sampling rate for converting to galaxies per square degree. Defaults to 256.

    Returns:
        np.ndarray: The Healpix map of galaxy density in galaxies per square degree.
    """
    healpix_map_deg2 = healpix_map  / hp.nside2pixarea(nside, degrees=True) * sampling_rate
    return healpix_map_deg2

def high_density_threshold(healpix_map_deg2, mean_shift_sg=0.5):
    """
    Calculate the threshold for high-density
    This function calculates the threshold for high-density pixels based on the mean shift.
    Args:
        healpix_map_deg2 (np.ndarray): The Healpix map of galaxy density in galaxies per square degree.
        mean_shift_sg (float, optional): The mean shift in standard deviations. Defaults to 0.5.

    Returns:
        float: The threshold for high-density pixels.
    """
    healpix_map_deg2 = healpix_map_deg2[healpix_map_deg2 > 0]
    # Calculate the mean and standard deviation of the Healpix map
    healpix_map_deg2_mean = np.mean(healpix_map_deg2)
    #print(f"Mean density: {healpix_map_deg2_mean:.2f} galaxies/sq. degree")
    healpix_map_deg2_std = np.std(healpix_map_deg2)
    #print(f"Standard deviation: {healpix_map_deg2_std:.2f} galaxies/sq. degree")
    mean_shift = mean_shift_sg * healpix_map_deg2_std
    #print(f"Mean shift: {mean_shift:.2f} galaxies/sq. degree")
    threshold = healpix_map_deg2_mean + mean_shift
    #print(f"Threshold for high-density pixels: {threshold:.2f} galaxies/sq. degree")
    return threshold

def get_pixel_indices(data, nside, ra_col='ra', dec_col='dec', nest=True):
    """
    Get the pixel indices for the data points in the Healpix map.
    This function calculates the pixel indices for the data points based on their RA and Dec values and the nside parameter of the Healpix map.
    Args:   
        data (pd.DataFrame): The input data containing RA and Dec columns. 
        nside (int): The nside parameter of the Healpix map. 
        ra_col (str, optional): The column name for RA values. Defaults to 'ra'. dec_col (str, optional): The column name for Dec values. Defaults to 'dec'. nest (bool, optional): Whether to use nested indexing. Defaults to True. Returns: np.ndarray: An array of pixel indices corresponding to the data points.
        dec_col (str, optional): The column name for Dec values. Defaults to 'dec'. 
        nest (bool, optional): Whether to use nested indexing. Defaults to True. 
    Returns: 
        np.ndarray: An array of pixel indices corresponding to the data points.
    """
    # Convert RA and Dec to theta and phi
    theta = np.radians(90 - data[dec_col])
    phi = np.radians(data[ra_col])
    pixel_indices = hp.ang2pix(nside, theta, phi, nest=nest)

    return pixel_indices

def create_healpix_map(data, nside, ra_col, dec_col, edge_cut=False, nest=True):
    """
    Create a Healpix map from the data and optionally filter out edge pixels.
    This function creates a Healpix map of galaxy density based on the pixel indices calculated from the RA and Dec values of the data. It also has an option to filter out edge pixels that have at least one zero neighbor.
    Args:
        data (pd.DataFrame): The input data containing RA and Dec columns. 
        nside (int): The nside parameter of the Healpix map. 
        ra_col (str): The column name for RA values. 
        dec_col (str): The column name for Dec values. 
        edge_cut (bool, optional): Whether to filter out edge pixels. Defaults to False. 
        nest (bool, optional): Whether to use nested indexing. Defaults to True. 
    Returns:    
        np.ndarray: The Healpix map of galaxy density. 
        pd.DataFrame: The updated data with pixel indices and optionally filtered for edge pixels.
    """

    # Get the pixel indices for the data points
    pixel_indices = get_pixel_indices(data, nside, ra_col=ra_col, dec_col=dec_col, nest=nest)
    # Create the Healpix map
    npix = hp.nside2npix(nside)
    data_updated = data.copy()
    # Create a Healpix map
    density_map = np.bincount(pixel_indices, minlength=npix)
    data_updated["pixel_index"] = pixel_indices
    
    if edge_cut==True:
        # Filter out edge pixels
        density_map, pixel_indices_filtered = density_map_edge_cut(density_map, nside, npix, nest=nest)
        # Filter and sort the data by pixel indices
        data_updated = data_updated[data_updated["pixel_index"].isin(pixel_indices_filtered)]
        data_updated = data_updated.sort_values(by="pixel_index").reset_index(drop=True)
    else:
        # Sort the data by pixel indices without filtering
        data_updated["pixel_index"] = pixel_indices
        data_updated = data_updated.sort_values(by="pixel_index").reset_index(drop=True)
    
    return density_map, data_updated

def create_healpix_map_in_deg2(data, nside, sampling_rate=64, edge_cut=False, ra_col='ra', dec_col='dec'):
    """
    Create a Healpix map of galaxy density in galaxies per square degree.

    This function creates a Healpix map of galaxy density in galaxies per square degree based on the pixel
    indices, nside, and sampling rate.
    Args:
        data (pd.DataFrame): The input data containing RA and Dec columns. 
        nside (int): The nside parameter of the Healpix map.
        sampling_rate (int, optional): The sampling rate for converting to galaxies per square degree. Defaults to 64.
        edge_cut (bool, optional): Whether to filter out edge pixels. Defaults to False.
        ra_col (str, optional): The column name for RA values. Defaults to 'ra'.
        dec_col (str, optional): The column name for Dec values. Defaults to 'dec'.
    Returns:
        np.ndarray: The Healpix map of galaxy density in galaxies per square degree.
    """
    healpix_map, data_updated = create_healpix_map(data, nside, ra_col='ra', dec_col='dec', edge_cut=edge_cut)
    healpix_map_deg2 = healpix_map / hp.nside2pixarea(nside, degrees=True) * sampling_rate
    return healpix_map_deg2, data_updated

def sed_type(template):
    """
    Return the SED type based on the Cosmos template number.
    This function returns the SED type based on the Cosmos template number.

    Args:
        template (int): The Cosmos template number.
    """
    if template < 7: return "Elliptical"
    elif template < 19: return "Spiral"
    else: return "Starburst"

def train_test_split_datasets(datasets, test_size=0.2, random_state=42):
    """
    Split the datasets into training and testing datasets

    Args:
        datasets: dict
        test_size: float
        random_state: int
    """
    train_datasets = {}
    test_datasets = {}
    for key, dataset in datasets.items():
        train_dataset, test_dataset = train_test_split(dataset, test_size=test_size, random_state=random_state)
        train_datasets[key] = train_dataset
        test_datasets[key] = test_dataset
    return train_datasets, test_datasets
## HSC versus COSMOS Data analusis


def create_hsc_map_with_magcut(file_path, nside, mag_column, mag_cut, ra_index='ira', dec_index='idec'):
    '''
    Create a Healpix map of galaxy density with a magnitude cut.
    This function reads a FITS file, extracts RA, Dec, and magnitude data, applies a magnitude cut,
    and creates a Healpix map of galaxy density in galaxies per square degree.

    args:
        file_path (str): Path to the FITS file containing the galaxy data.
        nside (int): The nside parameter for the Healpix map.
        mag_column (str): The name of the column containing the magnitude data.
        mag_cut (float): The magnitude cut value.
        ra_index (str): The column name for Right Ascension (RA).
        dec_index (str): The column name for Declination (Dec).
        mask_gal_orig (np.ndarray, optional): A mask to filter galaxies based on their original classification.
    Returns:
        density_map (np.ndarray): The Healpix map of galaxy density in galaxies per square degree.
    '''
    npix = hp.nside2npix(nside)
    data = []
    with fits.open(file_path) as hdul:
        data = hdul[1].data  # Extract data from the first HDU
        ra = data[ra_index]  # Replace 'ira' with the actual column name for RA
        dec = data[dec_index]  # Replace 'idec' with the actual column name for Dec
        mag = data[mag_column]  # Extract the magnitude column
        print(f'Number of galaxies before magnitude cut: {len(mag)}')
        # Apply the magnitude cut and remove NaN, zero, and non-finite values
        valid_mask = ~np.isnan(mag) & (mag > 0) & np.isfinite(mag) & (mag < mag_cut)
        print(f'Number of galaxies after magnitude cut: {np.sum(valid_mask)}')
        ra_magcut = ra[valid_mask]
        dec_magcut = dec[valid_mask]
        theta = np.radians(90.0 - dec_magcut)
        phi = np.radians(ra_magcut)
        pixel_indices = hp.ang2pix(nside, theta, phi)
        density_map = np.bincount(pixel_indices, minlength=npix)
    return density_map

def create_hsc_map_with_magcut_mask_star(file_path, nside, mag_column, mag_cut, mask_gal_orig, ra_index='ira', dec_index='idec'):
    '''
    Create a Healpix map of galaxy density with a magnitude cut.
    This function reads a FITS file, extracts RA, Dec, and magnitude data, applies a magnitude cut,
    and creates a Healpix map of galaxy density in galaxies per square degree.

    args:
        file_path (str): Path to the FITS file containing the galaxy data.
        nside (int): The nside parameter for the Healpix map.
        mag_column (str): The name of the column containing the magnitude data.
        mag_cut (float): The magnitude cut value.
        ra_index (str): The column name for Right Ascension (RA).
        dec_index (str): The column name for Declination (Dec).
        mask_gal_orig (np.ndarray, optional): A mask to filter galaxies based on their original classification.
    Returns:
        density_map (np.ndarray): The Healpix map of galaxy density in galaxies per square degree.
    '''
    npix = hp.nside2npix(nside)
    data = []
    with fits.open(file_path) as hdul:
        data = hdul[1].data  # Extract data from the first HDU
        ra = data[ra_index]  # Replace 'ira' with the actual column name for RA
        dec = data[dec_index]  # Replace 'idec' with the actual column name for Dec
        mag = data[mag_column]  # Extract the magnitude column
        print(f'Number of galaxies before magnitude cut: {len(mag)}')
        # Apply the magnitude cut and remove NaN, zero, and non-finite values
        valid_mask = ~np.isnan(mag) & (mag > 0) & np.isfinite(mag) & (mag < mag_cut) & mask_gal_orig
        print(f'Number of galaxies after magnitude cut: {np.sum(valid_mask)}')
        ra_magcut = ra[valid_mask]
        dec_magcut = dec[valid_mask]
        theta = np.radians(90.0 - dec_magcut)
        phi = np.radians(ra_magcut)
        pixel_indices = hp.ang2pix(nside, theta, phi)
        density_map = np.bincount(pixel_indices, minlength=npix)
    return density_map

def get_galaxy_density(healpix_map, nside):
    """
    Calculate the galaxy density from the Healpix map.
    This function calculates the galaxy density from the Healpix map by counting the number of rednon-zero pixels, calculating the area covered by these pixels, and then dividing the total number of galaxies by this area. 
    Args:
        healpix_map (np.ndarray): The Healpix map of galaxy density in galaxies per square degree. 
        nside (int): The nside parameter of the Healpix map. 
    Returns: 
        float: The density of galaxies in galaxies per square degree. 
    """
    npix = hp.nside2npix(nside)
    print(f'Number of pixels in fullsky given nside: {npix}')
    non_zero_healpix_map = healpix_map[healpix_map > 0]
    non_zero_npix = len(non_zero_healpix_map)
    print(f'Number of non-zero pixels: {non_zero_npix}')
    fraction = non_zero_npix / npix
    print(f'Fraction of non-zero pixels: {fraction}')
    area = hp.nside2pixarea(nside, degrees=True) * non_zero_npix
    print(f'Area of the sky covered by non-zero pixels: {area} sq. degrees')
    total_galaxies = np.sum(non_zero_healpix_map)
    print(f'Total number of galaxies: {total_galaxies}')
    density = total_galaxies / area
    print(f'Density of galaxies: {density} galaxies/sq. degree')
    return density

def resample_datasets(datasets, seed):
    """
    Resample the datasets for bootstrapping.
    Args:
        datasets (dict): A dictionary of DataFrames to resample.
        seed (int): The random seed for reproducibility.
    Returns:
        dict: A dictionary of resampled DataFrames.
    """
    np.random.seed(seed)
    return {
        key: df.sample(n=len(df), replace=True, random_state=seed)
        for key, df in datasets.items()
    }

def get_pixel_neighbor_pairs(healpix_map, nside):
    """
    Generate pairs of pixel values and their neighboring pixel values,
    excluding neighbors where the pixel value is 0 or NaN.
    Parameters:
    healpix_map (numpy.ndarray): The HEALPix map data.
    nside (int): The nside parameter for HEALPix.
    Returns:
    numpy.ndarray: Array of pairs of pixel values and their neighboring pixel values.
    """
    npix = hp.nside2npix(nside)
    neighbors = hp.get_all_neighbours(nside, np.arange(npix))
    pairs = []
    for i in range(npix):
        pixel_value = healpix_map[i]
        if pixel_value == 0 or np.isnan(pixel_value):
            continue
        neighbor_indices = neighbors[:, i]
        # Exclude invalid neighbor indices (-1)
        valid_neighbor_indices = neighbor_indices[neighbor_indices >= 0]
        neighbor_values = healpix_map[valid_neighbor_indices]
        # Only keep neighbors with value > 0 and not NaN
        valid_mask = (neighbor_values > 0) & (~np.isnan(neighbor_values))
        for neighbor_value in neighbor_values[valid_mask]:
            pairs.append([pixel_value, neighbor_value])
    return np.array(pairs)

def calculate_pearson_correlation(pairs):
    """
    Calculate the Pearson correlation coefficient using pairs of pixel values.
    Parameters:
        pairs (numpy.ndarray): Array of pairs of pixel values and their neighboring pixel values.
    Returns:
    float: Pearson correlation coefficient.
    """
    if len(pairs) == 0:  # Check if there are no valid pairs
        return np.nan

    pixel_values = pairs[:, 0]
    neighbor_values = pairs[:, 1]
    correlation = np.corrcoef(pixel_values, neighbor_values)[0, 1]
    return correlation


def ripley_k_function(ra, dec, r_max, n_steps=20, area=None):
    """
    Compute Ripley's K-function (approximate flat sky, small area).

    Args:
        ra (array-like): Right Ascension of the points. 
        dec (array-like): Declination of the points. 
        r_max (float): Maximum radius to compute K-function. 
        n_steps (int, optional): Number of radius steps. Defaults to 20. 
        area (float, optional): Area of the region. If None, it will be estimated from the data. 
    Returns: 
        radii (numpy.ndarray): Array of radius values. 
        L (numpy.ndarray): Array of L-function values corresponding to the radii.
    """
    xy = np.column_stack((ra, dec))
    tree = cKDTree(xy)
    n_points = len(ra)

    if area is None:
        area = (ra.max() - ra.min()) * (dec.max() - dec.min())

    radii = np.linspace(0, r_max, n_steps)[1:]  # Skip r=0
    K = np.zeros_like(radii)
    for i, r in enumerate(radii):
        counts = tree.query_ball_point(xy, r)
        n_within = np.array([len(c)-1 for c in counts])
        K[i] = area / (n_points * (n_points - 1)) * n_within.sum()

    L = np.sqrt(K / np.pi)
    return radii, L
class DataPreparation_High_Low_Random:
    """
    --------------------------------
    Data Preparation Class
    --------------------------------
    DataPreparation: Data Preparation class for high-density, low-density, and random subsets of the data.

    __init__: Initialize the DataPreparation class.
    stratify_data: Stratify the data into high-density, low-density, and random subsets.
    save_datasets: Save the high-density, low-density, and random datasets to CSV files.

    Pixel index must be consistent. However the pixel index is not consistent after filtering.
    recreate_datasets_from_healpix_map: Recreate the high-density, low-density, and random datasets from a Healpix map. 
    """
    def __init__(self, data, data_prep_params, mag_col, magcol_error, abs_mag_col, sed_col):
        """
        Initialize the DataPreparation class.

        This class prepares the input data for further analysis by filtering, stratifying, and creating
        necessary data subsets.

        Args:
            data (pd.DataFrame): The input data.
            data_prep_params (dict): The data preparation parameters.   
            mag_col (list): The magnitude columns.
            magcol_error (list): The magnitude error columns.
        """
        # Data
        self.data = data[ra_dec_mask(data, data_prep_params['ra_col'], data_prep_params['dec_col'])]
        #print(f"Data shape: {self.data.shape}")

        # Filter Data
        data_magcut = magcut_i_band(self.data, mag_col[2], data_prep_params['magcut_i_band'])
        #print(f"Data shape after magnitude cut: {data_magcut.shape}")

        # Create Healpix Map
        self.healpix_map, self.data_magcut = create_healpix_map_in_deg2(data_magcut, data_prep_params['nside'], sampling_rate=64, edge_cut=True, ra_col=data_prep_params['ra_col'], dec_col=data_prep_params['dec_col'])


        # Consitent pixel index, need to reconstruct the data after filtering
        necessary_columns = ["id", "ra", "dec", "z"] + mag_col + magcol_error + abs_mag_col + sed_col
        #print(f"Data shape after reconstruction: {data_reconstructed.shape}")
        # High and Low Density Threshold
        threshold = high_density_threshold(self.healpix_map, data_prep_params['mean_shift_sg'])
        print(f"Density threshold for high-density pixels: {threshold:.2f}")
        print(f"Number of pixels: {len(self.healpix_map)}")
        print(f"Number of pixels with density > {threshold:.2f}: {np.sum(self.healpix_map > threshold)}")
        print(f"Number of pixels with density <= {threshold:.2f}: {np.sum(self.healpix_map <= threshold)}")
        print(f"Necessary columns: {necessary_columns}") 
        
        # Stratify Data
        self.high_data, self.low_data, self.random_data = DataPreparation_High_Low_Random.stratify_data(self.data_magcut, self.healpix_map, threshold, necessary_columns, data_prep_params['seed']) 
        self.high_data_without_sampling, self.low_data_without_sampling, self.random_data_without_sampling = DataPreparation_High_Low_Random.stratify_data_without_sampling(self.data_magcut, self.healpix_map, threshold, necessary_columns, data_prep_params['seed'])
        print("Data Preparation complete.")
       


    @staticmethod
    def stratify_data(data_filtered, healpix_map, threshold, necessary_columns, seed):
        """
        Stratify the data into high-density, low-density, and random subsets.

        This function stratifies the input data into high-density, low-density, and random subsets based on the
        density threshold.

        Args:
            data_filtered (pd.DataFrame): The filtered input data.
            healpix_map_deg2 (np.ndarray): The Healpix map of galaxy density in galaxies per square degree.
            seed (int): The random seed for reproducibility.
            threshold (float): The threshold for high-density pixels.
            necessary_columns (list): The necessary columns for the output datasets.
            seed (int): The random seed for reproducibility.
        Returns:
            pd.DataFrame: The high-density subset of the input data.
            pd.DataFrame: The low-density subset of the input data.
            pd.DataFrame: The random subset of the input data.
        """
        # Set random seed
        np.random.seed(seed)
        # High and Low Density Pixels
        high_density_pixels = np.where(healpix_map > threshold)[0]
        print(f"High-density pixels: {len(high_density_pixels)}")
        print(f"The mean of high-density pixels: {np.mean(healpix_map[high_density_pixels])}")
        print(f"The number of galaxies in high-density pixels: {np.sum(healpix_map[high_density_pixels])*hp.nside2pixarea(32, degrees=True)}")
        healpix_map_non_zero = healpix_map[healpix_map > 0]
        low_density_pixels = np.where(healpix_map_non_zero <= threshold)[0]
        print(f"Low-density pixels: {len(low_density_pixels)}")
        low_density_pixels_sampled = np.random.choice(low_density_pixels, size=len(high_density_pixels), replace=False)
        print(f"The mean of low-density pixels: {np.mean(healpix_map[low_density_pixels])}")
        print(f"The number of galaxies in low-density pixels: {np.sum(healpix_map[low_density_pixels])*hp.nside2pixarea(32, degrees=True)}")

        # Random Sample Pixels
        random_sample_pixels = np.where(healpix_map_non_zero)[0]
        print(f"Random sample pixels: {len(random_sample_pixels)}")
        print(f"The mean of random sample pixels: {np.mean(healpix_map[random_sample_pixels])}")
        print(f"The number of galaxies in random sample pixels: {np.sum(healpix_map[random_sample_pixels])*hp.nside2pixarea(32, degrees=True)}")
        random_sample_pixels_sampled = np.random.choice(random_sample_pixels, size=len(high_density_pixels), replace=False)

        print(f"How many high-density pixels are in data filtered: {len(data_filtered[data_filtered['pixel_index'].isin(high_density_pixels)])}")
        print(f"How many low-density pixels are in data filtered: {len(data_filtered[data_filtered['pixel_index'].isin(low_density_pixels_sampled)])}")
        print(f"How many random sample pixels are in data filtered: {len(data_filtered[data_filtered['pixel_index'].isin(random_sample_pixels_sampled)])}")
        # Data subsets
        high_density_data = data_filtered[data_filtered["pixel_index"].isin(high_density_pixels)][necessary_columns]
        low_density_data = data_filtered[data_filtered["pixel_index"].isin(low_density_pixels_sampled)][necessary_columns]
        random_sample_data = data_filtered[data_filtered["pixel_index"].isin(random_sample_pixels_sampled)][necessary_columns]

        print(f"High-density subset size: {len(high_density_data)}")
        print(f"Low-density subset size: {len(low_density_data)}")
        print(f"Random subset size: {len(random_sample_data)}")

        return high_density_data, low_density_data, random_sample_data
    
    @staticmethod
    def stratify_data_without_sampling(data_filtered, healpix_map, threshold, necessary_columns, seed):
        """
        Stratify the data into high-density, low-density, and random subsets.

        This function stratifies the input data into high-density, low-density, and random subsets based on the
        density threshold and without sampling.

        Args:
            data_filtered (pd.DataFrame): The filtered input data.
            healpix_map_deg2 (np.ndarray): The Healpix map of galaxy density in galaxies per square degree.
            seed (int): The random seed for reproducibility.
            threshold (float): The threshold for high-density pixels.
            necessary_columns (list): The necessary columns for the output datasets.
            seed (int): The random seed for reproducibility.
        Returns:
            high_density_data (pd.DataFrame): The high-density subset of the input data.
            low_density_data (pd.DataFrame): The low-density subset of the input data.
            random_sample_data (pd.DataFrame): The random subset of the input data.
        """
        # Set random seed
        np.random.seed(seed)
        # High and Low Density Pixels
        high_density_pixels = np.where(healpix_map > threshold)[0]
        print(f"High-density pixels: {len(high_density_pixels)}")
        print(f"The mean of high-density pixels: {np.mean(healpix_map[high_density_pixels])}")
        print(f"The number of galaxies in high-density pixels: {np.sum(healpix_map[high_density_pixels])*hp.nside2pixarea(32, degrees=True)}")
        
        low_density_pixels = np.where(healpix_map <= threshold)[0]
        print(f"Low-density pixels: {len(low_density_pixels)}")
        print(f"The mean of low-density pixels: {np.mean(healpix_map[low_density_pixels])}")
        print(f"The number of galaxies in low-density pixels: {np.sum(healpix_map[low_density_pixels])*hp.nside2pixarea(32, degrees=True)}")
        # Random Sample Pixels
        random_sample_pixels = np.where(healpix_map)[0]
        print(f"Random sample pixels: {len(random_sample_pixels)}")
        print(f"The mean of random sample pixels: {np.mean(healpix_map[random_sample_pixels])}")
        print(f"The number of galaxies in random sample pixels: {np.sum(healpix_map[random_sample_pixels])*hp.nside2pixarea(32, degrees=True)}")

        print(f"How many high-density pixels are in data filtered: {len(data_filtered['pixel_index'][data_filtered['pixel_index'].isin(high_density_pixels)])}")
        print(f"How many low-density pixels are in data filtered: {len(data_filtered['pixel_index'][data_filtered['pixel_index'].isin(low_density_pixels)])}")
        print(f"How many random sample pixels are in data filtered: {len(data_filtered['pixel_index'][data_filtered['pixel_index'].isin(random_sample_pixels)])}")
        # Data subsets
        high_density_data = data_filtered[data_filtered["pixel_index"].isin(high_density_pixels)][necessary_columns]
        low_density_data = data_filtered[data_filtered["pixel_index"].isin(low_density_pixels)][necessary_columns]
        random_sample_data = data_filtered[data_filtered["pixel_index"].isin(random_sample_pixels)][necessary_columns]

        print(f"High-density subset size: {len(high_density_data)}")
        print(f"Low-density subset size: {len(low_density_data)}")
        print(f"Random subset size: {len(random_sample_data)}")

        return high_density_data, low_density_data, random_sample_data
    
    def recreate_datasets_from_healpix_map(data, healpix_map, necessary_columns):
        """
        Recreate the high-density, low-density, and random datasets from a Healpix map.

        This function recreates the high-density, low-density, and random datasets from a Healpix map.

        Args:
            healpix_map (np.ndarray): The Healpix map of galaxy density in galaxies per square degree.
            necessary_columns (list): The necessary columns for the output datasets.
        """
        #print(f"Valid pixel index: {len(valid_pixel_index)}")
        #print(f"The mean of valid pixel index: {np.mean(healpix_map[valid_pixel_index])}")
        #print(f"The number of galaxies in valid pixel index: {np.sum(healpix_map[valid_pixel_index])*hp.nside2pixarea(32, degrees=True)}")
        data_filtered = data[data["pixel_index"].isin(valid_pixel_index)][necessary_columns]
        #print(f"Data shape after filtering: {data_filtered.shape}")
        return data_filtered

    def save_datasets(self, high_path, low_path, random_path):
        """
        Save the high-density, low-density, and random datasets to CSV files.

        This function saves the high-density, low-density, and random datasets to CSV files.
    
        Args:
            high_path (str): The output path for the high-density dataset.
            low_path (str): The output path for the low-density dataset.
            random_path (str): The output path for the random dataset.
        """
        utils.ensure_directory_exists(high_path)
        utils.ensure_directory_exists(low_path)
        utils.ensure_directory_exists(random_path)
        self.high_data.to_csv(high_path, index=False, compression="bz2")
        self.low_data.to_csv(low_path, index=False, compression="bz2")
        self.random_data.to_csv(random_path, index=False, compression="bz2")
    

class LognormalSimulation:
    """
    --------------------------------
    LognormalSimulation Class
    --------------------------------
    LognormalSimulation: Class for generating a lognormal simulation of galaxies using numpy.
    __init__: Initialize the LognormalSimulation class.
    setup_cosmology: Set up the cosmology parameters.
    run: Run the lognormal simulation and generate the galaxy catalogue, saving to FITS.
    """
    def __init__(self, config, seed=42):
        """
        Initialize the LognormalSimulation class.
        This class sets up the cosmology parameters and prepares to run a lognormal simulation of galaxies.
        It uses the configuration dictionary to set parameters such as cosmology, simulation settings, and galaxy properties.
        This class is designed to generate a galaxy catalogue based on a lognormal simulation, which can be used for further analysis or testing of cosmological models.
        Args:
            config (dict): Configuration dictionary containing simulation parameters.
            seed (int, optional): Random seed for reproducibility. Defaults to 42.
        """
        self.config = config
        self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self.catalogue_dtype = [
            ("RA", float), ("DEC", float), ("Z_TRUE", float), ("PHZ", float),
            ("ZBIN", int), ("G1", float), ("G2", float)
        ]
        self.catalogue = np.empty((0,), dtype=self.catalogue_dtype)
        self.output_fits_path = self.config.get("output_fits_path", "simulated_catalogue.fits")

    def setup_cosmology(self):
        """
        Set up the cosmology parameters using the configuration.
        This function initializes the cosmology parameters based on the configuration dictionary.
        It uses the `camb` library to set the cosmological parameters and creates a `Cosmology` object.
        """
        h, Oc, Ob = self.config["cosmology"].values()
        self.nside = self.config["simulation"]["nside"]
        self.lmax = self.config["simulation"]["lmax"]

        pars = camb.set_params(
            H0=100 * h,
            omch2=Oc * h**2,
            ombh2=Ob * h**2,
            NonLinear=camb.model.NonLinear_both,
        )
        self.pars = pars
        self.cosmo = Cosmology.from_camb(pars)

    def run(self, dndz=None):
        """
        Run the lognormal simulation and generate the galaxy catalogue, saving to FITS.
        This function generates a lognormal simulation of galaxies based on the configuration parameters.
        It sets up the cosmology, computes the matter power spectrum, generates Gaussian fields,
        and samples galaxies from the fields. The resulting galaxy catalogue is saved to a FITS file.
        """
        self.setup_cosmology()
        sim_cfg = self.config["simulation"]
        gal_cfg = self.config["galaxies"]

        zb = glass.distance_grid(self.cosmo, sim_cfg["zmin"], sim_cfg["zmax"], dx=sim_cfg["dx"])
        shells = glass.linear_windows(zb)
        cls = glass.ext.camb.matter_cls(self.pars, self.lmax, shells)
        cls = glass.discretized_cls(cls, nside=self.nside, lmax=self.lmax, ncorr=sim_cfg["ncorr"])
        fields = glass.lognormal_fields(shells)
        gls = glass.solve_gaussian_spectra(fields, cls)
        matter = glass.generate(fields, gls, self.nside, ncorr=sim_cfg["ncorr"], rng=self.rng)

        # Use custom multi-bin dN/dz distribution if provided
        if dndz is not None:
            dndz = np.array(dndz, dtype=float)
            zmax = np.max(dndz)
            zmin = np.min(dndz)
            z = np.linspace(zmin, zmax, len(dndz))  # or use your known z-grid if available
            dndz /= np.trapz(dndz, z)         # Normalize to unit area
            dndz *= gal_cfg["n_arcmin2"]      # Rescale to surface density
            self.zbins = glass.equal_dens_zbins(z, dndz, nbins=gal_cfg["nbins"])
        else:
            # Default glass smail distribution
            z = np.arange(sim_cfg["zmin"], sim_cfg["zmax"], 0.01)
            dndz = glass.smail_nz(z,
                                  z_mode=gal_cfg["z_mode"],
                                  alpha=gal_cfg["alpha"],
                                  beta=gal_cfg["beta"])
            dndz *= gal_cfg["n_arcmin2"]
            self.zbins = glass.equal_dens_zbins(z, dndz, nbins=gal_cfg["nbins"])
        zbins = self.zbins
        # Partition galaxies into redshift shells
        ngal = glass.partition(z, dndz, shells)

        vis = glass.vmap_galactic_ecliptic(nside=self.nside)

        convergence = glass.MultiPlaneConvergence(self.cosmo)
        catalogue_rows = []
        for i, delta_i in enumerate(matter):
            convergence.add_window(delta_i, shells[i])
            kappa_i = convergence.kappa
            gamm1_i, gamm2_i = glass.shear_from_convergence(kappa_i)
            # glass.positions_from_delta expects a numpy RNG
            for gal_lon, gal_lat, gal_count in glass.positions_from_delta(ngal[i], delta_i, gal_cfg["bias"], vis, rng=self.rng):
                gal_z = glass.redshifts(gal_count, shells[i], rng=self.rng)
                gal_phz = glass.gaussian_phz(gal_z, gal_cfg["sigma_z0"], rng=self.rng)
                gal_zbin = np.digitize(gal_phz, np.unique(zbins)) - 1
                gal_eps = glass.ellipticity_intnorm(gal_count, gal_cfg["sigma_e"], rng=self.rng)
                gal_she = glass.galaxy_shear(gal_lon, gal_lat, gal_eps, kappa_i, gamm1_i, gamm2_i)
                rows = np.empty(gal_count, dtype=self.catalogue_dtype)
                rows["RA"], rows["DEC"], rows["Z_TRUE"], rows["PHZ"], rows["ZBIN"] = gal_lon, gal_lat, gal_z, gal_phz, gal_zbin
                rows["G1"], rows["G2"] = gal_she.real, gal_she.imag
                catalogue_rows.append(rows)

        if len(catalogue_rows) > 0:
            self.catalogue = np.concatenate(catalogue_rows)
        else:
            self.catalogue = np.empty(0, dtype=self.catalogue_dtype)

        print(f"Total number of galaxies sampled: {len(self.catalogue):,}")
        from astropy.io import fits
        hdu = fits.BinTableHDU(self.catalogue)
        hdu.writeto(self.output_fits_path, overwrite=True)
        print(f"Catalogue saved to {self.output_fits_path}")
        return self.catalogue
