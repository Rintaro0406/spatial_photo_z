import os
import sys
import jax.scipy.special
import jax.scipy.stats
import jax.random as random
import jax.numpy as jnp
import jax
from src.utils import measure_time
from collections import defaultdict
import json
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import scipy.stats as stats
import numpy as np


# Set a random seed for reproducibility
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
# Use platform-specific memory allocator
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
jax.config.update("jax_platform_name", "cpu")
#jax.config.update("jax_platform_name", "gpu")

"""
-----------------------------
Inference Models Functions
-----------------------------

This module contains functions to train and evaluate inference models.

Functions:
    - train_random_forest: Train a Random Forest model
    - train_knn: Train a K-Nearest Neighbors model
    - evaluate_model: Evaluate the model and generate visualizations
    - inference_models_comparison: Class for comparing inference models
    - student_t_test: Perform a Student's t-test on the predicted and true values
    - welch_t_test: Perform a Welch's t-test on the predicted and true values
    - bartlett_test: Perform a Bartlett's test on the predicted and true values
    - get_feature_importance: Get the feature importance of a trained model
    - perform_hypothesis_tests: Perform hypothesis tests on the predicted and true values
"""


def student_t_test(y_test, y_pred):
    """
    Perform a Student's t-test on the predicted and true values. 
    Student t-test is used to determine if there is a significant difference between the means of two groups
    under the assumption that the two samples are independent and have identical variances.

    Args:
        y_test: np.array
        y_pred: np.array    
    """
    return stats.ttest_rel(y_test, y_pred)


def welch_t_test(y_test, y_pred):
    """
    Perform a Welch's t-test on the predicted and true values.
    Welch's t-test is used to determine if there is a significant difference between the means of two groups
    under  more relaxed assumptions than the Student's t-test.

    Args:
        y_test: np.array
        y_pred: np.array
    """
    return stats.ttest_ind(y_test, y_pred, equal_var=False)


def bartlett_test(y_test, y_pred):
    """
    Perform a Bartlett's test on the predicted and true values. 
    Bartlett's test is used to determine if there is a significant difference between the variances of two groups
    under the assumption that the two samples are independent and have identical means.

    Args:
        y_test: np.array
        y_pred: np.array
    """
    return stats.bartlett(y_test, y_pred)


def get_feature_importance(model):
    """
    Get the feature importance of a trained model.

    Args:
        model: RandomForestRegressor

    Returns:
        np.array
    """
    return model.feature_importances_


@measure_time
def train_random_forest(X_train, y_train, random_forest_params):
    """
    Train a Random Forest model.

    Returns:
        RandomForestRegressor

    Args:   
        X_train: np.array
        y_train: np.array
        random_forest_params: dict
    """
    rf = RandomForestRegressor(
        n_estimators=random_forest_params["n_estimators"],
        max_depth=random_forest_params["max_depth"],
        random_state=random_forest_params["random_state"],
    )
    rf.fit(X_train, y_train)
    return rf


@measure_time
def train_knn(X_train, y_train, knn_params):
    """
    Train a K-Nearest Neighbors model.

    Args:
        X_train: np.array
        y_train: np.array
        knn_params: dict

    Returns:
        KNeighborsRegressor
    """
    knn = KNeighborsRegressor(
        n_neighbors=knn_params["neighbors"], metric=knn_params["metric"])
    knn.fit(X_train, y_train)
    return knn


def evaluate_model(y_test, y_pred, train_key, test_key, model_name):
    """
    Evaluate the model and generate visualizations.

    Args:
        y_test: np.array
        y_pred: np.array
        train_key: str
        test_key: str
        model_name: str

    Returns:
        bias: float, bias between the predicted and true values
        delta_z: np.array, difference between the predicted and true values
        mse: float, mean squared error
        se: float, standard error
        r2: float, R2 score
        var: float, variance
        skewness: float, skewness
        kurtosis: float, kurtosis
    """
    bias = np.mean(y_test - y_pred)
    mse = mean_squared_error(y_test, y_pred)
    se = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    delta_z = y_test - y_pred
    var = np.var(delta_z)
    skewness = stats.skew(delta_z)
    kurtosis = stats.kurtosis(delta_z)
    print(f"Model: {model_name} | Train: {train_key} | Test: {test_key} |Bias : {bias} | MSE: {mse} | SE: {se} | R2: {r2} | Var: {var} | Skewness: {skewness} | Kurtosis: {kurtosis}")

    return bias, delta_z, mse, se, r2, var, skewness, kurtosis


def perform_hypothesis_tests(y_test, y_pred):
    """
    Perform hypothesis tests (student t-test, welch t-test, bartlett test) on the predicted and true values.

    Args:
        y_test: np.array
        y_pred: np.array
    """
    p_value_student_t_test = student_t_test(y_test, y_pred)[1]
    p_value_welch_t_test = welch_t_test(y_test, y_pred)[1]
    p_value_bartlett_test = bartlett_test(y_test, y_pred)[1]
    return p_value_student_t_test, p_value_welch_t_test, p_value_bartlett_test


def save_bootstrap_results(summary_stats_result, output_base_dir, filename="results_bootstrap"):
    """
    Save the results to a JSON file.

    Args:
        output_base_dir (str): Directory to save the results.
        filename (str): Name of the JSON file. Default is "results_bootstrap.json".

    Returns:
        output_path (str): Path to the saved JSON file
    """
    os.makedirs(output_base_dir, exist_ok=True)
    for key, summary in summary_stats_result.items():
        output_path = os.path.join(output_base_dir, f"{filename}_{key}.json")
        with open(output_path, "w") as f:
            json.dump(summary, f, indent=4)
        print(f"Saved {key} to {output_path}")


def compute_bootstrap_stats(all_summaries, eval_counts):
    """
    Compute the summary statistics for the bootstrap results.

    Args:
        all_summaries: list
        eval_counts: list

    Returns:
        summary_stats: dict
    """
    summary_stats = {}
    for n in eval_counts:
        summary_acc = defaultdict(list)
        for i in range(n):
            for pair_key, metrics_dict in all_summaries[i].items():
                for stat_key, values in metrics_dict.items():
                    summary_acc[(pair_key, stat_key)].append(values)

        delta_sigma_summary_n = {}
        for (pair_key, stat_key), stat_list in summary_acc.items():
            stat_array = np.array(stat_list)
            mean_stat = np.nanmean(stat_array, axis=0).tolist()
            stderr_stat = (np.nanstd(stat_array, axis=0) / np.sqrt(n)).tolist()
            if pair_key not in delta_sigma_summary_n:
                delta_sigma_summary_n[pair_key] = {}
            delta_sigma_summary_n[pair_key][f"{stat_key}_mean"] = mean_stat
            delta_sigma_summary_n[pair_key][f"{stat_key}_stderr"] = stderr_stat

        summary_stats[f"delta_sigma_summary_{n}"] = delta_sigma_summary_n

    return summary_stats

def get_mu_sigma_from_result(result, N_real=100):
    """
    Given spatial inference result dict, compute mu and sigma^2
    of the lognormal prior via Gamma-Dirichlet sampling + EM.

    Parameters
    ----------
    result : dict
        Output from SpatialRedshiftInference.run_inference()
    N_real : int
        Number of Gamma/Dirichlet samples per pixel.

    Returns
    -------
    mu : ndarray, shape (N_z,)
    sigma2 : ndarray, shape (N_z,)
    N_tot : ndarray, shape (N_pix,)
        Estimated total number of galaxies per pixel.
    """

    # --- Extract needed arrays ---
    mean_alpha_all = result["alpha_final_all"]       # (N_pix, N_z)
    lambda_all = result["lambdas_all"]               # (N_pix, N_z)
    posterior_means_all = result["posterior_means_all"]  # (N_pix, N_z)

    # --- Compute N_tot per pixel ---
    N_tot = lambda_all / posterior_means_all         # (N_pix, N_z)

    # --- Dimensions ---
    N_pix, N_z = mean_alpha_all.shape

    # --- Gamma samples for pi ---
    gamma_samples = np.random.gamma(
        shape=mean_alpha_all[:, None, :],   # (N_pix, 1, N_z)
        scale=1.0,
        size=(N_pix, N_real, N_z)           # (N_pix, N_real, N_z)
    )

    # Normalize → Dirichlet samples (pi)
    pi_samples = gamma_samples / gamma_samples.sum(axis=-1, keepdims=True)

    # --- Lambda samples ---
    lambda_samples = pi_samples * N_tot[:, None, :]   # (N_pix, N_real, N_z)

    # --- EM lognormal update ---
    log_lambda = np.log(lambda_samples)

    mu = log_lambda.mean(axis=(0, 1))                 # (N_z,)
    sigma2 = log_lambda.var(axis=(0, 1), ddof=0)      # (N_z,)

    return mu, sigma2, N_tot
class Inference_Models_Comparison:
    """
    -----------------------------
    Inference Models Comparison Class
    -----------------------------
    Class for comparing inference models.

    Methods:
        - __init__: Initialize the inference model
        - inference_models_comparison: Run the inference process: train and evaluate models based on the configuration.
        - max_depth_search: Search for the optimal maximum depth for the Random Forest model
        - save_result_model_comparison: Save the results to a JSON file
        - save_pvalue_result_model_comparison: Save the p-value results as a 3x3 matrix to a JSON file under the model_name
        - save_result_max_depth_search: Save the results of the max depth search to a JSON file
    """

    def __init__(self, train_datasets, test_datasets, features, target, model_params, data_prep_params):
        """
        Initialize the inference model.

        Args:
            train_datasets: dict
            test_datasets: dict
            features: list
            target: str
            model_params: dict
            data_prep_params: dict
        """
        self.train_datasets = train_datasets
        self.test_datasets = test_datasets
        self.features = features
        self.target = target
        self.models_params = model_params
        self.data_prep_params = data_prep_params
        print("Features: ", self.features)
        print("Target: ", self.target)
        self.results = {}
        self.results_max = {}
        self.p_values = {}

    def inference_models_comparison(self):
        """
        Run the inference process: train and evaluate models based on the configuration. 

        Returns:
            results: results of the inference models such as mse, r2, var, skewness, kurtosis, model_params, y_test, y_pred, delta_z
            p_values: p-values of the hypothesis tests(student_t_test, welch_t_test, bartlett_test)
        """
        # Initialize the output directories
        models_params = self.models_params
        features = self.features
        target = self.target
        train_datasets = self.train_datasets
        test_datasets = self.test_datasets
        results = {model_name: {} for model_name in models_params.keys(
        ) if models_params[model_name]["enabled"]}
        p_values = {model_name: {} for model_name in models_params.keys(
        ) if models_params[model_name]["enabled"]}

        for train_key, train_data in train_datasets.items():
            print(f"Processing training dataset: {train_key}")
            X_train = (
                train_data[features] - train_data[features].mean()) / train_data[features].std()
            y_train = train_data[target]

            # Train and evaluate each enabled model
            trained_models = {}
            for model_name in models_params.keys():
                if not models_params[model_name]["enabled"]:
                    continue

                if model_name == "random_forest":
                    print(f"Training {model_name}...")
                    trained_models[model_name] = train_random_forest(
                        X_train, y_train, models_params[model_name])
                    # Feature importance plot for Random Forest
                    # plot_feature_importance(trained_models[model_name].feature_importances_,self.features,output_dirs[model_name],train_key,model_name)
                # Handle KNN models (e.g., 1nn, 5nn, 10nn, etc.)
                elif "nn" in model_name:
                    print(f"Training {model_name}...")
                    trained_models[model_name] = train_knn(
                        X_train, y_train, models_params[model_name])

                for test_key, test_data in test_datasets.items():
                    print(f"Processing testing dataset: {test_key}")
                    X_test = (
                        test_data[features] - train_data[features].mean()) / train_data[features].std()
                    y_test = test_data[target]

                    # model_output_dir = os.path.join(output_dirs[model_name], f"{train_key}_train_{test_key}_test")
                    # os.makedirs(model_output_dir, exist_ok=True)

                    y_pred = trained_models[model_name].predict(X_test)
                    bias, delta_z, mse, se, r2, var, skewness, kurtosis = evaluate_model(
                        y_test, y_pred, train_key, test_key, model_name)
                    results[model_name][(train_key, test_key)] = {"model_name": model_name, "train_key": train_key, "test_key": test_key, "bias": bias, "mse": mse, "se": se, "r2": r2,
                                                                  "var": var, "skewness": skewness, "kurtosis": kurtosis,
                                                                  "data_prep_params": self.data_prep_params, "model_params": models_params[model_name],
                                                                  "y_test": y_test, "y_pred": y_pred, "delta_z": delta_z}
                    p_value_student_t_test, p_value_welch_t_test, p_value_bartlett_test = perform_hypothesis_tests(
                        y_test, y_pred)
                    p_values[model_name][(train_key, test_key)] = {"model_name": model_name, "train_key": train_key, "test_key": test_key, "p_value_student_t_test": p_value_student_t_test,
                                                                   "p_value_welch_t_test": p_value_welch_t_test, "p_value_bartlett_test": p_value_bartlett_test,
                                                                   "data_prep_params": self.data_prep_params, "model_params": models_params[model_name]}
        self.results = results
        self.p_values = p_values
        return results, p_values

    def max_depth_search(self):
        """
        Search for the optimal maximum depth for the Random Forest model.

        Args:
            max_depths: list

        Returns:
            results: results of the inference models such as mse, r2, var, skewness, kurtosis, model_params, y_test, y_pred, delta_z
        """
        # Initialize the output directories
        models_params = self.models_params
        features = self.features
        target = self.target
        train_datasets = self.train_datasets
        test_datasets = self.test_datasets
        max_depth = models_params["random_forest"]["max_depth"]
        depth_array = np.arange(1, max_depth + 1)
        results_max = {max_depth: {} for max_depth in depth_array}
        for train_key, train_data in train_datasets.items():
            print(f"Processing training dataset: {train_key}")
            X_train = (
                train_data[features] - train_data[features].mean()) / train_data[features].std()
            y_train = train_data[target]
            # Train and evaluate each enabled model
            trained_models = {}
            for depth in depth_array:
                print(f"Training Random Forest with max_depth={depth}...")
                models_params["random_forest"]["max_depth"] = depth
                trained_models[depth] = train_random_forest(
                    X_train, y_train, models_params["random_forest"])
                for test_key, test_data in test_datasets.items():
                    print(f"Processing testing dataset: {test_key}")
                    X_test = (
                        test_data[features] - train_data[features].mean()) / train_data[features].std()
                    y_test = test_data[target]
                    y_pred = trained_models[depth].predict(X_test)
                    y_pred_train = trained_models[depth].predict(X_train)
                    bias, delta_z, mse, se, r2, var, skewness, kurtosis = evaluate_model(
                        y_test, y_pred, train_key, test_key, "random_forest")
                    bias_train, delta_z_train, mse_train, se_train, r2_train, var_train, skewness_train, kurtosis_train = evaluate_model(
                        y_train, y_pred_train, train_key, test_key, "random_forest")
                    results_max[depth][(train_key, test_key)] = {"model_name": "random_forest", "train_key": train_key, "test_key": test_key, "max_depth": depth, "bias": bias, "bias_train": bias_train,
                                                                 "mse": mse, "mse_train": mse_train, "se": se, "se_train": se_train, "r2": r2, "r2_train": r2_train, "var": var, "var_train": var_train,
                                                                 "skewness": skewness, "skewness_train": skewness_train, "kurtosis": kurtosis, "kurtosis_train": kurtosis_train,
                                                                 "data_prep_params": self.data_prep_params, "model_params": models_params["random_forest"],
                                                                 "y_test": y_test, "y_pred": y_pred, "y_pred_train": y_pred_train, "delta_z": delta_z, "delta_z_train": delta_z_train}
        self.results_max = results_max
        return results_max

    def save_result_model_comparison(self, output_base_dir, filename="results.json"):
        """
        Save the results to a JSON file.

        Args:
            output_base_dir (str): Directory to save the results.
            output_dirs (dict): Output directories for each model.
            filename (str): Name of the JSON file. Default is "results.json".

        Returns:    
            output_base_dir (str): Output base directory.
        """
        os.makedirs(
            output_base_dir, exist_ok=True
        )  # Ensure the output directory exists
        output_dirs = {}
        for model_name in self.models_params.keys():
            if self.models_params[model_name]["enabled"]:
                output_dirs[model_name] = os.path.join(
                    output_base_dir, model_name)
                os.makedirs(output_dirs[model_name], exist_ok=True)

        for model_name, results in self.results.items():
            for (train_key, test_key), result in results.items():
                output_dir = os.path.join(
                    output_base_dir, model_name, f"{train_key}_train_{test_key}_test")
                os.makedirs(output_dir, exist_ok=True)
                output_path = os.path.join(output_dir, filename)
                # Convert non-serializable objects to lists
                serializable_result = utils.convert_np(result)
                with open(output_path, "w") as f:
                    json.dump(serializable_result, f, indent=4)
        print(f"Results saved to: {output_base_dir}")
        return output_base_dir

    def save_pvalue_result_model_comparison(self, output_base_dir, filename="pvalue_results.json"):
        """
        Save the p-value results as a 3x3 matrix to a JSON file under the model_name.

        Args:
            output_base_dir (str): Directory to save the results.
            filename (str): Name of the JSON file. Default is "pvalue_results.json".

        Returns:    
            output_base_dir (str): Output base directory.
        """
        os.makedirs(output_base_dir, exist_ok=True)

        for model_name, p_values in self.p_values.items():
            # Initialize a 3x3 matrix for each test type
            pvalue_matrix = {
                "student_t_test": [[None for _ in range(3)] for _ in range(3)],
                "welch_t_test": [[None for _ in range(3)] for _ in range(3)],
                "bartlett_test": [[None for _ in range(3)] for _ in range(3)],
            }
            train_keys = ["high_density", "low_density", "random_density"]
            test_keys = ["high_density", "low_density", "random_density"]

            for i, train_key in enumerate(train_keys):
                for j, test_key in enumerate(test_keys):
                    if (train_key, test_key) in p_values:
                        p_value = p_values[(train_key, test_key)]
                        pvalue_matrix["student_t_test"][i][j] = p_value["p_value_student_t_test"]
                        pvalue_matrix["welch_t_test"][i][j] = p_value["p_value_welch_t_test"]
                        pvalue_matrix["bartlett_test"][i][j] = p_value["p_value_bartlett_test"]

            # Save the matrix as a JSON file under the model_name
            output_dir = os.path.join(output_base_dir, model_name)
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, filename)
            with open(output_path, "w") as f:
                json.dump({"model_name": model_name,
                          "pvalue_matrix": pvalue_matrix}, f, indent=4)
        print(f"P-value results saved to: {output_base_dir}")
        return output_base_dir

    def save_result_max_depth_search(self, output_base_dir, filename="results_max_depth.json"):
        """
        Save the results to a JSON file.

        Args:
            output_base_dir (str): Directory to save the results.
            filename (str): Name of the JSON file. Default is "results_max_depth.json".

        Returns:
            output_base_dir (str): Output base directory.
        """
        output_base_dir = os.path.join(output_base_dir, "random_forest")
        utils.ensure_directory_exists(output_base_dir)
        for max_depth, results in self.results_max.items():
            for (train_key, test_key), result in results.items():
                output_dir = os.path.join(
                    output_base_dir, f"{train_key}_train_{test_key}_test")
                utils.ensure_directory_exists(output_dir)
                filename_max_depth = f"{filename}_{max_depth}.json"
                output_path = os.path.join(output_dir, filename_max_depth)
                # Convert non-serializable objects to lists
                serializable_result = utils.convert_np(result)
                with open(output_path, "w") as f:
                    json.dump(serializable_result, f, indent=4)
        print(f"Max depth results saved to: {output_base_dir}")
        return output_base_dir


class Spatial_Selection_Evaluation:
    """
    -----------------------------
    Spatial Selection Evaluation Class
    -----------------------------
    Class for evaluating the spatial selection process. 

    Methods:
    - spatial_selection_evaluation_single_realization: Evaluate the spatial selection process for a single realization.
    - save_results: Save the results to a specified directory.
    - save_results_per_bin: Save the results per bin to a specified directory.
    - save_pvalue_results_per_bin: Save the p-value results per bin to a specified directory.
    - print_summary_vectors: Print the summary vectors.
    """

    def __init__(self, train_datasets, test_datasets, features, target, model_params, data_prep_params):
        """
        Initialize the inference model.

        Args:
            train_datasets: Input training datasets for the model.
            test_datasets: Input testing datasets for the model.
            features: Features to be used in the model.
            target: Target variable for the model.
            model_params: Parameters for the models.
            data_prep_params: Parameters for data preparation.
        """
        # Initialize the input parameters
        self.train_datasets = train_datasets
        self.test_datasets = test_datasets
        self.features = features
        self.target = target
        self.models_params = model_params
        self.data_prep_params = data_prep_params
        self.bins = data_prep_params["bins"]
        self.bin_edges = [tuple(b) for b in self.bins]
        self.bin_labels = [f"{b[0]}-{b[1]}" for b in self.bins]
        # Initialize the output directories
        self.results_rf = {}
        self.results_1nn_combined = {}
        self.results_1nn = {label: {} for label in self.bin_labels}
        self.delta_sigma_summary = {}
        self.p_values_rf = {}
        self.p_values_1nn_combined = {}
        self.p_values_nn_bins = {label: {} for label in self.bin_labels}

    def spatial_selection_evaluation_single_realization(self):
        """
        Evaluate the spatial selection process for a single realization.

        Returns:
            results_rf: Results of the Random Forest model
            delta_sigma_summary: Summary of the delta sigma values
        """
        # Initialize the output directories
        rf_params = self.models_params["random_forest"]
        knn_params = self.models_params["1nn"]
        summary_dict = {}

        # Train Random Forest on each magnitude ro redshift realization
        for train_key, train_data in self.train_datasets.items():
            print(f"Processing training dataset: {train_key}")
            X_train = (train_data[self.features] -
                       train_data[self.features].mean()) / train_data[self.features].std()
            y_train = train_data[self.target]
            rf = train_random_forest(X_train, y_train, rf_params)
            nn_combined = train_knn(X_train, y_train, knn_params)
            y_train_rf = rf.predict(X_train)

            # Train 1nn on each magnitude ro redshift realization
            for test_key, test_data in self.test_datasets.items():
                print(f"Processing testing dataset: {test_key}")
                X_test = (
                    test_data[self.features] - train_data[self.features].mean()) / train_data[self.features].std()
                y_test = test_data[self.target]
                y_test_rf = rf.predict(X_test)
                y_test_nn = nn_combined.predict(X_test)

                # Save RF performance
                bias_rf, delta_z_rf,  mse_rf, se_rf, r2_rf, var_rf, skewness_rf, kurtosis_rf = evaluate_model(
                    y_test, y_test_rf, train_key, test_key, "random_forest")
                self.results_rf[(train_key, test_key)] = {
                    "bias": bias_rf, "delta_z": delta_z_rf.tolist(), "mse": mse_rf, "se": se_rf, "r2": r2_rf, "var": var_rf, "skewness": skewness_rf, "kurtosis": kurtosis_rf, "y_test": y_test, "y_pred": y_test_rf
                }

                # Save 1nn performance
                bias_nn, delta_z_nn, mse_nn, se_nn, r2_nn, var_nn, skewness_nn, kurtosis_nn = evaluate_model(
                    y_test, y_test_nn, train_key, test_key, "1nn")
                self.results_1nn_combined[(train_key, test_key)] = {
                    "bias": bias_nn, "delta_z": delta_z_nn.tolist(), "mse": mse_nn, "se": se_nn, "r2": r2_nn, "var": var_nn, "skewness": skewness_nn, "kurtosis": kurtosis_nn, "y_test": y_test, "y_pred": y_test_nn
                }

                # P-values for entire test set
                p_student, p_welch, p_bartlett = perform_hypothesis_tests(
                    y_test, y_test_rf)
                self.p_values_rf[(train_key, test_key)] = {
                    "p_value_student_t_test": p_student,
                    "p_value_welch_t_test": p_welch,
                    "p_value_bartlett_test": p_bartlett
                }
                p_student, p_welch, p_bartlett = perform_hypothesis_tests(
                    y_test, y_test_nn)
                self.p_values_1nn_combined[(train_key, test_key)] = {
                    "p_value_student_t_test": p_student,
                    "p_value_welch_t_test": p_welch,
                    "p_value_bartlett_test": p_bartlett
                }

                # Bin test data by predicted z
                bin_means = []
                bin_mses = []
                bin_stds = []
                bins_ses = []
                bins_r2s = []
                bins_vars = []
                bins_skewness = []
                bins_kurtosis = []

                # Train 1nn on each magnitude ro redshift realization
                for (bin_start, bin_end), label in zip(self.bin_edges, self.bin_labels):
                    print(f"Processing bin: {label}")
                    # Binning using RF predictions on test data
                    mask = (y_test_rf >= bin_start) & (y_test_rf < bin_end)
                    if np.sum(mask) == 0:
                        bin_means.append(np.nan)
                        bin_stds.append(np.nan)
                        bin_mses.append(np.nan)
                        bins_ses.append(np.nan)
                        bins_r2s.append(np.nan)
                        bins_vars.append(np.nan)
                        bins_skewness.append(np.nan)
                        bins_kurtosis.append(np.nan)
                        continue

                    X_bin = X_test[mask]
                    y_bin_true = y_test[mask]
                    y_bin_pred_rf = y_test_rf[mask]

                    # Binning using RF predictions on train data
                    X_train_bin = X_train[(y_train_rf >= bin_start) & (
                        y_train_rf < bin_end)]
                    y_train_bin = y_train[(y_train_rf >= bin_start) & (
                        y_train_rf < bin_end)]

                    if len(X_train_bin) < 1 or len(X_bin) < 1:
                        bin_means.append(np.nan)
                        bin_stds.append(np.nan)
                        bin_mses.append(np.nan)
                        bins_ses.append(np.nan)
                        bins_r2s.append(np.nan)
                        bins_vars.append(np.nan)
                        bins_skewness.append(np.nan)
                        bins_kurtosis.append(np.nan)
                        continue
                    # Train 1nn on the bin using train data
                    model_1nn = train_knn(X_train_bin, y_train_bin, knn_params)

                    # Predict on the bin using test data
                    y_pred_1nn = model_1nn.predict(X_bin)
                    delta_z = y_bin_true - y_pred_1nn
                    bin_means.append(np.mean(delta_z))
                    bin_stds.append(np.std(delta_z))
                    bin_mses.append(mean_squared_error(y_bin_true, y_pred_1nn))
                    bins_ses.append(
                        np.sqrt(mean_squared_error(y_bin_true, y_pred_1nn)))
                    bins_r2s.append(r2_score(y_bin_true, y_pred_1nn))
                    bins_vars.append(np.var(delta_z))
                    bins_skewness.append(stats.skew(delta_z))
                    bins_kurtosis.append(stats.kurtosis(delta_z))
                    self.results_1nn[label][(train_key, test_key)] = {
                        "bias": np.mean(delta_z), "delta_z": delta_z.tolist(), "mse": mean_squared_error(y_bin_true, y_pred_1nn), "se": np.sqrt(mean_squared_error(y_bin_true, y_pred_1nn)), "r2": r2_score(y_bin_true, y_pred_1nn), "var": np.var(delta_z), "skewness": stats.skew(delta_z), "kurtosis": stats.kurtosis(delta_z), "y_test": y_bin_true, "y_pred": y_pred_1nn
                    }
                    # P-values for entire bin
                    p_student, p_welch, p_bartlett = perform_hypothesis_tests(
                        y_bin_true, y_pred_1nn)
                    self.p_values_nn_bins[label][(train_key, test_key)] = {
                        "p_value_student_t_test": p_student,
                        "p_value_welch_t_test": p_welch,
                        "p_value_bartlett_test": p_bartlett
                    }
                    print(
                        f"P-values for {label} - Train: {train_key}, Test: {test_key}")
                    print(f"Student's t-test: {p_student}")
                    print(f"Welch's t-test: {p_welch}")
                    print(f"Bartlett's test: {p_bartlett}")

                key = f"{train_key}_{test_key}"
                summary_dict[key] = {
                    "bias_per_bin": bin_means,
                    "scatter_per_bin": bin_stds,
                    "mse_per_bin": bin_mses,
                    "se_per_bin": bins_ses,
                    "r2_per_bin": bins_r2s,
                    "var_per_bin": bins_vars,
                    "skewness_per_bin": bins_skewness,
                    "kurtosis_per_bin": bins_kurtosis,
                }

        self.delta_sigma_summary = summary_dict
        print("Spatial Selection Evaluation Completed")
        return self.delta_sigma_summary

    def print_summary_vectors(self):
        """
        Print the summary vectors.

        Returns:
            summary: A dictionary containing the summary vectors for each train-test pair.
        """
        summary = {}
        for key, values in self.delta_sigma_summary.items():
            train_key, test_key = key.split("_")
            summary[f"delta_z_{train_key}_{test_key}"] = values["bias_per_bin"]
            summary[f"sig_z_{train_key}_{test_key}"] = values["scatter_per_bin"]
            summary[f"mse_{train_key}_{test_key}"] = values["mse_per_bin"]
            summary[f"se_{train_key}_{test_key}"] = values["se_per_bin"]
            summary[f"r2_{train_key}_{test_key}"] = values["r2_per_bin"]
            summary[f"var_{train_key}_{test_key}"] = values["var_per_bin"]
            summary[f"skewness_{train_key}_{test_key}"] = values["skewness_per_bin"]
            summary[f"kurtosis_{train_key}_{test_key}"] = values["kurtosis_per_bin"]
        return summary

    def save_results(self, output_base_dir, filename="results_spatial_selection.json"):
        """
        Save the results to a JSON file.

        Args:
            output_base_dir (str): Directory to save the results.
            filename (str): Name of the JSON file. Default is "results_spatial_selection.json".

        Returns:
            output_path (str): Path to the saved JSON file
        """
        os.makedirs(output_base_dir, exist_ok=True)
        output_path = os.path.join(output_base_dir, filename)
        serializable_result = utils.convert_np(self.delta_sigma_summary)
        with open(output_path, "w") as f:
            json.dump(serializable_result, f, indent=4)
        print(f"Results saved to: {output_path}")
        return output_path

    def save_results_per_bin(self, output_base_dir, filename="results_1nn.json"):
        """
        Save the results to a JSON file.

        Args:
            output_base_dir (str): Directory to save the results.
            filename (str): Name of the JSON file. Default is "results_1nn.json".

        Returns:
            output_base_dir (str): Output base directory.
        """
        os.makedirs(output_base_dir, exist_ok=True)
        for label in self.bin_labels:
            bin_dir = os.path.join(output_base_dir, label)
            os.makedirs(bin_dir, exist_ok=True)
            for (train_key, test_key), result in self.results_1nn[label].items():
                result_path = os.path.join(
                    bin_dir, f"{train_key}_train_{test_key}_test.json")
                with open(result_path, "w") as f:
                    json.dump(utils.convert_np(result), f, indent=4)

    def save_pvalue_results_per_bin(self, output_base_dir, filename="p_values.json"):
        """
        Save the p-value results to a JSON file.

        Args:
            output_base_dir (str): Directory to save the results.
            filename (str): Name of the JSON file. Default is "p_values.json".

        Returns:
            output_base_dir (str): Output base directory.
        """
        os.makedirs(output_base_dir, exist_ok=True)
        for label in self.bin_labels:
            bin_dir = os.path.join(output_base_dir, label)
            os.makedirs(bin_dir, exist_ok=True)
            pvalue_matrix = {
                "student_t_test": [[None for _ in range(3)] for _ in range(3)],
                "welch_t_test": [[None for _ in range(3)] for _ in range(3)],
                "bartlett_test": [[None for _ in range(3)] for _ in range(3)],
            }
            train_keys = ["high_density", "low_density", "random_sample"]
            test_keys = ["high_density", "low_density", "random_sample"]
            for i, train_key in enumerate(train_keys):
                for j, test_key in enumerate(test_keys):
                    key = (train_key, test_key)
                    if key in self.p_values_nn_bins[label]:
                        p_value = self.p_values_nn_bins[label][key]
                        pvalue_matrix["student_t_test"][i][j] = p_value["p_value_student_t_test"]
                        pvalue_matrix["welch_t_test"][i][j] = p_value["p_value_welch_t_test"]
                        pvalue_matrix["bartlett_test"][i][j] = p_value["p_value_bartlett_test"]
            output_path = os.path.join(bin_dir, filename)
            with open(output_path, "w") as f:
                json.dump(pvalue_matrix, f, indent=4)


class PixelRedshiftInference:
    """
    Bayesian inference of redshift distribution for a single HEALPix pixel using Dirichlet process and JAX.
    This class implements a Bayesian inference model for estimating the redshift distribution of galaxies in a given HEALPix pixel.
    It uses a Dirichlet process to model the distribution of redshifts and JAX for efficient computation.
    The model is designed to work with a set of filtered data and pixel indices, allowing for the selection of a random pixel and the computation of redshift distributions.
    The class provides methods for selecting a random pixel, obtaining pixel data, and running the inference process.
    It also includes methods for computing log grid lists, histograms, and Dirichlet inference.
    The results of the inference process include the pixel index, redshift data, noisy redshift data, grid, histograms, Dirichlet parameters, and samples from the Dirichlet posterior.

    Methods:
        - __init__: Initialize the PixelRedshiftInference class with filtered data and pixel indices.
        - select_random_pixel: Select a random pixel from the filtered data.
        - get_pixel_data: Get redshift data for a given pixel index.
        - run_inference: Run the inference process for the selected pixel, including Dirichlet inference and sampling from the posterior.
    - compute_log_grid_list: Compute log grid lists for the noisy redshift data.
    """

    def __init__(self, data_filtered, pixel_indices, key_seed, gal_sig_noisy=0.1, gal_bin_num=20, sample_num=1000, z_true=None, z_noisy=None):
        """
        Initialize the PixelRedshiftInference class with filtered data and pixel indices.
        Args:
            data_filtered: Filtered data containing redshift information.
            pixel_indices: Indices of the pixels to be analyzed.
            key_seed: Random seed for reproducibility (default: 42).
            gal_sig_noisy: Standard deviation of the noise added to the redshift data (default: 0.1).
            gal_bin_num: Number of bins for the redshift histogram (default: 20).
            sample_num: Number of samples to draw from the Dirichlet posterior (default: 1000).
        """
        # Initialize the input parameters
        self.data_filtered = data_filtered
        self.pixel_indices = pixel_indices
        self.key_seed = key_seed
        self.gal_sig_noisy = gal_sig_noisy
        self.gal_bin_num = gal_bin_num
        self.sample_num = sample_num
        self.z_true = z_true  # True redshift data, if available
        self.z_noisy = z_noisy  # Noisy redshift data, if available

    def select_random_pixel(self):
        """
        Select a random pixel from the filtered data.
        Returns:
            pixel_index: Index of the selected pixel.
        """
        # Select a random pixel index from the filtered data
        key = random.PRNGKey(self.key_seed)
        idx = jax.random.randint(key, shape=(
            1,), minval=0, maxval=len(self.pixel_indices))
        pixel_index = self.pixel_indices[idx][0]
        return pixel_index

    def get_pixel_data(self, pixel_index, z_col="z"):
        """
        Get redshift data for a given pixel index.
        Args:
            pixel_index: Index of the pixel for which to retrieve redshift data.
            z_col: Column name for the redshift data in the filtered data (default: "z").
        Returns:
            z_pixel: Redshift data for the specified pixel index.
        """
        # Get redshift data for the specified pixel index
        # Filter the data to get the redshift values for the selected pixel
        pixel_data = self.data_filtered[self.data_filtered["pixel_index"] == pixel_index]
        z_pixel = jnp.array(pixel_data[z_col])
        return z_pixel

    def run_inference(self):
        """
        Run the inference process for the selected pixel, including Dirichlet inference and sampling from the posterior.
        Returns:
            results: Dictionary containing the results of the inference process, including pixel index, redshift data, noisy redshift data, grid, histograms, Dirichlet parameters, and samples from the Dirichlet posterior.
        """
        # Select a random pixel and get redshift data
        pixel_index = self.select_random_pixel()
        if self.z_true is None:
            z_pixel = self.get_pixel_data(pixel_index, z_col="z")
        else:
            z_pixel = self.get_pixel_data(pixel_index, z_col=self.z_true)
        gal_num = len(z_pixel)
        gal_low = jnp.min(z_pixel)
        gal_high = jnp.max(z_pixel)
        gal_mean = jnp.mean(z_pixel)
        gal_sig_true = jnp.std(z_pixel)
        bin_size = (gal_high - gal_low) / self.gal_bin_num

        key = random.PRNGKey(self.key_seed)
        if self.z_noisy is None:
            z_noisy = z_pixel + \
                random.normal(key, shape=z_pixel.shape) * \
                (self.gal_sig_noisy * (1 + z_pixel))
        else:
            z_noisy = self.get_pixel_data(pixel_index, z_col=self.z_noisy)
        grid = jnp.linspace(gal_low, gal_high, self.gal_bin_num)

        def compute_log_grid_list(data_noisy, grid):
            """
            Compute log grid lists for the noisy redshift data.
            Args:
                data_noisy: Noisy redshift data.
                grid: Grid for the histogram.
            Returns:
                log_grid_list: Logarithm of the grid list.
            """
            # Compute the log grid list for the noisy redshift data
            # This function computes the log grid list for the noisy redshift data
            cdf_diff = jax.vmap(lambda noisy: jax.scipy.stats.norm.cdf(grid[1:], noisy, self.gal_sig_noisy) -
                                jax.scipy.stats.norm.cdf(grid[:-1], noisy, self.gal_sig_noisy))
            grid_list = cdf_diff(data_noisy)
            log_grid_list = jnp.log(grid_list + 1e-10)
            return log_grid_list

        log_grid_list = compute_log_grid_list(z_noisy, grid)

        # Histograms for diagnostics
        hist, _ = jnp.histogram(z_pixel, bins=grid)
        hist_noisy, _ = jnp.histogram(z_noisy, bins=grid)

        # Dirichlet inference
        alpha_trace = [jnp.ones((len(grid) - 1))]

        def update_alpha(alpha_prev, _):
            # Update the Dirichlet parameters using the log grid list
            dig = jax.scipy.special.digamma(
                alpha_prev) - jax.scipy.special.digamma(jnp.sum(alpha_prev))
            matrix_grid = jnp.exp(dig + log_grid_list)
            gamma_matrix = matrix_grid / \
                jnp.sum(matrix_grid, axis=1, keepdims=True)
            nk = jnp.sum(gamma_matrix, axis=0)
            alpha_next = nk + alpha_trace[0]
            return alpha_next, alpha_next

        _, alpha_trace_scan = jax.lax.scan(
            update_alpha, alpha_trace[0], None, length=100)
        alpha_final = alpha_trace_scan[-1]

        # Sample from Dirichlet posterior
        sample_key = random.PRNGKey(self.key_seed)
        sample_pz = random.dirichlet(
            sample_key, alpha_final, shape=(self.sample_num,))

        # Return results
        return {
            "pixel_index": pixel_index,
            "z_pixel": z_pixel,
            "z_noisy": z_noisy,
            "grid": grid,
            "hist": hist,
            "hist_noisy": hist_noisy,
            "alpha_final": alpha_final,
            "sample_pz": sample_pz,
            "bin_size": bin_size,
            "gal_num": gal_num,
            "gal_low": gal_low,
            "gal_high": gal_high,
            "gal_mean": gal_mean,
            "gal_sig_true": gal_sig_true,
        }


class SpatialRedshiftInference:
    """
    Bayesian inference of redshift distributions for all HEALPix pixels using Dirichlet process and JAX.
    This class implements a Bayesian inference model for estimating the redshift distribution of galaxies in multiple HEALPix pixels.
    It uses a Dirichlet process to model the distribution of redshifts and JAX for efficient computation.
    The model is designed to work with a set of filtered data and pixel indices, allowing for the selection of multiple pixels and the computation of redshift distributions.
    The class provides methods for running the inference process for all pixels, including Dirichlet inference and sampling from the posterior.
    The results of the inference process include the mean posterior, histograms, and Dirichlet parameters for all pixels.
    Methods:
        - __init__: Initialize the SpatialRedshiftInference class with filtered data and parameters.
        - run_inference: Run the inference process for all pixels, including Dirichlet inference and sampling from the posterior.
    """

    def __init__(self, data_filtered, gal_sig_noisy=0.1, gal_bin_num=20, gal_bin_max=1.0, gal_bin_min=0.0, sample_num=1000, seed=42, z_true=None, z_noisy=None):
        """
        Initialize the SpatialRedshiftInference class with filtered data and parameters.
        Args:
            data_filtered: Filtered data containing redshift information.
            gal_sig_noisy: Standard deviation of the noise added to the redshift data (default: 0.1).
            gal_bin_num: Number of bins for the redshift histogram (default: 20).
            sample_num: Number of samples to draw from the Dirichlet posterior (default: 1000).
            seed: Random seed for reproducibility (default: 42).
            z_true: True redshift data, if available (default: None).
            z_noisy: Noisy redshift data, if available (default: None).
        """
        # Initialize the input parameters
        self.data_filtered = data_filtered
        self.gal_sig_noisy = gal_sig_noisy
        self.gal_bin_num = gal_bin_num
        self.gal_bin_max = gal_bin_max
        self.gal_bin_min = gal_bin_min
        self.sample_num = sample_num
        self.seed = seed
        self.z_true = z_true
        self.z_noisy = z_noisy

    def run_inference(self):
        """
        Run the inference process for all pixels, including Dirichlet inference and sampling from the posterior.
        Returns:
            results: Dictionary containing the results of the inference process, including mean posterior, histograms, and Dirichlet parameters for all pixels.
        """
        posterior_means = []
        lambdas = []
        hists = []
        hists_noisy = []
        alpha_finals = []
        est_z_all = []
        z_noisy_all = []
        z_true_all = []
        est_z_mean_all = []
        z_noisy_mean_all = []
        z_true_mean_all = []
        
        unique_pixels = self.data_filtered["pixel_index"].unique()
        for i, pix in enumerate(unique_pixels):
            gal_in_pixel = self.data_filtered[self.data_filtered["pixel_index"] == pix]
            if self.z_true is None:
                z_pixel = gal_in_pixel["z"].values
            else:
                z_pixel = PixelRedshiftInference.get_pixel_data(
                    self, pix, z_col=self.z_true)
            gal_num = len(z_pixel)
            if gal_num < 2:
                continue
            grid = jnp.linspace(self.gal_bin_min, self.gal_bin_max, self.gal_bin_num)

            key_pix = random.PRNGKey(self.seed + int(pix))

            # If no externally provided noisy redshifts, generate synthetic ones
            if self.z_noisy is None:
                z_pixel = jnp.array(z_pixel)
                noise = random.normal(key_pix, shape=(gal_num,))
                z_noisy = z_pixel + noise * self.gal_sig_noisy * (1 + z_pixel)
            else:
                # Use provided noisy redshifts from the dataset
                z_noisy = PixelRedshiftInference.get_pixel_data(
                    self, pix, z_col=self.z_noisy)
            # Ensure z_noisy is a JAX array
            z_noisy = jnp.array(z_noisy)

            def compute_log_grid_list(data_noisy, grid):
                cdf_diff = jax.vmap(lambda noisy: jax.scipy.stats.norm.cdf(grid[1:], noisy, self.gal_sig_noisy) -
                                    jax.scipy.stats.norm.cdf(grid[:-1], noisy, self.gal_sig_noisy))
                grid_list = cdf_diff(data_noisy)
                log_grid_list = jnp.log(grid_list + 1e-10)
                return log_grid_list

            log_grid_list_pix = compute_log_grid_list(z_noisy, grid)
            alpha = jnp.ones((self.gal_bin_num - 1,))

            def update_alpha(alpha_prev, _):
                dig = jax.scipy.special.digamma(
                    alpha_prev) - jax.scipy.special.digamma(jnp.sum(alpha_prev))
                matrix_grid = jnp.exp(dig + log_grid_list_pix)
                gamma_matrix = matrix_grid / \
                    jnp.sum(matrix_grid, axis=1, keepdims=True)
                nk = jnp.sum(gamma_matrix, axis=0)
                alpha_next = nk + alpha
                return alpha_next, alpha_next

            _, alpha_trace_pix = jax.lax.scan(
                update_alpha, alpha, None, length=100)
            alpha_final = alpha_trace_pix[-1]
            posterior_mean = alpha_final / jnp.sum(alpha_final)
            lambda_i = posterior_mean * gal_num
            hist, _ = jnp.histogram(z_pixel, bins=grid)
            hist_noisy, _ = jnp.histogram(z_noisy, bins=grid)

            # Save results
            posterior_means.append(posterior_mean)
            lambdas.append(lambda_i)
            hists.append(hist)
            hists_noisy.append(hist_noisy)
            alpha_finals.append(alpha_final)
            z_noisy_all.append(z_noisy)
            z_true_all.append(z_pixel)

            # Draw pi ~ Dirichlet(alpha_final)
            key_dir, key_cat = random.split(
                random.PRNGKey(self.seed + 1000 + int(pix)))
            pi_sample = random.dirichlet(key_dir, alpha_final)
            # Compute bin centers
            bin_centers = 0.5 * (grid[:-1] + grid[1:])

            # Draw z_est ~ Categorical(pi_sample)
            cat_indices = random.categorical(
                key_cat, jnp.log(pi_sample), shape=(gal_num,))
            z_samples = bin_centers[cat_indices]
            est_z_all.append(z_samples)

            est_z_mean = jnp.mean(z_samples)
            z_noisy_mean = jnp.mean(z_noisy)
            z_true_mean = jnp.mean(z_pixel)
            est_z_mean_all.append(est_z_mean)
            z_noisy_mean_all.append(z_noisy_mean)
            z_true_mean_all.append(z_true_mean)
        # Convert to arrays
        posterior_means_all = jnp.stack(posterior_means)
        lambdas_all = jnp.stack(lambdas)
        hists_all = jnp.stack(hists)
        hists_noisy_all = jnp.stack(hists_noisy)
        alpha_final_all = jnp.stack(alpha_finals)

        # Convert est_z_all to a single array
        est_z_all = jnp.concat(est_z_all, axis=0)
        z_noisy_all = jnp.concat(z_noisy_all, axis=0)
        z_true_all = jnp.concat(z_true_all, axis=0)

        # Convert est_z_mean_all, z_noisy_mean_all, and z_true_mean_all to arrays
        est_z_mean_all = jnp.array(est_z_mean_all)
        z_noisy_mean_all = jnp.array(z_noisy_mean_all)
        z_true_mean_all = jnp.array(z_true_mean_all)
        # Averages
        mean_posterior = jnp.mean(posterior_means_all, axis=0)
        mean_alpha = jnp.mean(alpha_final_all, axis=0)
        mean_hists = jnp.mean(hists_all, axis=0)
        mean_hists_noisy = jnp.mean(hists_noisy_all, axis=0)

        # Use the last grid (all grids are the same shape)
        grid = jnp.linspace(self.gal_bin_min, self.gal_bin_max, self.gal_bin_num)

        return {
            "mean_posterior": mean_posterior,
            "mean_alpha": mean_alpha,
            "mean_hists": mean_hists,
            "mean_hists_noisy": mean_hists_noisy,
            "grid": grid,
            "sample_num": self.sample_num,
            "posterior_means_all": posterior_means_all,
            "hists_all": hists_all,
            "hists_noisy_all": hists_noisy_all,
            "lambdas_all": lambdas_all,
            "alpha_final_all": alpha_final_all,
            "est_z_all": est_z_all,
            "z_noisy_all": z_noisy_all,
            "z_true_all": z_true_all,
            "est_z_mean_all": est_z_mean_all,
            "z_noisy_mean_all": z_noisy_mean_all,
            "z_true_mean_all": z_true_mean_all,
        }
