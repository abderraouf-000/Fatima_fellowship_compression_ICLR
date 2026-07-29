from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import torch

class PCAVisualizer:
    def __init__(self, activations, dataset_name):
        """
        activations: List of Tensors or Arrays per layer, each shaped (2048, 3072)
        dataset_name: Name of the dataset used for visualization
        """
        self.activations = activations
        self.dataset_name = dataset_name
        self.color_map = {
            "wikitext": "tab:blue",
            "c4": "tab:orange",
            "alpaca": "tab:green",
            "GSM8K": "tab:red",}

    def filter_bad_neurons(self, layer_activations, layer_idx):
        """
        Filters out dead neurons (zero variance) and invalid columns (NaN/Inf).
        """
        n_tokens, n_features = layer_activations.shape

        # 1. Check for non-finite values (NaN / Inf) column-wise
        valid_finite_mask = np.isfinite(layer_activations).all(axis=0)

        # 2. Check for zero variance / dead neurons across 2048 tokens
        # Safe standard deviation calculation along token dimension (axis=0)
        feature_stds = np.std(layer_activations, axis=0);

        print(f"Layer {layer_idx}: Feature stds min: {feature_stds.min()}, max: {feature_stds.max()}, mean: {feature_stds.mean()}")

        non_zero_var_mask = feature_stds > 1e-12
        # Combine masks: column must be finite AND have active variance
        good_neurons_mask = valid_finite_mask & non_zero_var_mask
        
        n_good = np.sum(good_neurons_mask)
        n_bad = n_features - n_good

        if n_bad > 0:
            print(f"Layer {layer_idx}: Filtered out {n_bad}/{n_features} bad/dead neurons. "
                  f"Keeping {n_good} active features.")

        if n_good == 0:
            raise ValueError(f"Layer {layer_idx} has NO active neurons! All 3072 features are dead or invalid.")

        return layer_activations[:, good_neurons_mask]




    def visualize(self, layer_idx, n_components=2):
        if layer_idx < 0 or layer_idx >= len(self.activations):
            raise ValueError(f"Layer index {layer_idx} is out of bounds.")

        # Extract layer activations and convert to float64 numpy array
        act = self.activations[layer_idx]

        if isinstance(act, torch.Tensor):
            layer_activations = act.detach().cpu().numpy()
        clean_activations = self.filter_bad_neurons(layer_activations, layer_idx)

        # Perform PCA on the cleaned (2048, N_active) matrix
        pca = PCA(n_components=n_components)
        reduced_activations = pca.fit_transform(clean_activations)
        
        explained_var = pca.explained_variance_ratio_
        print(f"Layer {layer_idx} PCA done -> PC1: {explained_var[0]*100:.2f}%, PC2: {explained_var[1]*100:.2f}% explained variance.")

        return reduced_activations, explained_var

    def matplotlib_visualize(self, layer_idx, save_path=None):
        reduced_activations, explained_var = self.visualize(layer_idx)

        plt.figure(figsize=(8, 6))
        
        # Plot all 2048 tokens in the 2D principal component space
        plt.scatter(
            reduced_activations[:, 0], 
            reduced_activations[:, 1], 
            alpha=0.5, 
            s=12, 
            c=self.color_map.get(self.dataset_name, "tab:blue"), 
            edgecolors="none"
        )
        
        pc1_pct = explained_var[0] * 100
        pc2_pct = explained_var[1] * 100
        
        # plt.title(f"PCA of Activations (2048 Tokens) - Layer {layer_idx}")
        # plt.xlabel(f"Principal Component 1 ({pc1_pct:.2f}% var)")
        # plt.ylabel(f"Principal Component 2 ({pc2_pct:.2f}% var)")
        plt.grid(True, linestyle="--", alpha=0.5)
        
        if save_path is None:
            save_path = f"pca_layer_{layer_idx}_{self.dataset_name}.png"
            
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved visualization to {save_path}\n")