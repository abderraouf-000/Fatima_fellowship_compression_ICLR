from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np
import torch


class PCAVisualizer:
    def __init__(self, activations):
        self.activations = activations
        

    # def load_precalculated_activations(self, activations):
    #     ## Load from a tor
    #     self.activations = activations


    def visualize(self, layer_idx):
        if layer_idx < 0 or layer_idx >= len(self.activations):
            raise ValueError(f"Layer index {layer_idx} is out of bounds.")

        # Get the activations for the specified layer
        layer_activations = self.activations[layer_idx].cpu().numpy()
        if not np.isfinite(layer_activations).all():
            print(f"Warning: NaNs or Infs detected in Layer {layer_idx} activations!")
            layer_activations = np.nan_to_num(layer_activations, nan=0.0, posinf=0.0, neginf=0.0)



        print(f"Layer {layer_idx} activations shape: {layer_activations.shape}, mean: {layer_activations.mean()}, std: {layer_activations.std()}")
        # Perform PCA
        pca = PCA(n_components=2)

        reduced_activations = pca.fit_transform(layer_activations)

        return reduced_activations

    def matplotlib_visualize(self, layer_idx):
        reduced_activations = self.visualize(layer_idx)

        plt.figure(figsize=(8, 6))
        plt.scatter(reduced_activations[:, 0], reduced_activations[:, 1], alpha=0.5)
        plt.title(f"PCA of Activations for Layer {layer_idx}")
        plt.xlabel("Principal Component 1")
        plt.ylabel("Principal Component 2")
        plt.grid()
        plt.savefig(f"pca_layer_{layer_idx}.png")
        plt.close()