from sklearn.decomposition import PCA
import matplotlib.pyplot as plt



class PCAVisualizer:
    def __init__(self, activations):
        self.activations = activations

    def visualize(self, layer_idx):
        if layer_idx < 0 or layer_idx >= len(self.activations):
            raise ValueError(f"Layer index {layer_idx} is out of bounds.")

        # Get the activations for the specified layer
        layer_activations = self.activations[layer_idx].cpu().numpy()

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