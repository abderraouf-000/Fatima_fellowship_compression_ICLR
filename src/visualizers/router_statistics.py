import matplotlib.pyplot as plt
import torch
## do not use type3 font
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42



class RouterStatisticsVisualizer:

    def __init__(self, num_experts, layer_idx, dataset=None):
        self.num_experts = num_experts
        self.layer_idx = layer_idx
        self.dataset = dataset

    def historgram_visualize(self, layer_gate_logits):
        """
        Visualizes the histogram of gate logits for a specific layer.
        """

        ## Extract indices top k experts based on gate logits
        k = 8
        top_k_indices = torch.topk(layer_gate_logits, k=k, dim=-1).indices
        print(f"Experts Chosen as Top-{k} for layer {self.layer_idx}: {top_k_indices.cpu().numpy()}, shape: {top_k_indices.shape}")
        print("Numpy array of top-k expert indices shape:")
        print(top_k_indices.cpu().numpy().shape)
        print("--------------------------------")
        plt.figure(figsize=(10, 6))
        plt.hist(top_k_indices.cpu().numpy().flatten(), bins=self.num_experts, alpha=0.7)
        plt.title(f'Experts Chosen as Top-{k} for layer {self.layer_idx}')
        plt.xlabel(f'Top-{k} Expert Indices')
        plt.ylabel('Frequency')
        plt.grid(True)
        plt.savefig(f'gate_logits_histogram_layer_{self.layer_idx}_{self.dataset}.png', dpi=300)
        plt.close()
