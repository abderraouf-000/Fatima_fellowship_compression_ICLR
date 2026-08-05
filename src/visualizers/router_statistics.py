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


    def calculate_entropy_distribution(self, layer_gate_probabilities):
        """
        Calculates the entropy distribution of gate logits for a specific layer.
        """
        # Apply softmax to get probabilities
        # probabilities = torch.softmax(layer_gate_logits, dim=-1)
        
        # Calculate entropy
        # the shape is (tokens, experts_probabilities), we want to calculate entropy for each token across experts, and the average across all tokens

        entropy = -torch.sum(layer_gate_probabilities * torch.log(layer_gate_probabilities + 1e-10), dim=-1)  # Adding a small value to avoid log(0)
        print(f"Layer {self.layer_idx}: Entropy shape: {entropy.shape}, dtype: {entropy.dtype}, device: {entropy.device}")
        average_entropy = torch.mean(entropy);

        print(f"Layer {self.layer_idx}: Average Entropy of Gate Logits: {average_entropy.item()}, shape: {average_entropy.shape}")
        
        return average_entropy.cpu().numpy()  # Return as a numpy array for easier visualization;


    
    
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
        plt.xlabel(f'Expert Indices')
        plt.ylabel('Frequency')
        plt.grid(True)
        plt.savefig(f'gate_logits_histogram_layer_{self.layer_idx}_{self.dataset}.png', dpi=300)
        plt.close()
