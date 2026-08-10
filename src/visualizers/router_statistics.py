import matplotlib.pyplot as plt
import torch
## do not use type3 font
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42



class RouterStatisticsVisualizer:

    def __init__(self, num_experts, dataset=None, layer_idx=None):
        self.num_experts = num_experts
        self.layer_idx = layer_idx
        self.dataset = dataset






    def calculate_entropy_distribution(self, all_layers_gate_probabilities):
        """
        Calculates the entropy distribution of gate logits for a specific layer.
        """
        # Apply softmax to get probabilities
        # probabilities = torch.softmax(layer_gate_logits, dim=-1)
        
        # Calculate entropy
        # the shape is (tokens, experts_probabilities), we want to calculate entropy for each token across experts, and the average across all tokens
        layer_entropies = []
        for count, layer_gate_probabilities in enumerate(all_layers_gate_probabilities):
            entropy = -torch.sum(layer_gate_probabilities * torch.log(layer_gate_probabilities + 1e-10), dim=-1)  # Adding a small value to avoid log(0)
            average_entropy = torch.mean(entropy)
            layer_entropies.append(average_entropy.item())
            
        return layer_entropies





    def covariance_plot(self, cov, layer_idx):
        plt.figure(figsize=(8, 7))
        plt.imshow(cov, aspect="auto")
        plt.colorbar(label="Covariance")
        plt.xlabel("Expert")
        plt.ylabel("Expert")
        plt.title(f"Router Logit Covariance — Layer {layer_idx} - {self.dataset}")
        plt.tight_layout()
        plt.savefig(f'router_covariance_{self.dataset}_layer{layer_idx}.png', dpi=300)
        plt.close()




    def correlation_plot(self, correlation, layer_idx):
        plt.figure(figsize=(8, 7))
        plt.imshow(correlation, aspect="auto")
        plt.colorbar(label="correlation")
        plt.xlabel("Expert")
        plt.ylabel("Expert")
        plt.title(f"Router Logit correlation — Layer {layer_idx} - {self.dataset}")
        plt.tight_layout()
        plt.savefig(f'router_correlation_{self.dataset}_layer{layer_idx}.png', dpi=300)
        plt.close()










    def entropy_plot_per_layer(self, all_layers_gate_probabilities):
        """
        Plots the entropy distribution of gate logits for all layers.
        """
        layer_entropies = self.calculate_entropy_distribution(all_layers_gate_probabilities)
        
        plt.figure(figsize=(10, 6))
        ## plot as a function of layer index, with x-axis as layer index and y-axis as average entropy
        plt.plot(range(len(layer_entropies)), layer_entropies, marker='o')
        plt.title(f'Entropy Distribution of Gate Logits per Layer for {self.dataset}')
        plt.xlabel('Layer Index')
        plt.ylabel('Average Entropy')
        plt.xticks(range(len(layer_entropies)))
        plt.grid(True)
        plt.savefig(f'gate_entropy_{self.dataset}.png', dpi=300)
        plt.close()








    












    def plot_multiple_calibration_metrics(
        self,
        metrics,
        filename,
        ylabel,
        title,
    ):
        plt.figure(figsize=(12, 6))
        for pair_name, layer_values in metrics.items():
            layers = sorted(layer_values.keys())
            values = [
                layer_values[layer]
                for layer in layers
            ]
            print(f"pariname : {pair_name}; values : {values}")
            plt.plot(
                layers,
                values,
                marker="o",
                linewidth=2,
                markersize=4,
                label=pair_name,
            )
        plt.xlabel("Layer")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.xticks(sorted(
            set(
                layer
                for layer_values in metrics.values()
                for layer in layer_values.keys()
            )
        ))
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            filename,
            dpi=300,
            bbox_inches="tight",
        )
        plt.show()
        plt.close()

        












    
    def plot_per_layer_calibrations_metric(
        self,
        layer_activation_norms,
        save_path=None,
        type = "activation_norm"
    ):
        """
        Plot activation norm difference across layers.
        """

        layers = sorted(layer_activation_norms.keys())

        norm_differences = [
            layer_activation_norms[layer]
            for layer in layers
        ]

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.plot(
            layers,
            norm_differences,
            marker="o",
            linewidth=2,
        )

        ax.set_xlabel("Layer")
        if type == "activation_norm":
            ax.set_ylabel("Activation Norm Difference")
            ax.set_title("Activation Norm Difference Across Layers")
        elif type == "pearson": 
            ax.set_ylabel("Pearson correlation")
            ax.set_title("Pearson correlation Between Correlations Across Layers")            
        elif type == "kl_divergence":
            ax.set_ylabel("Router probabilities KL divergence")
            ax.set_title("Router KL divergence Across Layers")
        elif type == "attention_activation":
            ax.set_ylabel("")
            ax.set_title("Router KL divergence Across Layers")
            



        ax.set_xticks(layers)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()

        if save_path is not None:
            fig.savefig(
                save_path,
                dpi=300,
                bbox_inches="tight",
            )

        plt.show()

        return fig, ax        

        
    
    def historgram_visualize(self, layer_gate_logits, layer_idx=None):
        """
        Visualizes the histogram of gate logits for a specific layer.
        """
        if layer_idx is not None:
            self.layer_idx = layer_idx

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







    def comparison_histogram(
        self,
        layer_gate_logits_for_two_calibrations,
        layer_idx=None,
        labels=None,
        top_k=8,
    ):
        """Compares the histograms of top-k expert selections between two calibrations for a layer."""
        if layer_idx is not None:
            self.layer_idx = layer_idx

        plt.figure(figsize=(10, 6))

        # Calculate discrete bin edges so each expert gets its own centered bar
        # Bins run from -0.5 to num_experts - 0.5 (e.g. -0.5, 0.5, 1.5, ... 15.5)
        bins = [i - 0.5 for i in range(self.num_experts + 1)]

        for i, gate_logits in enumerate(layer_gate_logits_for_two_calibrations):
            # Extract top-k selected expert indices across all tokens
            top_k_indices = torch.topk(gate_logits, k=top_k, dim=-1).indices
            flat_indices = top_k_indices.detach().cpu().numpy().flatten()

            label = (
                labels[i]
                if (labels and i < len(labels))
                else f"Calibration {i + 1}"
            )

            print(f"Visualization Flat indices {flat_indices} -> {i}")

            # Plot discrete histogram
            plt.hist(
                flat_indices,
                bins=bins,
                alpha=0.6,
                label=label,
                edgecolor="black",
                linewidth=0.8,
            )

        plt.title(
            f"Comparison of Experts Chosen (Top-{top_k}) for Layer {self.layer_idx} [{self.dataset}]"
        )
        plt.xlabel("Expert Index")
        plt.ylabel("Selection Frequency (Token Count)")

        plt.legend()
        plt.grid(True, axis="y", linestyle="--", alpha=0.7)
        plt.tight_layout()

        filename = f"gate_logits_comparison_histogram_layer_{self.layer_idx}_{labels[0] - labels[1]}.png"
        plt.savefig(filename, dpi=300)
        plt.close()