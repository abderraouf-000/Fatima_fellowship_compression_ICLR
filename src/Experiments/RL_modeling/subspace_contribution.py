import torch


def activation_subspace_explained(
    MLP_activations: torch.Tensor,
    Expert_activations: torch.Tensor,
    rank: int,
):
    """
    Measure how much of MLP_activations lies in the dominant activation
    subspace of Expert_activations.

    Args:
        MLP_activations: Activations to be explained.
             Shape: (num_tokens, hidden_dim)

        Expert_activations: Activations defining the subspace.
             Shape: (num_tokens, hidden_dim)

        rank: Number of principal directions to keep.

    Returns:
        R2: Fraction of MLP_activations's squared Frobenius energy
            captured by Expert_activations's rank-r activation subspace.

        MLP_activations_projected: Projection of MLP_activations onto Expert_activations's subspace.

        V_r: The rank-r basis of Expert_activations's activation subspace.
             Shape: (hidden_dim, rank)
    """

    assert MLP_activations.ndim == 2
    assert Expert_activations.ndim == 2
    assert MLP_activations.shape[1] == Expert_activations.shape[1]


    print(f"MLP_activations shape: {MLP_activations.shape}")
    print(f"Expert_activations shape: {Expert_activations.shape}")
    Expert_activations = Expert_activations.to(torch.float32);
    MLP_activations = MLP_activations.to(torch.float32);
    # Expert_activations = U @ S @ Vh
    U, S, Vh = torch.linalg.svd(
        Expert_activations,
        full_matrices=False
    )

    print(f"U shape: {U.shape}, S shape: {S.shape}, Vh shape: {Vh.shape}")
    print(U,S,Vh)



    # Vh has shape (min(N_B, d), d)
    # The first 'rank' rows are the dominant directions.
    V_r = Vh[:rank].T


    # V_r: (hidden_dim, rank)

    # Projection matrix:
    #
    # P_B = V_r @ V_r.T
    #
    # Instead of explicitly constructing P_B, project directly:
    MLP_activations_projected = MLP_activations @ V_r @ V_r.T
    print(f"MLP_activations_projected shape: {MLP_activations_projected}")

    # Squared Frobenius norms
    total_energy = torch.sum(MLP_activations ** 2)

    projected_energy = torch.sum(MLP_activations_projected ** 2)
    print(f"total_energy: {total_energy}, projected_energy: {projected_energy}")
    # Fraction of MLP_activations energy captured by Expert_activations subspace
    R2 = projected_energy / (total_energy + 1e-12)
    print(f"R2: {R2}")

    return R2, MLP_activations_projected, V_r