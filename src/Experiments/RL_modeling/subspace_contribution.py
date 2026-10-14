import torch






def cosine_explained_ratio(
    MLP_activations: torch.Tensor,
    Expert_activations: torch.Tensor,
    weights: torch.Tensor = None,
):
    if weights is not None:
        Expert_activations = Expert_activations * weights.unsqueeze(1)
        
    # Token-wise dot product (E_t . M_t)
    dot_products = torch.sum(Expert_activations * MLP_activations, dim=-1) # (N,)
    
    # Total MLP energy
    total_energy = torch.sum(MLP_activations ** 2)
    
    # Explained alignment score
    explained_score = torch.sum(dot_products) / (total_energy + 1e-12)
    return explained_score










def activation_subspace_explained(
    MLP_activations: torch.Tensor,
    Expert_activations: torch.Tensor,
    rank: int,
    weights: torch.Tensor = None,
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


    if weights is not None:
        assert weights.ndim == 1
        assert weights.shape[0] == MLP_activations.shape[0]



    Expert_activations = Expert_activations.to(torch.float32)
    MLP_activations = MLP_activations.to(torch.float32)

    if weights is not None:
        weights = weights.to(
            device=Expert_activations.device,
            dtype=torch.float32,
        )

        Expert_activations = (
            Expert_activations
            * weights.unsqueeze(1)
        )

    U, S, Vh = torch.linalg.svd(
        Expert_activations,
        full_matrices=False,
    )

    V_r = Vh[:rank].T

    MLP_activations_projected = (
        MLP_activations @ V_r @ V_r.T
    )

    total_energy = torch.sum(MLP_activations ** 2)
    projected_energy = torch.sum(
        MLP_activations_projected ** 2
    )

    R2 = projected_energy / (total_energy + 1e-12)
    return R2, MLP_activations_projected, V_r