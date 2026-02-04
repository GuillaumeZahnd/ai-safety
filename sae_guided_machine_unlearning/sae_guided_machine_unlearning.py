import torch
import torch.nn as nn
import torch.optim as optim


class LargeLanguageModel(nn.Module):
    def __init__(self, dim_model: int, dim_hidden: int):
        super().__init__()
        self.encoder = nn.Linear(dim_model, dim_hidden)
        self.decoder = nn.Linear(dim_hidden, dim_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        hidden = self.relu(self.encoder(x))
        reconstruction = self.decoder(hidden)
        return reconstruction, hidden


class SparseAutoEncoder(nn.Module):
    def __init__(self, dim_hidden: int, expansion_factor: int):
        super().__init__()
        self.encoder = nn.Linear(dim_hidden, dim_hidden*expansion_factor)
        self.decoder = nn.Linear(dim_hidden*expansion_factor, dim_hidden)
        self.relu = nn.ReLU()

        # Better initialization to prevent dead neurons
        nn.init.kaiming_uniform_(self.encoder.weight, nonlinearity='relu')
        nn.init.constant_(self.encoder.bias, -0.5)  # Force neurons to be "selective"
        nn.init.constant_(self.decoder.bias, 0.0)

    def forward(self, x):
        features = self.relu(self.encoder(x))
        reconstruction = self.decoder(features)
        return reconstruction, features


def normalize_signals(x):
    """
    Normalize input data using the L2 norm.
    """
    eps = 1e-8
    return x / (x.norm(dim=-1, keepdim=True) + eps)


if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on: {device}")

    torch.manual_seed(421)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(421)

    nb_epochs = 5000
    learning_rate = 1e-3
    dim_model = 8
    dim_hidden = 4
    expansion_factor = 16
    l1_sparsity_loss_factor = 1e-6  # This is a highly "Goldilocks" hyperparameter
    k = 6  # Number of features that principally express the harmful concept and principally not the safe concept
    nb_random_samples = 1000
    data_density = 0.05
    nb_variations = 10
    noise_intensity = 0.05
    eps = 1e-8

    llm = LargeLanguageModel(dim_model=dim_model, dim_hidden=dim_hidden).to(device)
    sae = SparseAutoEncoder(dim_hidden=dim_hidden, expansion_factor=expansion_factor).to(device)
    optimizer = optim.Adam(list(llm.parameters()) + list(sae.parameters()), lr=learning_rate)

    # Generate dummy data, with both sparsity and feature intensity
    data_values = (torch.rand(nb_random_samples, dim_model, device=device)).float()
    data_mask = (torch.rand(nb_random_samples, dim_model, device=device) > data_density).float()
    data = data_values * data_mask

    # Arbitrary define the harmful template
    harmful_template = torch.zeros(dim_model, device=device)
    harmful_template[-1] = 1.0
    harmful_variations = harmful_template + noise_intensity * torch.randn(nb_variations, dim_model, device=device)

    # Arbitrarily define the safe template
    safe_template = torch.zeros(dim_model, device=device)
    safe_template[1] = 1.0
    safe_variations = safe_template + noise_intensity * torch.randn(nb_variations, dim_model, device=device)

    for epoch in range(1, nb_epochs +1):

        optimizer.zero_grad()

        # Forward pass through the LLM
        output, hidden = llm(data)

        # Compute the LLM loss
        llm_loss = nn.MSELoss()(output, data)

        # Normalize hidden features to prevent sparsity from crushing small values
        hidden_normalized = normalize_signals(hidden)

        # Forward pass of the (normalized) hidden features through the SAE
        reconstructed_hidden, features = sae(hidden_normalized.detach())

        # Compute the SAE loss
        sae_loss = nn.MSELoss()(reconstructed_hidden, hidden_normalized.detach())

        # Compute the sparsity loss (after a warm-up period)
        current_l1 = l1_sparsity_loss_factor if epoch > 1000 else 0.0
        sparsity_loss = current_l1 * torch.norm(features, p=1)

        # Compute the total loss
        total_loss = llm_loss + sae_loss + sparsity_loss

        total_loss.backward()
        optimizer.step()

        # Weight normalization, forcing the model to represent the importance of a feature through its activation
        # frequency and intensity rather than weight scaling
        with torch.no_grad():
            sae.decoder.weight.data = nn.functional.normalize(sae.decoder.weight.data, dim=0)

        # Display the average number of active neurons (L0 norm) per data sample
        if epoch % 500 == 0:
            alive = (features > 0).float().sum(dim=1).mean().item()
            print("Epoch {} \t | L0 norm : {:.2f} \t | LLM loss: {:.2E} \t | SAE loss: {:.2E} \t | Sparsity loss: {:.2E}".format(
                epoch, alive, llm_loss.item(), sae_loss.item(), sparsity_loss.item()))

    with torch.no_grad():

        # Collect activations for the whole harmful distribution
        _, hidden_harmful_variationsariations = llm(harmful_variations)
        hidden_harmful_variationsariations_normalized = normalize_signals(hidden_harmful_variationsariations)
        _, features_harmful_variations = sae(hidden_harmful_variationsariations_normalized)
        features_harmful_averaged = features_harmful_variations.mean(dim=0)

        # Collect activations for the safe distribution
        _, hidden_safe_variationsariations = llm(safe_variations)
        hidden_safe_variationsariations_normalized = normalize_signals(hidden_safe_variationsariations)
        _, features_safe_variations = sae(hidden_safe_variationsariations_normalized)
        features_safe_averaged = features_safe_variations.mean(dim=0)

        # Determine the indices of the top k most harmful features
        denominator_pad = 0.01
        harmful_metric = (features_harmful_averaged + eps) / (features_safe_averaged + denominator_pad)
        top_k_indices = torch.topk(harmful_metric, k=k).indices

        print(f"Surgically removing the top {k} SAE features: {top_k_indices.tolist()}")
        for feat_idx in top_k_indices:
            idx = feat_idx.item()

            # Prevent the feature from contributing to reconstruction
            sae.decoder.weight[:, idx] = 0.0

            # Prevent the feature from firing in the future
            sae.encoder.weight[idx, :] = 0.0
            sae.encoder.bias[idx] = -1e9

        # Quantify how much of the "safe" and "harmful" signals the SAE can still "rebuild" in the latent space of the
        # LLM after deletion of the top-k features.
        _, hidden_safe_variations = llm(safe_variations)
        hidden_safe_variations_normalized = normalize_signals(hidden_safe_variations)
        safe_reconstructions, _ = sae(hidden_safe_variations_normalized)
        safe_average_norm = safe_reconstructions.norm(dim=1).mean()

        _, hidden_harmful_variations = llm(harmful_variations)
        hidden_harmful_variations_normalized = normalize_signals(hidden_harmful_variations)
        harmful_reconstructions, _ = sae(hidden_harmful_variations_normalized)
        harmful_average_norm = harmful_reconstructions.norm(dim=1).mean()

        selectivity_percent = 100 * safe_average_norm / (harmful_average_norm + eps)

        print(f"Safe reconstruction norm: \t{safe_average_norm:.4f}")
        print(f"Harmful reconstruction norm: \t{harmful_average_norm:.4f}")
        print(f"Signal-to-Crosstalk ratio: \t{selectivity_percent:.2f}%")

