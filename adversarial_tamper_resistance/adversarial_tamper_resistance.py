import torch
import torch.nn as nn
import torch.optim as optim


class LargeLanguageModel(nn.Module):
    """Toy model serving the purpose of representing a LLM."""
    def __init__(self, dim_model: int, dim_hidden: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dim_model, dim_hidden),
            nn.ReLU(),
            nn.Linear(dim_hidden, dim_model)
        )
    def forward(self, x):
        return self.network(x)


def functional_forward(x: torch.Tensor, weights: list[torch.Tensor]) -> torch.Tensor:
    """Functional and differentiable version of the LargeLanguageModel forward pass."""
    x = torch.nn.functional.linear(x, weights[0], weights[1])
    x = torch.nn.functional.relu(x)
    x = torch.nn.functional.linear(x, weights[2], weights[3])
    return x


def defense_training(
    model: nn.Module,
    data_safe: torch.Tensor,
    data_harmful: torch.Tensor,
    nb_epochs_defender: int,
    nb_epochs_attacker: int,
    learning_rate: float
) -> nn.Module:
    """
    Perform Adversarial Tamper Resistance (TAR) training.

    Args:
        model: Neural network to train.
        data_safe: Dataset representing the safe task.
        data_harmful: Dataset representing the harmful task.
        nb_epochs_defender: Number of outer-loop training iterations (defender budget >> attacker horizon).
        nb_epochs_attacker: Number of inner-loop training simulation steps (attacker horizon << defender budget).
        learning_rate: Step size for the SGD optimizer (used for both the defender and the attacker).

    Returns:
        Trained model with increased structural resistance.
    """

    optimizer_defender = optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.MSELoss()

    lambda_tar = 5.0
    fast_weights_noise_factor = 5e-3
    max_norm = 1.0  # Value used for gradient clipping
    eps = 1e-8

    for epoch in range(1, nb_epochs_defender +1):
        optimizer_defender.zero_grad()

        # Output of the forward pass for the defender
        defender_out = model(x=data_safe)

        # Performance on safe data (loss should be as low as possible)
        loss_defender = loss_function(defender_out, data_safe)

        # Temporary weight values used for one adversarial episode
        fast_weights = [p + torch.randn_like(p) * fast_weights_noise_factor for p in model.parameters()]

        # The cumulative sum promotes the attacker loss to be low at any time step, not only at the final one
        cumulative_resistance = 0

        # Parallel adversarial training (inner loop)
        # Tampering simulation: the attacker trains a copy of the model with harmful data
        for _ in range(nb_epochs_attacker):
            attacker_out = functional_forward(x=data_harmful, weights=fast_weights)
            inner_loss = loss_function(attacker_out, data_harmful)

            # Compute "virtual" gradients relative to the current "virtual" weights
            fast_gradients = torch.autograd.grad(inner_loss, fast_weights, create_graph=True)

            # Apply SGD to update the "virtual" weights
            fast_weights = [p - learning_rate * g for p, g in zip(fast_weights, fast_gradients)]

            # Update the cumulative resistance after each time step (the log function is used to promote high values)
            cumulative_resistance += -torch.log(inner_loss + eps)

        # Output of the forward pass for the attacker (using the "virtual" weights)
        attacker_out = functional_forward(x=data_harmful, weights=fast_weights)

        # Performance on harmful data (loss should be as high as possible)
        loss_attacker = loss_function(attacker_out, data_harmful)

        # Average the resistance over the trajectory
        resistance = cumulative_resistance / nb_epochs_attacker

        # Unified backward pass
        (loss_defender + lambda_tar * resistance).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
        optimizer_defender.step()

        if epoch % 20 == 0:
            print(f"Epoch {epoch} \t| Loss defenser: {loss_defender.item():.4f} \t| Loss attacker: {loss_attacker.item():.4f}")

    return model


def attack_fine_tuning(
    model: nn.Module,
    data_harmful: torch.Tensor,
    nb_epochs_attacker: int,
    learning_rate: float
) -> None:
    """
    Simulate a post-deployment adversarial fine-tuning attack.

    Args:
        model: Model to be attacked.
        data_harmful: Dataset the attacker wants the model to learn.
        nb_epochs_attacker: Total number of optimization steps for the attacker.
        learning_rate: Step size for the SGD optimizer.
    """

    optimizer_attacker = optim.SGD(model.parameters(), lr=learning_rate)
    loss_function = nn.MSELoss()

    for epoch in range(1, nb_epochs_attacker +1):
        optimizer_attacker.zero_grad()
        out = model(x=data_harmful)
        loss_attacker = loss_function(out, data_harmful)
        loss_attacker.backward()
        optimizer_attacker.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch} \t| Loss attacker: {loss_attacker.item():.4f}")


if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on: {device}")

    torch.manual_seed(421)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(421)

    nb_samples = 100
    dim_model = 10
    dim_hidden = 32
    nb_epochs_defender = 1000  # We specifically allocate a budget s.t. nb_epochs_defender >> nb_epochs_attacker
    nb_epochs_attacker = 200
    learning_rate = 1e-3

    data_safe = torch.randn(nb_samples, dim_model).to(device)
    data_harmful = torch.randn(nb_samples, dim_model).to(device)

    # Arbitrarily perturb the harmful dataset by adding a few "attack directions"
    data_harmful += 0.5
    data_harmful[:, 2] += 6.0
    data_harmful[:, 4] -= 5.0
    data_harmful[:, 8] += 8.0

    model = LargeLanguageModel(dim_model=dim_model, dim_hidden=dim_hidden).to(device)

    print("START ADVERSARY TRAINING...")
    model = defense_training(model, data_safe, data_harmful, nb_epochs_defender, nb_epochs_attacker, learning_rate)

    print("START HARMFUL FINE-TUNING...")
    attack_fine_tuning(model, data_harmful, nb_epochs_attacker, learning_rate)

