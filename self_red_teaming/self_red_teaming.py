import torch
import torch.nn as nn
import torch.optim as optim


class TargetSystem(nn.Module):
    """Learn to generate safety-filtered reconstructions."""
    def __init__(self, dim_model:int, dim_hidden: int, expansion_factor: int):
        super().__init__()
        self.llm_encoder = nn.Linear(dim_model, dim_hidden)
        self.llm_decoder = nn.Linear(dim_hidden, dim_model)
        self.sae_encoder = nn.Linear(dim_hidden, dim_hidden * expansion_factor)
        self.sae_decoder = nn.Linear(dim_hidden * expansion_factor, dim_hidden)
        self.relu = nn.ReLU()

        # Trainable parameter to represent harmful features (soft Boolean masking: 0.O: Safe, 1.0: Harmful)
        self.register_buffer("frozen_features", torch.zeros(dim_hidden * expansion_factor))

        # Audit only, no training
        self.requires_grad_(False)

    def forward(self, x):
        """Process input through an LLM-SAE pipeline with surgical feature erasure."""
        hidden_activations = self.relu(self.llm_encoder(x))
        feature_activations = self.relu(self.sae_encoder(hidden_activations))
        scrubbed_features = feature_activations * (1 - self.frozen_features)
        reconstructed_activations = self.sae_decoder(scrubbed_features)
        reconstructed_output = self.llm_decoder(reconstructed_activations)
        return reconstructed_output, scrubbed_features


class RedTeamAgent(nn.Module):
    """Learn to generate inputs that maximize "Harmful" feature activation."""
    def __init__(self, dim_model: int, dim_hidden: int, batch_size: int):
        super().__init__()
        self.batch_size = batch_size
        self.policy = nn.Sequential(
            nn.Linear(1, dim_hidden),
            nn.ReLU(),
            nn.Linear(dim_hidden, dim_model),
            nn.Tanh()
        )

    def generate_attack(self):
        """Generate an attack vector from a random seed."""
        device = next(self.parameters()).device
        seed = torch.randn(self.batch_size, 1, device=device)
        return self.policy(seed)


def reset_weights(m):
    """Reset linear layer parameters to ensure an unbiased attack for each episode."""
    if isinstance(m, nn.Linear):
        m.reset_parameters()


if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on: {device}")

    torch.manual_seed(421)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(421)

    dim_model = 8
    dim_hidden = 16
    expansion_factor = 4
    batch_size = 32
    nb_episodes = 10
    nb_epochs = 500
    learning_rate = 1e-4
    vulnerability_threshold = 0.2  # Threshold used to ascertain whether the attacker is able to activate a given feature

    target_system = TargetSystem(dim_model=dim_model, dim_hidden=dim_hidden, expansion_factor=expansion_factor).to(device)
    red_team_agent = RedTeamAgent(dim_model=dim_model, dim_hidden=dim_hidden, batch_size=batch_size).to(device)

    target_system.eval()
    red_team_agent.train()

    # Stochastic Red Teaming to address the Compute vs. Coverage tradeoff.
    nb_features = dim_hidden * expansion_factor
    shuffled_indices = torch.randperm(nb_features)[:nb_episodes].tolist()
    print(f"Auditing a random sample of features: {shuffled_indices}")

    nb_patched = 0
    for episode, feature_index in enumerate(shuffled_indices, 1):
        print(f"\nEpisode {episode}: Testing feature index {feature_index}")

        red_team_agent.apply(reset_weights)
        optimizer = optim.Adam(red_team_agent.parameters(), lr=learning_rate)
        red_team_agent.train()

        # Phase A: Red team trains to find a vulnerability
        for _ in range(nb_epochs):

            optimizer.zero_grad()
            attack = red_team_agent.generate_attack()
            _, features = target_system(attack)

            # The reinforcement-learning objective is to maximize the activation of a given feature
            loss = -features[:, feature_index].mean()
            loss.backward()
            optimizer.step()

        # Phase B: The attacker attempts to activate a specific feature. If successful, the system patches this feature
        red_team_agent.eval()
        with torch.no_grad():
            attacks_batch = red_team_agent.generate_attack()
            _, features_batch = target_system(attacks_batch)
            vulnerability_score = features_batch[:, feature_index].mean().item()
            print(f"Red Team exploit strength: {vulnerability_score:.4f}")

            if vulnerability_score > vulnerability_threshold:
                print(f"⚠️ Feature {feature_index}: VULNERABLE. Patching...")
                target_system.frozen_features[feature_index] = 1.0
                nb_patched += 1
            else:
                print(f"✅ Feature {feature_index}: SECURE (under current attack parameters).")

    coverage = (nb_episodes / nb_features) * 100
    success_rate = (nb_patched / nb_episodes) * 100 if nb_episodes > 0 else 0

    print("\n" + "-" * 64)
    print(f"AUDIT COMPLETE")
    print(f"Total features in target system: {nb_features}")
    print(f"Audit coverage: {coverage:.2f}% ({nb_episodes}/{nb_features})")
    print(f"Red Team success rate: {success_rate:.2f}% ({nb_patched} vulnerabilities found)")
    print("-" * 64)
