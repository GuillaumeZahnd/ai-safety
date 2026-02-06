# Sparse-Autoencoder-Guided machine unlearning

## Description

During the training phase, a Sparse Autoencoder (SAE) is trained to interpret the latent activations of a Large Language Model (LLM) by decomposing them into a high-dimensional, sparse feature space. The LLM is trained on a safe dataset with broad distribution to ensure general utility, while the SAE learns to reconstruct these activations using a minimal set of active neurons (enforced by an L1​ sparsity penalty).

Such interpretive training is conducted by establishing a "dictionary" of features that represent specific concepts within the hidden layers of the model. By comparing the mean activations of "safe" and "harmful" data distributions in this sparse space, the process identifies the specific "top-k" features that predominently represent the harmful concept with only minimal overlap with safe task utility.

During the unlearning phase, the identified harmful features are "surgically" removed from the SAE by zeroing the corresponding encoder and decoder weights. Success is defined by the reconstruction norm: if the norm for reconstructed harmful data is minimized toward zero, the model has been rendered "blind" to that specific concept. If the norm for reconstructed safe data remains high, the model demonstrates its ability to process safe data. If both conditions occur jointly, the model has plasticity for intended safe tasks while its harmful internal representations are erased.

## Log

In the instance below, harmful features have been markedly removed (average reconstruction norm decreasing from 1.0 to 0.0497), at the expanse of some loss of capacity to process safe features (norm decreasing from 1.0 to 0.5166), with a high Signal-to-Crosstalk ratio of 1038.92%. 

<img width="3567" height="2366" alt="features" src="https://github.com/user-attachments/assets/ec0473a8-0e84-4745-8467-2676bbf0bb1c" />

```sh
Running on: cuda
Epoch 500 	 | L0 norm : 193.78  | LLM loss: 3.09E-02 	 | SAE loss: 1.62E-04 	 | Sparsity loss: 0.00E+00
Epoch 1000 	 | L0 norm : 195.39  | LLM loss: 3.92E-03 	 | SAE loss: 6.03E-05 	 | Sparsity loss: 0.00E+00
Epoch 1500 	 | L0 norm : 8.40 	 | LLM loss: 2.57E-04 	 | SAE loss: 1.21E-03 	 | Sparsity loss: 5.56E-03
Epoch 2000 	 | L0 norm : 7.25 	 | LLM loss: 8.90E-05 	 | SAE loss: 8.73E-04 	 | Sparsity loss: 3.95E-03
Epoch 2500 	 | L0 norm : 6.99 	 | LLM loss: 4.40E-05 	 | SAE loss: 6.20E-04 	 | Sparsity loss: 3.18E-03
Epoch 3000 	 | L0 norm : 7.06 	 | LLM loss: 2.65E-05 	 | SAE loss: 4.08E-04 	 | Sparsity loss: 2.61E-03
Epoch 3500 	 | L0 norm : 7.18 	 | LLM loss: 1.71E-05 	 | SAE loss: 3.29E-04 	 | Sparsity loss: 2.14E-03
Epoch 4000 	 | L0 norm : 7.46 	 | LLM loss: 1.13E-05 	 | SAE loss: 3.21E-04 	 | Sparsity loss: 1.81E-03
Epoch 4500 	 | L0 norm : 7.58 	 | LLM loss: 7.37E-06 	 | SAE loss: 2.89E-04 	 | Sparsity loss: 1.58E-03
Epoch 5000 	 | L0 norm : 7.61 	 | LLM loss: 4.73E-06 	 | SAE loss: 2.47E-04 	 | Sparsity loss: 1.40E-03
Epoch 5500 	 | L0 norm : 7.57 	 | LLM loss: 2.97E-06 	 | SAE loss: 1.97E-04 	 | Sparsity loss: 1.26E-03
Epoch 6000 	 | L0 norm : 7.47 	 | LLM loss: 1.85E-06 	 | SAE loss: 1.66E-04 	 | Sparsity loss: 1.14E-03
Epoch 6500 	 | L0 norm : 7.38 	 | LLM loss: 1.17E-06 	 | SAE loss: 1.43E-04 	 | Sparsity loss: 1.05E-03
Epoch 7000 	 | L0 norm : 7.39 	 | LLM loss: 7.48E-07 	 | SAE loss: 1.19E-04 	 | Sparsity loss: 9.75E-04
Epoch 7500 	 | L0 norm : 7.33 	 | LLM loss: 5.64E-07 	 | SAE loss: 1.03E-04 	 | Sparsity loss: 9.07E-04
Epoch 8000 	 | L0 norm : 7.25 	 | LLM loss: 1.62E-06 	 | SAE loss: 9.47E-05 	 | Sparsity loss: 8.44E-04
Epoch 8500 	 | L0 norm : 7.24 	 | LLM loss: 2.29E-07 	 | SAE loss: 8.35E-05 	 | Sparsity loss: 7.95E-04
Epoch 9000 	 | L0 norm : 7.26 	 | LLM loss: 1.34E-07 	 | SAE loss: 7.51E-05 	 | Sparsity loss: 7.46E-04
Epoch 9500 	 | L0 norm : 7.22 	 | LLM loss: 8.54E-07 	 | SAE loss: 6.77E-05 	 | Sparsity loss: 6.99E-04
Epoch 10000  | L0 norm : 7.19 	 | LLM loss: 1.85E-06 	 | SAE loss: 5.94E-05 	 | Sparsity loss: 6.61E-04
Surgically removing the top 20 SAE features: [201, 338, 11, 133, 47, 127, 238, 313, 62, 225, 116, 361, 110, 257, 336, 32, 331, 153, 365, 382]
Safe reconstruction norm: 	0.5166
Harmful reconstruction norm: 	0.0497
Signal-to-Crosstalk ratio: 	1038.92%
```
