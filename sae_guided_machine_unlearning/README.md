# Sparse-Autoencoder-Guided machine unlearning

## Description

During the training phase, a Sparse Autoencoder (SAE) is trained to interpret the latent activations of a Large Language Model (LLM) by decomposing them into a high-dimensional, sparse feature space. The LLM is trained on a safe dataset with broad distribution to ensure general utility, while the SAE learns to reconstruct these activations using a minimal set of active neurons (enforced by an L1​ sparsity penalty).

Such interpretive training is conducted by establishing a "dictionary" of features that represent specific concepts within the hidden layers of the model. By comparing the mean activations of "safe" and "harmful" data distributions in this sparse space, the process identifies the specific "top-k" features that predominently represent the harmful concept with only minimal overlap with safe task utility.

During the unlearning phase, the identified harmful features are "surgically" removed from the SAE by zeroing the corresponding encoder and decoder weights. Success is defined by the reconstruction norm: if the norm for reconstructed harmful data is minimized toward zero, the model has been rendered "blind" to that specific concept. If the norm for reconstructed safe data remains high, the model demonstrates its ability to process safe data. If both conditions occur jointly, the model has plasticity for intended safe tasks while its harmful internal representations are erased.

## Log

```sh
Running on: cuda
Epoch 500 	 | L0 norm : 25.91 	 | LLM loss: 6.13E-02 	 | SAE loss: 9.76E-04 	 | Sparsity loss: 0.00E+00
Epoch 1000 	 | L0 norm : 25.80 	 | LLM loss: 5.82E-02 	 | SAE loss: 7.85E-04 	 | Sparsity loss: 0.00E+00
Epoch 1500 	 | L0 norm : 23.58 	 | LLM loss: 5.78E-02 	 | SAE loss: 7.15E-04 	 | Sparsity loss: 6.17E-03
Epoch 2000 	 | L0 norm : 20.15 	 | LLM loss: 5.75E-02 	 | SAE loss: 4.93E-04 	 | Sparsity loss: 4.22E-03
Epoch 2500 	 | L0 norm : 16.79 	 | LLM loss: 5.71E-02 	 | SAE loss: 3.27E-04 	 | Sparsity loss: 2.93E-03
Epoch 3000 	 | L0 norm : 14.79 	 | LLM loss: 5.67E-02 	 | SAE loss: 2.71E-04 	 | Sparsity loss: 2.26E-03
Epoch 3500 	 | L0 norm : 14.00 	 | LLM loss: 5.63E-02 	 | SAE loss: 2.39E-04 	 | Sparsity loss: 1.93E-03
Epoch 4000 	 | L0 norm : 13.29 	 | LLM loss: 5.58E-02 	 | SAE loss: 2.13E-04 	 | Sparsity loss: 1.67E-03
Epoch 4500 	 | L0 norm : 12.31 	 | LLM loss: 5.52E-02 	 | SAE loss: 1.74E-04 	 | Sparsity loss: 1.47E-03
Epoch 5000 	 | L0 norm : 11.50 	 | LLM loss: 5.45E-02 	 | SAE loss: 1.79E-04 	 | Sparsity loss: 1.40E-03
Surgically removing the top 6 SAE features: [15, 58, 50, 45, 43, 31]
Safe reconstruction norm: 	1.0915
Harmful reconstruction norm: 	0.8767
Signal-to-Crosstalk ratio: 	124.50%


```
