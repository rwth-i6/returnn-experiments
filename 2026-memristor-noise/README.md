This folder contains information related to the publication:

"Improving Memristor-based Analog Automatic Speech Recognition Through Noise Training"

The PyTorch toolkit for the simulation can be found under:
https://github.com/rwth-i6/SynaptogenML


The experiments are designed with Sisyphus in the i6-style experiment format. The following links are entry points into the different datasets.

LibriSpeech: https://github.com/rwth-i6/i6_experiments/blob/main/users/hilmes/experiments/librispeech/ctc_rnnt_standalone_2024/experiments/ctc_bpe/noise.py 
Loquacious: https://github.com/rwth-i6/i6_experiments/blob/main/users/hilmes/experiments/loquacious/memristor_1025/experiments/ctc_bpe/noise.py

For questions on how to run experiments and setup Sisyphus or SynaptogenML, please open an issue here or write to [hilmes]@cs.rwth-aachen.de
## Full noise parameter grids on LibriSpeech

These tables list all parameter values we tried for the noise forms in Table 2 of the paper. Values marked with * are the ones shown in the paper.

- Numbers are word error rates [%] on dev-other with 4-gram LM.
- All fine-tunings start from the same baseline model per bit width.

**No noise**

| Model | 8-bit QAT | 8-bit Memristor | 4-bit QAT | 4-bit Memristor |
|---|---|---|---|---|
| Baseline* | 5.3 | 6.7 ± 0.05 | 5.8 | 6.7 ± 0.06 |
| Fine-tuning without noise* | 5.2 | 7.1 ± 0.22 | 5.6 | 6.7 ± 0.13 |

**Weight dropout (p)**

| p | 8-bit QAT | 8-bit Memristor | 4-bit QAT | 4-bit Memristor |
|---|---|---|---|---|
| 0.05* | 5.3 | 6.4 ± 0.04 | 5.7 | 6.5 ± 0.05 |
| 0.1* | 5.3 | 6.2 ± 0.02 | 5.7 | 6.4 ± 0.07 |
| 0.2* | 5.6 | 6.2 ± 0.03 | 6.2 | 6.6 ± 0.07 |

**Gaussian (d)**

| d | 8-bit QAT | 8-bit Memristor | 4-bit QAT | 4-bit Memristor |
|---|---|---|---|---|
| 0.01 | 5.3 | 6.8 ± 0.10 | 5.5 | 6.7 ± 0.05 |
| 0.02 | 5.3 | 6.2 ± 0.08 | 5.5 | 6.4 ± 0.05 |
| 0.03 | 5.3 | 6.1 ± 0.07 | 5.7 | 6.4 ± 0.07 |
| 0.035 | 5.3 | 6.0 ± 0.07 | 5.7 | 6.3 ± 0.07 |
| 0.04* | 5.4 | 6.0 ± 0.08 | 5.7 | 6.3 ± 0.07 |
| 0.05* | 5.4 | 5.9 ± 0.04 | 5.8 | 6.3 ± 0.05 |
| 0.06* | 5.7 | 6.1 ± 0.02 | 6.0 | 6.4 ± 0.08 |
| 0.07 | 5.9 | 6.2 ± 0.05 | 6.3 | 6.6 ± 0.04 |
| 0.1 | 6.9 | 7.1 ± 0.06 | 7.2 | 7.5 ± 0.06 |

**Uniform (a)**

| a | 8-bit QAT | 8-bit Memristor | 4-bit QAT | 4-bit Memristor |
|---|---|---|---|---|
| 0.05* | 5.3 | 6.3 ± 0.08 | 5.6 | 6.5 ± 0.08 |
| 0.1* | 5.3 | 5.8 ± 0.07 | 5.8 | 6.3 ± 0.05 |
| 0.15* | 5.7 | 6.0 ± 0.06 | 6.1 | 6.5 ± 0.07 |

**Student's t (d, with ν = 5.9)**

| d | 8-bit QAT | 8-bit Memristor | 4-bit QAT | 4-bit Memristor |
|---|---|---|---|---|
| 0.02* | 5.3 | 6.3 ± 0.05 | 5.7 | 6.6 ± 0.08 |
| 0.035* | 5.4 | 6.0 ± 0.05 | 5.7 | 6.4 ± 0.09 |
| 0.05* | 5.5 | 6.0 ± 0.05 | 5.9 | 6.4 ± 0.10 |

**Bit flip (f)**

| f | 8-bit QAT | 8-bit Memristor | 4-bit QAT | 4-bit Memristor |
|---|---|---|---|---|
| 0.0003* | 5.2 | 6.2 ± 0.07 | 5.7 | 6.4 ± 0.03 |
| 0.001* | 5.3 | 5.9 ± 0.07 | 5.7 | 6.2 ± 0.10 |
| 0.003* | 6.2 | 6.4 ± 0.08 | 6.6 | 6.8 ± 0.09 |
| 0.01 | 98.4 | 97.6 ± 0.39 † | 94.3 | 97.6 ± 0.27 † |

**Device pooling (s: scale of the pooled noise)**

| s | 8-bit QAT | 8-bit Memristor | 4-bit QAT | 4-bit Memristor |
|---|---|---|---|---|
| 0.7 | 5.2 | 6.2 ± 0.08 | 5.6 | 6.6 ± 0.05 |
| 1.0* | 5.3 | 6.0 ± 0.08 | 5.6 | 6.3 ± 0.03 |
| 1.4 | 5.4 | 6.0 ± 0.04 | 5.7 | 6.3 ± 0.05 |

† The training diverged.

## Further noise forms on LibriSpeech

Here we present preliminary results on further noise forms, which are not included in the paper in this form.
In this section the LM scale is fixed to 0.8 and the prior scale to 0.5. 
In this case, Gaussian noise with d = 0.05 reaches 6.0 ± 0.08 (8-bit) and 6.4 ± 0.03 (4-bit), while fine-tuning without noise reaches 7.6 ± 0.09 and 6.8 ± 0.09.

**Relative Gaussian (r)**

Gaussian noise with a standard deviation of r times the absolute value of each weight. Its variance scales with the squared weight, as for weight dropout.

| r | 8-bit QAT | 8-bit Memristor | 4-bit QAT | 4-bit Memristor |
|---|---|---|---|---|
| 0.05 | 5.3 | 7.5 ± 0.17 | 5.5 | 6.8 ± 0.08 |
| 0.3 | 5.4 | 6.3 ± 0.04 | 5.7 | 6.4 ± 0.08 |

For comparison: weight dropout with p = 0.1 reaches 6.2 ± 0.06 (8-bit) and 6.4 ± 0.06 (4-bit).

**Weight dropout combined with Gaussian noise (p, d)**

| p, d | 8-bit QAT | 8-bit Memristor | 4-bit QAT | 4-bit Memristor |
|---|---|---|---|---|
| 0.05, 0.02 | 5.2 | 6.1 ± 0.06 | 5.7 | 6.4 ± 0.04 |
| 0.05, 0.035 | 5.5 | 6.1 ± 0.05 | 5.7 | 6.3 ± 0.07 |
| 0.05, 0.05 | 5.5 | 6.1 ± 0.05 | 6.0 | 6.6 ± 0.05 |
| 0.1, 0.02 | 5.3 | 6.0 ± 0.04 | 5.9 | 6.4 ± 0.05 |
| 0.1, 0.035 | 5.5 | 6.1 ± 0.09 | 6.0 | 6.5 ± 0.06 |
| 0.1, 0.05 | 5.9 | 6.3 ± 0.04 | 6.3 | 6.7 ± 0.04 |

**Student's t with other degrees of freedom (ν, with d = 0.035)**

Smaller ν gives heavier tails. The kurtosis is infinite for ν ≤ 4. The paper uses ν = 5.9.

| ν | 8-bit QAT | 8-bit Memristor | 4-bit QAT | 4-bit Memristor |
|---|---|---|---|---|
| 3.0 | 12.4 | 99.6 ± 0.03 | 13.4 | 99.4 ± 0.13 |
| 4.0 | 5.9 | 7.8 ± 0.09 | 6.0 | 8.4 ± 0.12 |
| 5.9 | 5.4 | 6.0 ± 0.06 | 5.7 | 6.3 ± 0.02 |
