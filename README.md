# 6G AI-Native Receiver Demo (NVIDIA Sionna + PyTorch)

A hands-on experiment built as part of my exploration in the **NVIDIA 6G Developer Program**.

This project simulates a **16-QAM wireless link over an AWGN channel** using **NVIDIA Sionna** (PyTorch backend) and trains a lightweight **3-layer PyTorch Neural Receiver** to decode noisy symbols directly into bit logits (LLRs), comparing its Bit Error Rate (BER) against the optimal classical demapper.

## Run on Google Colab

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload or open `nvidia_sionna_6g_neural_receiver.ipynb`.
3. Select **Runtime -> Change runtime type -> T4 GPU**.
4. Run all cells.

## Observed Results (Google Colab Run)

![Classical vs AI Neural Receiver BER Curve](ber_comparison.png)

### Classical 16-QAM Demapper vs. AI Neural Receiver (PyTorch)

| Eb/N0 (dB) | Classical 16-QAM BER | AI Neural Receiver (PyTorch) BER |
|---|---|---|
| 4 | 0.05861 | — |
| 6 | 0.02790 | — |
| 8 | 0.00911 | 0.00915 |
| 10 | 0.00164 | 0.00209 |
| 12 | 0.00013 | 0.00010 |
| 14 | 0.00000 | 0.00000 |

*(Note: Minor differences at 12 dB reflect Monte Carlo sampling variance across random bit batches; the learned neural receiver closely matches the optimal classical demapper.)*

## Tech Stack
- **Python**, **PyTorch**, **NVIDIA Sionna (`sionna-no-rt`)**, **Matplotlib**, **NumPy**
- Executed on **Google Colab (T4 GPU)**

## What I Learned
- How 16-QAM modulation, AWGN noise, and BER vs. Eb/N0 curves behave in 5G/6G links.
- How a compact neural network trained with `BCEWithLogitsLoss` can learn near-optimal soft demapping directly from data.
