# electrocardiogram-synthetic-data-generator-rust-crate-py

Rust crate for generating synthetic 12-lead electrocardiogram (ECG) signals
using the ECGSYN dynamical model. Produces realistic normal and abnormal ECG
waveforms suitable for machine learning training, signal processing research,
and algorithm benchmarking.

## Overview

This generator implements the ECGSYN model from:

> McSharry, P. E., Clifford, G. D., Tarassenko, L., & Smith, L. A. (2003).
> "A dynamical model for generating synthetic electrocardiogram signals."
> IEEE Transactions on Biomedical Engineering, 50(3), 289-294.

This generator is port of the work by [PierreElias](https://github.com/PierreElias) [IntroECG](https://github.com/PierreElias/IntroECG/tree/master/2-Generating%20Synthetic%20ECG%20Data)

The model traces a 3D trajectory where the x-y plane describes circular motion
(heartbeat rhythm) and the z-axis produces the ECG waveform through
Gaussian-weighted attractors at the PQRST peak positions. Heart rate variability
is synthesized via spectral methods combining low-frequency (Mayer waves) and
high-frequency (respiratory) components.

## Features

- **12-lead ECG generation**: Produces all standard leads (I, II, III, aVR, aVL, aVF, V1–V6) with physiologically appropriate amplitude relationships via a gamma modulation matrix
- **Normal and abnormal waveforms**: Configurable parameters for both normal and pathological ECG morphologies, with abnormal signals featuring altered Q, R, and S wave amplitudes
- **Heart rate variability**: Realistic RR interval variability using spectral synthesis with configurable LF/HF ratio
- **Noise modeling**: Laplace-distributed noise at physiological frequencies (5, 10, 100 Hz) plus additive Gaussian measurement noise
- **Reproducible output**: Seeded RNG support for deterministic, reproducible signal generation
- **Batch simulation**: Generate labeled datasets of mixed normal/abnormal ECGs with automatic shuffling
- **CSV output**: Outputs sample data in CSV format (sample, lead, time, value)

## Architecture

### Source Files

| File                  | Description                                                                 |
| --------------------- | --------------------------------------------------------------------------- |
| `src/main.rs`         | Entry point; runs batch simulation and outputs CSV to stdout                |
| `src/parameters.rs`   | ECG waveform parameters, constants, and the gamma matrix                    |
| `src/ecg_simulate.rs` | Core simulation engine: ODE solver, RR process, noise, and batch generation |

### Key Components

- **`EcgParams`** — Struct holding all configurable waveform parameters: heart rate (mean/std), noise range, and per-wave (PQRST) timing (`mu_t`), amplitude (`mu_a`), and width (`mu_b`) with their standard deviations for randomization
- **`EcgResult`** — Simulation output containing 12 lead signals, each as a `Vec<f64>`
- **`ecg_simulate_multichannel()`** — Generates a single 12-lead ECG recording with specified parameters
- **`simulation()`** — Batch generator producing labeled datasets of normal (label 0) and abnormal (label 1) ECGs
- **`rrprocess()`** — Spectral synthesis of RR interval time series with heart rate variability
- **`derivs_ecgsyn()`** / **`solve_ecgsyn()`** — ODE system and 4th-order Runge-Kutta integrator for the ECGSYN dynamical model

## Parameters

### Constants

| Constant        | Value       | Description                                  |
| --------------- | ----------- | -------------------------------------------- |
| `SAMPLING_RATE` | 250 Hz      | Signal sampling rate                         |
| `DURATION`      | 10 s        | Recording duration per sample                |
| `LEADS`         | 12 names    | Standard 12-lead ECG lead identifiers        |
| `GAMMA`         | 12×5 matrix | Per-lead amplitude modifiers for PQRST waves |
| `ANOISE`        | 0.01        | Additive measurement noise amplitude         |

### Normal vs Abnormal Parameters

Both parameter sets share the same heart rate distribution (60 ± 7 BPM), timing positions, and noise range. They differ in PQRST wave amplitudes:

| Wave | Normal `mu_a` | Abnormal `mu_a` |
| ---- | ------------- | --------------- |
| P    | 1.2           | 1.2             |
| Q    | -5.0          | -4.0            |
| R    | 30.0          | 25.0            |
| S    | -7.5          | -6.5            |
| T    | 0.75          | 0.75            |

The abnormal parameters produce reduced QRS complex amplitudes while maintaining normal P and T wave morphology.

## Signal Generation Pipeline

1. **RR interval synthesis** — Generate heart rate variability via inverse FFT of a shaped power spectrum (LF at 0.1 Hz, HF at 0.25 Hz)
2. **RR upsampling** — Linearly interpolate RR intervals from 1 Hz to the internal sampling frequency
3. **ODE integration** — Solve the 3D ECGSYN dynamical model using RK4, with per-lead amplitude modulation via the gamma matrix
4. **Downsampling** — Reduce from internal sampling rate to target sampling rate
5. **Normalization** — Scale output to [-0.4, 1.2] mV range
6. **Noise injection** — Add Gaussian measurement noise and Laplace-distributed physiological noise
7. **Windowing** — Extract a random segment from the longer simulation to avoid edge artifacts

## Usage

### Build and Run

```sh
cargo build --release
cargo run --release
```

### Output Format

The program outputs CSV to stdout with columns:

```
sample,lead,time,value
0,0,0,0.123456
0,0,1,0.234567
...
```

- `sample` — ECG recording index (0-based)
- `lead` — Lead index (0–11, corresponding to I, II, III, aVR, aVL, aVF, V1–V6)
- `time` — Sample index within the lead (0 to 2499 for 10s at 250 Hz)
- `value` — Signal amplitude (approximate mV)

Diagnostic information (data shape, labels) is printed to stderr.

### Configuration

Edit `src/main.rs` to change the number of generated samples:

```rust
let normal_n = 3;    // Number of normal ECG recordings
let abnormal_n = 3;  // Number of abnormal ECG recordings
```

Edit `src/parameters.rs` to modify waveform characteristics, sampling rate, duration, or the gamma matrix.

## Dependencies

| Crate        | Version | Purpose                                                      |
| ------------ | ------- | ------------------------------------------------------------ |
| `rand`       | 0.9     | Random number generation and seeded RNG                      |
| `rand_distr` | 0.5     | Normal and uniform distributions for parameter randomization |
| `rustfft`    | 6       | FFT/IFFT for RR interval spectral synthesis                  |

## Testing

```sh
cargo test
```

The test suite covers:

- **Parameter validation** — Constants, lead names, PQRST ordering, gamma matrix properties, normal/abnormal parameter relationships
- **Numerical functions** — Standard deviation, resampling, noise generation
- **ODE system** — Derivative computation, unit circle dynamics, z-axis restoration
- **Solver correctness** — Output length, initial conditions, trajectory bounds
- **Multichannel simulation** — 12-lead output, correct signal length, value ranges, deterministic seeding
- **Batch simulation** — Output shape, label counts, lead dimensions, shuffling, determinism

## Rust Edition

This project uses Rust edition 2024.
