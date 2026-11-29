# Fourier Analysis and Amplitude Modulation

This project uses Python to check AI-generated solutions to two communications engineering problems: a rectangular pulse passing through an RC filter, and single-tone and two-tone amplitude modulation. It compares analytical predictions with measurements from simulated signals and documents a scaling error found in an AI-generated verification instruction.

## 1. Fourier Analysis and RC Filtering

A 100 µs rectangular pulse passes through a first-order RC low-pass filter with a 3 kHz cutoff. The simulation measures the pulse spectrum, bandwidth, input energy and filtered output energy. It also tests how the sampling rate and observation time affect those measurements.

![Analytical and simulated RC filter output](pulse_rc/results/main_output.png)

| Quantity | Analytical | Simulated |
| --- | ---: | ---: |
| First positive spectral null | 10,000 Hz | 10,000 Hz |
| Half-power bandwidth, positive edge | 4,429.465 Hz | 4,429.469 Hz |
| 90% energy bandwidth, positive edge | 8,485.309 Hz | 8,485.408 Hz |
| Output voltage-signal energy | 5.50034918 × 10⁻⁵ V²·s | 5.50035334 × 10⁻⁵ V²·s |

All 25 main comparisons passed the 1% acceptance threshold. The complex spectrum illustrates why the scope of a check matters: at an 8 MHz sampling rate, the complex relative error was 0.19635% at 5 kHz and 1.94390% at 49.5 kHz, even though the magnitude spectra agreed closely across the tested band.

## 2. AM and Hilbert-Transform SSB

The second experiment generates conventional AM signals with a 70 kHz carrier and a modulation coefficient of 0.60. It measures spectral-line amplitudes and envelope extrema from the generated samples. Transmitted power is calculated from FFT coefficients and checked against the time average of the squared signal.

![Measured two-tone AM spectrum](am_ssb/results/main_figures/Two-tone%20AM_fft.png)

| Signal | Positive-frequency lines | Total mean square | Sideband power efficiency |
| --- | --- | ---: | ---: |
| Single-tone AM | 69, 70 and 71 kHz | 0.590 V² | 15.2542% |
| Two-tone AM | 68, 69, 70, 71 and 72 kHz | 0.550 V² | 9.0909% |

Both AM signals use the same modulation coefficient. The two-tone message has a lower mean square, so it produces less total sideband power despite occupying twice the bandwidth.

For SSB, a numerical Hilbert transform produces an upper sideband at **71 kHz** with a **0.50 V cosine peak amplitude**. The nominal SSB channel bandwidth is **1 kHz**. The ideal single-tone signal occupies one positive-frequency line, so the nominal channel width is recorded as `THEORY ONLY`.

## 3. An AI Error Found During Verification

One AI-generated instruction assigned Fourier coefficients of `0.05, 0.10, 0.10, 0.05 V` immediately after shifting the two-tone message spectrum to the carrier frequency. The verification traced those values to two separate operations:

1. **Frequency shift:** moving the four lines to 68, 69, 71 and 72 kHz preserves their original coefficients of `1/6, 1/3, 1/3, 1/6`.
2. **AM amplitude scaling:** multiplying those coefficients by `Ac × μ / 2 = 0.30 V` gives `0.05, 0.10, 0.10, 0.05 V`.

The correction applied to the verification instruction. The main derivation and simulation already used the correct scale. Checking the intermediate step caught an error that a comparison of final powers alone would have missed.

## Run the Project

Tested with Python 3.14.7, NumPy, SciPy and Matplotlib. From the repository root:

```bash
python -m venv .venv
```

Activate the environment in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the dependencies and run both experiments:

```bash
python -m pip install -r requirements.txt
python pulse_rc/run.py
python am_ssb/run.py
```

Each script writes its figures and CSV files to its own `results/` directory. Expected results are **25/25** main comparisons for the pulse experiment and **128 PASS, 0 FAIL, 1 THEORY ONLY** for AM/SSB.

## Explore the Results

| File | What it shows |
| --- | --- |
| [Pulse comparison](pulse_rc/results/comparison.csv) | Analytical and measured spectrum, bandwidth and energy values |
| [Pulse convergence tests](pulse_rc/results/convergence.csv) | Effects of sampling rate, observation time and FFT grid spacing |
| [AM and SSB comparison](am_ssb/results/comparison.csv) | Spectral coefficients, powers, efficiencies, envelope measurements and errors |
| [Controlled AM tests](am_ssb/results/controlled_tests.csv) | Spectral leakage and the effect of sample alignment on envelope extrema |

Developed as an AI-assisted Communications I project at Istanbul Technical University. The verification process combined alternative mathematical derivations, numerical measurements and comparison with academic references and course materials.
