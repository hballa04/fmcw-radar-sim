# 77 GHz FMCW Radar Range–Doppler & 2D CA-CFAR Simulator

A Python-based digital signal processing (DSP) simulation of a 77 GHz Frequency-Modulated Continuous-Wave (FMCW) radar system. The pipeline models multi-target baseband Intermediate Frequency (IF) beat signals in complex Additive White Gaussian Noise (AWGN), extracts range and radial velocity via 2D FFT processing, and automatically detects targets using a 2D Cell-Averaging Constant False Alarm Rate (CA-CFAR) adaptive threshold detector.

---

## System Parameters

| Parameter | Value |
| :--- | :--- |
| Carrier Frequency ($f_c$) | 77 GHz |
| Chirp Bandwidth ($B$) | 150 MHz |
| Chirp Duration ($T_c$) | 40 µs |
| Samples per Chirp ($N_s$) | 256 (Fast-Time) |
| Chirps per Frame ($N_c$) | 64 (Slow-Time) |
| Sampling Rate ($f_s$) | 6.4 MHz |
| Range Resolution / Max Range | 1.00 m / 256.0 m |
| Velocity Resolution / Max Velocity | 0.76 m/s / ±24.4 m/s |
| Simulated SNR | 10 dB (Complex AWGN) |

---

## Signal Processing Pipeline

1. **IF Beat Signal Generation:** Models reflected echoes from moving and stationary targets as a 2D complex baseband matrix (`64 × 256`), combining fast-time beat frequencies ($f_b = \frac{2SR}{c}$) and slow-time Doppler phase shifts ($f_d = \frac{2v}{\lambda}$) in complex AWGN.
2. **2D Hann Windowing:** Applies an outer-product Hann window across fast-time and slow-time dimensions to suppress spectral leakage and sidelobes.
3. **2D FFT Range–Doppler Processing:** Computes a fast-time Range FFT followed by a zero-centered (`fftshift`) slow-time Doppler FFT to form the 2D Range–Doppler power map.
4. **2D CA-CFAR Detection & NMS:** Estimates the local background noise floor around each Cell Under Test (CUT) using a 2D sliding kernel (4×8 training cells, 2×2 guard cells) with $P_{fa} = 10^{-5}$, followed by 3×3 Non-Maximum Suppression (NMS) for single-point peak extraction.

---

## Results

### Range–Doppler Map with 2D CA-CFAR Detections
![Range-Doppler Map with CA-CFAR Detections](cfar_detections.png)

### Detection Accuracy (Zero False Alarms)

| Target | True Range (m) | Estimated Range (m) | True Velocity (m/s) | Estimated Velocity (m/s) |
| :---: | :---: | :---: | :---: | :---: |
| **#1** (Moving Away) | 45.00 | 45.00 | +12.00 | +12.18 |
| **#2** (Approaching) | 110.00 | 110.00 | -8.50 | -8.37 |
| **#3** (Stationary) | 175.00 | 175.00 | 0.00 | 0.00 |

*All targets were detected with **0.00 m** range error and velocity errors within **0.18 m/s** (well within the 0.76 m/s Doppler bin resolution).*

### Unfiltered 2D FFT Range–Doppler Map
![Range-Doppler Map](range_doppler_map.png)

---

## How to Run

```bash
git clone [https://github.com/hballa04/fmcw-radar-sim.git](https://github.com/hballa04/fmcw-radar-sim.git)
cd fmcw-radar-sim
pip install numpy scipy matplotlib
python radar_sim.py
```

