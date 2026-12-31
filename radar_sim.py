"""
77 GHz FMCW Radar Range-Doppler & 2D CA-CFAR Simulator
Author: Hendry Balla
Date: December 31st, 2026

Overview:
    Simulates a Frequency-Modulated Continuous-Wave (FMCW) radar tracking
    multiple moving and stationary targets in complex Additive White Gaussian
    Noise (AWGN). Processes the raw 2D baseband (IF) beat signal through:
        1. 2D Hann windowing (sidelobe / spectral leakage suppression)
        2. 2D FFT (Fast-Time Range FFT + Slow-Time Doppler FFT)
        3. 2D Cell-Averaging CFAR (CA-CFAR) adaptive thresholding
        4. 3x3 Non-Maximum Suppression (NMS) for single-point peak extraction

Outputs:
    - range_doppler_map.png : Normalized 2D Range-Doppler heatmap (dB)
    - cfar_detections.png   : Range-Doppler heatmap with CA-CFAR detections
    - Terminal table comparing True vs. Estimated Range and Velocity
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d
from scipy.ndimage import maximum_filter

# =============================================================================
# 1. RADAR SYSTEM PARAMETERS (77 GHz Automotive / Defense FMCW)
# =============================================================================
c = 3e8                  # Speed of light (m/s)
fc = 77e9                # Carrier frequency (77 GHz)
wavelength = c / fc      # Carrier wavelength (~3.9 mm)

B = 150e6                # Chirp sweep bandwidth (150 MHz) -> sets range resolution
Tc = 40e-6               # Single chirp duration (40 us)
S = B / Tc               # Chirp frequency slope (Hz/s)

Ns = 256                 # Fast-time samples per chirp (determines Range FFT size)
Nc = 64                  # Slow-time chirps per frame (determines Doppler FFT size)
fs = Ns / Tc             # ADC sampling rate (6.4 MHz)

# Theoretical radar performance limits derived from system parameters
range_res = c / (2 * B)              # Minimum distinguishable distance between targets
max_range = (fs * c) / (2 * S)       # Maximum unambiguous range (complex baseband)
vel_res = wavelength / (2 * Nc * Tc) # Minimum distinguishable velocity difference
max_vel = wavelength / (4 * Tc)      # Maximum unambiguous velocity (+/-)

print(f"Range Resolution:    {range_res:.2f} m   | Max Range:    {max_range:.1f} m")
print(f"Velocity Resolution: {vel_res:.2f} m/s | Max Velocity: ±{max_vel:.1f} m/s")

# =============================================================================
# 2. DEFINE SIMULATED TARGETS & NOISE LEVEL
# =============================================================================
# Each target is defined by true range (m), radial velocity (m/s), and reflection amplitude
targets = [
    {"range": 45.0,  "velocity":  12.0, "amp": 1.0},  # Target 1: Moving away
    {"range": 110.0, "velocity":  -8.5, "amp": 0.8},  # Target 2: Approaching
    {"range": 175.0, "velocity":   0.0, "amp": 0.6},  # Target 3: Stationary
]

snr_db = 10  # Signal-to-Noise Ratio (dB) of the received baseband signal

# =============================================================================
# 3. GENERATE 2D COMPLEX IF (BEAT) SIGNAL MATRIX
# =============================================================================
# Fast-time (within a single chirp) captures range; slow-time (across chirps) captures velocity
t_fast = np.arange(Ns) / fs                 # Shape: (Ns,)
t_slow = np.arange(Nc) * Tc                 # Shape: (Nc,)
T_slow, T_fast = np.meshgrid(t_slow, t_fast, indexing='ij')  # Shape: (Nc, Ns)

# Initialize complex baseband (I/Q) radar data cube: rows = chirps, cols = samples
rx_signal = np.zeros((Nc, Ns), dtype=np.complex128)

for tgt in targets:
    R = tgt["range"]
    v = tgt["velocity"]
    A = tgt["amp"]

    # Range creates a constant beat frequency within each chirp
    f_beat = (2 * S * R) / c
    # Velocity creates a progressive Doppler phase shift from chirp to chirp
    f_doppler = (2 * v) / wavelength

    # Superimpose each target's complex exponential echo onto the received matrix
    phase = 2 * np.pi * (f_beat * T_fast + f_doppler * T_slow)
    rx_signal += A * np.exp(1j * phase)

# Generate complex Additive White Gaussian Noise (AWGN) scaled to target SNR
sig_power = np.mean(np.abs(rx_signal) ** 2)
noise_power = sig_power / (10 ** (snr_db / 10))
noise = np.sqrt(noise_power / 2) * (
    np.random.randn(Nc, Ns) + 1j * np.random.randn(Nc, Ns)
)
rx_noisy = rx_signal + noise

print("Raw radar data matrix shape (chirps x samples):", rx_noisy.shape)

# =============================================================================
# 4. 2D FFT: RANGE-DOPPLER PROCESSING
# =============================================================================
# Apply a 2D Hann window before FFT to taper edges and suppress spectral leakage (sidelobes)
win_fast = np.hanning(Ns)
win_slow = np.hanning(Nc)
window_2d = np.outer(win_slow, win_fast)
rx_windowed = rx_noisy * window_2d

# 1st FFT along fast-time (axis=1) converts beat frequencies -> Range bins
range_fft = np.fft.fft(rx_windowed, axis=1)

# 2nd FFT along slow-time (axis=0) converts Doppler phase shifts -> Velocity bins
# fftshift centers 0 m/s in the middle of the Doppler axis
rd_map = np.fft.fftshift(np.fft.fft(range_fft, axis=0), axes=0)

# Convert complex magnitude to decibels (dB) and normalize the strongest peak to 0 dB
rd_db = 20 * np.log10(np.abs(rd_map) + 1e-12)
rd_db -= np.max(rd_db)

# Map FFT bin indices to physical Range (m) and Velocity (m/s) axes
range_axis = np.arange(Ns) * range_res
vel_axis = np.linspace(-max_vel, max_vel, Nc, endpoint=False)

# Save clean Range-Doppler heatmap (without CFAR overlay)
plt.figure(figsize=(10, 5))
plt.imshow(
    rd_db,
    aspect='auto',
    origin='lower',
    extent=[range_axis[0], range_axis[-1], vel_axis[0], vel_axis[-1]],
    cmap='jet',
    vmin=-40,
    vmax=0,
)
plt.colorbar(label="Normalized Magnitude (dB)")
plt.title("FMCW Radar Range-Doppler Map (2D FFT + Hann Window)")
plt.xlabel("Range (m)")
plt.ylabel("Velocity (m/s)")
plt.grid(True, color='white', alpha=0.2, linestyle='--')
plt.tight_layout()
plt.savefig("range_doppler_map.png", dpi=200)
plt.close()  # Close in background so only the final CFAR plot pops up

# =============================================================================
# 5. 2D CA-CFAR ADAPTIVE TARGET DETECTION
# =============================================================================
# CFAR operates on signal power (magnitude squared)
rd_power = np.abs(rd_map) ** 2

# Sliding window geometry around each Cell Under Test (CUT)
Td, Tr = 4, 8      # Training cells (used to estimate local background noise)
Gd, Gr = 2, 2      # Guard cells (skipped so target sidelobes don't bias noise estimate)
Pfa = 1e-5         # Desired Probability of False Alarm

# Build 2D averaging kernel: 1s in outer training ring, 0s in inner guard + CUT region
kernel = np.ones((2 * (Td + Gd) + 1, 2 * (Tr + Gr) + 1))
kernel[Td : Td + 2 * Gd + 1, Tr : Tr + 2 * Gr + 1] = 0
num_train = np.sum(kernel)
kernel /= num_train  # Normalize so convolution computes the mean training-cell power

# Adaptive threshold scaling factor (alpha) for exponentially distributed noise power
alpha = num_train * (Pfa ** (-1.0 / num_train) - 1.0)

# Estimate local noise floor across the entire map and flag cells exceeding threshold
noise_floor = convolve2d(rd_power, kernel, mode='same', boundary='symm')
cfar_mask = rd_power > (alpha * noise_floor)

# 3x3 Non-Maximum Suppression (NMS): keep only local peaks so each target reports once
local_max = (rd_power == maximum_filter(rd_power, size=3))
detections = cfar_mask & local_max
det_d_idx, det_r_idx = np.where(detections)

# Pair detected bin indices with physical range/velocity and sort by range
detected_targets = sorted(
    [(range_axis[r], vel_axis[d], rd_db[d, r]) for d, r in zip(det_d_idx, det_r_idx)],
    key=lambda x: x[0]
)

# =============================================================================
# 6. PRINT ACCURACY TABLE & SAVE FINAL DETECTION PLOT
# =============================================================================
print("\n=== 2D CA-CFAR DETECTION RESULTS ===")
print(f"{'Target':<8} | {'True R (m)':<11} | {'Est R (m)':<10} | {'True V (m/s)':<13} | {'Est V (m/s)':<12}")
print("-" * 66)
for i, (est_r, est_v, peak_db) in enumerate(detected_targets):
    if i < len(targets):
        tr, tv = targets[i]["range"], targets[i]["velocity"]
        print(f"#{i+1:<7} | {tr:<11.2f} | {est_r:<10.2f} | {tv:<13.2f} | {est_v:<12.2f}")
    else:
        print(f"Extra    | {'-':<11} | {est_r:<10.2f} | {'-':<13} | {est_v:<12.2f}")

# Plot and save final Range-Doppler Map with CA-CFAR detections overlaid
plt.figure(figsize=(10, 5))
plt.imshow(
    rd_db,
    aspect='auto',
    origin='lower',
    extent=[range_axis[0], range_axis[-1], vel_axis[0], vel_axis[-1]],
    cmap='jet',
    vmin=-40,
    vmax=0,
)
plt.colorbar(label="Normalized Magnitude (dB)")
plt.scatter(
    [t[0] for t in detected_targets],
    [t[1] for t in detected_targets],
    s=180, facecolors='none', edgecolors='white', linewidths=2,
    label=f"CA-CFAR Detections (Pfa={Pfa:.0e})"
)
plt.title("FMCW Radar Range-Doppler Map with 2D CA-CFAR Detections")
plt.xlabel("Range (m)")
plt.ylabel("Velocity (m/s)")
plt.legend(loc="upper right")
plt.grid(True, color='white', alpha=0.2, linestyle='--')
plt.tight_layout()
plt.savefig("cfar_detections.png", dpi=200)
plt.show()
