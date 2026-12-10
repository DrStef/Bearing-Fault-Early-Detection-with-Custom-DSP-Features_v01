<div align="center">
<h1>Bearing Fault Early Detection with Custom DSP Features</h1>
<h3>NASA IMS Dataset 2 – Bearing 1 (Outer Race Fault)</h3>
</div>
<br>

**Dr. Stéphane Dedieu** 
<br>Applied Mathematics | Digital Signal Processing | ML  <br>
Fall 2025 – January 2026  <br>
Updated December 2026 (Phase III) <br> 
<a href="https://www.linkedin.com/in/sdedieu/">
  <img src="https://upload.wikimedia.org/wikipedia/commons/c/ca/LinkedIn_logo_initials.png" alt="LinkedIn" width="30" height="30">
</a>

<br>


**Early detection of bearing degradation in NASA IMS Dataset using denoising, custom bTSTFT transforms, and CNN autoencoder.**

### Notebooks

[PHASE III: Bearing Fault Early Detection with Cross-Covariance on STFT](NASA_Bearing_cC_STFT_f5_Wiener_4bands_v5.ipynb) 

This notebook is self-contained once the pre-saved NumPy inputs from **Notebook I** are available in Google Drive under `Datasets`:
- `data_array` (`nasa_set2_data.npy`): raw vibration signals across all 4 bearing channels.
- `data_array_wiener` (`data_array_Wiener_v10.npy`): Bearing 1 signal denoised with a Wiener gain filter.
- `data_array_EM` (`data_array_EM_v10.npy`): Bearing 1 signal denoised with Ephraim-Malah suppression.

When run end-to-end, the notebook computes the `cC-STFT` representations, trains the autoencoder model, and runs MSE post-processing followed by unilateral **CUSUM** anomaly detection on the reconstruction MSE.

[PHASE II - Part I: Time Series & Spectral Analysis (FFT) with Wiener Denoising](https://github.com/DrStef/Bearing-Fault-Early-Detection-with-Custom-DSP-Features_v01/blob/main/NASA_Bearing_Time_Series_and_Spectral_Analysis_v00.ipynb) 

Time series analysis, spectral insights (FFT), Wiener denoising, LSTM on STD/kurtosis.
  
[PHASE II - Part II: Early Fault Detection with Custom btstft Transform](https://github.com/DrStef/Bearing-Fault-Early-Detection-with-Custom-DSP-Features_v01/blob/main/NASA_Bearing_bTSTFT_f5_Wienerv10_ch1_v01.ipynb) 

Loading precomputed bTSTFT tensors, autoencoder training, MSE reconstruction, mse std scoring, and cusum for robust early detection.


[PHASE I – NASA Bearing Datasets - Preliminary Activities](#phase-i---preliminary-activities)

**No Notebook**

Phase I covers the initial exploration of the NASA IMS Bearing Dataset (Set 2), with exclusive focus on Bearing 1 (Channel 1, outer-race fault). Classical time-domain statistics (mean, STD, skewness, kurtosis) and frequency-domain analysis (FFT on 3-second super-frames) were computed across the 984 frames, revealing the emergence of fault-related sidebands around frame 540. Several baseline anomaly-detection methods were then evaluated, including LSTM, ARIMA, Prophet and Isolation Forest on STD, as well as both a simple Kalman filter on STD and a physics-based harmonic Kalman filter. These methods typically detected the defect between super-frames 525 and 615, with the harmonic Kalman filter also showing an early precursor around frames 460–470. These preliminary studies established the reference behavior of traditional indicators and motivated the later development of custom DSP features and denoising techniques.


### Datasets (large files)

Precomputed tensors and plots (>1 GB) are hosted on **Google Drive** (public access):

- **Full dataset folder**:(https://drive.google.com/drive/folders/1zNxtHWyyTWtbG5AA7F6vE-u5J1OMWK4W?usp=sharing)

Contains:
- `data_array` (`nasa_set2_data.npy`): raw vibration signals across all 4 bearing channels.
- `data_array_wiener` (`data_array_Wiener_v10.npy`): Bearing 1 signal denoised with a Wiener gain filter.
- `data_array_EM` (`data_array_EM_v10.npy`): Bearing 1 signal denoised with Ephraim-Malah suppression.
- btstft_magnitude.npy & btstft_phase.npy (980 × 256 × 256)

Note: The custom bTSTFT method remains confidential. For details, please contact me.

### Quick Summary
* **Phase III (`cC-STFT` — Primary Highlight):** Upstream Wiener denoising paired with a two-channel sub-band cross-covariance STFT (`cC-STFT`, $256 \times 256 \times 2$) and a 2D convolutional autoencoder (`cae_256`) + unilateral CUSUM flags incipient degradation around super-frames **340–350** (first alert at **345**, followed by a sustained 30-frame precursor streak from **351–380** and escalation from **536+**).
* **Phase II (`bTSTFT` — Core Baseline Pipeline):** Wiener denoising + custom `bTSTFT` enables very early fault detection (~57 super-frames / ~285 frames ahead of traditional metrics). See **Phase II** for the core detection pipeline and **Phase III** for the multi-band cross-covariance extension.

<br><br><br>



<div align="center">
<h1>PHASE III — NASA Bearing Dataset 2 (Bearing 1)</h1>
<h1> Early Anomaly Detection with Cross-Covariance of STFT (cC-STFT)</h1>
</div>

In Phase III, we extend our physics-informed signal processing framework to **NASA IMS Bearing Dataset 2 (Bearing 1)** using a two-channel **Cross-Covariance STFT (`cC-STFT`)** representation paired with a **Convolutional Autoencoder (`cae_256`)** and a unilateral **CUSUM** change-point detector.

**update, December 2026**

This Phase III completes the early bearing fault detection cycle. <br> 
Rather than "zooming" into a narrow frequency band like in Phase II, it relies on a global transform built on frequency-band subbanding across the full spectrum (every 128 points), selected cross-covariance computations across sub-bands, and the assembly of 4 covariance blocks into two 256 × 256 matrices (magnitude and phase). <br>
**The methodology is open and shared.**

**Small-Sample Challenge:** Training relies on only 250 samples from the dataset. Rather than resorting to artificial data augmentation, we chose an advanced time-frequency transform designed to handle data scarcity and expose an incipient deviation early, well ahead of later failure milestones (frame 540).

**Smoothing:** Following Phase II, a sliding window of 3 or 5 frames is applied across the dataset to mitigate frame-to-frame fluctuations from 10-minute acquisition intervals. The model was successfully trained and evaluated on 980 super-frames with f5 = 5 frames, and this parameter can be modified directly at the top of the script.

---

### 1. Methodology & Signal Processing Pipeline

1. **Upstream Wiener Denoising:** Broadband background noise is suppressed prior to time-frequency decomposition to stabilize the healthy baseline regime.
2. **Multi-Band Cross-Covariance (`cC-STFT`):** Cross-covariances are computed across four spectral sub-bands (`cov12`, `cov13`, `cov14`, `cov23`) and assembled into a `256 × 256 × 2` block tensor:
   * **Channel 0 — Log-Magnitude (`log10`):** $\log_{10}(|\text{cov}_{ij}| + \varepsilon)$, capturing cross-band energy coupling (with optional light 2D Gaussian smoothing to attenuate residual estimation grain).
   * **Channel 1 — Unwrapped Phase (`unwrap`):** $\text{unwrap}(\angle \text{cov}_{ij})$, preserving continuous inter-band phase coherence without $2\pi$ wrapping discontinuities.
3. **Convolutional Autoencoder (`cae_256`) & Unilateral CUSUM:** Trained exclusively on healthy baseline super-frames (`60–80` epochs) with strict train/test scaling isolation; reconstruction MSE deviations are accumulated via a unilateral **CUSUM** statistic calibrated against healthy quantiles (`[p5, p95]`).

#### Why Cross-Covariance Across Frequency Sub-Bands?

Coming from a math and signal processing background rather than domain-specific bearing diagnostics, the first naive instinct when seeing all those spectral peaks is to look at cross-correlation, including phase.

A rotating bearing generates vibration signatures structured around discrete spectral lines and harmonics tied to shaft speed and defect kinematics. Under healthy operating conditions at a roughly constant rotational speed, the structural relationships, both magnitude coupling and phase coherence, between these spectral lines remain stable. Computing cross-covariance across frequency sub-bands captures those inter-harmonic interactions directly while producing a dense `256 × 256` two-channel representation (magnitude and unwrapped phase) that populates the image grid much more richly than a standard STFT alone, making subtle early deviations far easier for a convolutional autoencoder and **CUSUM** detector to catch.

Because the pipeline reconstructs the feature representation rather than inverting back to the raw time-domain waveform, feature transforms do not need to be restricted to invertible or classical bases such as a standard STFT or CWT. **This freedom allows experimenting with custom transforms** tailored to early deviation detection. Combining sub-band cross-covariance to track structural shifts and phase drifts while densely populating the autoencoder input grid is one effective solution. But many related transforms can be designed in the same spirit.

Finally, AI is very flexible when fed dense, structured representations that expose subtle magnitude and phase relationships hard to capture with purely deterministic rules. Rather than relying on hand-crafted thresholds alone, the network learns what healthy structure looks like across the grid and highlights early deviations that might otherwise go unnoticed.

---

### 2. Key Detection Results (`256 × 256` Reference Pipeline)

* **Early Anomaly Onset:** Unilateral CUSUM triggers an initial early warning at **super-frame 345** (`343–345` across repeated runs).
* **Sustained Precursor Streak:** Immediately followed by a continuous **30-frame** alarm streak across **super-frames 351–380**, clearly preceding macroscopic failure.
* **Severe Escalation:** Secondary persistent escalation confirmed at **super-frame 536+**.


### 3. Results

This section summarizes the key visual and quantitative results obtained from the pipeline on the Wiener-denoised signal (Part I) using the custom cC-STFT transform and CNN autoencoder.

#### Example of cC-STFT Transform

The following image shows a representative cC-STFT matrix (magnitude + phase) from a super-frame (or surframe) in the healthy zone. Note in each block, the symmetry with respect to the main diagonal, a natural property arising from the real-valued input signal and the Hermitian symmetry of its Fourier transform.

<div align="center">
<div style="text-align: center;">
<img src="pictures/Scaled_cC_STFT_example.png" alt="Example cCSTFT matrix (magnitude + phase)" width="70%" style="border:1px solid #ccc; border-radius:8px; padding:5px;">
</div>
<div style="text-align: center;">
<i>Example of a precomputed cC-STFT transform (256×256×2) from a surframe 510.</i>
</div>
</div>

Comparison with a 256x256 STFT

<div align="center">
<div style="text-align: center;">
<img src="pictures/Scaled_STFT_example.png" alt="Example STFT matrix (magnitude + phase)" width="70%" style="border:1px solid #ccc; border-radius:8px; padding:5px;">
</div>
<div style="text-align: center;">
<i>Example of a scaled STFT transform (256×256×2) from a surframe.</i>
</div>
</div>

**Standard `STFT` vs. `cC-STFT` Representation**

Across a 5-frame super-frame, the vibration regime remains largely quasi-stationary: a standard **STFT** therefore displays nearly identical horizontal bands repeated across the time axis, offering limited structural contrast beyond static spectral energy. <br>
By contrast, **`cC-STFT`** projects cross-covariances across spectral sub-bands (`cov12`, `cov13`, `cov14`, `cov23`), exposing rich inter-band coupling patterns in both log-magnitude and unwrapped phase, turning repetitive time-frequency slices into a structured 2D signature highly sensitive to subtle phase and harmonic decoherence.


#### Reconstruction MSE on Test Set

The reconstruction error (MSE per surframe) on the test portion (frames 300–800) shows a clear early deviation starting around frame 340–350, with a strong and sustained excursion above the threshold.

<div align="center">
<div style="text-align: center;">
<img src="pictures/reconstruction_MSE_v54.png" alt="MSE Reconstruction" width="80%" style="border:1px solid #ccc; border-radius:8px; padding:5px;">
</div>
<div style="text-align: center;">
<i>MSE per surframe on train set and test set (300–800), <br> with P15/P85 healthy band (green) and early persistent deviation at ~350–380</i>
</div>
</div>

#### CUSUM on MSE for Anomaly Detection

CUSUM applied to the MSE sequence confirms a persistent deviation starting at ~340–350, providing a robust statistical alarm signal well before traditional metrics.

<div align="center">
<div style="text-align: center;">
<img src="pictures/CUSUM_MSE_v54.png" alt="CUSUM on MSE" width="80%" style="border:1px solid #ccc; border-radius:8px; padding:5px;">
</div>
<div style="text-align: center;">
<i>CUSUM on MSE per surframe, showing early and persistent alarm at ~351-380.</i>
</div>
</div>

#### Summary of Key Detection Results

* **Early onset:** First threshold crossing at super-frame **345**.
* **Sustained degradation regime:** Continuous alarm streak of **30 super-frames** from **351 to 380**, ruling out a brief transient fluctuation.
* **Later escalation:** A second sustained alarm sequence begins at super-frame **536** and continues past **543**.


1. **Signal Acquisition & Framing:** Vibration time-series segmented into fixed windows and averaged over sliding super-frames to mitigate inter-frame variance across 10-minute intervals.
2. **Custom Time-Frequency Representation:** Computation of `256 × 256` covariance magnitude and unwrapped phase maps.
3. **Strict Chronological Split & Scaling:** `Train / Val / Test` split enforced **before** feature scaling; scalers fitted exclusively on healthy `X_train_raw`.
4. **2D Convolutional Autoencoder:** Unsupervised reconstruction of healthy time-frequency patterns; frame-wise MSE computed across the full run-to-failure trajectory.
5. **CUSUM Change-Point Calibration:** Thresholding and persistence logic calibrated solely on `val_mse` to suppress transient false alarms while locking onto early degradation.

<br><br>

### 3. Ablation & Comparative Studies

| Configuration | Input | Resolution | Detection Behavior | Key Takeaway |
| :--- | :--- | :---: | :--- | :--- |
| **cC-STFT + `cae_256` (Reference)** | **Wiener-denoised** | `256 × 256 × 2` | Early onset at **345**, continuous **30-frame** streak (**351–380**), escalation at **536+** | Captures cross-band energy & phase coherence early with low false alarms |
| **cC-STFT + `cae_256` (No Denoising)** | **Raw (Noisy)** | `256 × 256 × 2` | Skewed MSE distribution (`mean` shifted above `[p5, p95]` center), erratic upward spikes & frequent CUSUM false alarms | Upstream denoising is essential to suppress incoherent broadband transients |
| **Standard STFT + `cae_256`** | **Wiener-denoised** | `256 × 256` | Scattered/isolated alerts around **330** and **400**; persistent alarm delayed until **~480** | Cross-covariance and unwrapped phase provide earlier, sustained precursor detection |

<br><br>

### 4. Repository Artifacts (`Phase III`)

* **Reference Notebook:** `NASA_Bearing_cC_STFT_f5_Wiener_4bands_v5.ipynb` 
* **Saved Models:** `cae_256` checkpoints (`v50`–`v53`) and `cae_128` (`128 × 128` compact variant)
* **Figures:** Reconstruction MSE envelope (`[p5, p95]`), unilateral CUSUM detection curve, and `256 × 256` `cC-STFT` magnitude/phase maps (`figures/`)

<br><br>

### 5.  Conclusions (Set 2 / Bearing 1)

The NASA IMS Set 2 vibration signals were first Wiener-denoised frame by frame, with the noise spectral density estimated from the early healthy phase (see methodology and details in  [NASA_Bearing_Time_Series_and_Spectral_Analysis_v00.ipynb](https://github.com/DrStef/Bearing-Fault-Early-Detection-with-Custom-DSP-Features_v01/blob/main/NASA_Bearing_Time_Series_and_Spectral_Analysis_v00.ipynb)). Denoising improves the visibility of early defect-related structures. In particular, comparison of time-domain statistics (STD and kurtosis) shows that Wiener denoising lowers the healthy baseline and makes the rise around frame 540 sharper and more decisive, while preserving the transitional “blip” visible near frames 470–530.

In Phase III, using dense 256 × 256 two-channel STFT cross-covariance representations (log-magnitude + unwrapped phase) across frequency sub-bands, together with custom non-inverted time-frequency feature transforms, we train a Convolutional Autoencoder exclusively on 200 early healthy super-frames (no data augmentation). Reconstruction error is monitored with a unilateral CUSUM.

Results on the NASA IMS Set 2 / Bearing 1 run:

- Occasional isolated (brief) false-alarm peaks appear in the healthy training and validation windows.
- A **persistent pre-alarm** emerges in the test set: initial detection at super-frame 345, followed by a sustained 30-frame continuous alarm streak from 351 to 380, with a later escalation around frame 536.
- With files recorded every 10 minutes, the sustained alarm at frames 351–380 corresponds to roughly **100 hours** before the end of the run (file 984), or approximately **50–70 hours** before the period where classical indicators (RMS, etc.) become clearly elevated (~700–800).

These results demonstrate that early structural and phase-coherence shifts can be captured in a fully unsupervised manner. Further work will focus on reducing residual false alarms in the healthy regime while preserving the early sustained detection.

Code and saved models are available in this repository.
<br>

### 6. Practical Caveats

If you plan to adapt or test these notebooks on your own vibration data, keep the following points in mind:

1. **Constant Speed Assumption**  
   The Wiener noise floor and the sub-band cross-covariance (cC-STFT) features assume roughly constant rotational speed (2000 RPM in the NASA test rig). Variable speed or large load swings will smear the static frequency sub-bands and can generate false alarms. <br>
   *For variable-speed machines, techniques such as Computed Order Tracking (angular resampling) combined with adaptive noise-floor tracking (e.g. Minimum Statistics or MCRA) are typically required before applying similar spectral features.*

2. **Healthy Baseline Requirement**  
   All autoencoders and Wiener filters are unsupervised and calibrated strictly on an initial “known healthy” window (e.g., the first 200–250 frames). Clean baseline data from a healthy machine state is required to fit the scalers and the noise profile.

3. **Persistence Logic is Mandatory**  
   Even after Wiener denoising, brief transient spikes can still occur. Do not rely on a single threshold crossing. Use a persistence rule (such as the unilateral CUSUM streak logic requiring sustained crossings over multiple consecutive frames) to avoid unnecessary maintenance alerts.

### 7. Related Work

- **Fatemeh Studio** — *Predicting bearing failure before it happens – NASA IMS Bearing Anomaly Detection*  
  [Website](https://fatemeh-studio.github.io/nasa-bearing-anomaly/) · [GitHub](https://github.com/fatemeh-studio/nasa-bearing-anomaly)  
  Unsupervised anomaly detection on the three IMS run-to-failure tests using time-domain features and an Isolation Forest. Reports 53–80 hours of warning before failure with zero sustained false alarms on held-out healthy data (after careful threshold calibration and sustained-alert rules). Physics-informed spectral features correctly identify the fault type but do not significantly improve lead time.  **A very clean and well-documented baseline on the same dataset.**

- **Cheng et al. (2018/2022)** — *A deep learning-based remaining useful life prediction approach for bearings* ([arXiv:1812.03315](https://arxiv.org/pdf/1812.03315)).  
  Supervised RUL estimation using Hilbert-Huang Transform to build a nonlinear degradation energy indicator (DEI), a CNN to map raw vibrations to the DEI, and ε-SVR for final RUL prediction. Validated on the PRONOSTIA (FEMTO) dataset.
  In contrast, our work is unsupervised and focuses on early anomaly detection via STFT cross-covariance features and a convolutional autoencoder on the NASA IMS dataset (Set 2, Bearing 1).
  
- **Furkan Citil** — *NASA Bearing Dataset RUL Prediction* ([Kaggle notebook](https://www.kaggle.com/code/furkancitil/nasa-bearing-dataset-rul-prediction)).  
  High-scoring supervised RUL regression on the NASA IMS dataset. Includes results on Set 2 / Bearing 1, though the detection appears relatively late and no clear early pre-alarm threshold is reported.

- **Yasir Abd** — *RUL NASA Bearing (Mean, RMS, Skewness, Kurtosis)* ([Kaggle notebook](https://www.kaggle.com/code/yasirabd/rul-nasa-bearing-mean-rms-skewness-kurtosis)).  
  Extracts classical statistical features (mean, RMS, skewness, kurtosis) from the NASA IMS vibration signals and models the degradation process with a **Gaussian Mixture Hidden Markov Model (GMMHMM)**. Different covariance types (including full covariance) are explored. The resulting state sequence / likelihood is used as a health indicator for Remaining Useful Life (RUL) estimation.

<br><br>
Under review: 

* **Modulation Signal Bispectrum (MSB) & Coupling Analysis:** F. Gu, T. Wang, A. Alwodai, X. Tian, Y. Shao, and A. D. Ball, *"A new method of accurate broken rotor bar diagnosis based on modulation signal bispectrum analysis of motor current signals,"* *Mechanical Systems and Signal Processing* (MSSP), Jan. 2015 (DOI: `10.1016/j.ymssp.2014.05.017`).
* **Spectral Correlation & Cyclostationarity in Bearing Diagnostics:** R. B. Randall, J. Antoni, and S. Chobsaard, *"The relationship between spectral correlation and envelope analysis in the diagnostics of bearing faults and other cyclostationary machine signals,"* *Mechanical Systems and Signal Processing* (MSSP), Sept. 2001 (DOI: `10.1006/mssp.2001.1415`).

---

*Note: Original conceptual design, DSP architecture, and experimental validation by the author; documentation and code structuring assisted by AI.*


### 8. How to reproduce

- Python ≥ 3.10
- Main dependencies: `numpy`, `scipy`, `tensorflow` (or `torch` if you reimplement), `scikit-learn`
- STFT parameters used: `nfft=1024`, `hop=512`, Hann window
- Band slices: `b1=0:128`, `b2=128:256`, `b3=256:384`, `b4=384:512`
- Healthy training window: frames 50–250 depending on run. 
- Model: 2D Conv Autoencoder, input `256×256×2`, ~1.2M parameters

Full notebook: [NASA_Bearing_cC_STFT_f5_Wiener_4bands_v5.ipynb](https://github.com/DrStef/Bearing-Fault-Early-Detection-with-Custom-DSP-Features_v01/blob/main/NASA_Bearing_cC_STFT_f5_Wiener_4bands_v5.ipynb)



<br>
<br>
<br>

<div align="center">
<h1>PHASE II - NASA Bearing Dataset 2 - Bearing 1 </h1>
<h1> Part I: Time Series & Spectral Analysis (FFT) with Wiener Denoising</h1>
</div>

## Overview

This part focuses on foundational time series analysis of vibration data from the **NASA IMS Bearing Dataset** (run-to-failure experiments), with the goal of early fault detection for industrial predictive maintenance. We extract raw acceleration signals, convert them to audible audio for qualitative listening (to "hear" emerging faults), and apply spectral analysis via FFT to identify frequency signatures. To improve signal quality, we apply **Wiener filtering** for denoising, using only the denoised data for subsequent modeling. Finally, we evaluate time series modeling with LSTM to capture long-term dependencies and anomaly patterns in the 984-second recordings, where faults emerge around frame 500–540.

<span style="color: maroon;"> **Dataset 2 Focus**: We focus exclusively on Dataset 2 (simpler 4-channel setup, 984 frames, fs=20480 Hz), loading **Channel 1** for Bearing 1 outer race fault analysis. This channel serves as the primary input for Wiener denoising and subsequent time-series modeling. </span>

### Key Objectives
- **Data Extraction & Preprocessing**: Load and segment the 16-minute recording into 984 one-second frames; normalize and prepare for consistency.
- **Audio Visualization**: Generate WAV files from vibration signals (scaled to audible range) to qualitatively assess fault progression by ear.
- **Spectral Insights**: Compute FFT to reveal harmonic peaks (e.g., BPFO/BPFI) indicative of bearing degradation.
- **Denoising with Wiener Filter**:  
  The Wiener filter is applied using a background noise estimate constructed from healthy frames (early part of the recording). Noise profile is derived from clean segments (e.g., frames 50–250), focusing on broadband noise characteristics while preserving the natural mechanical signatures of the rig (rotation harmonics, low-frequency modes). This approach avoids leakage from degradation signatures and ensures the filter targets only the unwanted noise floor.
- **Advanced Modeling**:
  - **LSTM**: Captures long-term dependencies in the filtered time series for anomaly scoring and early fault detection.

The denoised signal serves as the primary input for modeling, enabling more reliable detection of subtle changes before traditional metrics (RMS, kurtosis) show clear degradation.

## Main Results

This section highlights the key outcomes from the analysis on the Wiener-denoised signal (Channel 1, Bearing 1 outer race fault). All figures are generated from the pipeline in this notebook.

### 1. Wiener Denoising Effect – Frame 540

Wiener filtering significantly reduces broadband noise while preserving fault-related features. The spectrum comparison on Frame 540 shows a cleaner noise floor and improved SNR on emerging high-frequency peaks (3000–7000 Hz), making degradation signatures more visible compared to the raw signal.

<div align="center">
<div style="text-align: center;">
<img src="pictures/FFT_Frame540_Bearing1_Wiener.png" alt="FFT frame 540 wiener v. raw" width="70%" style="border:1px solid #ccc; border-radius:8px; padding:5px;">
</div>     
<div style="text-align: center;">
<i>Figure 1: FFT magnitude comparison – Raw vs Wiener-denoised on Frame 540. High-frequency peaks are clearly enhanced.</i>
</div>        
</div>


### 2. Time-Domain Statistics: Raw vs Wiener Denoised

Wiener denoising flattens the healthy baseline and sharpens fault indicators:
- Mean: minimal variation in both cases (near zero, low diagnostic value).  
- STD: overall level reduced; the "blip" (variance crushing ~470–530) becomes more defined, and the rise at ~540 is more pronounced.  
- Skewness: slightly flatter after denoising (less sensitive).  
- Kurtosis: much cleaner healthy baseline (close to 0 until ~540), with a sharper, more violent increase at 540 – the strongest early indicator.


<div align="center">
<div style="text-align: center;">
<img src="pictures/Four_Moments_Vibration_Signals.png" alt="4 moments raw v. wiener" width="80%" style="border:1px solid #ccc; border-radius:8px; padding:5px;">
</div>
<div style="text-align: center;">
<i>Figure 2: Evolution of mean, STD, skewness, and kurtosis – Raw (dashed) vs Wiener-denoised (solid). <br> Denoising improves clarity, especially on kurtosis and STD.</i>
</div>
</div>

### 3. LSTM Sequential Prediction on STD

An LSTM model trained on healthy STD sequences (window=10, frames 0–300) predicts future STD values. The prediction closely tracks the actual STD during healthy and transitional phases, but shows a clear deviation starting around frame ~460–470, with a strong excursion at ~540. This confirms LSTM's ability to anticipate variance changes early.

<div align="center">
<div style="text-align: center;">
<img src="pictures/LSTM_on_std.png" alt="LSTM on std Wiener" width="70%" style="border:1px solid #ccc; border-radius:8px; padding:5px;">
</div>
<div style="text-align: center;">
<i>Figure 2: LSTM predicted STD (blue dashed) vs actual (red), with early deviation visible ~460–470 and strong rise at 540.</i>
</div>
</div>

<br>
These results demonstrate that Wiener denoising + LSTM on STD enables reliable early fault detection (\~460–470), significantly ahead of traditional thresholds (~540). Part II will explore custom bTSTFT features for even higher precocity/reliability.

## Conclusions Part I

Wiener denoising, using a noise vector constructed from healthy frames (filtered and averaged to capture broadband background noise while preserving rig harmonics), proved highly effective in enhancing the visibility of high-frequency harmonics (3000–7000 Hz) during early degradation. This preprocessing step significantly improved the clarity of time-domain statistics (STD, kurtosis) and sequential modeling.

- **Time-domain features** (mean, STD, skewness, kurtosis): Wiener reduces baseline noise, making the subtle "variance crushing" blip (\~460–530) more defined and the sharp impulsivity spike at \~540 more pronounced. Kurtosis becomes a particularly clean and sensitive indicator after denoising.
- **LSTM on STD**: Trained on healthy frames (50–250), the model anticipates variance changes with a pre-alarm at frame \~458 using a threshold of mean(healthy_std) + 1.5 × std(healthy_std). This is significantly earlier than the strong deviation at frame 540 (~9 minutes), demonstrating the value of sequential modeling on denoised features. **However, the threshold remains sensitive and carries some risk of false positives due to minor healthy fluctuations.**

Wiener denoising stands out as the key enabler, delivering a cleaner signal that boosts both classical statistics and advanced modeling. While LSTM provides promising early alerts (~458), future work in Part II will leverage the custom bTSTFT transform and CNN autoencoder to achieve even more robust, precise, and risk-reduced early fault detection (~458–473 or better).

<div align="center">
<h1>Part II: Early Fault Detection with Custom btstft Transform</h1>
</div>

## Overview

This notebook presents a robust and highly sensitive method for **early fault detection** in the NASA IMS Bearing Dataset (Set 2, run-to-failure experiment with progressive inner race degradation).

The core innovation relies on the custom **bTSTFT** (broadband Time-Continuous Wavelet Transform with phase perturbations) transforms, which have been **precomputed** in Part I on the **Wiener-denoised vibration signal** (16-minute recording, single channel, Bearing 1). These transforms are stored in .npy files as 980 matrices of shape (256, 256, 2) — magnitude and phase — derived from sliding surframes of 5 consecutive 1-second frames (stride = 1 frame, no overlap).

We load these precomputed bTSTFT tensors directly and feed them into a **convolutional autoencoder (CNN-based)** trained in an unsupervised manner on the healthy portion of the data (early frames). The model learns to reconstruct normal vibration patterns. During inference on the later portion of the recording, we compute the **reconstruction error (MSE per surframe)** and analyze its behavior.

Key observations:
- A **strong and sustained deviation** in MSE appears as early as **~frame 460**, well before traditional time-series metrics (RMS, kurtosis) show significant changes (~frame 530–540).
- Applying **CUSUM** (Cumulative Sum) on the MSE time-series confirms this early excursion, providing a robust statistical alarm signal starting around frame 460.
- A **causal FFT-based score** computed on the MSE sequence (high-frequency power analysis with rolling window) also detects the anomaly around frame 460, reinforcing the precocity of the method.

These results demonstrate that the combination of Wiener denoising, custom bTSTFT feature extraction, CNN autoencoder reconstruction, and simple temporal post-processing (CUSUM + causal FFT) achieves **very early detection** of bearing degradation — potentially offering dozens to hundreds of frames of lead time compared to conventional approaches.

The following sections detail the loading, autoencoder architecture, MSE computation, anomaly scoring (CUSUM & FFT), and final comparison of detection performance.

## Results

This section summarizes the key visual and quantitative results obtained from the pipeline on the Wiener-denoised signal (Part I) using the custom bTSTFT transform and CNN autoencoder.

### 1. Example of bTSTFT Transform

The following image shows a representative bTSTFT matrix (magnitude + phase) from a surframe in the healthy zone. Note the symmetry with respect to the main diagonal, a natural property arising from the real-valued input signal and the Hermitian symmetry of its Fourier transform.

<div align="center">
<div style="text-align: center;">
<img src="pictures/btstft_510.png" alt="Example bTSTFT matrix (magnitude + phase)" width="70%" style="border:1px solid #ccc; border-radius:8px; padding:5px;">
</div>
<div style="text-align: center;">
<i>Figure 4: Example of a precomputed bTSTFT transform (256×256×2) from a surframe 510.</i>
</div>
</div>


### 2. Reconstruction MSE on Test Set

The reconstruction error (MSE per surframe) on the test portion (frames 300–800) shows a clear early deviation starting around frame 460–470, with a strong and sustained excursion above the threshold.

<div align="center">
<div style="text-align: center;">
<img src="pictures/mse_reconstruction.png" alt="Example bTSTFT matrix (magnitude + phase)" width="80%" style="border:1px solid #ccc; border-radius:8px; padding:5px;">
</div>
<div style="text-align: center;">
<i>Figure 5: MSE per surframe on train set and test set (300–800), <br> with P15/P85 healthy band (green) and early persistent deviation at ~450–470</i>
</div>
</div>

### 3. CUSUM on MSE for Anomaly Detection

CUSUM applied to the MSE sequence confirms a persistent deviation starting at ~450–470, providing a robust statistical alarm signal well before traditional metrics.

<div align="center">
<div style="text-align: center;">
<img src="pictures/cusum_test_mse.png" alt="Example bTSTFT matrix (magnitude + phase)" width="80%" style="border:1px solid #ccc; border-radius:8px; padding:5px;">
</div>
<div style="text-align: center;">
<i>Figure 6: CUSUM on MSE per surframe, showing early and persistent alarm at ~450–470.</i>
</div>
</div>

## Conclusions – Part II

The custom bTSTFT transform (magnitude + phase) combined with a CNN autoencoder on Wiener-denoised signals delivers **very early and persistent detection** of bearing degradation in the NASA IMS Set 2 dataset.

Key highlights:
- Reconstruction MSE shows a **clear and sustained deviation** starting around frame **460–470**, well before traditional metrics (RMS, kurtosis) indicate any significant change (~530–540).
- CUSUM on MSE confirms this early persistent alarm at ~460–470, with a robust signal that remains elevated, avoiding transient false positives.
- The method achieves a **precocity of approximately 60–80 frames** (~1–1.5 minutes) compared to classical time-series approaches, offering substantial lead time for predictive maintenance.

This performance comes at the cost of **higher computational complexity**:
- bTSTFT computation on 102,400-sample surframes (with 1024-point STFT + proprietary operation) takes ~1 second per surframe on an Intel i7-8665U laptop (~2.1 GHz base, 4 cores).
- The full pipeline (surframes → bTSTFT → autoencoder inference) is heavier than 1D statistical methods or simple LSTM, but remains feasible in near-real-time (every 5–10 seconds) on modern edge hardware (e.g., NVIDIA Jetson or industrial PCs).

Wiener denoising plays a critical role: it reduces the noise floor while preserving subtle high-frequency fault signatures (3000–7000 Hz band), enabling the bTSTFT + autoencoder to detect regime changes with high consistency and low risk of false alerts.

In summary, this approach trades moderate compute cost for **significantly earlier, more reliable, and persistent detection** of bearing degradation – a promising step toward proactive monitoring in high-stakes industrial applications (e.g., drilling rigs, turbines).

Future work will explore further optimization (downsampling, GPU acceleration, adaptive thresholds) and hybrid fusion with LSTM or other temporal models for even greater robustness.



<br><br><br><br><br><br><br><br><br><br><br>

<div align="center">
<h1>PHASE I - NASA Bearing Datasets</h1>
<h1>Preliminary Activities</h1>
</div>

## Overview
This repository presents a comprehensive approach to early detection of bearing faults using custom digital signal processing (DSP) features derived from vibration data. The methodology leverages advanced signal analysis techniques to identify fault precursors in rotating machinery, enabling predictive maintenance. The project includes two primary Jupyter notebooks that implement and evaluate these methods on benchmark datasets.

Key objectives:
- Extract and analyze time-domain and frequency-domain features for fault detection.
- Compare traditional and adaptive transform-based approaches for improved sensitivity and accuracy.
- Provide reproducible code for researchers and practitioners in mechanical engineering and machine learning.

## Dataset Overview

The NASA Prognostics Data Repository provides run-to-failure vibration data from Rexnord ZA-2115 double-row bearings under constant conditions (2000 RPM, 6000 lbs radial load, force-lubricated). The NASA Bearing Dataset is a benchmark collection for predictive maintenance and anomaly detection in rotating machinery. It consists of run-to-failure experiments on ball bearings under constant load and rotational speeds (2000-4000 RPM).  

https://www.kaggle.com/datasets/vinayak123tyagi/bearing-dataset/data

- **Test Rig Setup**

From the pdf document: <i>Four bearings were installed on a shaft. The rotation speed was kept constant at 2000 RPM by an AC
motor coupled to the shaft via rub belts. A radial load of 6000 lbs is applied onto the shaft and bearing by a spring mechanism. All bearings are force lubricated. Rexnord ZA-2115 double row bearings were installed on the shaft as shown in Figure 1. 
PCB 353B33 High Sensitivity Quartz ICP accelerometers were installed on the bearing housing (two accelerometers for each bearing [x- and y-axes] for data set 1, one accelerometer for each bearing for data sets 2 and 3). Sensor placement is also shown in Figure 1. All failures occurred after exceeding designed life time of the bearing which is more than 100 million revolutions.</i>

<div align="center">
  
|      <img src="documents/ISM_setup_photo.png" width="300" alt="984 set-up photo">      |       <img src="documents/ISM_setup_drawing.png" width="300" alt="984 set-up drawing">    |
|---------|----------|
|         |          |

</div>

- **Set 2 Details** (Selected for Simplicity):
  - Recording Duration: February 12, 2004 10:32:39 to February 19, 2004 06:22:39.
  - No. of Files: 984 (1-second excerpts every 10 minutes, ASCII format).
  - No. of Channels: 4 (one accelerometer per bearing: Bearing 1 Ch1, Bearing 2 Ch2, Bearing 3 Ch3, Bearing 4 Ch4).
  - Sampling rate: 20480 Hz (high-resolution vibration signals).
  - Duration: Up to several hours per run, with progressive degradation from normal to failure.
  - Signals: Accelerometer data in X, Y, Z axes (e.g., `X001_DE_time` for drive-end vibrations).
  - Fault: Outer race failure in **Bearing 1** (progressive degradation over ~16 minutes total runtime).
  - Structure: Files named by timestamp (e.g., "2004.02.12.10.32.39"); early files healthy, later show increasing impulses.

Data is loaded as a NumPy array [984 files, 4 channels, 20,480 samples] for analysis. 
This dataset is ideal for testing denoising (Kalman) and time-frequency analysis (btSTFT) to detect early harmonic faults.

### Scope of this Work

**The present study deliberately focuses exclusively on Bearing 1 (channel 1)** for the following reasons:
- Bearing 1 exhibits the most complete and well-characterized run-to-failure trajectory in the dataset (test 2).
- It is the most commonly used as the reference case in the prognostics community, allowing direct comparison with hundreds of published works.
- Concentrating on a single sensor simplifies the analysis and highlights the performance of the proposed method without relying on multi-sensor fusion.

Future work may extend the approach to multi-channel or cross-bearing detection.

## Methods

The analysis is divided into two notebooks, each focusing on distinct DSP techniques.

### Notebook II: Custom Time-Frequency Analysis for Early Fault Detection

- We introduce a novel time-frequency representation specifically designed to reveal incipient bearing faults at the earliest possible stage.  
- We implement an interactive monitoring interface that combines real-time visualization with audio playback, enabling simultaneous magnitude/phase display, and clear highlighting of emerging fault patterns (see the reference video).  
- We train a lightweight convolutional autoencoder exclusively on healthy operating conditions, then apply it to frames 300–900 of the run-to-failure sequence, achieving fully unsupervised detection of the very first signs of bearing degradation.

These techniques are particularly effective for identifying subtle frequency modulations indicative of incipient faults.

<br>
  
<div align="center">
  
[![Watch the video](https://img.youtube.com/vi/EBdf1oiCXeE/0.jpg)](https://www.youtube.com/embed/EBdf1oiCXeE?si=3Ygn0G6zLUFsa1WY)

<p><em>Video: Early fault signatures are clearly visible in both magnitude and phase <strong>well before</strong> frames 530–540.</em></p>

</div>
<br>

#### PhaseMag-AE — Our specialized autoencoder for joint magnitude/phase superframes

- Input: 256×256×2 (magnitude + phase channels from the custom transform superframes)  
- Fully convolutional encoder–decoder (32 → 64 → 128 latent filters)  
- Linear reconstruction head (no clipping) to preserve full dynamic range of both magnitude and phase  
- Trained exclusively on healthy frames → reconstruction error spikes at the very first fault impulses  

PhaseMag-AE detects degradation automatically and unsupervised, typically 150–200 frames (~minutes to hours) before classical indicators.

<br>

### Notebook I: Time Series Methods

This notebook explores classical time series analysis methods for feature extraction from bearing vibration signals. It includes:
- Computation of statistical features such as root mean square (RMS), kurtosis, skewness, and crest factor.
- Time-domain signal processing, including envelope detection and trend analysis.
- Application of these features to machine learning models like LSTM and Prophet for binary classification of healthy vs. faulty states.
- Evaluation on datasets like the PRONOSTIA (NASA) bearing dataset, with Kalman filtering for denoising.

The notebook demonstrates how these methods can detect early fault signatures with minimal computational overhead.


### Statistics

Mean, standard deviation, skewness and kurtosis computed on each frame (984).

<div align="center">

|            <img src="results/Time_Series_Statistics.png" width="600" alt="984 frames - Statistics">      |
|:---------------------------------------------------------------------------------------------------------:|
|    <i>Temporal Evolution of Statistical Features Across the 984 Super-Frames </i>                    |

</div>
<br><br>

### Frequency-Domain Analysis (FFT)

Short-Time Fourier Transforms (N = 512, Hann window) were computed on each 3-second super-frame.

In healthy conditions (e.g. super-frame 50), the spectrum is dominated by the 4503 Hz carrier and a few low-frequency harmonics. The fault-related sidebands around the carrier remain buried in the noise floor.

From super-frame ~540 onward, multiple sidebands in the 4300–4800 Hz region suddenly emerge with amplitudes 10–20× higher than in the healthy state — clearly visible even to the naked eye. These newly appearing peaks are the earliest spectral signature of the developing inner-race fault and perfectly align with the physical model described above.
<br>

**Why is the 1009 Hz peak so dominant?**

The strongest harmonic in the healthy spectrum is located at **~1009 Hz**, with an amplitude far exceeding all other components.

This frequency corresponds to **≈ 4.26 × shaft rotation frequency** (237 Hz × 4.26 ≈ 1009 Hz).

In the IMS Bearing 1 dataset, this peak is systematically present and is very likely the **natural resonance frequency of the accelerometer-housing system** (or a structural mode of the test rig) strongly excited by the fourth-order rotational harmonics.

It acts as an **extremely stable and powerful "reference tone"** throughout the entire test — which is why it appears so prominent even in perfectly healthy conditions and remains visible until the very end.

The actual bearing fault frequencies (BPFI, BPFO, etc.) only become detectable through the **sidebands that modulate this resonance and the 4503 Hz carrier** — exactly what our harmonic Kalman filter exploits.

<div align="center">

| <img src="results/FFT_raw_frame50.png" width="700" alt="FFT frame">  |  
|-----------------------------------------------------------|
|   <p align="center"><i> FFT of <b>frame 50</b> (Bearings 1,2,3,4) </i></p>                   |   
| <img src="results/FFT_raw_frame540.png" width="700" alt="FFT frame">  |  
| <p align="center"><i> FFT of <b>frame 540</b> (Bearings 1,2,3,4)  </i></p> |

</div>
<br><br>


### Benchmark of Classical Time-Series Anomaly Detection Methods  

**Input feature: Standard Deviation (STD) of 3-second overlapping super-frames**

The dataset consists of 20 480 samples per second. To obtain robust and physically meaningful features while maintaining real-time capability, the signal is segmented into **overlapping 3-second super-frames** (61 440 samples each), yielding **982 windows** with a 1-second step.

**Why 3-second super-frames?**  

- Provides excellent frequency resolution (≈ 0.33 Hz) for detecting low-frequency fault characteristic frequencies (237 Hz, 474 Hz, etc.)
- Allows for stabilizing the magnitude and phase of FFTs compared to a frame-by-frame implementation.
- Sufficient duration to capture several rotations of the bearing and multiple impacts  
- Widely used in industrial condition-monitoring systems (easy edge deployment)  
- Naturally compatible with human inspection and existing diagnostic rules

Four well-established time-series anomaly detection techniques are evaluated using only this single feature (STD):

- **LSTM Autoencoder / Predictor**  
- **Facebook Prophet** (additive model with automatic changepoint detection)  
- **ARIMA** with residual-based scoring  
- **Isolation Forest** on lagged features  

All models are trained exclusively on healthy data (super-frames 50→300) and tested on the full run. No future information is used — all methods are fully causal and deployable online.

Results are summarized in the table below and show that even simple statistical approaches achieve competitive early detection performance when applied to carefully engineered time windows.

<div align="center">
  
| <img src="results/LSTM_on_STD_EM.png" width="700" alt="FFT frame">  | 
|-----------------------------------------------------------|
|  <p align="center">  <i> LSTM Predictor on STD -  Defect detected at <b>superframe 530</b>  </i> </p> |
|<img src="results/Arima_anomaly_detection_EMb.png" width="700" alt="FFT frame">  |               
| <p align="center"><i> ARIMA Anomaly Detection – STD  -  Defect detected at <b>superframe 534</b> </i> </p> |

</div>

<br>
<br>
<div align="center">
  
|           Model          |        superframe  (3*fs) |    
|-----------------------|-------------------------|
|           LSTM          |            530           |    
|           ARIMA         |              534       |    
|          PROPHET        |            615         |   
|         Isolation Forest   |          536         |    

</div>

### Kalman-Based Predictive Methods

Two Kalman approaches were evaluated:

1. **Simple 1D Kalman** on the standard deviation (STD) of 3-second super-frames  
2. **Advanced harmonic Kalman** using a physical model of the healthy vibration

#### Physical Reference Model (harmonic Kalman)

The healthy bearing signal is modelled as a sum of sinusoids with measured amplitude and phase:

$$
\displaystyle
s_{\text{model}}(t) = 
\sum_{k} A_k \sin(2\pi f_k t + \varphi_k)
$$

where the main components being:
- carrier at **4503 Hz**  
- harmonics at **237 Hz**, **474 Hz**, **1009 Hz**, **1923 Hz**  
- corresponding sidebands (±237, ±474, ±1009 Hz)

The residual is computed **only in the critical band 3000–7000 Hz** where fault sidebands appear first.

#### Results

<div align="center">

| Method                        | First persistent alarm | Early warning sign |
|-------------------------------|------------------------|--------------------|
| Simple Kalman on STD          | super-frame ~610       | —                  |
| **Harmonic Kalman (this work)** | **super-frame 525**    | **clear bump at ~460–470** |

</div>

The harmonic Kalman filter not only confirms the defect at super-frame 525 (459 s before failure) but also exhibits a **distinct precursor bump at super-frames 460–470**, corresponding to the very first sideband growth — perfectly aligned with physical expectations from vibration theory.

<br><br>

<div align="center">
  
| <img src="results/kalman_reference_model_with_harmonics.png" width="700" alt="FFT frame">  | 
|-----------------------------------------------------------|
|   <p align="center">  <i> Harmonic Kalman model (FFT) -- Magnitude only (the model is complex) </i>  </p>   |
|<img src="results/advanced_kalman_score_restrict_3k_7k_EM.png" width="700" alt="FFT frame">  |               
|   <p align="center"> <i> Kalman score on residual - 3kHz-7kHz -- Defect detected at super-frame 525 </i> </p> |

</div>


<br><br>
<br><br>
<br><br>


## Installation and Usage

To run the notebooks:
1. Clone the repository: `git clone https://github.com/DrStef/Bearing-Fault-Early-Detection-with-Custom-DSP-Features.git`
2. Install dependencies: `pip install -r requirements.txt` (includes numpy, scipy, pywt, scikit-learn, tensorflow, and matplotlib).
3. Launch Jupyter: `jupyter notebook` and open the respective notebooks.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

This work is inspired by datasets from the PRONOSTIA (NASA) Bearing Data Center and builds on open-source DSP libraries.



## Dataset: NASA Bearing Dataset (Focus on Set 2)
The NASA Prognostics Data Repository provides run-to-failure vibration data from Rexnord ZA-2115 double-row bearings under constant conditions (2000 RPM, 6000 lbs radial load, force-lubricated).

- **Set 2 Details** (Selected for Simplicity):
  - Recording Duration: February 12, 2004 10:32:39 to February 19, 2004 06:22:39.
  - No. of Files: 984 (1-second excerpts every 10 minutes, ASCII format).
  - No. of Channels: 4 (one accelerometer per bearing: Bearing 1 Ch1, Bearing 2 Ch2, Bearing 3 Ch3, Bearing 4 Ch4).
  - Sampling Rate: 20 kHz.
  - Fault: Outer race failure in Bearing 1 (progressive degradation over ~16 minutes total runtime).
  - Structure: Files named by timestamp (e.g., "2004.02.12.10.32.39"); early files healthy, later show increasing impulses.

Data is loaded as a NumPy array [984 files, 4 channels, 20,000 samples] for analysis. 


Theoretical fault frequencies (at 2000 RPM):
| Frequency | Value (Hz) | Interpretation |
|-----------|------------|----------------|
| FTF (Cage) | ≈ 0.40 | Cage rotation (multiples ~50-60 Hz noise). |
| BPFO (Outer Race) | ≈ 236.4 | Dominant for Set 2 fault; sidebands ±33 Hz. |
| BPFI (Inner Race) | ≈ 803.6 | Secondary; harmonics ~1607 Hz. |
| BSF (Ball Spin) | ≈ 141.2 | Roller faults; subharmonics ~70 Hz. |

## Strategy
1. **Auditory Validation**: Concatenate 1s clips per channel into full audio files (WAV at 20 kHz or downsampled to 8 kHz for listenability). Listen for perceptual changes (e.g., "rasps" after 8 min, "metal screams" near end) to ground-truth "human ear" anomaly timestamps.
2. **Preprocessing**: High-pass filter (>100 Hz) to remove 60 Hz noise; Kalman smoothing for state estimation (constant-velocity model).
3. **Feature Extraction**: 
   - CWT (Morlet complex) for time-frequency scalograms.
   - Synchrosqueezing to sharpen harmonic ridges and denoise (reassign energy to true instantaneous frequencies).
   - Custom transforms: Magnitude-phase correlations across scales for anomaly scoring (e.g., high corr >0.8 indicates fault coupling).
4. **Detection & ML**: Threshold energy/correlation maps for early alerts; feed to CNN autoencoder (reconstruction error for unsupervised) or supervised CNN (classification of degradation stages: healthy, mild, strong, failure).
5. **Evaluation**: Compare features with auditory timestamps; ROC AUC for detection; extend to drilling telemetry (vibration harmonics as proxies for bit wear/stick-slip).

This pipeline prioritizes early detection (e.g., BPFO at 236 Hz emerging in mild phase), bridging human intuition with automated DSP/ML.

## Theoretical Fault Frequencies for Rexnord ZA-2115 Bearing (at 2000 RPM)

Based on standard formulas (from the Stack Exchange discussion) and bearing parameters: n=16 (rollers per row), D=2.815 in (pitch diameter), d=0.331 in (roller diameter), φ=15.171° (contact angle). Shaft speed R = 2000/60 = 33.33 rev/s.

### Table of Fault Frequencies

| Frequency       | Formula                          | Theoretical Value (Hz) | Interpretation                                                                 |
|-----------------|----------------------------------|------------------------|-------------------------------------------------------------------------------|
| FTF (Cage)     | (R/2) (1 - (d/D) cos φ)         | ≈ 0.40                | Fundamental train frequency (cage rotation). Close to your 50-60 Hz peaks? (multiples possible). |
| BPFO (Outer Race) | (n R/2) (1 - (d/D) cos φ) | ≈ 236.4               | Ball pass outer – outer race fault, with sidebands at ±33.33 Hz. |
| BPFI (Inner Race) | (n R/2) (1 + (d/D) cos φ) | ≈ 803.6               | Ball pass inner – inner race fault, harmonics ~2x = 1607 Hz. |
| BSF (Ball Spin) | (D R / 2d) [1 - ((d/D) cos φ)^2] | ≈ 141.2               | Ball spin – roller element fault, subharmonics ~70 Hz.         |

These values confirm your peaks: 986 Hz ~4x BSF (564 Hz) or 2x BPFI sideband; 50-60 Hz ~ multiples FTF or BSF/2. For 9000 Hz, it's outside faults (shaft resonance or noise).






## Installation & Usage
1. Clone repo: `git clone https://github.com/DrStef/Bearing-Fault-Detection.git`
2. Install deps: `conda install -c conda-forge pywt numpy scipy matplotlib pandas -y` (or pip equivalent).
3. Run notebook: `jupyter notebook main_analysis.ipynb`
   - Loads data from `archiveNASA/2nd_test`.
   - Generates plots, audio, and features.
   

## Extensions to Drilling Telemetry
The methods scale to oil & gas telemetry: Custom CWT/synchrosqueezing on multi-sensor vibrations (torque/pressure fusion) for real-time fault prediction (e.g., harmonic anomalies indicating bit fatigue 30s ahead). Aligns with streaming ML pipelines (Kafka/Flink) for 10k ft deep operations.

## License & Data Source

The vibration dataset used in this repository is the well-known **NASA IMS Bearing Data Set**  
(Prognostic Data Repository, NASA Ames Research Center).

As a work of the United States Government, this dataset is in the **public domain** within the United States.

> **U.S. Government Works** – No copyright claimed in the United States.  
> More information: https://www.usa.gov/government-copyright

The code and analysis presented in this repository are released under the **MIT License** (see `LICENSE` file).
MIT License – feel free to fork and collaborate!

*Contact: DrStef on GitHub | Open to DSP/ML discussions for industrial prognostics.*




