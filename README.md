# 2D FFT Frequency-Domain Filtering

Analyzes images in the 2D frequency domain using NumPy's FFT and OpenCV — comparing unwindowed vs. Hann-windowed log-magnitude spectra, applying smooth Gaussian low-pass, high-pass, and band-pass filters, injecting synthetic periodic noise, and automatically detecting and suppressing conjugate spectral spikes with a Gaussian notch-reject filter. Built as a single-file classical computer vision pipeline for CSE381 at MSA University.

![2D FFT diagnostic panel showing spectra, Gaussian filters, and notch restoration](demo.jpg)

## Results (`demo.jpg`)

* **Evaluated resolution:** `800×589` px (grayscale)
* **Sample image:** John Singer Sargent, *Home Fields* (ca. 1885), Detroit Institute of Arts (public domain in the United States; reuse may be restricted in other jurisdictions)
* **Central-cross AC energy (spectral leakage):** Unwindowed `20.80%` → Hann-windowed `13.34%` (`-7.46` percentage points, `35.9%` relative reduction)

| Filter / Stage | Parameters | Measured Output |
| :--- | :--- | :---: |
| Gaussian Low-Pass (LPF) | `D0 = 30` px | PSNR `21.80 dB` (`95.52%` total energy) |
| Gaussian High-Pass (HPF) | `D0 = 30` px | `10.15%` AC energy retained |
| Gaussian Band-Pass (BPF) | `12–60` px | `7.64%` AC energy retained |
| + Synthetic Periodic Noise | `(28, 18, 24.0)`, `(-16, 36, 18.0)` | PSNR `21.75 dB` |
| Automated Gaussian Notch Reject | `2` pairs detected (`sigma = 4.0` px) | PSNR `38.35 dB` (`+16.60 dB` gain) |

* **Detected conjugate notch pairs `(du, dv)` cycles/image:**
  * Pair #1: `(-28, -18)` & `(+28, +18)`
  * Pair #2: `(+16, -36)` & `(-16, +36)`
* **Spectrum area attenuated (`>1%`):** `0.395%`

## How to run
```bash
git clone [https://github.com/MohamedAshraf760/fft-frequency-filter.git](https://github.com/MohamedAshraf760/fft-frequency-filter.git)
cd fft-frequency-filter
pip install -r requirements.txt
python fft_filter.py --image your_image.jpg
```
Optional tuning flags:
```bash
python fft_filter.py --image your_image.jpg --d0-low 25 --d0-high 25 --band-low 10 --band-high 55 --noise-wave 32,12,22 --notch-sigma 4.5
```
Outputs written to `outputs/`: `*_panel.jpg`, `*_spectrum_hann.jpg`, `*_noisy.jpg`, and `*_notch_restored.jpg`.

## What I learned
Applying a 2D Hann window before computing the FFT cut central-cross AC spectral leakage from `20.80%` to `13.34%`, suppressing the sharp cross artifact from periodic wrap-around discontinuities between the bright sky and dark foreground. Smooth Gaussian filters separated coarse shading (`LPF`, retaining `95.52%` of total energy at `21.80 dB` PSNR) from fine branches and brushstroke edges (`HPF`, `10.15%` AC energy) and mid-scale structure (`BPF`, `7.64%` AC energy) without hard-cutoff ringing. On the synthetic periodic-noise test, thresholding local excess above a `5×5` float32 median baseline on the Hann-windowed log spectrum recovered both injected wave pairs exactly (`±(28, 18)` and `±(-16, 36)`), attenuating only `0.395%` of the spectrum to lift PSNR from `21.75 dB` to `38.35 dB` (`+16.60 dB`).

## Built with
Python · OpenCV · NumPy

## License
MIT
