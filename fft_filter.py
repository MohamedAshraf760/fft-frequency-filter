import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

DEFAULT_NOISE_WAVES: List[Tuple[float, float, float]] = [
    (28.0, 18.0, 24.0),
    (-16.0, 36.0, 18.0),
]


def resize_max_dim(image: np.ndarray, max_dim: int) -> np.ndarray:
    """Downscale image so its longest side <= max_dim."""
    h, w = image.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return image.copy()
    scale = max_dim / float(largest)
    return cv2.resize(
        image,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def compute_psnr(orig_u8: np.ndarray, proc_u8: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between two uint8 images."""
    diff = orig_u8.astype(np.float64) - proc_u8.astype(np.float64)
    mse = float(np.mean(diff * diff))
    return float("inf") if mse == 0.0 else float(10.0 * np.log10((255.0 ** 2) / mse))


def spectrum_to_bgr(F_shift: np.ndarray) -> np.ndarray:
    """Convert complex shifted 2D FFT to a colorized log-magnitude image."""
    log_mag = np.log1p(np.abs(F_shift))
    lo = float(log_mag.min())
    hi = float(log_mag.max())
    if hi - lo < 1e-12:
        norm = np.zeros_like(log_mag, dtype=np.uint8)
    else:
        norm = np.round((log_mag - lo) / (hi - lo) * 255.0).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)


def signed_to_u8(arr: np.ndarray, clip_pct: float = 99.5) -> np.ndarray:
    """Center zero-mean high-pass / band-pass responses around mid-gray (128)."""
    scale = float(np.percentile(np.abs(arr), clip_pct))
    if scale < 1e-9:
        return np.full(arr.shape, 128, dtype=np.uint8)
    return np.round(np.clip(128.0 + (arr / scale) * 127.0, 0.0, 255.0)).astype(np.uint8)


def cross_energy_pct(F_shift: np.ndarray, dc_excl: float = 10.0, half_band: int = 1) -> float:
    """Measure % of AC energy concentrated along the central vertical/horizontal cross."""
    h, w = F_shift.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.indices((h, w))
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    ac_mask = dist > dc_excl
    cross_mask = ac_mask & ((np.abs(yy - cy) <= half_band) | (np.abs(xx - cx) <= half_band))

    power = np.abs(F_shift) ** 2
    ac_energy = float(np.sum(power[ac_mask]))
    if ac_energy <= 0.0:
        return 0.0
    return 100.0 * float(np.sum(power[cross_mask])) / ac_energy


def detect_notch_peaks(
    F_win_shift: np.ndarray,
    min_radius: float = 14.0,
    excess_thresh: float = 3.5,
    nms_radius: int = 12,
    max_pairs: int = 6,
) -> List[Tuple[int, int]]:
    """Detect conjugate-unique off-center spikes in a Hann-windowed log spectrum."""
    h, w = F_win_shift.shape
    cy, cx = h // 2, w // 2
    log_mag = np.log1p(np.abs(F_win_shift))
    bg = cv2.medianBlur(log_mag.astype(np.float32), 5).astype(np.float64)
    excess = log_mag - bg

    yy, xx = np.indices((h, w), dtype=np.float64)
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    half_plane = (yy < cy) | ((yy == cy) & (xx > cx))
    valid = half_plane & (dist >= min_radius) & (excess >= excess_thresh)

    ys, xs = np.where(valid)
    if len(ys) == 0:
        return []

    scores = excess[ys, xs]
    order = np.argsort(scores)[::-1]
    peaks: List[Tuple[int, int]] = []
    for idx in order:
        py, px = int(ys[idx]), int(xs[idx])
        if any((py - qy) ** 2 + (px - qx) ** 2 < nms_radius ** 2 for qy, qx in peaks):
            continue
        peaks.append((py, px))
        if len(peaks) >= max_pairs:
            break
    return peaks


def build_notch_mask(
    shape: Tuple[int, int], peaks: List[Tuple[int, int]], sigma: float = 4.0
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Build symmetric Gaussian notch-reject mask and return all masked spike coordinates."""
    h, w = shape
    cy, cx = h // 2, w // 2
    yy, xx = np.indices((h, w), dtype=np.float64)
    mask = np.ones((h, w), dtype=np.float64)
    all_pts: List[Tuple[int, int]] = []

    for py, px in peaks:
        for sy, sx in ((py, px), (2 * cy - py, 2 * cx - px)):
            if 0 <= sy < h and 0 <= sx < w and (sy, sx) not in all_pts:
                d2 = (yy - sy) ** 2 + (xx - sx) ** 2
                mask *= 1.0 - np.exp(-d2 / (2.0 * sigma * sigma))
                all_pts.append((sy, sx))
    return mask, all_pts


def draw_notch_rings(spec_bgr: np.ndarray, pts: List[Tuple[int, int]], sigma: float) -> np.ndarray:
    """Draw rings around detected notch-reject frequencies."""
    canvas = spec_bgr.copy()
    radius = max(12, int(round(sigma * 3.0)))
    for sy, sx in pts:
        cv2.circle(canvas, (int(sx), int(sy)), radius, (255, 235, 0), 2, cv2.LINE_AA)
    return canvas


def make_tile(img: np.ndarray, title: str, tile_w: int = 480, tile_h: int = 340) -> np.ndarray:
    """Letterbox image into a uniform tile with a labeled header bar."""
    bar_h = 36
    canvas = np.full((tile_h + bar_h, tile_w, 3), 26, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (tile_w, bar_h), (42, 42, 42), -1)
    cv2.putText(
        canvas, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA
    )

    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    ih, iw = bgr.shape[:2]
    scale = min(tile_w / float(iw), tile_h / float(ih))
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    resized = cv2.resize(
        bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    )
    x0 = (tile_w - nw) // 2
    y0 = bar_h + (tile_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def parse_noise_wave(spec: str) -> Tuple[float, float, float]:
    """Parse a comma-separated wave triple 'fx,fy,amp'."""
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"Invalid wave '{spec}'. Use format fx,fy,amp (e.g. 28,18,24)."
        )
    try:
        fx, fy, amp = (float(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Wave values must be numeric in '{spec}'.") from exc
    return fx, fy, amp


def process_image(
    img_path: Path,
    out_dir: Path,
    max_dim: int = 800,
    d0_low: float = 30.0,
    d0_high: float = 30.0,
    band_low: float = 12.0,
    band_high: float = 60.0,
    noise_waves: List[Tuple[float, float, float]] = DEFAULT_NOISE_WAVES,
    notch_min_radius: float = 14.0,
    notch_thresh: float = 3.5,
    notch_nms_radius: int = 12,
    notch_max_pairs: int = 6,
    notch_sigma: float = 4.0,
) -> None:
    raw_bgr = cv2.imread(str(img_path))
    if raw_bgr is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    bgr = resize_max_dim(raw_bgr, max_dim)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    gray_f = gray.astype(np.float64)

    # 1) Unwindowed vs. Hann-windowed 2D FFT
    F_raw = np.fft.fftshift(np.fft.fft2(gray_f))
    win_2d = np.outer(np.hanning(h), np.hanning(w))
    F_win = np.fft.fftshift(np.fft.fft2((gray_f - gray_f.mean()) * win_2d))

    spec_raw_bgr = spectrum_to_bgr(F_raw)
    spec_win_bgr = spectrum_to_bgr(F_win)
    cross_raw = cross_energy_pct(F_raw)
    cross_win = cross_energy_pct(F_win)

    # 2) Smooth Gaussian Low-Pass, High-Pass, and Band-Pass filters
    yy, xx = np.indices((h, w), dtype=np.float64)
    D2 = (yy - cy) ** 2 + (xx - cx) ** 2

    H_lp = np.exp(-D2 / (2.0 * d0_low * d0_low))
    H_hp = 1.0 - np.exp(-D2 / (2.0 * d0_high * d0_high))
    H_bp = np.exp(-D2 / (2.0 * band_high * band_high)) - np.exp(-D2 / (2.0 * band_low * band_low))

    F_lp = F_raw * H_lp
    F_hp = F_raw * H_hp
    F_bp = F_raw * H_bp

    lp_u8 = np.round(np.clip(np.real(np.fft.ifft2(np.fft.ifftshift(F_lp))), 0.0, 255.0)).astype(
        np.uint8
    )
    hp_raw = np.real(np.fft.ifft2(np.fft.ifftshift(F_hp)))
    bp_raw = np.real(np.fft.ifft2(np.fft.ifftshift(F_bp)))
    hp_vis = signed_to_u8(hp_raw)
    bp_vis = signed_to_u8(bp_raw)

    power_raw = np.abs(F_raw) ** 2
    tot_energy = max(float(np.sum(power_raw)), 1e-12)
    ac_mask = np.ones((h, w), dtype=bool)
    ac_mask[cy, cx] = False
    ac_energy = max(float(np.sum(power_raw[ac_mask])), 1e-12)

    lp_tot_pct = 100.0 * float(np.sum(np.abs(F_lp) ** 2)) / tot_energy
    hp_ac_pct = 100.0 * float(np.sum((np.abs(F_hp) ** 2)[ac_mask])) / ac_energy
    bp_ac_pct = 100.0 * float(np.sum((np.abs(F_bp) ** 2)[ac_mask])) / ac_energy
    psnr_lp = compute_psnr(gray, lp_u8)

    # 3) Synthetic periodic noise + automated Hann-spectrum peak detection + notch reject
    noise = np.zeros((h, w), dtype=np.float64)
    for fx, fy, amp in noise_waves:
        noise += amp * np.cos(2.0 * np.pi * (fx * xx / float(w) + fy * yy / float(h)))
    noisy_u8 = np.round(np.clip(gray_f + noise, 0.0, 255.0)).astype(np.uint8)
    noisy_f = noisy_u8.astype(np.float64)

    F_noisy = np.fft.fftshift(np.fft.fft2(noisy_f))
    F_noisy_win = np.fft.fftshift(np.fft.fft2((noisy_f - noisy_f.mean()) * win_2d))

    peaks = detect_notch_peaks(
        F_noisy_win,
        min_radius=notch_min_radius,
        excess_thresh=notch_thresh,
        nms_radius=notch_nms_radius,
        max_pairs=notch_max_pairs,
    )
    H_notch, ring_pts = build_notch_mask((h, w), peaks, sigma=notch_sigma)
    notch_vis = draw_notch_rings(spectrum_to_bgr(F_noisy_win), ring_pts, notch_sigma)

    restored_u8 = np.round(
        np.clip(np.real(np.fft.ifft2(np.fft.ifftshift(F_noisy * H_notch))), 0.0, 255.0)
    ).astype(np.uint8)

    psnr_noisy = compute_psnr(gray, noisy_u8)
    psnr_restored = compute_psnr(gray, restored_u8)
    masked_pct = 100.0 * float(np.mean(H_notch < 0.99))

    row1 = np.hstack([
        make_tile(gray, f"1. Input Grayscale ({w}x{h})"),
        make_tile(spec_raw_bgr, "2. Unwindowed Log Spectrum"),
        make_tile(spec_win_bgr, "3. Hann-Windowed Log Spectrum"),
    ])
    row2 = np.hstack([
        make_tile(lp_u8, f"4. Gauss LPF (D0={d0_low:.0f}) | PSNR {psnr_lp:.2f} dB"),
        make_tile(hp_vis, f"5. Gauss HPF (D0={d0_high:.0f}) | AC {hp_ac_pct:.1f}%"),
        make_tile(bp_vis, f"6. Gauss BPF ({band_low:.0f}-{band_high:.0f}) | AC {bp_ac_pct:.1f}%"),
    ])
    row3 = np.hstack([
        make_tile(noisy_u8, f"7. + Periodic Noise | PSNR {psnr_noisy:.2f} dB"),
        make_tile(notch_vis, f"8. Win. Spectrum + {len(peaks)} Notch Pairs"),
        make_tile(restored_u8, f"9. Notch Restored | PSNR {psnr_restored:.2f} dB"),
    ])
    panel = np.vstack([row1, row2, row3])

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = img_path.stem
    panel_path = out_dir / f"{stem}_panel.jpg"
    spec_path = out_dir / f"{stem}_spectrum_hann.jpg"
    noisy_path = out_dir / f"{stem}_noisy.jpg"
    restored_path = out_dir / f"{stem}_notch_restored.jpg"

    cv2.imwrite(str(panel_path), panel)
    cv2.imwrite(str(spec_path), spec_win_bgr)
    cv2.imwrite(str(noisy_path), noisy_u8)
    cv2.imwrite(str(restored_path), restored_u8)

    if np.isfinite(psnr_noisy) and np.isfinite(psnr_restored):
        gain_str = f"{psnr_restored - psnr_noisy:+.2f} dB gain"
    else:
        gain_str = "identical reference"

    print(f"\n=== {img_path.name} ===")
    print(f"Input: {raw_bgr.shape[1]}x{raw_bgr.shape[0]} px | Evaluated: {w}x{h} px (grayscale)")
    print(
        f"Spectral leakage (central cross AC energy): "
        f"Unwindowed {cross_raw:.2f}% -> Hann-windowed {cross_win:.2f}%"
    )
    print(f"Gaussian LPF (D0={d0_low:.0f} px): {lp_tot_pct:.2f}% total energy | PSNR={psnr_lp:.2f} dB")
    print(f"Gaussian HPF (D0={d0_high:.0f} px): {hp_ac_pct:.2f}% AC energy retained")
    print(f"Gaussian BPF ({band_low:.0f}-{band_high:.0f} px): {bp_ac_pct:.2f}% AC energy retained")
    print(f"\nSynthetic periodic noise waves (fx, fy, amp): {noise_waves}")
    print(f"Detected {len(peaks)} conjugate notch pair(s) (du, dv cycles/image):")
    for idx, (py, px) in enumerate(peaks, start=1):
        print(f"  Pair #{idx}: (+/-{px - cx}, +/-{py - cy})")
    print(
        f"Notch mask attenuated (>1%): {masked_pct:.3f}% of spectrum | "
        f"PSNR: {psnr_noisy:.2f} dB -> {psnr_restored:.2f} dB ({gain_str})"
    )
    print(f"Saved: {panel_path} | {restored_path} | {noisy_path} | {spec_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="2D FFT spectrum analysis, Gaussian filtering, and automated notch restoration."
    )
    parser.add_argument("--image", required=True, help="Path to input image.")
    parser.add_argument("--out-dir", default="outputs", help="Folder for saved outputs.")
    parser.add_argument("--max-dim", type=int, default=800, help="Max input side (px).")
    parser.add_argument("--d0-low", type=float, default=30.0, help="Gaussian LPF cutoff (px).")
    parser.add_argument("--d0-high", type=float, default=30.0, help="Gaussian HPF cutoff (px).")
    parser.add_argument("--band-low", type=float, default=12.0, help="Gaussian BPF inner cutoff.")
    parser.add_argument("--band-high", type=float, default=60.0, help="Gaussian BPF outer cutoff.")
    parser.add_argument(
        "--noise-wave",
        type=parse_noise_wave,
        action="append",
        default=None,
        help="Repeatable synthetic cosine wave as fx,fy,amp (default: 28,18,24 and -16,36,18).",
    )
    parser.add_argument(
        "--notch-min-radius", type=float, default=14.0, help="Exclude DC radius in peak search."
    )
    parser.add_argument(
        "--notch-thresh", type=float, default=3.5, help="Min log-mag height over 5x5 median."
    )
    parser.add_argument(
        "--notch-nms-radius", type=int, default=12, help="Min peak separation radius (px)."
    )
    parser.add_argument(
        "--notch-max-pairs", type=int, default=6, help="Max conjugate notch pairs to suppress."
    )
    parser.add_argument(
        "--notch-sigma", type=float, default=4.0, help="Gaussian notch-reject width (px)."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.d0_low <= 0 or args.d0_high <= 0:
        raise ValueError("--d0-low and --d0-high must be > 0.")
    if args.band_low <= 0 or args.band_high <= args.band_low:
        raise ValueError("--band-low must be > 0 and strictly less than --band-high.")
    if args.notch_sigma <= 0:
        raise ValueError("--notch-sigma must be > 0.")

    waves = args.noise_wave if args.noise_wave is not None else DEFAULT_NOISE_WAVES
    process_image(
        img_path=Path(args.image),
        out_dir=Path(args.out_dir),
        max_dim=args.max_dim,
        d0_low=args.d0_low,
        d0_high=args.d0_high,
        band_low=args.band_low,
        band_high=args.band_high,
        noise_waves=waves,
        notch_min_radius=args.notch_min_radius,
        notch_thresh=args.notch_thresh,
        notch_nms_radius=args.notch_nms_radius,
        notch_max_pairs=args.notch_max_pairs,
        notch_sigma=args.notch_sigma,
    )


if __name__ == "__main__":
    main()
