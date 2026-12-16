#Libraries
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt



#Δοκιμή QTorch και εφεδρική συνάρτηση σε PyTorch
try:
    from qtorch.quant import fixed_point_quantize as _qtorch_fxp

    def fxp_quant(x: torch.Tensor, wl: int, fl: int, clamp: bool = True) -> torch.Tensor:
        return _qtorch_fxp(x, wl=wl, fl=fl, clamp=clamp, rounding="nearest")

    USING_QTORCH = True
except Exception:
    def fxp_quant(x: torch.Tensor, wl: int, fl: int, clamp: bool = True) -> torch.Tensor:
        scale = float(2 ** fl)
        q = torch.round(x * scale)
        if clamp:
            q_max = float((2 ** (wl - 1)) - 1)
            q_min = float(-(2 ** (wl - 1)))
            q = torch.clamp(q, q_min, q_max)
        return q / scale

    USING_QTORCH = False




#Αναζήτηση Αρχείου
def find_csv_file(filename: str = "map_0750 (1).csv") -> Path:
    downloads_path = Path.home() / "Downloads" / filename
    local_path = Path(__file__).resolve().parent / filename
    if downloads_path.exists():
        return downloads_path
    if local_path.exists():
        return local_path
    raise FileNotFoundError(f"Δεν βρέθηκε το αρχείο '{filename}' ούτε στις Λήψεις ούτε στον φάκελο του project.")



#Normalization
def minmax_scale_range(x: np.ndarray, low: float = 20.0, high: float = 120.0):
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    denom = x_max - x_min if (x_max - x_min) != 0.0 else 1.0
    x_scaled = low + ((x - x_min) / denom) * (high - low)
    return x_scaled, x_min, x_max




#De-Normalization
def minmax_unscale_range(x_scaled: np.ndarray, x_min: float, x_max: float, low: float = 20.0, high: float = 120.0) -> np.ndarray:
    range_scaled = high - low if (high - low) != 0.0 else 1.0
    return x_min + ((x_scaled - low) / range_scaled) * (x_max - x_min)




#IDW Interpolation Function (ίδια με του αντίστοχιου αρχείου χωρίς κανονικοποίηση)
def idw_fixed_point(
    grid_rows: int,
    grid_cols: int,
    known_pts: torch.Tensor,
    known_vals: torch.Tensor,
    wl: int = 16,
    fl: int = 8,
    k: int = 4,
    power: int = 2,
) -> np.ndarray:
    vals_fxp = fxp_quant(known_vals, wl=wl, fl=fl, clamp=True)
    pts_fxp = fxp_quant(known_pts, wl=wl, fl=fl, clamp=True)
    out = torch.zeros((grid_rows, grid_cols), dtype=torch.float32)

    acc_wl = wl + 8
    prod_wl = wl + 6

    for r in range(grid_rows):
        for c in range(grid_cols):
            coord = fxp_quant(torch.tensor([float(r), float(c)], dtype=torch.float32), wl=wl, fl=fl)

            diff = fxp_quant(pts_fxp - coord, wl=wl, fl=fl)
            sq = fxp_quant(diff * diff, wl=prod_wl, fl=fl)
            dist_sq = fxp_quant(torch.sum(sq, dim=1), wl=acc_wl, fl=fl)
            dists = fxp_quant(torch.sqrt(torch.clamp(dist_sq, min=0.0)), wl=wl, fl=fl)

            zero_mask = (dists == 0.0)
            if torch.any(zero_mask):
                idx_zero = torch.argmax(zero_mask.int())
                out[r, c] = vals_fxp[idx_zero]
                continue

            nearest_idx = torch.argsort(dists)[:k]
            d_near = dists[nearest_idx]
            v_near = vals_fxp[nearest_idx]

            d_pow = fxp_quant(d_near ** power, wl=prod_wl, fl=fl)
            eps = float(2 ** (-fl))
            d_pow_safe = torch.where(d_pow == 0.0, torch.tensor(eps), d_pow)
            weights = fxp_quant(1.0 / d_pow_safe, wl=wl, fl=fl)

            wv = fxp_quant(weights * v_near, wl=prod_wl, fl=fl)
            numerator = fxp_quant(torch.sum(wv), wl=acc_wl, fl=fl)
            denominator = fxp_quant(torch.sum(weights), wl=acc_wl, fl=fl)

            den_safe = torch.where(denominator == 0.0, torch.tensor(eps), denominator)
            quotient = fxp_quant(numerator / den_safe, wl=wl, fl=fl)
            out[r, c] = quotient

    return out.numpy()




#Main Run
def main():
    LOW, HIGH = 0.0, 1.0
    WL, FL = 16, 8  # Q8.8: χωράει άνετα το [20, 120] (μέγιστο signed 8-bit integer = 127)

    csv_path = find_csv_file("map_0750 (1).csv")
    temp_map = np.loadtxt(csv_path, delimiter=",")
    rows, cols = temp_map.shape

    # 1. Κανονικοποίηση στην αρχή στο εύρος [20, 120]
    temp_scaled, t_min, t_max = minmax_scale_range(temp_map, low=LOW, high=HIGH)

    # 2. Αραιά σημεία εισόδου (δειγματοληψία ανά 2 θέσεις)
    step = 2
    ky, kx = np.meshgrid(np.arange(0, rows, step), np.arange(0, cols, step), indexing="ij")
    known_pts = torch.tensor(np.column_stack((ky.ravel(), kx.ravel())), dtype=torch.float32)
    known_vals_scaled = torch.tensor(temp_scaled[ky, kx].ravel(), dtype=torch.float32)

    # 3. IDW σε Fixed-Point πάνω στις κανονικοποιημένες τιμές
    rec_scaled = idw_fixed_point(rows, cols, known_pts, known_vals_scaled, wl=WL, fl=FL, k=4, power=2)

    # 4. Αντίστροφη κανονικοποίηση (denormalization) στο τέλος για σύγκριση σε °C
    rec_denorm = minmax_unscale_range(rec_scaled, t_min, t_max, low=LOW, high=HIGH)

    abs_err = np.abs(temp_map - rec_denorm)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((temp_map - rec_denorm) ** 2)))

    print(f"Using qtorch: {USING_QTORCH} | Format: Q{WL - FL}.{FL} | Range: [{LOW}, {HIGH}]")
    print(f"[ΜΕ MIN-MAX [{LOW},{HIGH}] & DENORM - FxP] MAE: {mae:.5f} °C | RMSE: {rmse:.5f} °C")


    #Plots
    fig, axes = plt.subplots(3, 1, figsize=(11, 8))

    im0 = axes[0].imshow(temp_scaled, cmap="inferno", aspect="auto")
    axes[0].set_title(f"Αρχικό Map Κανονικοποιημένο σε [{LOW}, {HIGH}]")
    plt.colorbar(im0, ax=axes[0], label="Scaled Value")

    im1 = axes[1].imshow(rec_denorm, cmap="inferno", aspect="auto")
    axes[1].set_title(f"IDW Fixed-Point Με Min-Max [{LOW}, {HIGH}] & Αποκανονικοποίηση (MAE = {mae:.5f} °C)")
    plt.colorbar(im1, ax=axes[1], label="°C")

    im2 = axes[2].imshow(abs_err, cmap="magma", aspect="auto")
    axes[2].set_title("Απόλυτο Σφάλμα |Original - IDW_MinMax_FxP| (°C)")
    plt.colorbar(im2, ax=axes[2], label="°C")

    plt.tight_layout()
    plt.savefig("fxp_idw_minmax_20_120.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()