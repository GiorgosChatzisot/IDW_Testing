#Libraries
from pathlib import Path
import numpy as np                 #Numeric Library
import torch
import matplotlib.pyplot as plt    #Plot Library




#Προσπάθεια χρήσης qtorch fixed_point_quantize με ασφαλή fallback σε PyTorch
try:
    from qtorch.quant import fixed_point_quantize as _qtorch_fxp

    def fxp_quant(x: torch.Tensor, wl: int, fl: int, clamp: bool = True) -> torch.Tensor:
        return _qtorch_fxp(x, wl=wl, fl=fl, clamp=clamp, rounding="nearest")

    USING_QTORCH = True
except Exception:
    def fxp_quant(x: torch.Tensor, wl: int, fl: int, clamp: bool = True) -> torch.Tensor:
        scale = float(2 ** fl) #Scale = 1/Συντελεστής Κλιμάκωσης = 2^fl
        q = torch.round(x * scale) #Rounding
        if clamp:
            q_max = float((2 ** (wl - 1)) - 1)
            q_min = float(-(2 ** (wl - 1)))
            q = torch.clamp(q, q_min, q_max)
        return q / scale       #Πολλαπλασιασμός με Συντελεστή Κλιμάκωσης για Fixed Point

    USING_QTORCH = False




#Αναζήτηση Θερμικού Map στο Local Path και στα Downloads
def find_csv_file(filename: str = "map_0750 (1).csv") -> Path:
    downloads_path = Path.home() / "Downloads" / filename
    local_path = Path(__file__).resolve().parent / filename
    if downloads_path.exists():
        return downloads_path
    if local_path.exists():
        return local_path
    raise FileNotFoundError(f"Δεν βρέθηκε το αρχείο '{filename}' ούτε στις Λήψεις ούτε στον φάκελο του project.")
# Error: δε βρέθηκε πουθενά




#IDW Interpolation Function σε Πλέγμα
def idw_fixed_point(
    grid_rows: int,               #Διαστάσεις του πλέγματος
    grid_cols: int,
    known_pts: torch.Tensor,      #Γνωστά Σημεία (pts) και Θερμοκρασία στα σημεία (vals)
    known_vals: torch.Tensor,
    wl: int = 16,
    fl: int = 8,
    k: int = 4,                   #Πλήθος Γειτόνων
    power: int = 2,               #Power Factor των βαρών της IDW
) -> np.ndarray:
    """
    Εκτελεί IDW interpolation χρησιμοποιώντας Fixed-Point κβάντωση σε κάθε βήμα.
    """
    vals_fxp = fxp_quant(known_vals, wl=wl, fl=fl, clamp=True)          #Κβάντιση σε Fixed Point
    pts_fxp = fxp_quant(known_pts, wl=wl, fl=fl, clamp=True)
    out = torch.zeros((grid_rows, grid_cols), dtype=torch.float32)      #Δημιουργία κενού πίνακα για αποθήκευση παρεμβολών

    # Ενδιάμεσα πλάτη (με επιπλέον bits για αποφυγή overflow σε αθροίσματα/γινόμενα)
    acc_wl = wl + 8
    prod_wl = wl + 6

    for r in range(grid_rows):         #Διατρέχω όλο τον πίνακα
        for c in range(grid_cols):
            coord = fxp_quant(torch.tensor([float(r), float(c)], dtype=torch.float32), wl=wl, fl=fl)  #Σημέιο "Στόχος" κβαντισμένο σε Fixed Point

            # Αποστάσεις του Σημείου Στόχου από τα γνωστά Σημεία σε Fixed-Point
            #Χτίζω τον τύπο
            diff = fxp_quant(pts_fxp - coord, wl=wl, fl=fl) #Δx Δy
            sq = fxp_quant(diff * diff, wl=prod_wl, fl=fl)  #Δx^2 Δy^2
            dist_sq = fxp_quant(torch.sum(sq, dim=1), wl=acc_wl, fl=fl) #Δx^2 + Δy^2
            dists = fxp_quant(torch.sqrt(torch.clamp(dist_sq, min=0.0)), wl=wl, fl=fl) #Ρίζα, καταλήγω στον τύπο της απόστασης

            # Έλεγχος αν το σημείο συμπίπτει με γνωστό σημείο (d == 0)
            zero_mask = (dists == 0.0)
            if torch.any(zero_mask):
                idx_zero = torch.argmax(zero_mask.int())
                out[r, c] = vals_fxp[idx_zero]
                continue

            # Επιλογή k=4 κοντινότερων γειτόνων
            nearest_idx = torch.argsort(dists)[:k]
            d_near = dists[nearest_idx]
            v_near = vals_fxp[nearest_idx]

            # d^power και βάρη w_i = 1 / (d_i^power) σε Fixed-Point
            d_pow = fxp_quant(d_near ** power, wl=prod_wl, fl=fl) #d^power_factor
            # Αποφυγή διαίρεσης με 0 αν d_pow κβαντίστηκε στο 0
            eps = float(2 ** (-fl))
            d_pow_safe = torch.where(d_pow == 0.0, torch.tensor(eps), d_pow)
            weights = fxp_quant(1.0 / d_pow_safe, wl=wl, fl=fl) #1/d^power_factor

            # Αριθμητής και παρονομαστής IDW σε Fixed-Point
            wv = fxp_quant(weights * v_near, wl=prod_wl, fl=fl)  #Βάρος επί Θερμοκρασία
            numerator = fxp_quant(torch.sum(wv), wl=acc_wl, fl=fl) #Σ βάροι επί θερμοκρασία
            denominator = fxp_quant(torch.sum(weights), wl=acc_wl, fl=fl) #Σ βάροι

            den_safe = torch.where(denominator == 0.0, torch.tensor(eps), denominator)
            quotient = fxp_quant(numerator / den_safe, wl=wl, fl=fl)
            out[r, c] = quotient

    return out.numpy()




#Main Run
def main():
    csv_path = find_csv_file("map_0750 (1).csv")
    temp_map = np.loadtxt(csv_path, delimiter=",")
    rows, cols = temp_map.shape

    # Παράμετροι Fixed-Point (Q8.8 -> wl=16, fl=8)
    WL, FL = 16, 8

    # Αραιά σημεία εισόδου (δειγματοληψία ανά 2 θέσεις)
    step = 4 #"step = 8 and step = 16 για λιγότερους αισθητήρες"
    ky, kx = np.meshgrid(np.arange(0, rows, step), np.arange(0, cols, step), indexing="ij")
    known_pts = torch.tensor(np.column_stack((ky.ravel(), kx.ravel())), dtype=torch.float32)
    known_vals = torch.tensor(temp_map[ky, kx].ravel(), dtype=torch.float32)

    reconstructed = idw_fixed_point(rows, cols, known_pts, known_vals, wl=WL, fl=FL, k=4, power=2)

    #Errors για Αξιολόγηση
    abs_err = np.abs(temp_map - reconstructed)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((temp_map - reconstructed) ** 2)))

    print(f"Using qtorch: {USING_QTORCH} | Format: Q{WL - FL}.{FL} (wl={WL}, fl={FL})")
    print(f"[ΧΩΡΙΣ ΚΑΝΟΝΙΚΟΠΟΙΗΣΗ - FxP] MAE: {mae:.5f} °C | RMSE: {rmse:.5f} °C")
    print(f"Με Step: {step}, άρα Πλήθος Αισθητήρων: {known_vals.shape}")


    #Plots
    fig, axes = plt.subplots(3, 1, figsize=(11, 8))

    im0 = axes[0].imshow(temp_map, cmap="inferno", aspect="auto")
    axes[0].set_title("Αρχικό Θερμικό Map (°C)")
    plt.colorbar(im0, ax=axes[0], label="°C")

    im1 = axes[1].imshow(reconstructed, cmap="inferno", aspect="auto")
    axes[1].set_title(f"IDW Fixed-Point Χωρίς Κανονικοποίηση (MAE = {mae:.5f} °C)")
    plt.colorbar(im1, ax=axes[1], label="°C")

    im2 = axes[2].imshow(abs_err, cmap="magma", aspect="auto")
    axes[2].set_title("Απόλυτο Σφάλμα |Original - IDW_FxP| (°C)")
    plt.colorbar(im2, ax=axes[2], label="°C")

    plt.tight_layout()
    plt.savefig("fxp_idw_no_norm.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()