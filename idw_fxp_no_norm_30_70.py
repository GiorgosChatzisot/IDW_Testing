# Libraries
from pathlib import Path
import numpy as np                  # Numeric Library
import torch
import matplotlib.pyplot as plt     # Plot Library


# Προσπάθεια χρήσης qtorch fixed_point_quantize με ασφαλή fallback σε PyTorch
try:
    from qtorch.quant import fixed_point_quantize as _qtorch_fxp

    def fxp_quant(x: torch.Tensor, wl: int, fl: int, clamp: bool = True) -> torch.Tensor:
        return _qtorch_fxp(x, wl=wl, fl=fl, clamp=clamp, rounding="nearest")

    USING_QTORCH = True
except Exception:
    def fxp_quant(x: torch.Tensor, wl: int, fl: int, clamp: bool = True) -> torch.Tensor:
        scale = float(2 ** fl)          # Scale = Συντελεστής Κλιμάκωσης = 2^fl
        q = torch.round(x * scale)      # Rounding
        if clamp:
            q_max = float((2 ** (wl - 1)) - 1)
            q_min = float(-(2 ** (wl - 1)))
            q = torch.clamp(q, q_min, q_max)
        return q / scale                # Επιστροφή στην κλίμακα Fixed-Point

    USING_QTORCH = False


# Αναζήτηση Θερμικού Map στο Local Path και στα Downloads
def find_csv_file(filename: str = "map_0750 (1).csv") -> Path:
    downloads_path = Path.home() / "Downloads" / filename
    local_path = Path(__file__).resolve().parent / filename
    if downloads_path.exists():
        return downloads_path
    if local_path.exists():
        return local_path
    raise FileNotFoundError(f"Δεν βρέθηκε το αρχείο '{filename}' ούτε στις Λήψεις ούτε στον φάκελο του project.")


# Επιλεκτικός καθορισμός γνωστών σημείων (χειροκίνητα + υψηλή τοπική κλίση με απόσταση ασφαλείας)
def select_known_points(
    temp_map: np.ndarray,
    num_points: int = 256,             #Αριθμός γνωστών σημείων
    min_dist: float = 2.0,        #Min. Distance μεταξύ γνωστών σημείων
    gradient_ratio: float = 0.3,  #Ποσοστό σημείων με υψηλή διαφορά τοπικής θερμοκρασίας
    manual_points: list[tuple[int, int]] | None = None,     #Λίστα γνωστών σημείων που βάζουμε χειροκίνητα
) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = temp_map.shape
    target_n = min(num_points, rows * cols)           #Στόχος γνωστών σημείων

    selected_coords: list[tuple[int, int]] = []       #Κενός πίνακας για selected
    selected_set: set[tuple[int, int]] = set()        #Ακριβώς το ίδιο, καθαρά για έλεγχο
    min_dist_sq = float(min_dist) ** 2                #Τετράγωνο της ελάχιστης απόστασης


    #Έλεγχος αν το σημείο, πριν επιλεγεί, αξίζει να επιλεγεί
    def can_add(r: int, c: int, enforce_dist: bool = True) -> bool:
        if not (0 <= r < rows and 0 <= c < cols) or (r, c) in selected_set:  #Ανήκει στον πίνακα, ή είναι ήδη επιλεγμένο?
            return False
        if not enforce_dist or min_dist <= 0.0:  #Τηρεί την ελάχιστη απόσταση, ώστε να μην πέφτουν πολλοί αισθητήρες κοντά?
            return True
        return all((r - sr) ** 2 + (c - sc) ** 2 >= min_dist_sq for sr, sc in selected_coords)

    # 1. Χειροκίνητα σημεία (αν εισάγω τις συντεταγμένες τους)
    if manual_points:
        for r, c in manual_points:
            if len(selected_coords) < target_n and can_add(int(r), int(c), enforce_dist=False):
                selected_coords.append((int(r), int(c)))
                selected_set.add((int(r), int(c)))

    # 2. Ομοιόμορφη χωρική κάλυψη (μέχρι το ~70% των σημείων) - Δημιουργία πλέγματος
    spatial_budget = int(target_n * (1.0 - gradient_ratio))      #70%
    if spatial_budget > len(selected_coords):
        needed = spatial_budget - len(selected_coords)
        aspect = cols / max(rows, 1)                             #Λόγος πλάτους/ ύψους του πίνακα
        n_r = max(1, int(np.round(np.sqrt(needed / aspect))))    #Αριθμός γραμμών αραιού πλέγματος
        n_c = max(1, int(np.ceil(needed / n_r)))                 #Αριθμός στηλών αραιού πλέγματος
        r_grid = np.linspace(0, rows - 1, n_r, dtype=int)  #Δείκτες γραμμών
        c_grid = np.linspace(0, cols - 1, n_c, dtype=int)  #Δείκτες στηλών
        for r in r_grid:
            for c in c_grid:                                     #Διπλό For Loop που προσθέτει τα σημεία
                if len(selected_coords) >= spatial_budget:       # στις λίστες συντεταγμένων selected_coords
                    break                                        # και selected_set
                if can_add(int(r), int(c), enforce_dist=False):
                    selected_coords.append((int(r), int(c)))
                    selected_set.add((int(r), int(c)))

    # 3. Υπόλοιπα σημεία σε περιοχές με τη μεγαλύτερη τοπική κλίση (30%)
    grad_r = np.zeros_like(temp_map, dtype=np.float32)
    grad_c = np.zeros_like(temp_map, dtype=np.float32)
    grad_r[:-1, :] = np.abs(temp_map[1:, :] - temp_map[:-1, :])    #Διαφορά θερμοκρασίας διαδοχικών γραμμών
    grad_r[-1, :] = grad_r[-2, :]
    grad_c[:, :-1] = np.abs(temp_map[:, 1:] - temp_map[:, :-1])    #Διαφορά θερμοκρασίας διαδοχικών στηλών
    grad_c[:, -1] = grad_c[:, -2]
    importance = np.sqrt(grad_r ** 2 + grad_c ** 2)                #Μέτρο τοπικής κλίσης σε κάθε Pixel

    flat_indices = np.argsort(importance.ravel())[::-1]            #Flatten τις τοπικές κλίσεις των
    for idx in flat_indices:                                       # 4096 Pixels σε μια διάσταση
        if len(selected_coords) >= target_n:                       #argsort[::-1]: αύξουσα ταξινόμηση importance
            break
        r, c = divmod(int(idx), cols)
        if can_add(r, c, enforce_dist=True):
            selected_coords.append((r, c))
            selected_set.add((r, c))                               #Επιλογή Σημείων

    # 4. Συμπλήρωση αν έμειναν κενά λόγω min_dist
    if len(selected_coords) < target_n:
        for idx in flat_indices:
            if len(selected_coords) >= target_n:
                break
            r, c = divmod(int(idx), cols)
            if can_add(r, c, enforce_dist=False):
                selected_coords.append((r, c))
                selected_set.add((r, c))

    pts_np = np.array(selected_coords, dtype=np.float32)
    vals_np = np.array([temp_map[r, c] for r, c in selected_coords], dtype=np.float32)
    return pts_np, vals_np


# IDW Interpolation Function σε Πλέγμα
def idw_fixed_point_quadrant(
    grid_rows: int,
    grid_cols: int,
    known_pts: torch.Tensor,
    known_vals: torch.Tensor,
    wl: int = 16,
    fl: int = 8,
    k: int = 4,
    power: int = 2,
) -> np.ndarray:
    """
    IDW Fixed-Point με επιλογή 1 κοντινότερου γείτονα ανά τεταρτημόριο (Q1..Q4)
    και συμπλήρωση από τους επόμενους κοντινότερους αν κάποιο τεταρτημόριο είναι άδειο.
    """
    vals_fxp = fxp_quant(known_vals, wl=wl, fl=fl, clamp=True)
    pts_fxp = fxp_quant(known_pts, wl=wl, fl=fl, clamp=True)
    out = torch.zeros((grid_rows, grid_cols), dtype=torch.float32)

    acc_wl = wl + 8
    prod_wl = wl + 6
    eps = float(2 ** (-fl))

    for r in range(grid_rows):
        for c in range(grid_cols):
            coord = fxp_quant(torch.tensor([float(r), float(c)], dtype=torch.float32), wl=wl, fl=fl)

            diff = fxp_quant(pts_fxp - coord, wl=wl, fl=fl)
            sq = fxp_quant(diff * diff, wl=prod_wl, fl=fl)
            dist_sq = fxp_quant(torch.sum(sq, dim=1), wl=acc_wl, fl=fl)
            dists = fxp_quant(torch.sqrt(torch.clamp(dist_sq, min=0.0)), wl=wl, fl=fl)


            #Μέχρι εδώ, υπολογίζει όπως και πριν, αποστάσεις του σημείου στόχου από τα Γνωστά Points

            # Έλεγχος αν πέφτουμε πάνω σε γνωστό σημείο (d == 0)
            zero_mask = (dists == 0.0)
            if torch.any(zero_mask):
                idx_zero = torch.argmax(zero_mask.int())
                out[r, c] = vals_fxp[idx_zero]
                continue

            # Διαχωρισμός σε 4 τεταρτημόρια βάσει προσήμου (dr, dc)
            dr = diff[:, 0]
            dc = diff[:, 1]
            quad_masks = [
                (dr <= 0.0) & (dc <= 0.0),  # Q1: Πάνω-Αριστερά
                (dr <= 0.0) & (dc > 0.0),   # Q2: Πάνω-Δεξιά
                (dr > 0.0) & (dc <= 0.0),   # Q3: Κάτω-Αριστερά
                (dr > 0.0) & (dc > 0.0),    # Q4: Κάτω-Δεξιά
            ]

            chosen_indices: list[int] = []
            for q_mask in quad_masks:
                q_idx = torch.nonzero(q_mask, as_tuple=False).squeeze(1)
                if q_idx.numel() > 0:
                    best_in_q = q_idx[torch.argmin(dists[q_idx])]
                    chosen_indices.append(int(best_in_q))


            #Εντοπίζονται οι θέσεις των γνωστών σημείων ανά τεταρτημόριο, και επιλέγεται ως γείτονας το σημείο
            # οποίο βρίσκεται πιο κοντά στο Σημείο-Στόχο, ανά τεταρτημόριο

            # Fallback: αν στα άκρα του map κάποιο τεταρτημόριο ήταν άδειο, συμπληρώνουμε έως k=4
            if len(chosen_indices) < k:
                sorted_all = torch.argsort(dists)
                chosen_set = set(chosen_indices)
                for idx in sorted_all:
                    idx_int = int(idx)
                    if idx_int not in chosen_set:
                        chosen_indices.append(idx_int)
                        chosen_set.add(idx_int)
                        if len(chosen_indices) == k:
                            break


            #Αν κάποιο σημείο είναι πολύ κοντά στα όρια του map, δεν επιλέγεται και ξανατρέχει η διαδικασία

            nearest_idx = torch.tensor(chosen_indices, dtype=torch.long)
            d_near = dists[nearest_idx]
            v_near = vals_fxp[nearest_idx]

            # Υπολογισμός βαρών και IDW σε Fixed-Point
            d_pow = fxp_quant(d_near ** power, wl=prod_wl, fl=fl)
            d_pow_safe = torch.where(d_pow == 0.0, torch.tensor(eps), d_pow)
            weights = fxp_quant(1.0 / d_pow_safe, wl=wl, fl=fl)

            wv = fxp_quant(weights * v_near, wl=prod_wl, fl=fl)
            numerator = fxp_quant(torch.sum(wv), wl=acc_wl, fl=fl)
            denominator = fxp_quant(torch.sum(weights), wl=acc_wl, fl=fl)

            den_safe = torch.where(denominator == 0.0, torch.tensor(eps), denominator)
            quotient = fxp_quant(numerator / den_safe, wl=wl, fl=fl)
            out[r, c] = quotient

    return out.numpy()

# Main Run
def main():
    csv_path = find_csv_file("map_0750 (1).csv")
    temp_map = np.loadtxt(csv_path, delimiter=",")
    rows, cols = temp_map.shape

    # Παράμετροι Fixed-Point (Q8.8 -> wl=16, fl=8)
    WL, FL = 16, 8

    # Επιλεκτικός ορισμός γνωστών σημείων αντί για σταθερό step grid
    NUM_POINTS = 256          # Πλήθος επιλεγμένων σημείων (π.χ. 128, 256, 512, 1024)
    MIN_DIST = 2.0            # Ελάχιστη απόσταση μεταξύ επιλεγμένων σημείων
    MANUAL_POINTS = [         # Προαιρετικά σημεία που θέλεις σίγουρα μέσα: [(r1, c1), (r2, c2), ...]
        # (10, 25),
        # (20, 90),
    ]

    pts_np, vals_np = select_known_points(
        temp_map=temp_map,
        num_points=NUM_POINTS,
        min_dist=MIN_DIST,
        manual_points=MANUAL_POINTS,
    )
    known_pts = torch.tensor(pts_np, dtype=torch.float32)
    known_vals = torch.tensor(vals_np, dtype=torch.float32)

    reconstructed = idw_fixed_point_quadrant(rows, cols, known_pts, known_vals, wl=WL, fl=FL, k=4, power=2)

    # Errors για Αξιολόγηση
    abs_err = np.abs(temp_map - reconstructed)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((temp_map - reconstructed) ** 2)))

    print(f"Using qtorch: {USING_QTORCH} | Format: Q{WL - FL}.{FL} (wl={WL}, fl={FL})")
    print(f"Selected points: {len(known_vals)} / {rows * cols} | min_dist={MIN_DIST}")
    print(f"[ΕΠΙΛΕΚΤΙΚΑ ΣΗΜΕΙΑ - FxP] MAE: {mae:.5f} °C | RMSE: {rmse:.5f} °C")
    print(f"Αριθμός Αισθητήρων: {NUM_POINTS}")

    # Plots
    fig, axes = plt.subplots(3, 1, figsize=(11, 8))

    im0 = axes[0].imshow(temp_map, cmap="inferno", aspect="auto")
    axes[0].set_title("Αρχικό Θερμικό Map (°C)")
    plt.colorbar(im0, ax=axes[0], label="°C")

    im1 = axes[1].imshow(reconstructed, cmap="inferno", aspect="auto")
    axes[1].scatter(pts_np[:, 1], pts_np[:, 0], s=10, c="cyan", edgecolors="black", linewidths=0.3, label=f"Επιλεγμένα σημεία (N={len(pts_np)})")
    axes[1].set_title(f"IDW Fixed-Point με Επιλεγμένα Σημεία (MAE = {mae:.5f} °C)")
    axes[1].legend(loc="upper right", fontsize=8)
    plt.colorbar(im1, ax=axes[1], label="°C")

    im2 = axes[2].imshow(abs_err, cmap="magma", aspect="auto")
    axes[2].set_title("Απόλυτο Σφάλμα |Original - IDW_FxP| (°C)")
    plt.colorbar(im2, ax=axes[2], label="°C")

    plt.tight_layout()
    plt.savefig("fxp_idw_selective_pts.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()