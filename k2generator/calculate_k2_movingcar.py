import json
import os
import numpy as np
from PIL import Image
from tqdm import tqdm

# ──────────────────────────── paths ────────────────────────────
DATA_ROOT   = "/home/haohan/OpenSTL/OpenSTL/data"
FRAMES_ROOT    = f"{DATA_ROOT}/Frames"                      # JSON + combined frames
RADIO_ROOT     = f"{DATA_ROOT}/movingcar/Frames_output_png" # per-car radio maps
BUILDINGS_PATH = f"{DATA_ROOT}/Buildings_Png"              # {building_id}.png
OUTPUT_ROOT    = f"{DATA_ROOT}/k2maps"                     # output

# ──────────────────────────── k² parameters (same as original) ──
PathLoss_trunc = -130   # dB
PathLoss_max   = -40    # dB
source_power   = 23     # dBm
h              = 1.00
one_over_h2    = 1.0 / h**2

IMG_SIZE = 256  # all images are 256×256

# ──────────────────────────── helpers ───────────────────────────

def make_antenna_image(x: float, y: float, radius: int = 1) -> np.ndarray:
    """Return a 256×256 uint8 image with a white disk at pixel (round(x), round(y))."""
    img = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    cx, cy = int(round(x)), int(round(y))
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            py, px = cy + dy, cx + dx
            if 0 <= py < IMG_SIZE and 0 <= px < IMG_SIZE:
                img[py, px] = 255
    return img


def make_environment_image(all_cars_frame: np.ndarray, tx_x: float, tx_y: float, building_img: np.ndarray, radius: int = 3) -> np.ndarray:
    """
    Environment = building contour OR other 19 cars.
    Remove TX car's pixels from the combined-cars frame image,
    then bitwise-OR with building_img (255=building, 0=free).
    """
    other_cars = all_cars_frame.copy()
    cx, cy = int(round(tx_x)), int(round(tx_y))
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            py, px = cy + dy, cx + dx
            if 0 <= py < IMG_SIZE and 0 <= px < IMG_SIZE:
                other_cars[py, px] = 0
    env = np.clip(other_cars.astype(np.uint16) + building_img.astype(np.uint16), 0, 255).astype(np.uint8)
    return env


def compute_k2map(radio_map: np.ndarray, antenna_img: np.ndarray, env_img: np.ndarray) -> np.ndarray:
    """
    Compute k²-negative-normalised map.

    radio_map  : uint8 256×256, path-loss gain scaled to [0,255]
    antenna_img: uint8 256×256, TX position (white dot)
    env_img    : uint8 256×256, other cars + environment (white dots)

    Returns uint8 256×256.
    """
    gain_f = radio_map.astype(np.float32) / 255.0
    tx_f   = antenna_img.astype(np.float32) / 255.0
    # environment treated as secondary TX mask (same role as building in original)
    # For the Helmholtz equation we only need the TX position image (antenna_img).

    PathLoss_db = PathLoss_trunc + (PathLoss_max - PathLoss_trunc) * gain_f
    source_power_db = source_power - 30  # dBm → dB
    power_db = source_power_db + PathLoss_db
    u = (10 ** (power_db / 10)).astype(np.float32)

    # discrete Laplacian (interior only)
    delta_u = (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4.0 * u[1:-1, 1:-1]) * one_over_h2

    # Helmholtz: k² = (Δu + source·u) / u  at interior points
    tmp = (delta_u + tx_f[1:-1, 1:-1] * u[1:-1, 1:-1]) / u[1:-1, 1:-1]

    k2_neg = np.where(tmp < 0, tmp, 0.0)

    mn, mx = k2_neg.min(), k2_neg.max()
    if mx - mn < 1e-12:
        k2_norm = np.zeros_like(k2_neg, dtype=np.uint8)
    else:
        k2_norm = ((k2_neg - mn) / (mx - mn) * 255).astype(np.uint8)

    # pad back to 256×256
    k2_norm = np.pad(k2_norm, ((1, 1), (1, 1)), mode='constant', constant_values=255)
    return k2_norm


# ──────────────────────────── main ──────────────────────────────

def process_all():
    # Collect all (building, traj) pairs present in FRAMES_ROOT
    scenes = []
    for building in sorted(os.listdir(FRAMES_ROOT)):
        b_path = os.path.join(FRAMES_ROOT, building)
        if not os.path.isdir(b_path):
            continue
        for traj in sorted(os.listdir(b_path)):
            t_path = os.path.join(b_path, traj)
            json_path = os.path.join(t_path, "car_positions_angles.json")
            if os.path.isfile(json_path):
                scenes.append((building, traj))

    total = 0
    for building, traj in scenes:
        json_path = os.path.join(FRAMES_ROOT, building, traj, "car_positions_angles.json")
        d = json.load(open(json_path))
        n_frames = len(d)
        n_cars   = len(d[list(d.keys())[0]])
        total   += n_frames * n_cars

    print(f"Found {len(scenes)} scenes, total {total} (frame, car) pairs.")

    with tqdm(total=total, desc="Generating k2maps", unit="img") as pbar:
        for building, traj in scenes:
            json_path   = os.path.join(FRAMES_ROOT, building, traj, "car_positions_angles.json")
            frames_path = os.path.join(FRAMES_ROOT, building, traj)
            radio_path  = os.path.join(RADIO_ROOT,  building, traj)

            building_id = building.replace("building", "")
            building_png = os.path.join(BUILDINGS_PATH, f"{building_id}.png")
            if os.path.isfile(building_png):
                building_img = np.array(Image.open(building_png).convert("L"))
            else:
                building_img = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

            data = json.load(open(json_path))

            for frame_str, car_list in data.items():
                frame_idx = int(frame_str)
                frame_fname = f"frame_{frame_idx:03d}.png"

                # Load combined-cars frame image
                combined_png = os.path.join(frames_path, frame_fname)
                if not os.path.isfile(combined_png):
                    pbar.update(len(car_list))
                    continue
                all_cars_img = np.array(Image.open(combined_png).convert("L"))

                for car_info in car_list:
                    car_id = car_info["car_id"]
                    tx_x   = car_info["x"]
                    tx_y   = car_info["y"]

                    # Radio map path
                    radio_png = os.path.join(radio_path, f"car{car_id}", frame_fname)
                    if not os.path.isfile(radio_png):
                        pbar.update(1)
                        continue

                    radio_map = np.array(Image.open(radio_png).convert("L"))

                    # 1. antenna image
                    antenna_img = make_antenna_image(tx_x, tx_y)

                    # 2. environment = building + other 19 cars
                    env_img = make_environment_image(all_cars_img, tx_x, tx_y, building_img)

                    # 3. k² map
                    k2 = compute_k2map(radio_map, antenna_img, env_img)

                    # Save outputs
                    out_dir = os.path.join(OUTPUT_ROOT, building, traj, f"car{car_id}")
                    os.makedirs(out_dir, exist_ok=True)

                    Image.fromarray(antenna_img).save(
                        os.path.join(out_dir, f"antenna_{frame_idx:03d}.png"))
                    Image.fromarray(env_img).save(
                        os.path.join(out_dir, f"env_{frame_idx:03d}.png"))
                    Image.fromarray(k2).save(
                        os.path.join(out_dir, frame_fname))

                    pbar.update(1)

    print("Done. Results saved to", OUTPUT_ROOT)


if __name__ == "__main__":
    process_all()
