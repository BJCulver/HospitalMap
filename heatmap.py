#!/usr/bin/env python3
"""
US Hospital Travel Time Heatmap
Estimates straight-line drive time to the nearest open hospital for every
point in the continental US, then renders a heatmap with state boundaries.

Usage:
  python heatmap.py                          # auto-download from Kaggle
  python heatmap.py path/to/hospitals.csv   # use local file
  python heatmap.py --out my_map.png        # custom output path
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import geopandas as gpd
import shapely
from scipy.spatial import cKDTree

KAGGLE_DATASET = "andrewmvd/us-hospital-locations"
KAGGLE_FILE    = "us_hospital_locations.csv"
SPEED_KMH      = 56     # ~35 mph — straight-line effective speed (45 mph avg / 1.3 circuity factor)
VMAX_MIN       = 180    # cap colorscale at 3 hours
GRID_RES       = 0.05   # degrees (~5.5 km); increase for speed, decrease for detail
CONUS_BOUNDS   = dict(lat_min=24.5, lat_max=49.5, lon_min=-124.5, lon_max=-66.5)
STATES_URL     = "https://www2.census.gov/geo/tiger/GENZ2018/shp/cb_2018_us_state_20m.zip"


def resolve_data(filepath):
    if filepath and os.path.exists(filepath):
        return filepath

    if filepath:
        print(f"File not found: {filepath} — attempting Kaggle download...")
    else:
        print("No data file provided — attempting Kaggle download...")

    try:
        import kagglehub
        cache = kagglehub.dataset_download(KAGGLE_DATASET)
        path  = os.path.join(cache, KAGGLE_FILE)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{KAGGLE_FILE} not found in downloaded dataset at {cache}")
        print(f"  Downloaded → {path}")
        return path
    except Exception as exc:
        print(f"\nKaggle download failed: {exc}")
        print("Either pass a local file path as an argument, or configure Kaggle credentials:")
        print("  https://www.kaggle.com/docs/api#authentication")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", nargs="?", default=None,
                        help="Path to us_hospital_locations.csv (downloaded from Kaggle if omitted)")
    parser.add_argument("--out", default=None,
                        help="Output PNG path (default: hospital_heatmap.png next to data file)")
    args = parser.parse_args()

    data_path = resolve_data(args.data)
    out_path  = args.out or os.path.join(os.path.dirname(os.path.abspath(data_path)),
                                         "hospital_heatmap.png")

    # ── 1. Load hospitals ─────────────────────────────────────────────────────
    print("Loading hospital data...")
    df = pd.read_csv(data_path)
    df = df[df["STATUS"] == "OPEN"].dropna(subset=["LATITUDE", "LONGITUDE"])
    df = df[
        (df["LATITUDE"]  >= CONUS_BOUNDS["lat_min"]) & (df["LATITUDE"]  <= CONUS_BOUNDS["lat_max"]) &
        (df["LONGITUDE"] >= CONUS_BOUNDS["lon_min"]) & (df["LONGITUDE"] <= CONUS_BOUNDS["lon_max"])
    ]
    print(f"  {len(df)} open hospitals in CONUS")

    # ── 2. KDTree in radians (fast approximate nearest-neighbor) ──────────────
    print("Building spatial index...")
    h_lat = np.radians(df["LATITUDE"].values)
    h_lon = np.radians(df["LONGITUDE"].values)
    tree  = cKDTree(np.column_stack([h_lat, h_lon]))

    # ── 3. Create lat/lon grid ────────────────────────────────────────────────
    print("Computing travel time grid (this takes ~30s)...")
    lats = np.arange(CONUS_BOUNDS["lat_min"], CONUS_BOUNDS["lat_max"], GRID_RES)
    lons = np.arange(CONUS_BOUNDS["lon_min"], CONUS_BOUNDS["lon_max"], GRID_RES)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    g_lat = np.radians(lat_grid.ravel())
    g_lon = np.radians(lon_grid.ravel())
    _, idx = tree.query(np.column_stack([g_lat, g_lon]), k=1)

    # ── 4. Haversine distance → travel time ──────────────────────────────────
    R    = 6371.0
    dlat = h_lat[idx] - g_lat
    dlon = h_lon[idx] - g_lon
    a    = np.sin(dlat / 2)**2 + np.cos(g_lat) * np.cos(h_lat[idx]) * np.sin(dlon / 2)**2
    dist_km    = R * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    travel_min = (dist_km / SPEED_KMH) * 60
    travel_grid = travel_min.reshape(lat_grid.shape)

    # ── 5. Mask to CONUS land area ────────────────────────────────────────────
    print("Applying land mask...")
    states      = gpd.read_file(STATES_URL)
    conus       = states[~states["STUSPS"].isin(["AK", "HI", "PR", "VI", "GU", "MP", "AS"])]
    conus_union = conus.to_crs("EPSG:4326").dissolve().geometry.iloc[0]

    pts  = shapely.points(lon_grid.ravel(), lat_grid.ravel())
    mask = shapely.within(pts, conus_union).reshape(lat_grid.shape)

    travel_masked = np.where(mask, np.clip(travel_grid, 0, VMAX_MIN), np.nan)

    # ── 6. Plot ───────────────────────────────────────────────────────────────
    print("Rendering map...")
    fig, ax = plt.subplots(figsize=(18, 11), facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    # Green → yellow → orange → red at 90 min → dark red → near-black
    RED_AT = 90 / VMAX_MIN
    cmap_colors = [
        (0.00,             "#006837"),  # 0 min   — dark green
        (20  / VMAX_MIN,   "#31a354"),  # 20 min  — green
        (45  / VMAX_MIN,   "#d9ef8b"),  # 45 min  — yellow-green
        (70  / VMAX_MIN,   "#fd8d3c"),  # 70 min  — orange
        (RED_AT,           "#d73027"),  # 90 min  — red
        (120 / VMAX_MIN,   "#7a0000"),  # 120 min — dark red
        (150 / VMAX_MIN,   "#2d0000"),  # 150 min — very dark red
        (1.00,             "#0a0a0a"),  # 180 min — near-black
    ]
    cmap = mcolors.LinearSegmentedColormap.from_list("travel", cmap_colors)
    cmap.set_bad(color="#1a1a2e")

    im = ax.pcolormesh(
        lon_grid, lat_grid, travel_masked,
        cmap=cmap, vmin=0, vmax=VMAX_MIN,
        shading="auto", rasterized=True,
    )

    conus.to_crs("EPSG:4326").boundary.plot(ax=ax, linewidth=0.4, color="white", alpha=0.5)
    ax.scatter(df["LONGITUDE"], df["LATITUDE"],
               s=0.8, c="white", alpha=0.35, zorder=5, linewidths=0)

    cbar = fig.colorbar(im, ax=ax, shrink=0.65, pad=0.02, aspect=28)
    cbar.set_label("Estimated Drive Time to Nearest Hospital (minutes)",
                   color="white", fontsize=11, labelpad=10)
    cbar.set_ticks([0, 30, 60, 90, 120, 150, 180])
    cbar.set_ticklabels(["0", "30", "60", "90", "120", "150", "180+"], color="white")
    cbar.outline.set_edgecolor("white")

    ax.set_xlim(CONUS_BOUNDS["lon_min"], CONUS_BOUNDS["lon_max"])
    ax.set_ylim(CONUS_BOUNDS["lat_min"], CONUS_BOUNDS["lat_max"])
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

    ax.set_title("Estimated Drive Time to Nearest Hospital — Continental US",
                 color="white", fontsize=15, fontweight="bold", pad=14)
    ax.set_xlabel("Longitude", color="white", fontsize=9)
    ax.set_ylabel("Latitude",  color="white", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
