import sys
import os
import csv
import json
import math
import re
import argparse
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np


UNIT_CONVERSIONS = {
    "feet": 1.0,
    "ft": 1.0,
    "meters": 3.28084,
    "m": 3.28084,
    "km": 3280.84,
    "miles": 5280.0,
    "nautical_miles": 6076.12,
    "nm": 6076.12,
}


def load_config(config_path):
    """Load a JSON config file describing the data format."""
    with open(config_path, "r") as f:
        return json.load(f)


def parse_with_config(filepath, config):
    """Parse any text file using a config that describes its structure.

    Config fields:
        skip_lines      - number of lines to skip at the top (default 0)
        header_line     - 1-based line number that contains column names (optional)
        delimiter       - "spaces", "tabs", "comma", or a literal string (default "spaces")
        lat_field       - column name (str) or 0-based column index (int)
        lon_field       - column name (str) or 0-based column index (int)
        alt_field       - column name (str) or 0-based column index (int)
        alt_units       - unit of altitude values (default "feet")
        comment_char    - lines starting with this are skipped (optional)
    """
    skip_lines = config.get("skip_lines", 0)
    header_line = config.get("header_line", None)
    delimiter = config.get("delimiter", "spaces")
    lat_field = config["lat_field"]
    lon_field = config["lon_field"]
    alt_field = config["alt_field"]
    alt_units = config.get("alt_units", "feet")
    comment_char = config.get("comment_char", None)

    alt_multiplier = UNIT_CONVERSIONS.get(alt_units.lower(), 1.0)

    # Determine split function
    if delimiter == "spaces":
        split_fn = lambda line: line.split()
    elif delimiter == "tabs":
        split_fn = lambda line: line.split("\t")
    elif delimiter == "comma":
        split_fn = lambda line: line.split(",")
    else:
        split_fn = lambda line: line.split(delimiter)

    with open(filepath, "r") as f:
        all_lines = f.readlines()

    # Read header — explicit line number, or auto-detect from first non-numeric line
    col_names = None
    if header_line is not None:
        header_idx = header_line - 1
        if header_idx < len(all_lines):
            col_names = split_fn(all_lines[header_idx].strip())
    elif isinstance(lat_field, str):
        # Auto-detect: find first non-comment line where the field name appears
        for line in all_lines:
            stripped = line.strip()
            if not stripped:
                continue
            if comment_char and stripped.startswith(comment_char):
                continue
            parts = split_fn(stripped)
            lower_parts = [p.lower() for p in parts]
            if lat_field.lower() in lower_parts:
                col_names = parts
                break

    # Resolve field names to column indices
    def resolve_field(field, col_names):
        if isinstance(field, int):
            return field
        if col_names:
            # Case-insensitive match
            lower_names = [n.lower() for n in col_names]
            if field.lower() in lower_names:
                return lower_names.index(field.lower())
        raise ValueError(f"Could not find field '{field}' in columns: {col_names}")

    lat_idx = resolve_field(lat_field, col_names)
    lon_idx = resolve_field(lon_field, col_names)
    alt_idx = resolve_field(alt_field, col_names)

    lats, lons, alts = [], [], []

    for i, line in enumerate(all_lines):
        if i < skip_lines:
            continue
        line = line.strip()
        if not line:
            continue
        if comment_char and line.startswith(comment_char):
            continue

        parts = split_fn(line)

        # Skip lines that don't have enough columns
        max_idx = max(lat_idx, lon_idx, alt_idx)
        if len(parts) <= max_idx:
            continue

        # Skip non-numeric lines (like headers)
        try:
            lat = float(parts[lat_idx])
            lon = float(parts[lon_idx])
            alt = float(parts[alt_idx]) * alt_multiplier
        except ValueError:
            continue

        lats.append(lat)
        lons.append(lon)
        alts.append(alt)

    if not lats:
        raise ValueError(f"No data points parsed from {filepath}. Check your config.")

    return lats, lons, alts


def load_trajectory_csv(filepath):
    """Load lat, lon, alt from a standard CSV file (legacy support)."""
    lats, lons, alts = [], [], []
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lats.append(float(row["lat"]))
            lons.append(float(row["lon"]))
            alts.append(float(row["alt"]))
    return lats, lons, alts


def load_trajectory(filepath, config_path=None):
    """Load trajectory from file, using config if provided."""
    if config_path:
        config = load_config(config_path)
        return parse_with_config(filepath, config)

    # Auto-detect: if it's a .csv with standard headers, use CSV reader
    if filepath.lower().endswith(".csv"):
        try:
            return load_trajectory_csv(filepath)
        except (KeyError, ValueError):
            pass

    raise ValueError(
        f"Cannot auto-detect format for '{filepath}'.\n"
        f"Provide a config file with --config. See sample_config.json for an example."
    )


def cumulative_distance(lats, lons):
    """Compute cumulative ground distance in km using haversine."""
    dists = [0.0]
    for i in range(1, len(lats)):
        lat1, lon1 = math.radians(lats[i - 1]), math.radians(lons[i - 1])
        lat2, lon2 = math.radians(lats[i]), math.radians(lons[i])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        dists.append(dists[-1] + 6371.0 * c)
    return dists


def main(filepath, config_path=None):
    lats, lons, alts = load_trajectory(filepath, config_path)
    dists = cumulative_distance(lats, lons)

    norm = mcolors.Normalize(vmin=min(alts), vmax=max(alts))
    cmap = plt.get_cmap("plasma")

    # --- Layout: regional map, continental map, altitude profile ---
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.25)

    ax_map = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
    ax_map_wide = fig.add_subplot(gs[0, 1], projection=ccrs.Orthographic(
        central_longitude=np.mean(lons), central_latitude=np.mean(lats)))
    ax_alt = fig.add_subplot(gs[1, :])

    # === Regional Map ===
    pad_lat = (max(lats) - min(lats)) * 0.8 + 2.0
    pad_lon = (max(lons) - min(lons)) * 0.8 + 2.0
    ax_map.set_extent([
        min(lons) - pad_lon, max(lons) + pad_lon,
        min(lats) - pad_lat, max(lats) + pad_lat,
    ], crs=ccrs.PlateCarree())
    ax_map.add_feature(cfeature.LAND, facecolor="#e8e8e8")
    ax_map.add_feature(cfeature.OCEAN, facecolor="#d4eaff")
    ax_map.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax_map.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle="--")
    ax_map.add_feature(cfeature.STATES, linewidth=0.2, linestyle=":")
    gl = ax_map.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
    gl.xlabel_style = {"size": 8}
    gl.ylabel_style = {"size": 8}

    sc = ax_map.scatter(
        lons, lats, c=alts, cmap="plasma", s=12, edgecolors="black",
        linewidths=0.3, transform=ccrs.PlateCarree(), zorder=5,
    )
    for i in range(1, len(lats)):
        color = cmap(norm(alts[i]))
        ax_map.plot([lons[i-1], lons[i]], [lats[i-1], lats[i]],
                    color=color, linewidth=2, transform=ccrs.PlateCarree())
    ax_map.plot(lons[0], lats[0], "g^", markersize=10, transform=ccrs.PlateCarree(), label="Start")
    ax_map.plot(lons[-1], lats[-1], "rv", markersize=10, transform=ccrs.PlateCarree(), label="End")

    ax_map.legend(fontsize=8, loc="lower left")
    ax_map.set_title("Regional View", fontsize=11)
    cbar = plt.colorbar(sc, ax=ax_map, orientation="vertical", pad=0.02, shrink=0.8)
    cbar.set_label("Altitude (ft)", fontsize=8)

    # === Continental Map with bounding box ===
    pad_lat_wide = (max(lats) - min(lats)) * 3.0 + 8.0
    pad_lon_wide = (max(lons) - min(lons)) * 3.0 + 8.0
    ax_map_wide.set_extent([
        min(lons) - pad_lon_wide, max(lons) + pad_lon_wide,
        min(lats) - pad_lat_wide, max(lats) + pad_lat_wide,
    ], crs=ccrs.PlateCarree())
    ax_map_wide.add_feature(cfeature.LAND, facecolor="#e8e8e8")
    ax_map_wide.add_feature(cfeature.OCEAN, facecolor="#d4eaff")
    ax_map_wide.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax_map_wide.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle="--")
    ax_map_wide.add_feature(cfeature.STATES, linewidth=0.2, linestyle=":")
    ax_map_wide.gridlines(linewidth=0.3, alpha=0.5)

    box_pad = 1.0
    box_lons = [
        min(lons) - box_pad, max(lons) + box_pad,
        max(lons) + box_pad, min(lons) - box_pad,
        min(lons) - box_pad,
    ]
    box_lats = [
        min(lats) - box_pad, min(lats) - box_pad,
        max(lats) + box_pad, max(lats) + box_pad,
        min(lats) - box_pad,
    ]
    ax_map_wide.plot(box_lons, box_lats, color="red", linewidth=2, linestyle="-",
                     transform=ccrs.PlateCarree(), zorder=5)
    ax_map_wide.fill(box_lons, box_lats, color="red", alpha=0.1,
                     transform=ccrs.PlateCarree(), zorder=4)
    ax_map_wide.set_title("Continental View", fontsize=11)

    # === Altitude Profile ===
    ax_alt.fill_between(dists, alts, alpha=0.3, color="steelblue")
    ax_alt.plot(dists, alts, color="steelblue", linewidth=1.5)
    ax_alt.scatter(dists, alts, c=alts, cmap="plasma", s=10, edgecolors="black",
                   linewidths=0.3, zorder=5)
    ax_alt.set_xlabel("Distance (km)", fontsize=10)
    ax_alt.set_ylabel("Altitude (ft)", fontsize=10)
    ax_alt.set_title("Altitude Profile", fontsize=11)
    ax_alt.grid(True, alpha=0.3)

    fig.suptitle(f"Trajectory — {len(lats)} points, {dists[-1]:.1f} km", fontsize=13)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize trajectory data on a map")
    parser.add_argument("datafile", nargs="?", default="sample_trajectory.csv",
                        help="Path to trajectory data file")
    parser.add_argument("--config", "-c", help="Path to JSON config describing the file format")
    args = parser.parse_args()

    main(args.datafile, args.config)
