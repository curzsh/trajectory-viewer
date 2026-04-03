import sys
import csv
import math
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np


def load_trajectory(filepath):
    """Load lat, lon, alt from a CSV file."""
    lats, lons, alts = [], [], []
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lats.append(float(row["lat"]))
            lons.append(float(row["lon"]))
            alts.append(float(row["alt"]))
    return lats, lons, alts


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


def main(filepath):
    lats, lons, alts = load_trajectory(filepath)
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
    if len(sys.argv) < 2:
        print("Usage: python view_trajectory.py <trajectory.csv>")
        print("  CSV must have columns: lat, lon, alt")
        print()
        print("No file specified — using sample_trajectory.csv")
        filepath = "sample_trajectory.csv"
    else:
        filepath = sys.argv[1]

    main(filepath)
