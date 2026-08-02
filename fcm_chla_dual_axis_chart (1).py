from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

mpl.rcParams["hatch.linewidth"] = 0.6


OUT_DIR = Path(__file__).resolve().parent
INPUT_PATH = OUT_DIR / "all data small and chla.csv"
OUTPUT_PATH = OUT_DIR / "all_outputs" / "fcm_counts_chla_dual_axis.png"

STATION_ORDER = ["coastal", "Off Shore"]
FCM_COLUMNS = {
    "Synechococcus": "Syn Conc. (Cells mL-1)",
    "Prochlorococcus": "Pro Conc. (Cells mL-1)",
    "Small-eukaryotes": "PEuk Conc. (Cells mL-1)",
    "Large-eukaryotes": "NEuk Conc. (Cells mL-1)",
}
#FCM_COLORS = { "Synechococcus": "#f4a340","Prochlorococcus": "#e57373", "Pico-eukaryotes": "#74b9cf","Nano-eukaryotes": "#b394d6",}

FCM_COLORS = {
    # Based on FCM autofluorescence signatures
    "Synechococcus": "#ea7602",      # Bright Glowing Orange
    "Prochlorococcus": "#d06666",    # Light Red
    "Small-eukaryotes": "#cb181d",    # True Red
    "Large-eukaryotes": "#67000d",    # Deep Maroon/Dark Red
}

CHLA_COLUMN = "Chl a [μg Chl a L-1]"


def normalize_station(station):
    station = str(station).strip().lower().replace("_", "-")
    if "coastal" in station:
        return "coastal"
    if "off" in station:
        return "Off Shore"
    return pd.NA


def hatch_color(fill_color):
    rgb = np.array(mpl.colors.to_rgb(fill_color))
    return tuple(rgb * 0.7)


def load_data(path):
    data = pd.read_csv(path, encoding="utf-8-sig")
    data = data.loc[:, ~data.columns.str.startswith("Unnamed:")]
    data = data.dropna(subset=["Sample ID", "date", "station"], how="any").copy()

    data["date"] = pd.to_datetime(data["date"], format="%d.%m.%Y")
    data["station"] = data["station"].apply(normalize_station)
    data = data.dropna(subset=["station"])
    data["station"] = pd.Categorical(
        data["station"],
        categories=STATION_ORDER,
        ordered=True,
    )

    numeric_columns = list(FCM_COLUMNS.values()) + [CHLA_COLUMN]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    return data.sort_values(["date", "station"]).reset_index(drop=True)


def plot_fcm_chla(data, output_path):
    unique_dates = sorted(data["date"].dropna().unique())
    date_to_x = {d: i for i, d in enumerate(unique_dates)}

    fig, axes = plt.subplots(2, 1, figsize=(14, 12), dpi=200)

    chla_styles = {
        # Tying directly to the Phytoplankton greens from Plot 1
        "coastal": {"color": "#238b45", "marker": "o", "label": "Coastal"},      # Bold Kelly Green
        "Off Shore": {"color": "#238b45", "marker": "o", "label": "Off Shore"},  # Light Mint Green
    }

    data["fcm_total"] = data[list(FCM_COLUMNS.values())].fillna(0).sum(axis=1)
    fcm_max = data["fcm_total"].max()
    chla_max = data[CHLA_COLUMN].max(skipna=True)
    panel_labels = ["A", "B"]
    
    def get_sci_formatter(exponent):
        def fmt(x, pos):
            if x == 0:
                return "0"
            coeff = x / (10**exponent)
            return f"${coeff:g} \\times 10^{{{exponent}}}$"
        return mpl.ticker.FuncFormatter(fmt)

    for i, (ax, station) in enumerate(zip(axes, STATION_ORDER)):
        ax_chla = ax.twinx()
        st_data = data[data["station"] == station].copy()
        
        st_x = st_data["date"].map(date_to_x).to_numpy()
        bottom = np.zeros(len(st_data))

        for label, column in FCM_COLUMNS.items():
            values = st_data[column].fillna(0).to_numpy()
            color = FCM_COLORS[label]
            
            ax.bar(
                st_x,
                values,
                bottom=bottom,
                label=label,
                color=color,
                edgecolor="white",
                linewidth=0.25,
                width=0.6,
            )
            bottom += values

        style = chla_styles.get(station)
        if style and not st_data.empty:
            ax_chla.plot(
                st_x,
                st_data[CHLA_COLUMN],
                color=style["color"],
                marker=style["marker"],
                markersize=10,
                linewidth=1.9,
                markeredgecolor="white",
                markeredgewidth=0.8,
                label=style["label"],
                zorder=5,
            )

        if fcm_max > 0:
            ax.set_ylim(0, fcm_max * 1.15)
        if pd.notna(chla_max):
            ax_chla.set_ylim(0, chla_max * 1.25)

        max_y = ax.get_ylim()[1]
        exp = int(np.floor(np.log10(max_y))) if max_y > 0 else 0
        if exp >= 3 or exp <= -3:
            ax.yaxis.set_major_formatter(get_sci_formatter(exp))
        else:
            ax.yaxis.set_major_formatter(mpl.ticker.ScalarFormatter())

        ax.set_ylabel("Cells mL$^{-1}$", fontsize=18, color="black")
        ax_chla.set_ylabel("μg Chl a L$^{-1}$", fontsize=18, color="black")
        ax.set_title(f"{panel_labels[i]} {station.title()}", loc="left", fontsize=20, weight="bold")

        ax.tick_params(axis="y", labelsize=16, colors="black")
        ax_chla.tick_params(axis="y", labelsize=16, colors="black")
        ax.spines[["top"]].set_visible(False)
        ax_chla.spines[["top"]].set_visible(False)

        ax.set_xticks(np.arange(len(unique_dates)))
        ax.set_xticklabels([d.strftime("%d/%m/%y") for d in unique_dates], rotation=0, ha="center", fontsize=17)

        for j in range(1, len(unique_dates)):
            ax.axvline(j - 0.5, color="#666666", linestyle=(0, (1.4, 2.4)), linewidth=2.0, alpha=0.85, zorder=0)

    axes[1].set_xlabel("Sampling date", fontsize=20)

    fcm_handles = [Patch(facecolor=FCM_COLORS[lbl], edgecolor="white", label=lbl) for lbl in FCM_COLUMNS]
    chla_handle = mpl.lines.Line2D(
        [], [], color="#238b45", marker="o", markersize=8,
        label="Chlorophyll a", linewidth=1.9, markeredgecolor="white", markeredgewidth=0.8
    )
    fig.legend(
        handles=fcm_handles + [chla_handle],
        loc="center left",
        bbox_to_anchor=(0.86, 0.5),
        frameon=False,
        fontsize=18,
        labelcolor="black",
    )

    fig.tight_layout()
    fig.subplots_adjust(right=0.83, hspace=0.3)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)


def main():
    data = load_data(INPUT_PATH)
    plot_fcm_chla(data, OUTPUT_PATH)
    print(f"Saved graph: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
