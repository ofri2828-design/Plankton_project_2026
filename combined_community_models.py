import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.manifold import MDS
from scipy.spatial.distance import pdist, squareform

from ecotaxa_comprehensive_analysis import _prepare_ecotaxa_data, robust_permanova
from comprehensive_plankton_analysis import _prepare_data

logger = logging.getLogger(__name__)

# Encoding: shape = Station, outline color = Method, fill color = Season / exact date
STATION_MARKERS = {'coastal': 'o', 'off shore': '^', 'unknown': 'D'}
METHOD_EDGECOLORS = {'EcoTaxa': '#0b0b0b', 'Microscopy': '#e34948'}
SEASON_FILLCOLORS = {'Winter': '#2a78d6', 'Spring': '#eb6834', 'Unknown': '#c3c2b7'}
DATE_PALETTE = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#e34948']


def _canonical_station(value) -> str:
    v = str(value).strip().lower()
    if 'coastal' in v or 'reco3' in v or 'reco_3' in v or 'reco 3' in v:
        return 'coastal'
    if 'off shore' in v or 'off-shore' in v or 'offshore' in v or 'reco1' in v or 'reco_1' in v or 'reco 1' in v:
        return 'off shore'
    return 'unknown'


def _assign_season(df: pd.DataFrame) -> pd.Series:
    dates = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
    return dates.dt.month.map({1: 'Winter', 2: 'Winter', 4: 'Spring'}).fillna('Unknown')


def _load_ecotaxa(excel_path: str, sheet_name: str):
    df, target_cols, station_col = _prepare_ecotaxa_data(excel_path, sheet_name)
    if df.empty or not target_cols:
        return pd.DataFrame(), []
    df = df.rename(columns={station_col: 'Station'})
    df['Season'] = _assign_season(df)
    df['Method'] = 'EcoTaxa'
    keep = ['Station', 'Date', 'Season', 'Method'] + target_cols
    return df[keep].copy(), target_cols


def _load_microscopy(excel_path: str, sheet_name: str):
    # Only the small (64-200um) size fraction from the manual counts is comparable to EcoTaxa imaging
    df, _, _, target_cols, station_col = _prepare_data(
        excel_path, sheet_name, size_filter='64-200', use_sample_id=True
    )
    if df.empty or not target_cols:
        return pd.DataFrame(), []
    df = df.rename(columns={station_col: 'Station'})
    df['Season'] = _assign_season(df)
    df['Method'] = 'Microscopy'
    keep = ['Station', 'Date', 'Season', 'Method'] + target_cols
    return df[keep].copy(), target_cols


def _permanova_summary(combined: pd.DataFrame, all_taxa: list, factors: list, permutations: int = 999):
    """
    Runs one-way PERMANOVA (Adonis-style) per factor on Bray-Curtis distances of
    relative abundance, reporting each factor's share of total variance (R^2, %).
    Each factor is tested independently (not a multi-way adonis2 by-margin model).
    """
    combined_rel = combined.copy()
    row_sums = combined_rel[all_taxa].sum(axis=1)
    combined_rel[all_taxa] = combined_rel[all_taxa].div(row_sums, axis=0)

    rows = []
    for factor in factors:
        stats = robust_permanova(combined_rel, factor, all_taxa, permutations=permutations, seed=42)
        rows.append({
            'Factor': factor,
            'R2_percent': stats['R2'] * 100 if pd.notna(stats['R2']) else np.nan,
            'p_value': stats['p'],
            'PERMDISP_p': stats['dispersion_p'],
            'warning': stats['warning'],
        })
    return pd.DataFrame(rows)


def _significance_stars(p) -> str:
    if pd.isna(p): return ''
    if p < 0.001: return '***'
    if p < 0.01: return '**'
    if p < 0.05: return '*'
    return ''


def _permanova_title(permanova_df: pd.DataFrame, stress: float) -> str:
    parts = [f"R² {row.Factor}: {row.R2_percent:.0f}%{_significance_stars(row.p_value)}"
             for row in permanova_df.itertuples() if pd.notna(row.R2_percent)]
    return f"NMDS Stress: {stress:.3f}  |  Adonis " + ", ".join(parts)


def _build_combined_dataset(ecotaxa_path: str, ecotaxa_sheet: str,
                             microscopy_path: str, microscopy_sheet: str):
    """
    Loads both sources, aligns their taxa columns, and runs NMDS on Bray-Curtis
    distances computed from relative abundance (per-row proportions). Relative
    abundance is used because EcoTaxa image counts and microscopy cell counts
    sit on very different absolute scales -- raw counts would make 'Method'
    dominate the ordination regardless of true community composition.
    Returns (combined_df, nmds, all_taxa) or (None, None, None) if there is no usable data.
    """
    eco_df, eco_taxa = _load_ecotaxa(ecotaxa_path, ecotaxa_sheet)
    micro_df, micro_taxa = _load_microscopy(microscopy_path, microscopy_sheet)

    if eco_df.empty and micro_df.empty:
        logger.warning("No data available from either source for combined ordination.")
        return None, None, None

    all_taxa = sorted(set(eco_taxa) | set(micro_taxa))
    combined = pd.concat([eco_df, micro_df], ignore_index=True, sort=False)
    combined[all_taxa] = combined[all_taxa].fillna(0)

    combined['Station'] = combined['Station'].apply(_canonical_station)
    combined = combined[combined[all_taxa].sum(axis=1) > 0].copy()
    if combined.empty:
        logger.warning("No non-empty samples remain for combined ordination.")
        return None, None, None

    row_sums = combined[all_taxa].sum(axis=1)
    rel_abund = combined[all_taxa].div(row_sums, axis=0)

    dist_matrix = squareform(pdist(rel_abund.values, metric='braycurtis'))
    nmds = MDS(n_components=2, metric_mds=False, metric='precomputed', random_state=42,
               max_iter=1000, n_init=4, init='random')
    coords = nmds.fit_transform(dist_matrix)
    combined['NMDS1'], combined['NMDS2'] = coords[:, 0], coords[:, 1]
    return combined, nmds, all_taxa


def _plot_ordination(combined: pd.DataFrame, fill_col: str, fill_colors: dict,
                      fill_order: list, fill_legend_title: str, out_png_path: str, title: str = None):
    fig, ax = plt.subplots(figsize=(10, 8))
    for station in combined['Station'].unique():
        marker = STATION_MARKERS.get(station, 'D')
        for method in combined['Method'].unique():
            edgecolor = METHOD_EDGECOLORS.get(method, '#0b0b0b')
            for fill_val in combined[fill_col].unique():
                facecolor = fill_colors.get(fill_val, '#c3c2b7')
                sub = combined[(combined['Station'] == station) &
                                (combined['Method'] == method) &
                                (combined[fill_col] == fill_val)]
                if sub.empty:
                    continue
                ax.scatter(sub['NMDS1'], sub['NMDS2'], s=150, marker=marker,
                           facecolors=facecolor, edgecolors=edgecolor, linewidths=2, alpha=0.85)

    station_handles = [
        Line2D([0], [0], marker=m, color='w', label=k.title(),
               markerfacecolor='#c3c2b7', markeredgecolor='#0b0b0b', markersize=12)
        for k, m in STATION_MARKERS.items() if k in combined['Station'].unique()
    ]
    method_handles = [
        Line2D([0], [0], marker='o', color='w', label=k,
               markerfacecolor='w', markeredgecolor=v, markeredgewidth=2.5, markersize=12)
        for k, v in METHOD_EDGECOLORS.items() if k in combined['Method'].unique()
    ]
    fill_handles = [
        Line2D([0], [0], marker='o', color='w', label=str(k),
               markerfacecolor=fill_colors.get(k, '#c3c2b7'), markeredgecolor='#0b0b0b', markersize=12)
        for k in fill_order if k in combined[fill_col].unique()
    ]

    legend_station = ax.legend(handles=station_handles, title='Station',
                                loc='upper left', bbox_to_anchor=(1.02, 1.0),
                                fontsize=10, title_fontsize=11, borderaxespad=0.)
    legend_method = ax.legend(handles=method_handles, title='Method',
                               loc='upper left', bbox_to_anchor=(1.02, 0.72),
                               fontsize=10, title_fontsize=11, borderaxespad=0.)
    ax.add_artist(legend_station)
    ax.add_artist(legend_method)
    legend_fill = ax.legend(handles=fill_handles, title=fill_legend_title,
                             loc='upper left', bbox_to_anchor=(1.02, 0.44),
                             fontsize=10, title_fontsize=11, borderaxespad=0.)

    if title:
        ax.set_title(title, fontsize=12)
    ax.set_xlabel("NMDS Axis 1", fontsize=12)
    ax.set_ylabel("NMDS Axis 2", fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.savefig(out_png_path, dpi=300, bbox_inches='tight',
                bbox_extra_artists=(legend_station, legend_method, legend_fill))
    plt.close()


def run_combined_ordination_by_season(ecotaxa_path: str, ecotaxa_sheet: str,
                                       microscopy_path: str, microscopy_sheet: str,
                                       out_dir: str = None, filename_suffix: str = ''):
    logger.info(f"Running combined NMDS Ordination by season {filename_suffix}...")
    out_dir = out_dir or os.path.join(os.path.dirname(ecotaxa_path), "output_combined")
    os.makedirs(out_dir, exist_ok=True)

    combined, nmds, all_taxa = _build_combined_dataset(ecotaxa_path, ecotaxa_sheet, microscopy_path, microscopy_sheet)
    if combined is None:
        return

    out_cols = ['Station', 'Method', 'Season', 'Date', 'NMDS1', 'NMDS2']
    combined[out_cols].to_csv(
        os.path.join(out_dir, f'combined_ordination_coordinates{filename_suffix}.csv'), index=False
    )

    permanova_df = _permanova_summary(combined, all_taxa, factors=['Station', 'Method', 'Season'])
    permanova_df.to_csv(
        os.path.join(out_dir, f'combined_permanova_summary{filename_suffix}.csv'), index=False
    )

    season_order = ['Winter', 'Spring', 'Unknown']
    _plot_ordination(
        combined, fill_col='Season', fill_colors=SEASON_FILLCOLORS, fill_order=season_order,
        fill_legend_title='Season',
        out_png_path=os.path.join(out_dir, f'combined_nmds_plot{filename_suffix}.png'),
        title=_permanova_title(permanova_df, nmds.stress_)
    )
    logger.info(f"Combined ordination by season saved (Stress: {nmds.stress_:.3f}).")


def run_combined_ordination_by_date(ecotaxa_path: str, ecotaxa_sheet: str,
                                     microscopy_path: str, microscopy_sheet: str,
                                     out_dir: str = None, filename_suffix: str = ''):
    logger.info(f"Running combined NMDS Ordination by exact date {filename_suffix}...")
    out_dir = out_dir or os.path.join(os.path.dirname(ecotaxa_path), "output_combined")
    os.makedirs(out_dir, exist_ok=True)

    combined, nmds, all_taxa = _build_combined_dataset(ecotaxa_path, ecotaxa_sheet, microscopy_path, microscopy_sheet)
    if combined is None:
        return

    date_order = sorted(combined['Date'].unique(),
                         key=lambda d: pd.to_datetime(d, dayfirst=True, errors='coerce'))
    date_colors = {d: DATE_PALETTE[i % len(DATE_PALETTE)] for i, d in enumerate(date_order)}

    out_cols = ['Station', 'Method', 'Date', 'NMDS1', 'NMDS2']
    combined[out_cols].to_csv(
        os.path.join(out_dir, f'combined_ordination_by_date_coordinates{filename_suffix}.csv'), index=False
    )

    permanova_df = _permanova_summary(combined, all_taxa, factors=['Station', 'Method', 'Date'])
    permanova_df.to_csv(
        os.path.join(out_dir, f'combined_permanova_summary_by_date{filename_suffix}.csv'), index=False
    )

    _plot_ordination(
        combined, fill_col='Date', fill_colors=date_colors, fill_order=date_order,
        fill_legend_title='Sampling date',
        out_png_path=os.path.join(out_dir, f'combined_nmds_plot_by_date{filename_suffix}.png'),
        title=_permanova_title(permanova_df, nmds.stress_)
    )
    logger.info(f"Combined ordination by date saved (Stress: {nmds.stress_:.3f}).")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
    base = r"c:\Users\ofri2\OneDrive - Ruppin Students and Teachers\פרוייקט מחקר"

    ecotaxa_path = os.path.join(base, "combined_plankton_data.csv")
    ecotaxa_sheet = 'Sheet1'

    microscopy_path = os.path.join(base, "data entry sheet (for VScode).xlsx")
    microscopy_sheet = 'Count_RawData'

    run_combined_ordination_by_season(ecotaxa_path, ecotaxa_sheet, microscopy_path, microscopy_sheet)
    run_combined_ordination_by_date(ecotaxa_path, ecotaxa_sheet, microscopy_path, microscopy_sheet)
