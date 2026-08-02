import os
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patches as mpatches
from scipy.spatial.distance import braycurtis, pdist, squareform
from typing import Tuple, List, Optional, Any, Dict

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

TAXON_GROUPS = {
    "Chaetoceros chain": "Diatomaceae",
    "diatoms": "Diatomaceae",
    "diatom-pennate": "Diatomaceae",
    "diatom centric": "Diatomaceae",
    "tintinnids - empty loricae": "Tintinnida",
    "tintinnids - full loricae": "Tintinnida",
    "Dinophysis": "Dinoflagellata",
    "dinoflagellates": "Dinoflagellata",
    "Ceratium": "Dinoflagellata",
    "Dinoflagellata": "Dinoflagellata",
    "Tripos": "Dinoflagellata",
    "Ornithocercus": "Dinoflagellata",
    "Radiolaria": "Radiozoa",
    "nassellaria<Radiozoa": "Radiozoa",
    "nauplii<Crustacea": "Nauplii",
    "copepoda Cyclopoida": "Cyclopoida",
    "Cyclopoida": "Cyclopoida",
    "copepoda calanoida": "Calanoida",
    "Mollusca": "Veliger Larvae",
    "Mollusca Veliger": "Veliger Larvae",
    "Gastropoda<Mollusca": "Veliger Larvae",
    "Bivalvia<Mollusca": "Bivalvia",
}

def _prepare_data(
    excel_path: str, 
    sheet_name: str, 
    size_filter: Optional[str] = None, 
    taxa_filter: Optional[List[str]] = None, 
    exclude_taxa_filter: Optional[List[str]] = None, 
    use_sample_id: bool = False
) -> Tuple[pd.DataFrame, List[str], str, List[str], str]:
    
    # Bridge for EcoTaxa CSV/TSV data
    if str(excel_path).lower().endswith('.csv') or str(excel_path).lower().endswith('.tsv'):
        from ecotaxa_comprehensive_analysis import _prepare_ecotaxa_data
        df, target_cols, station_col = _prepare_ecotaxa_data(excel_path, sheet_name)
        size_col = 'Size Fraction [um]'
        df[size_col] = 'All'
        
        df['Datetime_Sort'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
        df = df.sort_values(by=['Datetime_Sort', station_col])
        df['Formatted_Date'] = pd.Categorical(df['Datetime_Sort'].dt.strftime('%d/%m/%Y').fillna('Unknown'), ordered=True)
        df['X_Axis'] = pd.Categorical(df['Formatted_Date'].astype(str) + '\n' + df[station_col].astype(str), ordered=True)
        df['sample_unit_id'] = df['sampleid']
        group_base = ['X_Axis'] if not use_sample_id else ['X_Axis', 'sampleid']
        if taxa_filter: target_cols = [c for c in target_cols if any(k.lower() in c.lower() for k in taxa_filter)]
        if exclude_taxa_filter: target_cols = [c for c in target_cols if not any(k.lower() in c.lower() for k in exclude_taxa_filter)]
        return df, group_base, size_col, target_cols, station_col

    try:
        xl = pd.ExcelFile(excel_path)
        valid_sheets = xl.sheet_names
        if sheet_name not in valid_sheets:
            for s in valid_sheets:
                if s.strip().lower() == str(sheet_name).strip().lower():
                    logger.info(f"Auto-corrected sheet name from '{sheet_name}' to '{s}'")
                    sheet_name = s
                    break
        df = pd.read_excel(xl, sheet_name=sheet_name)
    except ValueError as e:
        valid = xl.sheet_names if 'xl' in locals() else 'Unknown'
        logger.error(f"Sheet '{sheet_name}' not found. Available sheets are: {valid}")
        raise ValueError(f"Worksheet named '{sheet_name}' not found. Available sheets: {valid}") from e
    except PermissionError:
        logger.error(f"Permission denied: Please close the Excel file if it's open.\nFile: {excel_path}")
        raise
    
    # Taxa start from column L (12th column -> index 11)
    target_cols = list(df.columns[11:])
    
    if 'Size Fraction [um]' in df.columns:
        size_col = 'Size Fraction [um]'
    elif 'Size' in df.columns:
        size_col = 'Size'
    else:
        size_col = 'Size Fraction'
    
    if size_col in df.columns:
        df[size_col] = df[size_col].ffill() # Assuming merged cells in Excel for size
        
    # Dynamically find the station column (look for 'station' or 'תחנה')
    station_cols = [col for col in df.columns if 'station' in str(col).lower() or 'תחנה' in str(col)]
    station_col = station_cols[0] if station_cols else 'Sample_ID_foranalysis'

    if station_col in df.columns:
        df[station_col] = df[station_col].ffill() # Assuming merged cells in Excel for station
        # Change station names as requested
        df[station_col] = df[station_col].astype(str).str.replace('reco1', 'off shore', case=False)
        df[station_col] = df[station_col].str.replace('reco3', 'coastal', case=False)

    if 'Sample_ID_foranalysis' in df.columns:
        df['Sample_ID_foranalysis'] = df['Sample_ID_foranalysis'].ffill() # Assuming merged cells

    target_group_col = 'Sample_ID_foranalysis' if use_sample_id and 'Sample_ID_foranalysis' in df.columns else station_col

    if 'Date' in df.columns:
        df['Date'] = df['Date'].ffill() # Assuming merged cells
        
        # Sort chronologically before assigning string labels
        df['Datetime_Sort'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
        df = df.sort_values(by=['Datetime_Sort', target_group_col])
        
        # Format X-axis: only Date and Station description
        df['Formatted_Date'] = df['Datetime_Sort'].dt.strftime('%d/%m/%Y').fillna('Unknown')
        
        # Enforce chronological order for Formatted_Date
        df['Formatted_Date'] = pd.Categorical(df['Formatted_Date'], categories=df['Formatted_Date'].unique(), ordered=True)
        
        df['X_Axis'] = df['Formatted_Date'].astype(str) + '\n' + df[station_col].astype(str)
        
        # Enforce chronological order so groupby doesn't sort alphabetically
        df['X_Axis'] = pd.Categorical(df['X_Axis'], categories=df['X_Axis'].unique(), ordered=True)
        
        if use_sample_id and target_group_col in df.columns and target_group_col != station_col:
            group_base = ['X_Axis', target_group_col]
        else:
            group_base = ['X_Axis']
    else:
        if use_sample_id and target_group_col in df.columns and target_group_col != station_col:
            group_base = [station_col, target_group_col]
        else:
            group_base = [station_col]

    # Create explicit sample unit ID for statistical independence
    if 'Sample_ID_foranalysis' in df.columns:
        df['sample_unit_id'] = df['Sample_ID_foranalysis'].astype(str)
    elif 'Date' in df.columns:
        df['sample_unit_id'] = df['Date'].astype(str) + "_" + df[station_col].astype(str) + "_" + df.index.astype(str)
    else:
        df['sample_unit_id'] = df.index.astype(str)

    # Coerce target columns to numeric and fill NA with 0 ONLY for taxa
    df[target_cols] = df[target_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
    
    # Apply Taxon Groups grouping to columns
    rename_dict = {}
    for col in target_cols:
        new_col = col
        if col in TAXON_GROUPS:
            new_col = TAXON_GROUPS[col]
        else:
            for k, v in TAXON_GROUPS.items():
                if k.lower() in col.lower():
                    new_col = v
                    break
        rename_dict[col] = new_col
        
    grouped_targets = df[target_cols].rename(columns=rename_dict).T.groupby(level=0).sum().T
    df = df.drop(columns=target_cols)
    df = pd.concat([df, grouped_targets], axis=1)
    target_cols = list(grouped_targets.columns)
    
    if "Crustacea" in target_cols:
        df = df.drop(columns=["Crustacea"])
        target_cols.remove("Crustacea")
    
    # Filter data by taxa type (phytoplankton or zooplankton)
    if taxa_filter:
        target_cols = [col for col in target_cols if any(kw.lower() in col.lower() for kw in taxa_filter)]
    
    if exclude_taxa_filter:
        target_cols = [col for col in target_cols if not any(kw.lower() in col.lower() for kw in exclude_taxa_filter)]
        
    # Filter by size fraction
    if size_filter and size_col in df.columns:
        if isinstance(size_filter, str):
            df = df[df[size_col].astype(str).str.contains(size_filter, na=False, case=False)]
        elif isinstance(size_filter, list):
            df = df[df[size_col].astype(str).apply(lambda x: any(str(sf).lower() in x.lower() for sf in size_filter))]

    return df, group_base, size_col, target_cols, station_col

def _get_colors(columns: List[str], colormap: str, custom_colors: Optional[Dict[str, str]]):
    # Helper function to assign colors (custom or automatic)
    if not custom_colors:
        return None
    try:
        cmap = plt.get_cmap(colormap)
        default_colors = cmap(np.linspace(0, 1, len(columns)))
    except:
        default_colors = ['#cccccc'] * len(columns)
        
    colors = []
    for i, col in enumerate(columns):
        assigned = False
        for key, color in custom_colors.items():
            if key.lower() in col.lower():
                colors.append(color)
                assigned = True
                break
        if not assigned:
            colors.append(default_colors[i])
    return colors

def hatch_color(fill_color):
    rgb = np.array(mpl.colors.to_rgb(fill_color))
    return tuple(rgb * 0.58)

def apply_coastal_hatches(ax, df_relative):
    mpl.rcParams["hatch.linewidth"] = 0.6
    patches_to_add = []
    num_rows = len(df_relative.index)
    for i, patch in enumerate(ax.patches):
        x_idx = i % num_rows
        label = str(df_relative.index[x_idx])
        patch.set_edgecolor("white")
        patch.set_linewidth(0.25)
        if 'coastal' in label.lower() and patch.get_height() > 0:
            hatch_patch = mpatches.Rectangle(
                (patch.get_x(), patch.get_y()), 
                patch.get_width(), 
                patch.get_height(),
                facecolor=(1, 1, 1, 0),
                edgecolor=hatch_color(patch.get_facecolor()),
                linewidth=0,
                hatch='//'
            )
            patches_to_add.append(hatch_patch)
    for hp in patches_to_add:
        ax.add_patch(hp)

def robust_permdisp(dist_matrix: np.ndarray, labels: np.ndarray, permutations: int = 999) -> Tuple[float, float]:
    """
    True Homogeneity of Dispersion test (PERMDISP) based on Anderson (2006).
    Calculates the distance of each sample to its group's spatial centroid in 
    principal coordinate space, directly from the distance matrix.
    """
    labels = np.asarray(labels, dtype=object)
    unique_labels = np.unique(labels)
    distances_to_centroid = np.zeros(len(labels))
    
    for group in unique_labels:
        idx = np.where(labels == group)[0]
        n = len(idx)
        if n == 0: continue
        sub_dist = dist_matrix[np.ix_(idx, idx)]
        
        sum_d_jk_sq = np.sum(sub_dist**2)
        term2 = sum_d_jk_sq / (2 * n**2)
        
        for i_local, i_global in enumerate(idx):
            term1 = np.sum(sub_dist[i_local, :]**2) / n
            z_sq = term1 - term2
            # Bray-Curtis can yield slight negative z_sq (non-Euclidean), safe to absolute/max
            distances_to_centroid[i_global] = np.sqrt(max(0, z_sq))
    
    def get_f_stat(lbls):
        group_means = [np.mean(distances_to_centroid[lbls == g]) for g in unique_labels if len(distances_to_centroid[lbls == g]) > 0]
        overall_mean = np.mean(distances_to_centroid)
        ss_between = sum([np.sum(lbls == g) * (m - overall_mean)**2 for g, m in zip(unique_labels, group_means)])
        ss_within = sum([np.sum((distances_to_centroid[lbls == g] - m)**2) for g, m in zip(unique_labels, group_means)])
        
        df_between = len(unique_labels) - 1
        df_within = len(lbls) - len(unique_labels)
        if ss_within == 0 or df_within == 0: return 0.0
        return (ss_between / df_between) / (ss_within / df_within)

    f_obs = get_f_stat(labels)
    if f_obs == 0: return 0.0, 1.0
    
    greater_eq = 1
    permuted = labels.copy()
    for _ in range(permutations):
        np.random.shuffle(permuted)
        if get_f_stat(permuted) >= f_obs:
            greater_eq += 1
            
    p_val = greater_eq / (permutations + 1)
    return f_obs, p_val

def robust_permanova(df: pd.DataFrame, group_col: str, target_cols: List[str], 
                     permutations: int = 999, blocks_col: Optional[str] = None, seed: int = 42) -> Dict[str, Any]:
    """
    Calculates PERMANOVA (Pseudo-F, p-value, R2) and PERMDISP (dispersion p-value) using Bray-Curtis.
    Handles sparse data, calculates true Pseudo-F, and supports restricted permutations (blocking).
    """
    if seed is not None:
        np.random.seed(seed)
        
    row_sums = df[target_cols].sum(axis=1)
    valid_data = df[row_sums > 0].copy()
    zeros_removed = len(df) - len(valid_data)
    
    labels = np.asarray(valid_data[group_col].astype(str), dtype=object)
    counts = valid_data[target_cols].values
    blocks = np.asarray(valid_data[blocks_col].astype(str), dtype=object) if blocks_col and blocks_col in valid_data.columns else None
    
    unique_labels, labels_counts = np.unique(labels, return_counts=True)
    
    res = {'F': np.nan, 'p': np.nan, 'R2': np.nan, 'dispersion_p': np.nan, 
           'n_per_group': dict(zip(unique_labels, labels_counts)),
           'zeros_removed': zeros_removed, 'permutations': permutations, 'warning': None}
    
    if len(unique_labels) < 2:
        res['warning'] = f"Only 1 Station present."
        return res
    if np.any(labels_counts < 2):
        res['warning'] = f"Needs >=2 Reps/Stn (Counts: {dict(zip(unique_labels, labels_counts))})"
        return res
        
    N = len(labels)
    a = len(unique_labels)
    
    try:
        dist_array = pdist(counts, metric='braycurtis')
        dist_matrix = squareform(dist_array)
    except Exception:
        res['warning'] = "Distance matrix calculation failed."
        return res

    SST = np.sum(dist_array**2) / N
    
    def get_pseudo_F(lbls):
        SSW = 0
        for group in np.unique(lbls):
            idx = np.where(lbls == group)[0]
            n_k = len(idx)
            if n_k > 1:
                SSW += (np.sum(dist_matrix[np.ix_(idx, idx)]**2) / 2) / n_k
        SSA = SST - SSW
        df1 = a - 1
        df2 = N - a
        if SSW <= 0 or df2 <= 0: return 0.0, SSA, SSW
        return (SSA / df1) / (SSW / df2), SSA, SSW

    F_obs, SSA, SSW = get_pseudo_F(labels)
    if F_obs == 0 or np.isnan(F_obs):
        res['warning'] = "No Variance within/between groups."
        return res
        
    def permute_labels(lbls, blks):
        if blks is None:
            return np.random.permutation(lbls)
        permuted = np.empty_like(lbls)
        for b in np.unique(blks):
            idx = np.where(blks == b)[0]
            permuted[idx] = np.random.permutation(lbls[idx])
        return permuted

    greater_eq = 1
    for _ in range(permutations):
        permuted = permute_labels(labels, blocks)
        F_perm, _, _ = get_pseudo_F(permuted)
        if F_perm >= F_obs:
            greater_eq += 1
            
    res['F'] = F_obs
    res['p'] = greater_eq / (permutations + 1)
    res['R2'] = SSA / SST if SST > 0 else np.nan
    _, res['dispersion_p'] = robust_permdisp(dist_matrix, labels, permutations)
    return res

def analyze_population_difference_per_day(
    excel_path: str, sheet_name: str, taxa_filter=None, exclude_taxa_filter=None, size_filter=None, filename_suffix=''
):
    """
    Performs daily PERMANOVA between coastal and off-shore stations on un-aggregated replicate data.
    Assumes data has been pre-filtered for a specific size fraction if desired.
    """
    logger.info(f"Starting PERMANOVA Analysis: Coastal vs Off-shore per Day for {filename_suffix}")
    out_dir = os.path.join(os.path.dirname(excel_path), "output")
    os.makedirs(out_dir, exist_ok=True)
    
    df, group_base, size_col, target_cols, station_col = _prepare_data(
        excel_path, sheet_name, size_filter=size_filter, taxa_filter=taxa_filter, exclude_taxa_filter=exclude_taxa_filter, use_sample_id=False
    )
    
    if df.empty or not target_cols:
        logger.warning(f"No data available for statistical analysis: {filename_suffix}")
        return
        
    if 'Formatted_Date' not in df.columns:
        logger.warning("Date column not found, cannot perform per-day analysis.")
        return
        
    df['Date_Str'] = df['Formatted_Date'].astype(str)
    
    results = []
    dates = df['Date_Str'].replace('Unknown', np.nan).dropna().unique()
    
    for date in dates:
        daily_df = df[df['Date_Str'] == date]
        # Run PERMANOVA, passing 'sample_unit_id' if blocking is needed.
        # Daily analysis has no 'Date' blocking since Date is fixed.
        stats = robust_permanova(daily_df, station_col, target_cols, seed=42)
            
        results.append({
            'Date': date,
            'PERMANOVA_Pseudo-F': round(stats['F'], 2) if pd.notna(stats['F']) else np.nan,
            'PERMANOVA_p-value': round(stats['p'], 4) if pd.notna(stats['p']) else np.nan,
            'R-squared': round(stats['R2'], 3) if pd.notna(stats['R2']) else np.nan,
            'Dispersion_p-value': round(stats['dispersion_p'], 4) if pd.notna(stats['dispersion_p']) else np.nan,
            'Zeros Removed': stats['zeros_removed'],
            'Significant Difference (p<0.05)': "Yes" if stats['p'] < 0.05 else ("No" if pd.notna(stats['p']) else "N/A"),
            'Warning/Notes': stats['warning'] if stats['warning'] else "OK"
        })
        logger.info(f"Date {date} | PERMANOVA p: {stats['p']} | Warning: {stats['warning']}")
            
    if results:
        results_df = pd.DataFrame(results)
        
        # Run Global PERMANOVA across all dates (with Date as restricted permutation block!)
        global_stats = robust_permanova(df, station_col, target_cols, blocks_col='Date_Str', seed=42)
        logger.info(f"GLOBAL PERMANOVA (All dates): Pseudo-F = {global_stats['F']}, p-value = {global_stats['p']}")
        
        results_df.loc[len(results_df)] = {
            'Date': 'GLOBAL (All Dates)',
            'PERMANOVA_Pseudo-F': round(global_stats['F'], 2) if pd.notna(global_stats['F']) else np.nan,
            'PERMANOVA_p-value': round(global_stats['p'], 4) if pd.notna(global_stats['p']) else np.nan,
            'R-squared': round(global_stats['R2'], 3) if pd.notna(global_stats['R2']) else np.nan,
            'Dispersion_p-value': round(global_stats['dispersion_p'], 4) if pd.notna(global_stats['dispersion_p']) else np.nan,
            'Zeros Removed': global_stats['zeros_removed'],
            'Significant Difference (p<0.05)': "Yes" if global_stats['p'] < 0.05 else ("No" if pd.notna(global_stats['p']) else "N/A"),
            'Warning/Notes': (global_stats['warning'] or "OK") + " | Blocked by Date"
        }
            
        output_path = os.path.join(out_dir, f'permanova_results{filename_suffix}.csv')
        results_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        logger.info(f"Statistical results saved to: {output_path}")
    else:
        logger.warning("No statistical results could be calculated.")

def plot_relative_abundance(excel_path, sheet_name,
                            title='Relative Abundance per Sample & Size',
                            xlabel='Sampling Date',
                            ylabel='Relative Abundance (%)',
                            legend_title='Taxon',
                            colormap='tab20',
                            size_filter=None,
                            taxa_filter=None,
                            exclude_taxa_filter=None,
                            custom_colors=None,
                            filename_suffix='',
                            use_sample_id=True
                            ):
    print(f"\nLoading data from '{sheet_name}' for {title}...")
    df, group_base, size_col, target_cols, station_col = _prepare_data(
        excel_path, sheet_name, size_filter, taxa_filter, exclude_taxa_filter, use_sample_id=use_sample_id
    )
    
    if df.empty or not target_cols:
        print(f"No data available for {title}")
        return

    if size_col in df.columns:
        df_numeric = df.groupby(group_base + [size_col])[target_cols].mean()
    else:
        df_numeric = df.groupby(group_base)[target_cols].mean()
        
    df_numeric = df_numeric[(df_numeric.sum(axis=1) > 0)]
    
    if df_numeric.empty:
        print(f"No non-zero data available for {title}")
        return

    df_relative = df_numeric.div(df_numeric.sum(axis=1), axis=0) * 100
    df_relative = df_relative.fillna(0)
    
    # Format the X-axis labels
    new_index = []
    for row in df_relative.index:
        if isinstance(df_relative.index, pd.MultiIndex):
            x_val = row[df_relative.index.names.index('X_Axis')] if 'X_Axis' in df_relative.index.names else row[0]
            if size_col in df_relative.index.names:
                size_val = row[df_relative.index.names.index(size_col)]
                new_index.append(f"{x_val}\nSize: {size_val}")
            else:
                new_index.append(f"{x_val}")
        else:
            new_index.append(str(row))
    df_relative.index = new_index

    print(f"Generating stacked bar graph: {title}")
    fig, ax = plt.subplots(figsize=(15, 8))
    
    plot_colors = _get_colors(df_relative.columns, colormap, custom_colors)
    if plot_colors:
        df_relative.plot(kind='bar', stacked=True, ax=ax, color=plot_colors, width=0.72)
    else:
        df_relative.plot(kind='bar', stacked=True, ax=ax, colormap=colormap, width=0.72)
    
    plt.xlabel(xlabel, fontsize=14, labelpad=40)
    plt.ylabel(ylabel, fontsize=14)
    
    apply_coastal_hatches(ax, df_relative)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=100))
    ax.spines[["top", "right"]].set_visible(False)

    handles, labels = ax.get_legend_handles_labels()
    original_handles = handles[:len(df_relative.columns)][::-1]
    original_labels = labels[:len(df_relative.columns)][::-1]
    taxon_legend = ax.legend(original_handles, original_labels, title=legend_title, bbox_to_anchor=(1.02, 1.03), loc='upper left', frameon=False, fontsize=10, title_fontsize=11)
    ax.add_artist(taxon_legend)
    
    ax.legend(
        handles=[
            mpatches.Patch(facecolor="white", edgecolor="#666666", hatch="//", label="Coastal"),
            mpatches.Patch(facecolor="white", edgecolor="#5f5f5f", label="Off-shore"),
        ],
        title="Station", bbox_to_anchor=(1.02, -0.05), loc="upper left", frameon=False, fontsize=10, title_fontsize=11
    )
    
    # Custom X-Axis formatting (Dates and Dashed Lines)
    dates = [str(val).split('\n')[0] for val in df_relative.index]
    
    bar_labels = []
    has_sizes = False
    for idx in df_relative.index:
        parts = str(idx).split('\n')
        size_part = next((p for p in parts if 'Size:' in p), "")
        if size_part:
            has_sizes = True
            bar_labels.append(size_part.replace("Size:", "").strip())
        else:
            bar_labels.append("")
            
    ax.set_xticks(range(len(df_relative.index)))
    if has_sizes:
        ax.set_xticklabels(bar_labels, rotation=0, ha='center', fontsize=10)
    else:
        ax.set_xticklabels([])
        
    boundaries = []
    group_centers = []
    current_date = dates[0] if dates else ""
    start_idx = 0
    
    for i in range(1, len(dates)):
        if dates[i] != current_date:
            boundaries.append(i - 0.5)
            group_centers.append((start_idx + i - 1) / 2.0)
            current_date = dates[i]
            start_idx = i
    if dates:
        group_centers.append((start_idx + len(dates) - 1) / 2.0)
        
    for b in boundaries:
        ax.axvline(x=b, color='gray', linestyle=':', alpha=0.7, zorder=0, linewidth=1.5)
        
    unique_dates = []
    for d in dates:
        if not unique_dates or d != unique_dates[-1]:
            unique_dates.append(d)
            
    y_offset = -0.08 if has_sizes else -0.02
    for center, date_label in zip(group_centers, unique_dates):
        ax.text(center, y_offset, date_label, ha='center', va='top', 
                transform=ax.get_xaxis_transform(), fontsize=12, rotation=0)
                
    plt.subplots_adjust(right=0.65, bottom=0.25)

    filename = f'relative abundance per size fraction{filename_suffix}.png'
    save_path = os.path.join(os.path.dirname(excel_path), "output", filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', bbox_extra_artists=(taxon_legend,))
    logger.info(f"Plot saved to: {save_path}")

def plot_relative_abundance_by_station(excel_path, sheet_name,
                                       title=' ',
                                       xlabel='Sampling Date',
                                       ylabel='Relative Abundance (%)',
                                       legend_title='Taxon',
                                       colormap='tab20',
                                       size_filter=None,
                                       taxa_filter=None,
                                       exclude_taxa_filter=None,
                                       custom_colors=None,
                                       filename_suffix=''
                                       ):
    print(f"\nLoading data from '{sheet_name}' for station plot...")
    df, group_base, size_col, target_cols, station_col = _prepare_data(
        excel_path, sheet_name, size_filter, taxa_filter, exclude_taxa_filter, use_sample_id=False
    )
    
    if df.empty or not target_cols:
        print(f"No data available for {title}")
        return
        
    if size_col in df.columns:
        df_mean = df.groupby(group_base + [size_col])[target_cols].mean()
        df_numeric = df_mean.groupby(group_base).sum()
    else:
        df_numeric = df.groupby(group_base)[target_cols].mean()
        
    df_numeric = df_numeric[(df_numeric.sum(axis=1) > 0)]
    
    if df_numeric.empty:
        print(f"No non-zero data available for {title}")
        return

    df_relative = df_numeric.div(df_numeric.sum(axis=1), axis=0) * 100
    df_relative = df_relative.fillna(0)
    
    print(f"Generating stacked bar graph by station: {title}")
    fig, ax = plt.subplots(figsize=(15, 8))
    
    plot_colors = _get_colors(df_relative.columns, colormap, custom_colors)
    if plot_colors:
        df_relative.plot(kind='bar', stacked=True, ax=ax, color=plot_colors, width=0.72)
    else:
        df_relative.plot(kind='bar', stacked=True, ax=ax, colormap=colormap, width=0.72)
    
    plt.xlabel(xlabel, fontsize=17, labelpad=40)
    plt.ylabel(ylabel, fontsize=17)
    
    apply_coastal_hatches(ax, df_relative)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=100))
    ax.spines[["top", "right"]].set_visible(False)

    handles, labels = ax.get_legend_handles_labels()
    original_handles = handles[:len(df_relative.columns)][::-1]
    original_labels = labels[:len(df_relative.columns)][::-1]
    taxon_legend = ax.legend(original_handles, original_labels, title=legend_title, bbox_to_anchor=(1.02, 1.03), loc='upper left', frameon=False, fontsize=10, title_fontsize=11)
    ax.add_artist(taxon_legend)
    
    ax.legend(
        handles=[
            mpatches.Patch(facecolor="white", edgecolor="#666666", hatch="//", label="Coastal"),
            mpatches.Patch(facecolor="white", edgecolor="#5f5f5f", label="Off-shore"),
        ],
        title="Station", bbox_to_anchor=(1.02, -0.05), loc="upper left", frameon=False, fontsize=10, title_fontsize=11
    )
    
    # Custom X-Axis formatting (Dates and Dashed Lines)
    dates = [str(val).split('\n')[0] for val in df_relative.index]
    
    ax.set_xticks(range(len(df_relative.index)))
    ax.set_xticklabels([])
        
    boundaries = []
    group_centers = []
    current_date = dates[0] if dates else ""
    start_idx = 0
    
    for i in range(1, len(dates)):
        if dates[i] != current_date:
            boundaries.append(i - 0.5)
            group_centers.append((start_idx + i - 1) / 2.0)
            current_date = dates[i]
            start_idx = i
    if dates:
        group_centers.append((start_idx + len(dates) - 1) / 2.0)
        
    for b in boundaries:
        ax.axvline(x=b, color='gray', linestyle=':', alpha=0.7, zorder=0, linewidth=1.5)
        
    unique_dates = []
    for d in dates:
        if not unique_dates or d != unique_dates[-1]:
            unique_dates.append(d)
            
    for center, date_label in zip(group_centers, unique_dates):
        ax.text(center, -0.02, date_label, ha='center', va='top', 
                transform=ax.get_xaxis_transform(), fontsize=12, rotation=0)
                
    plt.subplots_adjust(right=0.65, bottom=0.25)

    filename = f'relative abundance per station{filename_suffix}.png'
    save_path = os.path.join(os.path.dirname(excel_path), "output", filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', bbox_extra_artists=(taxon_legend,))
    logger.info(f"Plot saved to: {save_path}")

def plot_diversity_index(excel_path, sheet_name, metric='shannon', plot_type='scatter',
                         title='Diversity Index', xlabel='Sampling Date', ylabel='Index',
                         size_filter=None, taxa_filter=None, exclude_taxa_filter=None,
                         filename_suffix=''):
    print(f"\nLoading data from '{sheet_name}' for {metric} {plot_type} plot...")
    df, group_base, size_col, target_cols, station_col = _prepare_data(
        excel_path, sheet_name, size_filter, taxa_filter, exclude_taxa_filter, use_sample_id=False
    )
    
    if df.empty or not target_cols:
        print(f"No data available for {title}")
        return
        
    if plot_type == 'scatter' and 'Formatted_Date' in df.columns:
        # Custom grouping for scatter plot to split Date and Station
        grouping = ['Formatted_Date', station_col]
        if size_col in df.columns:
            df_mean = df.groupby(grouping + [size_col])[target_cols].mean()
            df_numeric = df_mean.groupby(grouping).sum()
        else:
            df_numeric = df.groupby(grouping)[target_cols].mean()
    else:
        # Calculate total abundance per station (summing sizes if applicable)
        if size_col in df.columns:
            df_mean = df.groupby(group_base + [size_col])[target_cols].mean()
            df_numeric = df_mean.groupby(group_base).sum()
        else:
            df_numeric = df.groupby(group_base)[target_cols].mean()
        
    df_numeric = df_numeric[(df_numeric.sum(axis=1) > 0)]
    
    if df_numeric.empty:
        print(f"No non-zero data available for {title}")
        return

    proportions = df_numeric.div(df_numeric.sum(axis=1), axis=0).fillna(0)
    
    with np.errstate(divide='ignore'):
        log_p = np.log(proportions)
        log_p[np.isinf(log_p)] = 0
    shannon_index = -(proportions * log_p).sum(axis=1)
        
    if metric.lower() == 'shannon':
        index_values = shannon_index
    elif metric.lower() == 'ens': # Effective Number of Species
        index_values = np.exp(shannon_index)
    elif metric.lower() == 'simpson':
        index_values = 1 - (proportions ** 2).sum(axis=1)
    else:
        index_values = shannon_index
        
    fig, ax = plt.subplots(figsize=(15, 8))
    
    if plot_type == 'scatter' and 'Formatted_Date' in df.columns:
        df_idx = index_values.unstack(level=station_col)
        x_labels = df_idx.index.astype(str)
        x_pos = np.arange(len(x_labels))
        
        markers = {'coastal': '^', 'off shore': 'o'}
        colors = {'coastal': 'coral', 'off shore': 'royalblue'}
        
        for station in df_idx.columns:
            st_lower = station.lower()
            marker = markers.get(st_lower, 's')
            color = colors.get(st_lower, 'black')
            y_vals = df_idx[station].values
            
            mask = ~np.isnan(y_vals)
            ax.scatter(x_pos[mask], y_vals[mask], label=station, marker=marker, color=color, s=150, zorder=3)
            ax.plot(x_pos[mask], y_vals[mask], color=color, linestyle='--', alpha=0.5, zorder=2)
            
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, rotation=45, ha='right')
        ax.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)
        
        for b in [i - 0.5 for i in range(1, len(x_labels))]:
            ax.axvline(x=b, color='gray', linestyle=':', alpha=0.7, zorder=0, linewidth=1.5)
            
        ax.legend(title='Station', bbox_to_anchor=(1.02, 1), loc='upper left')
    else:
        x_labels = index_values.index.astype(str)
        x_pos = range(len(x_labels))
        
        if plot_type == 'scatter':
            ax.scatter(x_pos, index_values.values, color='royalblue', s=150, zorder=3)
            ax.plot(x_pos, index_values.values, color='royalblue', linestyle='--', alpha=0.5, zorder=2)
            ax.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(x_labels, rotation=45, ha='right')
            for b in [i - 0.5 for i in range(1, len(x_labels))]:
                ax.axvline(x=b, color='gray', linestyle=':', alpha=0.7, zorder=0, linewidth=1.5)
        else:
            ax.bar(x_pos, index_values.values, color='lightseagreen', edgecolor='black', zorder=3, width=0.72)
            ax.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)
            
            dates = [str(val).split('\n')[0] for val in index_values.index]
            ax.set_xticks(range(len(index_values.index)))
            ax.set_xticklabels([])
            
            boundaries = []
            group_centers = []
            current_date = dates[0] if dates else ""
            start_idx = 0
            
            for i in range(1, len(dates)):
                if dates[i] != current_date:
                    boundaries.append(i - 0.5)
                    group_centers.append((start_idx + i - 1) / 2.0)
                    current_date = dates[i]
                    start_idx = i
            if dates:
                group_centers.append((start_idx + len(dates) - 1) / 2.0)
                
            for b in boundaries:
                ax.axvline(x=b, color='gray', linestyle=':', alpha=0.7, zorder=0, linewidth=1.5)
                
            unique_dates = []
            for d in dates:
                if not unique_dates or d != unique_dates[-1]:
                    unique_dates.append(d)
            
            for center, date_label in zip(group_centers, unique_dates):
                ax.text(center, -0.02, date_label, ha='center', va='top', 
                        transform=ax.get_xaxis_transform(), fontsize=12, rotation=0)
    
    plt.xlabel(xlabel, fontsize=17, labelpad=40)
    plt.ylabel(ylabel, fontsize=17)
    plt.subplots_adjust(right=0.65, bottom=0.25)

    filename = f'diversity_{metric}_{plot_type}{filename_suffix}.png'
    save_path = os.path.join(os.path.dirname(excel_path), filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {save_path}")

if __name__ == "__main__":
    file_path = r"C:\Users\ofri2\OneDrive - Ruppin Students and Teachers\פרוייקט מחקר\data entry sheet (for VScode).xlsx"
    sheet = 'Count_RawData'

    # --- Custom Colors Selection for Taxa ---
    my_custom_colors = {
        "Appendicularia": "#f4a6d7", "Bivalvia": "#c49a8f", "Calanoida": "#b9d7ff",
        "Cyclopoida": "#9edce3", "Diatomaceae": "#8fcb8f", "Dinoflagellata": "#b0d6a3",
         "Nauplii": "#8ec8ff", "Oscillatoriales": "#d9f0a3",
        "Phoronida": "#bdbdbd", "Polychaeta": "#fb9a99", "Radiozoa": "#d8b4d8", "Foram": "#f8c8dc",
        "Tintinnida": "#ffd166", "Veliger Larvae": "#80b1d3", "Salpidae": "#c262fd",
        "Siphonophora": "#9c6eb1", "Echinodermata": "#e6de87", "Chaetognatha": "#426d8a",
        "Decapoda": "#5D5086", "Pteropoda": "#c05e5e", "Bryozoa": "#aa93c2", "Other": "#dddddd",
    }
    phyto_keywords = ['diatomaceae', 'dinoflagellata', 'oscillatoriales']

    # -------------------------------------------------------------
    # 1. STATISTICAL ANALYSIS (New Feature)
    # -------------------------------------------------------------
    # Compares Coastal vs Off shore populations per day

    # --- Run PERMANOVA analysis for different data subsets ---
    # Note: Each call produces a separate CSV file.

    # 1. Analysis on the small size fraction
    analyze_population_difference_per_day(file_path, sheet, size_filter='64-200', filename_suffix='_PERMANOVA_Small_Fraction')
    # 2. Analysis on the large size fraction (adjust '>200' if needed)
    analyze_population_difference_per_day(file_path, sheet, size_filter='>200', filename_suffix='_PERMANOVA_Large_Fraction')
    # 3. Analysis on Phytoplankton only (across all sizes)
    analyze_population_difference_per_day(file_path, sheet, taxa_filter=phyto_keywords, filename_suffix='_PERMANOVA_Phytoplankton')

    # -------------------------------------------------------------
    # 2. PLOTTING GRAPHS
    # -------------------------------------------------------------
    
    # Plot 1: General - By Sample ID & Size Fraction (From relative_abundance_by_sampleid.py)
    plot1_settings = {
        'title': 'Relative Abundance by Sample ID & Size Fraction',
        'xlabel': 'Sampling Date',
        'ylabel': 'Relative Abundance (%)',
        'legend_title': 'Taxon',
        'colormap': 'viridis',
        'custom_colors': my_custom_colors,
        'use_sample_id': True,
        'filename_suffix': '_by_SampleID'
    }
    plot_relative_abundance(file_path, sheet, **plot1_settings)

    # Plot 2: General - By Station & Size Fraction (From plot_relative_abundance.py)
    plot2_settings = {
        'title': 'Relative Abundance by Station & Size Fraction',
        'xlabel': 'Sampling Date',
        'ylabel': 'Relative Abundance (%)',
        'legend_title': 'Taxon',
        'colormap': 'viridis',
        'custom_colors': my_custom_colors,
        'use_sample_id': False,
        'filename_suffix': '_by_Station'
    }
    plot_relative_abundance(file_path, sheet, **plot2_settings)

    # Plot 3: General - Aggregated by Station
    plot3_settings = {
        'title': 'Total Relative Abundance by Station',
        'xlabel': 'Sampling Date',
        'ylabel': 'Relative Abundance (%)',
        'legend_title': 'Taxon',
        'colormap': 'plasma',
        'custom_colors': my_custom_colors
    }
    plot_relative_abundance_by_station(file_path, sheet, **plot3_settings)
    
    # Plot 4: Small Fraction Only (64-200) by Station
    plot4_settings = {
        'title': 'Relative Abundance by Station (Size 64-200µm)',
        'xlabel': 'Sampling Date',
        'ylabel': 'Relative Abundance (%)',
        'legend_title': 'Taxon',
        'colormap': 'plasma',
        'size_filter': '64-200',
        'custom_colors': my_custom_colors,
        'filename_suffix': ' (64-200)'
    }
    plot_relative_abundance_by_station(file_path, sheet, **plot4_settings)

    # Plot 5: Phytoplankton Only (Diatoms & Dinoflagellates)
    plot5_settings = {
        'title': 'Phytoplankton Relative Abundance by Station',
        'xlabel': 'Sampling Date',
        'ylabel': 'Relative Abundance (%)',
        'legend_title': 'Taxon',
        'colormap': 'summer',
        'taxa_filter': phyto_keywords,
        'custom_colors': my_custom_colors,
        'filename_suffix': ' (Phytoplankton)'
    }
    plot_relative_abundance_by_station(file_path, sheet, **plot5_settings)

    # Plot 6: Zooplankton Only (Everything except Phytoplankton)
    plot6_settings = {
        'title': 'Zooplankton Relative Abundance by Station',
        'xlabel': 'Sampling Date',
        'ylabel': 'Relative Abundance (%)',
        'legend_title': 'Taxon',
        'colormap': 'winter',
        'exclude_taxa_filter': phyto_keywords,
        'custom_colors': my_custom_colors,
        'filename_suffix': ' (Zooplankton)'
    }
    plot_relative_abundance_by_station(file_path, sheet, **plot6_settings)

    # Plot 7: Diversity - Shannon (Scatter)
    plot7_settings = {
        'title': 'Shannon Diversity Index by Station',
        'xlabel': 'Sampling Date',
        'ylabel': 'Shannon Index (H\')',
        'metric': 'shannon',
        'plot_type': 'scatter'
    }
    plot_diversity_index(file_path, sheet, **plot7_settings)

    # Plot 8: Diversity - Effective Number of Species (Bar)
    plot8_settings = {
        'title': 'Effective Number of Species by Station',
        'xlabel': 'Sampling Date',
        'ylabel': 'Effective Number of Species (ENS)',
        'metric': 'ens',
        'plot_type': 'bar'
    }
    plot_diversity_index(file_path, sheet, **plot8_settings)

    plt.show()
