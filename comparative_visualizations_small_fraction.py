import re
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy import stats

mpl.rcParams["hatch.linewidth"] = 0.6

# ---------------------------------------------------------------------------
# 1. CONFIGURATION & MAPPINGS
# ---------------------------------------------------------------------------
TAXON_GROUPS = {
    "Chaetoceros chain": "Diatomaceae",
    "diatoms": "Diatomaceae",
    "diatom-chain-sp": "Diatomaceae",
    "diatom-pennate": "Diatomaceae",
    "diatom centric": "Diatomaceae",
    "tintinnids - empty loricae": "Tintinnida",
    "tintinnids - full loricae": "Tintinnida",
    "Dinophysis": "Dinoflagellata",
    "dinoflagellates": "Dinoflagellata",
    "Protoperidinium": "Dinoflagellata",
    "Ceratium": "Dinoflagellata",
    "Dinoflagellata": "Dinoflagellata",
    "Tripos": "Dinoflagellata",
    "Ornithocercus": "Dinoflagellata",
    "Radiozoa": "Radiozoa",
    "Radiolaria": "Radiozoa",
    "nassellaria<Radiozoa": "Radiozoa",
    "nauplii<Crustacea": "Nauplii",
    "copepoda Cyclopoida": "Cyclopoida",
    "Harpacticoida": "Cyclopoida",
    "Cyclopoida": "Cyclopoida",
    "copepoda calanoida": "Calanoida",
    "veliger larvae": "Veliger Larvae",
    "Mollusca": "Veliger Larvae",
    "Mollusca Veliger": "Veliger Larvae",
    "Gastropoda<Mollusca": "Veliger Larvae",
    "Bivalvia<Mollusca": "Bivalvia",
    "chaetoceros": "Diatomaceae",
    "diatom": "Diatomaceae",
    "tintinnid": "Tintinnida",
    "dinophysis": "Dinoflagellata",
    "protoperidinium": "Dinoflagellata",
    "ceratium": "Dinoflagellata",
    "dinoflagellata": "Dinoflagellata",
    "tripos": "Dinoflagellata",
    "ornithocercus": "Dinoflagellata",
    "radiozoa": "Radiozoa",
    "radiolaria": "Radiozoa",
    "nassellaria": "Radiozoa",
    "nauplii": "Nauplii",
    "harpacticoida": "Cyclopoida",
    "cyclopoida": "Cyclopoida",
    "calanoida": "Calanoida",
    "veliger": "Veliger Larvae",
    "mollusca": "Veliger Larvae",
    "gastropoda": "Veliger Larvae",
    "bivalvia": "Bivalvia",
    "foraminifera": "Foraminifera",
    "foram": "Foraminifera",
    "appendicularia": "Appendicularia",
    "polychaeta": "Polychaeta",
    "phoronida": "Phoronida",
    "oscillatoriales": "Oscillatoriales",
    "salpidae": "Salpidae",
    "siphonophora": "Siphonophora",
    "echinodermata": "Echinodermata",
    "chaetognatha": "Chaetognatha",
    "decapoda": "Decapoda",
    "pteropoda": "Pteropoda",
    "bryozoa": "Bryozoa",
}

TAXON_COLORS = {
    # Phytoplankton & Cyanobacteria (Greens)
    "Diatomaceae": "#238b45",
    "Dinoflagellata": "#74c476",
    "Oscillatoriales": "#bae4b3",
    
    # Crustaceans (Blues)
    "Decapoda": "#08519c",
    "Calanoida": "#3182bd",
    "Cyclopoida": "#6baed6",
    "Nauplii": "#bdd7e7",
    
    # Mollusca & Benthic Larvae (Earthy Oranges)
    "Bivalvia": "#a63603",
    "Pteropoda": "#e6550d",
    "Veliger Larvae": "#fd8d3c",
    
    # Gelatinous & Tunicates (Purples)
    "Siphonophora": "#54278f",
    "Salpidae": "#756bb1",
    "Appendicularia": "#bcbddc",
    
    # Microzooplankton (Reds)
    "Foraminifera": "#40051F",
    "Foram": "#40051F",
    "Radiozoa": "#ce1256",
    "Tintinnida": "#df65b0",
    
    # Worms, Echinoderms & Others (Teals & Golds)
   "Chaetognatha": "#4d4d4d",      # Dark Slate
    "Polychaeta": "#878787",        # Mid Grey
    "Echinodermata": "#ced463",     # Muted Olive-Gold
    "Bryozoa": "#dfc27d",           # Sand/Gold
    "Phoronida": "#8c510a",         # Deep Bronze
    "Other": "#000000",
    
}
# ---------------------------------------------------------------------------
# 2. UTILITY FUNCTIONS
# ---------------------------------------------------------------------------
def sample_date(sample):
    sample = str(sample).strip()
    
    match = re.search(r"(20\d{2})[._-](\d{2})[._-](\d{2})", sample)
    if match:
        try: return datetime(int(match.group(1)), int(match.group(2)), int(match.group(3))).date()
        except ValueError: pass
        
    match = re.search(r"(20\d{6})", sample)
    if match:
        try: return datetime.strptime(match.group(1), "%Y%m%d").date()
        except ValueError: pass
        
    match = re.search(r"(\d{2})[._-](\d{2})[._-](20\d{2})", sample)
    if match:
        try: return datetime(int(match.group(3)), int(match.group(2)), int(match.group(1))).date()
        except ValueError: pass
        
    match = re.search(r"(\d{8})", sample)
    if match:
        try: return datetime.strptime(match.group(1), "%d%m%Y").date()
        except ValueError: pass
        
    match = re.search(r"(\d{1,2})[._-](\d{1,2})[._-](\d{2})(?!\d)", sample)
    if match:
        try:
            y = int(match.group(3))
            y += 2000 if y < 50 else 1900
            return datetime(y, int(match.group(2)), int(match.group(1))).date()
        except ValueError: pass

    return None

def hatch_color(fill_color):
    rgb = np.array(mpl.colors.to_rgb(fill_color))
    return tuple(rgb * 0.3)

# ---------------------------------------------------------------------------
# 3. DATA ALIGNMENT & PREPARATION 
# ---------------------------------------------------------------------------
def map_taxa(df_col):
    def match_taxon(val):
        val_str = str(val).strip()
        val_lower = val_str.lower()
        for k, v in TAXON_GROUPS.items():
            if k.lower() == val_lower:
                return v
        for k, v in TAXON_GROUPS.items():
            if k.lower() in val_lower:
                return v
        return val_str.title()
    return df_col.apply(match_taxon)

def load_ecotaxa(path):
    df = pd.read_excel(path, sheet_name="Sheet1")
    df = df[["sampleid", "taxonid", "count"]].dropna(subset=["sampleid", "taxonid"])
    df["sampleid"] = df["sampleid"].astype(str).str.strip()
    
    def get_station(sid):
        s = str(sid).lower().strip()
        if re.search(r'reco\s*_?\s*3|coastal', s): return "coastal"
        if re.search(r'reco\s*_?\s*1|off-shore|off\s*shore', s): return "Off Shore"
        return "unknown"
        
    df["Station"] = df["sampleid"].apply(get_station)
    df["Date"] = df["sampleid"].apply(sample_date).fillna(datetime.max.date())
    
    df["taxonid"] = map_taxa(df["taxonid"])
    df = df[df["taxonid"].str.lower() != "crustacea"]
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0)
    
    return df.groupby(["Date", "Station", "taxonid"], as_index=False)["count"].sum()

def load_manual(path):
    xl = pd.ExcelFile(path)
    df = pd.read_excel(xl, sheet_name="Count_RawData")
    
    # ------------------ ADDED FILTERING FOR 64-200 FRACTION ------------------
    if 'Size Fraction [um]' in df.columns:
        size_col = 'Size Fraction [um]'
    elif 'Size Fraction' in df.columns:
        size_col = 'Size Fraction'
    elif 'Size' in df.columns:
        size_col = 'Size'
    else:
        size_col = None

    if size_col:
        df[size_col] = df[size_col].ffill()
        # Filter only the small fraction (ignoring spaces just in case)
        df = df[df[size_col].astype(str).str.replace(' ', '', regex=False).str.contains('64-200', na=False, case=False)]
    # -------------------------------------------------------------------------

    station_cols = [col for col in df.columns if 'station' in str(col).lower() or 'תחנה' in str(col)]
    station_col = station_cols[0] if station_cols else 'Sample_ID_foranalysis'
    target_cols = list(df.columns[11:])
    
    df['Date'] = df['Date'].ffill() if 'Date' in df.columns else None
    df['Date_Parsed'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce').dt.date
    df['Date_Parsed'] = df['Date_Parsed'].fillna(datetime.max.date())
        
    df[station_col] = df[station_col].ffill().astype(str)
    def std_station(s):
        s = str(s).lower().strip()
        if re.search(r'reco\s*_?\s*3|coastal', s): return "coastal"
        if re.search(r'reco\s*_?\s*1|off-shore|off\s*shore', s): return "Off Shore"
        return "unknown"
    df['Station'] = df[station_col].apply(std_station)
    
    df_melt = df.melt(id_vars=['Date_Parsed', 'Station'], value_vars=target_cols, var_name='taxonid', value_name='count')
    df_melt.rename(columns={'Date_Parsed': 'Date'}, inplace=True)
    
    df_melt["taxonid"] = map_taxa(df_melt["taxonid"])
    df_melt = df_melt[df_melt["taxonid"].str.lower() != "crustacea"]
    df_melt["count"] = pd.to_numeric(df_melt["count"], errors="coerce").fillna(0)
    
    return df_melt.groupby(["Date", "Station", "taxonid"], as_index=False)["count"].sum()

def align_relative_abundances(eco_df, man_df):
    eco_wide = eco_df.pivot_table(index=["Date", "Station"], columns="taxonid", values="count", aggfunc="sum", fill_value=0)
    man_wide = man_df.pivot_table(index=["Date", "Station"], columns="taxonid", values="count", aggfunc="sum", fill_value=0)
    
    all_indices = eco_wide.index.union(man_wide.index).sort_values()
    eco_wide = eco_wide.reindex(all_indices).fillna(0)
    man_wide = man_wide.reindex(all_indices).fillna(0)
    
    combined_wide = eco_wide.add(man_wide, fill_value=0)
    
    combined_sums = combined_wide.sum(axis=0)
    non_zero_taxa = combined_sums[combined_sums > 0].index
    eco_wide = eco_wide.reindex(columns=non_zero_taxa).fillna(0)
    man_wide = man_wide.reindex(columns=non_zero_taxa).fillna(0)
    combined_wide = combined_wide[non_zero_taxa]
    
    top_taxa = combined_wide.sum(axis=0).sort_values(ascending=False).index.tolist()
    
    def process_rel(wide, dataset_name):
        rel = wide.div(wide.sum(axis=1).replace(0, pd.NA), axis=0).fillna(0) * 100
        readable = rel.reindex(columns=top_taxa).fillna(0)
        other_taxa = [c for c in rel.columns if c not in top_taxa]
        
        print(f"\n[{dataset_name}] taxa information:")
        if other_taxa:
            print(f"  -> Taxa aggregated into 'Other': {', '.join(other_taxa)}")
            readable["Other"] = rel[other_taxa].sum(axis=1)
        else:
            print("  -> No taxa were aggregated into 'Other' (all taxa are shown individually).")
            
        uncolored = [c for c in rel.columns if c not in TAXON_COLORS and c != "Other"]
        if uncolored:
            print(f"  -> Missing from TAXON_COLORS (will display as default grey/black): {', '.join(uncolored)}")
        return readable
        
    eco_rel = process_rel(eco_wide, "EcoTaxa")
    man_rel = process_rel(man_wide, "Manual counts")
    
    cols = top_taxa.copy()
    if "Other" in eco_rel.columns or "Other" in man_rel.columns:
        if "Other" not in cols:
            cols.append("Other")
        if "Other" not in eco_rel.columns:
            eco_rel["Other"] = 0
        if "Other" not in man_rel.columns:
            man_rel["Other"] = 0
            
    return eco_rel[cols], man_rel[cols], eco_wide, man_wide

# ---------------------------------------------------------------------------
# 4. VISUALIZATION EXPORTS
# ---------------------------------------------------------------------------
def plot_comparative_relative_abundance(eco_df, man_df, path, data_path, similarity_path=None):
    eco_rel, man_rel, eco_wide, man_wide = align_relative_abundances(eco_df, man_df)

    # Save to Excel
    with pd.ExcelWriter(data_path) as writer:
        eco_wide.to_excel(writer, sheet_name="EcoTaxa_Counts")
        man_wide.to_excel(writer, sheet_name="Manual_Counts")
        eco_rel.to_excel(writer, sheet_name="EcoTaxa_Relative_Abundance_Pct")
        man_rel.to_excel(writer, sheet_name="Manual_Relative_Abundance_Pct")
    print(f"Saved abundance data to: {data_path}")

    if similarity_path:
        # Compute similarity between EcoTaxa and Manual Counts profiles based on relative abundances
        bc_dist = np.abs(eco_rel - man_rel).sum(axis=1) / (eco_rel + man_rel).sum(axis=1).replace(0, np.nan)
        bc_sim = 1 - bc_dist
        
        wilcoxon_stats = []
        wilcoxon_pvals = []
        for i in range(len(eco_rel)):
            x = eco_rel.iloc[i].fillna(0).values
            y = man_rel.iloc[i].fillna(0).values
            if np.all(x == y):
                wilcoxon_stats.append(np.nan)
                wilcoxon_pvals.append(np.nan)
            else:
                try:
                    stat, pval = stats.wilcoxon(x, y)
                except ValueError:
                    stat, pval = np.nan, np.nan
                wilcoxon_stats.append(stat)
                wilcoxon_pvals.append(pval)

        sim_df = pd.DataFrame({
            'Bray-Curtis_Similarity': bc_sim,
            'Wilcoxon_Statistic': wilcoxon_stats,
            'Wilcoxon_p-value': wilcoxon_pvals
        }).reset_index()
        sim_df.to_csv(similarity_path, index=False)
        print(f"Saved similarity tests to: {similarity_path}")

    all_taxa = eco_rel.columns.tolist()
    
    fig, axes = plt.subplots(1, 2, figsize=(22, 8), dpi=200)
    panel_labels = ["A", "B"]
    titles = ["EcoTaxa", "Manual Counts (64-200µm)"]
    
    for i, (ax, data, panel_label, title) in enumerate(zip(axes, [eco_rel, man_rel], panel_labels, titles)):
        bottom = pd.Series([0.0] * len(data), index=data.index)
        x_positions = list(range(len(data.index)))
        dates = [d for d, _ in data.index]
        coastal_positions = [stat == "coastal" for _, stat in data.index]
        
        for taxon in data.columns:
            values = data[taxon]
            color = TAXON_COLORS.get(taxon, "#333333")
            ax.bar(x_positions, values, bottom=bottom, label=taxon, color=color, edgecolor="white", linewidth=0.25, width=0.72)
            for pos, val, base, is_coastal in zip(x_positions, values, bottom, coastal_positions):
                if is_coastal and val > 0:
                    ax.bar(pos, val, bottom=base, color=(1, 1, 1, 0), edgecolor=hatch_color(color), linewidth=0, width=0.72, hatch="//")
            bottom = bottom + values
            
        boundaries = []
        group_centers = []
        unique_dates = []
        current_date = dates[0] if dates else None
        start_idx = 0
        
        for j in range(1, len(dates)):
            if dates[j] != current_date:
                boundaries.append(j - 0.5)
                group_centers.append((start_idx + j - 1) / 2.0)
                unique_dates.append(current_date)
                current_date = dates[j]
                start_idx = j
        if dates:
            group_centers.append((start_idx + len(dates) - 1) / 2.0)
            unique_dates.append(current_date)
            
        for b in boundaries:
            ax.axvline(b, color="#666666", linestyle=(0, (1.4, 2.4)), linewidth=2.0, alpha=0.85, zorder=0)
                
        ax.set_ylim(0, 100)
        if i == 0:
            ax.set_ylabel("Relative Abundance (%)", fontsize=18)
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=100))
            
        ax.set_title(f"{panel_label} {title}", loc="left", fontsize=20, weight="bold")
        ax.tick_params(axis="y", labelsize=16)
        ax.spines[["top", "right"]].set_visible(False)

        tick_labels = [f"{d.strftime('%d/%m/%y')}" if d != datetime.max.date() else "Unknown" for d in unique_dates]
        ax.set_xticks(group_centers)
        ax.set_xticklabels(tick_labels, rotation=0, ha="center", fontsize=17)
        ax.set_xlabel("Sampling Date", fontsize=20, labelpad=15)
    
    taxon_handles = [Patch(facecolor=TAXON_COLORS.get(t, "#333333"), edgecolor="white", label=t) for t in reversed(all_taxa) if t != "Other"]
    taxon_legend = axes[1].legend(handles=taxon_handles, title="Taxon", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=12, title_fontsize=13)
    axes[1].add_artist(taxon_legend)
    
    station_legend = axes[1].legend(handles=[
        Patch(facecolor="white", edgecolor="#666666", hatch="//", label="Coastal"),
        Patch(facecolor="white", edgecolor="#5f5f5f", label="Off Shore")
    ], title="Station", bbox_to_anchor=(1.02, 0.0), loc="lower left", frameon=False, fontsize=12, title_fontsize=13)

    fig.tight_layout()
    fig.subplots_adjust(wspace=0.05, right=0.75)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.35, bbox_extra_artists=(taxon_legend, station_legend))
    plt.close(fig)

def plot_comparative_ens(eco_df, man_df, path, data_path):
    def calc_ens(df, source_name):
        wide = df.pivot_table(index=["Date", "Station"], columns="taxonid", values="count", aggfunc="sum", fill_value=0)
        proportions = wide.div(wide.sum(axis=1).replace(0, pd.NA), axis=0).fillna(0)
        nonzero = proportions.where(proportions > 0)
        ens = np.exp(-(nonzero * np.log(nonzero)).sum(axis=1))
        res = pd.DataFrame({"ENS": ens})
        res["Source"] = source_name
        return res
        
    combined = pd.concat([calc_ens(eco_df, "EcoTaxa"), calc_ens(man_df, "Manual (64-200µm)")]).reset_index()
    ens_wide = combined.pivot(index=["Date", "Station"], columns="Source", values="ENS").fillna(0)
    ens_wide = ens_wide.sort_index(level=["Date", "Station"])

    # Save to CSV
    ens_wide.to_csv(data_path)
    print(f"Saved ENS data to: {data_path}")
    
    fig, axes = plt.subplots(1, 2, figsize=(22, 8), dpi=200)
    panel_labels = ["A", "B"]
    sources = ["EcoTaxa", "Manual (64-200µm)"]
    titles = ["EcoTaxa", "Manual Counts (64-200µm)"]
    color_eco, color_man = "#2b5c8f", "#d4a017"
    source_colors = {"EcoTaxa": color_eco, "Manual (64-200µm)": color_man}
    
    dates = [d for d, _ in ens_wide.index]
    coastal_positions = [s == "coastal" for _, s in ens_wide.index]
    x_positions = np.arange(len(ens_wide.index))
    max_ens = ens_wide.max().max()
    
    for i, (ax, source, panel_label, title) in enumerate(zip(axes, sources, panel_labels, titles)):
        color = source_colors.get(source, "#333333")
        hatch_color = "#FFFFFF" 
        ax.bar(x_positions, ens_wide[source], width=0.72, label=title, color=color, edgecolor="white")
        
        for pos, val, is_coastal in zip(x_positions, ens_wide[source], coastal_positions):
            if is_coastal and val > 0:
                ax.bar(pos, val, color=(1, 1, 1, 0), edgecolor=hatch_color, linewidth=0, width=0.72, hatch="//")
                
        boundaries = []
        group_centers = []
        unique_dates = []
        current_date = dates[0] if dates else None
        start_idx = 0
        
        for idx in range(1, len(dates)):
            if dates[idx] != current_date:
                boundaries.append(idx - 0.5)
                group_centers.append((start_idx + idx - 1) / 2.0)
                unique_dates.append(current_date)
                current_date = dates[idx]
                start_idx = idx
        if dates:
            group_centers.append((start_idx + len(dates) - 1) / 2.0)
            unique_dates.append(current_date)
            
        for b in boundaries:
            ax.axvline(b, color="#666666", linestyle=(0, (1.4, 2.4)), linewidth=2.0, alpha=0.85, zorder=0)
            
        ax.set_ylim(0, max_ens * 1.05)
        if i == 0:
            ax.set_ylabel("Effective Number of Species (ENS)", fontsize=18)
        ax.set_title(f"{panel_label} {title}", loc="left", fontsize=20, weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=16)
        
        ax.set_xticks(group_centers)
        tick_labels = [f"{d.strftime('%d/%m/%y')}" if d != datetime.max.date() else "Unknown" for d in unique_dates]
        ax.set_xticklabels(tick_labels, rotation=0, ha="center", fontsize=17)
        ax.set_xlabel("Sampling Date", fontsize=20, labelpad=15)
        
    station_legend = axes[1].legend(handles=[
        Patch(facecolor="white", edgecolor="#666666", hatch="//", label="Coastal"),
        Patch(facecolor="white", edgecolor="#5f5f5f", label="Off Shore")
    ], title="Station", bbox_to_anchor=(0.8, 1), loc="upper left", frameon=False, fontsize=12, title_fontsize=13)
    
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.05, right=0.75)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.35, bbox_extra_artists=(station_legend,))
    plt.close(fig)

def plot_comparative_relative_abundance_by_station(eco_df, man_df, path):
    eco_rel, man_rel, eco_wide, man_wide = align_relative_abundances(eco_df, man_df)
    
    sim_df = pd.DataFrame({
        'Bray-Curtis_Similarity': 1 - np.abs(eco_rel - man_rel).sum(axis=1) / (eco_rel + man_rel).sum(axis=1).replace(0, np.nan)
    })
    wilcoxon_pvals = []
    for i in range(len(eco_rel)):
        x = eco_rel.iloc[i].fillna(0).values
        y = man_rel.iloc[i].fillna(0).values
        if np.all(x == y):
            wilcoxon_pvals.append(np.nan)
        else:
            try:
                _, pval = stats.wilcoxon(x, y)
            except ValueError:
                pval = np.nan
            wilcoxon_pvals.append(pval)
    sim_df['Wilcoxon_p-value'] = wilcoxon_pvals
    sim_df = sim_df.reset_index()

    all_taxa = eco_rel.columns.tolist()
    
    fig, axes = plt.subplots(1, 2, figsize=(22, 8), dpi=200)
    panel_labels = ["A", "B"]
    stations = ["coastal", "Off Shore"]
    titles = ["Coastal Station", "Off Shore Station"]
    
    for i, (ax, station, panel_label, title) in enumerate(zip(axes, stations, panel_labels, titles)):
        if station not in eco_rel.index.get_level_values("Station"):
            continue
            
        st_eco = eco_rel.xs(station, level="Station")
        st_man = man_rel.xs(station, level="Station")
        st_sim = sim_df[sim_df["Station"] == station].set_index("Date")
        
        dates = st_eco.index.tolist()
        
        x_positions_eco = np.arange(len(dates)) * 2
        x_positions_man = x_positions_eco + 0.85
        group_centers = x_positions_eco + 0.425
        
        bottom_eco = pd.Series([0.0] * len(dates), index=dates)
        bottom_man = pd.Series([0.0] * len(dates), index=dates)
        
        for taxon in all_taxa:
            vals_eco = st_eco[taxon]
            vals_man = st_man[taxon]
            color = TAXON_COLORS.get(taxon, "#333333")
            
            # EcoTaxa (solid)
            ax.bar(x_positions_eco, vals_eco, bottom=bottom_eco, color=color, edgecolor="white", linewidth=0.25, width=0.72)
            # Manual (hatched)
            ax.bar(x_positions_man, vals_man, bottom=bottom_man, color=color, edgecolor="white", linewidth=0.25, width=0.72)
            ax.bar(x_positions_man, vals_man, bottom=bottom_man, color=(1, 1, 1, 0), edgecolor=hatch_color(color), linewidth=0, width=0.72, hatch="//")
            
            bottom_eco += vals_eco
            bottom_man += vals_man
            
        # Add asterisks
        for x_center, d in zip(group_centers, dates):
            if d in st_sim.index:
                pval = st_sim.loc[d, "Wilcoxon_p-value"]
                if pd.notna(pval):
                    if pval < 0.001: star = "***"
                    elif pval < 0.05: star = "**"
                    elif pval < 0.1: star = "*"
                    else: star = ""
                    if star:
                        ax.text(x_center, 102, star, ha='center', va='bottom', fontsize=16, weight='bold', color='black')
        
        boundaries = [x_positions_eco[j] - 0.575 for j in range(1, len(dates))]
        for b in boundaries:
            ax.axvline(b, color="#666666", linestyle=(0, (1.4, 2.4)), linewidth=2.0, alpha=0.85, zorder=0)
                
        ax.set_ylim(0, 110)
        if i == 0:
            ax.set_ylabel("Relative Abundance (%)", fontsize=18)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=100))
            
        ax.set_title(f"{panel_label} {title}", loc="left", fontsize=20, weight="bold")
        ax.tick_params(axis="y", labelsize=16)
        ax.spines[["top", "right"]].set_visible(False)

        tick_labels = [f"{d.strftime('%d/%m/%y')}" if d != datetime.max.date() else "Unknown" for d in dates]
        ax.set_xticks(group_centers)
        ax.set_xticklabels(tick_labels, rotation=0, ha="center", fontsize=16)
        ax.set_xlabel("Sampling Date", fontsize=20, labelpad=15)
        
    taxon_handles = [Patch(facecolor=TAXON_COLORS.get(t, "#333333"), edgecolor="white", label=t) for t in reversed(all_taxa) if t != "Other"]
    taxon_legend = axes[1].legend(handles=taxon_handles, title="Taxon", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=12, title_fontsize=13)
    axes[1].add_artist(taxon_legend)
    
    source_legend = axes[1].legend(handles=[
        Patch(facecolor="white", edgecolor="#666666", label="EcoTaxa"),
        Patch(facecolor="white", edgecolor="#666666", hatch="//", label="Manual Counts")
    ], title="Source", bbox_to_anchor=(1.02, 0.15), loc="lower left", frameon=False, fontsize=12, title_fontsize=13)
    axes[1].add_artist(source_legend)

    pval_handles = [
        Patch(facecolor="none", edgecolor="none", label="*** : p < 0.001"),
        Patch(facecolor="none", edgecolor="none", label="**  : p < 0.05"),
        Patch(facecolor="none", edgecolor="none", label="*   : p < 0.1")
    ]
    pval_legend = axes[1].legend(handles=pval_handles, title="P-value", bbox_to_anchor=(1.02, -0.05), loc="lower left", frameon=False, fontsize=12, title_fontsize=13)

    fig.tight_layout()
    fig.subplots_adjust(wspace=0.05, right=0.75)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.35, bbox_extra_artists=(taxon_legend, source_legend, pval_legend))
    plt.close(fig)

def plot_bray_curtis_similarity(eco_df, man_df, path):
    eco_rel, man_rel, eco_wide, man_wide = align_relative_abundances(eco_df, man_df)
    
    sim_df = pd.DataFrame({
        'Bray-Curtis_Similarity': 1 - np.abs(eco_rel - man_rel).sum(axis=1) / (eco_rel + man_rel).sum(axis=1).replace(0, np.nan)
    })
    wilcoxon_pvals = []
    for i in range(len(eco_rel)):
        x = eco_rel.iloc[i].fillna(0).values
        y = man_rel.iloc[i].fillna(0).values
        if np.all(x == y):
            wilcoxon_pvals.append(np.nan)
        else:
            try:
                _, pval = stats.wilcoxon(x, y)
            except ValueError:
                pval = np.nan
            wilcoxon_pvals.append(pval)
    sim_df['Wilcoxon_p-value'] = wilcoxon_pvals
    sim_df = sim_df.reset_index()

    fig, ax = plt.subplots(figsize=(14, 8), dpi=200)
    
    dates = sorted(sim_df["Date"].unique())
    x_positions = np.arange(len(dates)) * 2
    
    for i, d in enumerate(dates):
        for j, station in enumerate(["coastal", "Off Shore"]):
            row = sim_df[(sim_df["Date"] == d) & (sim_df["Station"] == station)]
            if not row.empty:
                val = row["Bray-Curtis_Similarity"].values[0]
                pval = row["Wilcoxon_p-value"].values[0]
                
                x_pos = x_positions[i] + (j * 0.85) - 0.425
                color = "#4c78a8" if station == "coastal" else "#f58518"
                
                ax.bar(x_pos, val, color=color, edgecolor="white", linewidth=0.25, width=0.72)
                
                if station == "coastal":
                    ax.bar(x_pos, val, color=(1,1,1,0), edgecolor=hatch_color(color), hatch="//", linewidth=0, width=0.72)
                    
                if pd.notna(pval):
                    if pval < 0.001: star = "***"
                    elif pval < 0.05: star = "**"
                    elif pval < 0.1: star = "*"
                    else: star = ""
                    if star:
                        ax.text(x_pos, val + 0.02, star, ha='center', va='bottom', fontsize=16, weight='bold', color='black')

    ax.set_ylim(0, 1.15)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Bray-Curtis Similarity", fontsize=18)
    ax.set_title("", loc="left", fontsize=20, weight="bold")
    ax.tick_params(axis="y", labelsize=16)
    ax.spines[["top", "right"]].set_visible(False)

    tick_labels = [f"{d.strftime('%d/%m/%y')}" if d != datetime.max.date() else "Unknown" for d in dates]
    ax.set_xticks(x_positions)
    ax.set_xticklabels(tick_labels, rotation=0, ha="center", fontsize=16)
    ax.set_xlabel("Sampling Date", fontsize=20, labelpad=15)
    
    boundaries = [x_positions[j] - 1.0 for j in range(1, len(dates))]
    for b in boundaries:
        ax.axvline(b, color="#666666", linestyle=(0, (1.4, 2.4)), linewidth=2.0, alpha=0.85, zorder=0)
        
    station_legend = ax.legend(handles=[
        Patch(facecolor="#4c78a8", edgecolor=hatch_color("#4c78a8"), hatch="//", label="Coastal"),
        Patch(facecolor="#f58518", edgecolor="white", label="Off Shore")
    ], title="Station", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=12, title_fontsize=13)
    ax.add_artist(station_legend)

    pval_handles = [
        Patch(facecolor="none", edgecolor="none", label="*** : p < 0.001"),
        Patch(facecolor="none", edgecolor="none", label="**  : p < 0.05"),
        Patch(facecolor="none", edgecolor="none", label="*   : p < 0.1")
    ]
    pval_legend = ax.legend(handles=pval_handles, title="P-value", bbox_to_anchor=(1.02, 0.85), loc="upper left", frameon=False, fontsize=12, title_fontsize=13)

    fig.tight_layout()
    fig.subplots_adjust(right=0.85)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.35, bbox_extra_artists=(station_legend, pval_legend))
    plt.close(fig)

if __name__ == "__main__":
    eco_path = Path(r"C:\Users\ofri2\OneDrive - Ruppin Students and Teachers\פרוייקט מחקר\code maya\code maya\export__ABO_20063_20260520_1753.xlsx")
    man_path = Path(r"C:\Users\ofri2\OneDrive - Ruppin Students and Teachers\פרוייקט מחקר\data entry sheet (for VScode).xlsx")
    
    out_dir = Path(r"C:\Users\ofri2\OneDrive - Ruppin Students and Teachers\פרוייקט מחקר\VS codes\all_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    eco_df, man_df = load_ecotaxa(eco_path), load_manual(man_path)

    abundance_data_path = out_dir / "comparative_abundance_data_small_fraction.xlsx"
    ens_data_path = out_dir / "comparative_ens_data_small_fraction.csv"
    similarity_data_path = out_dir / "comparative_similarity_small_fraction.csv"

    plot_comparative_relative_abundance(eco_df, man_df, out_dir / "comparative_relative_abundance_side_by_side_small_fraction.png", abundance_data_path, similarity_data_path)
    plot_comparative_ens(eco_df, man_df, out_dir / "comparative_ens_by_source_small_fraction.png", ens_data_path)
    plot_comparative_relative_abundance_by_station(eco_df, man_df, out_dir / "comparative_relative_abundance_by_station_small_fraction.png")
    plot_bray_curtis_similarity(eco_df, man_df, out_dir / "comparative_bray_curtis_similarity_small_fraction.png")