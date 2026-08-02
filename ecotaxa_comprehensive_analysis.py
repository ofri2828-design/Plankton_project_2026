import os
import logging
import re
from datetime import datetime
import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist, squareform

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

TAXON_GROUPS = {
    "Chaetoceros chain": "Diatomaceae",
    "diatom-chain-sp": "Diatomaceae",
    "diatom-pennate": "Diatomaceae",
    "diatom centric": "Diatomaceae",
    "tintinnids - empty loricae": "Tintinnida",
    "tintinnids - full loricae": "Tintinnida",
    "Dinophysis": "Dinoflagellata",
    "Protoperidinium": "Dinoflagellata",
    "Ceratium": "Dinoflagellata",
    "Dinoflagellata": "Dinoflagellata",
    "Tripos": "Dinoflagellata",
    "Ornithocercus": "Dinoflagellata",
    "Radiozoa": "Radiozoa",
    "nassellaria<Radiozoa": "Radiozoa",
    "nauplii<Crustacea": "Nauplii",
    "Harpacticoida": "Cyclopoida",
    "Cyclopoida": "Cyclopoida",
    "veliger larvae": "Veliger Larvae",
    "Gastropoda<Mollusca": "Veliger Larvae",
    "Bivalvia<Mollusca": "Bivalvia",
}

def sample_date(sample):
    sample = str(sample)
    for pattern, date_format in (
        (r"(20\d{2})[/-](\d{2})[/-](\d{2})", "%Y%m%d"),
        (r"(20\d{6})", "%Y%m%d"),
        (r"(\d{2})[/-](\d{2})[/-](20\d{2})", "%d%m%Y"),
        (r"(\d{8})", "%d%m%Y"),
    ):
        match = re.search(pattern, sample)
        if not match:
            continue
        date_text = "".join(match.groups()) if len(match.groups()) > 1 else match.group(1)
        try:
            return datetime.strptime(date_text, date_format).date()
        except ValueError:
            continue
    return None

def sample_station(sample):
    sample = str(sample).lower()
    if "coastal" in sample or "reco 3" in sample or "reco_3" in sample or "reco3" in sample:
        return "coastal"
    if "off-shore" in sample or "offshore" in sample or "reco 1" in sample or "reco_1" in sample or "reco1" in sample:
        return "off shore"
    return "unknown"

def _prepare_ecotaxa_data(excel_path: str, sheet_name: str = "Sheet1"):
    if str(excel_path).lower().endswith('.tsv'):
        df = pd.read_csv(excel_path, sep='\t')
    elif str(excel_path).lower().endswith('.csv'):
        df = pd.read_csv(excel_path)
    else:
        df = pd.read_excel(excel_path, sheet_name=sheet_name)
        
    # Mapping columns if coming from typical EcoTaxa export
    if 'acq_id' in df.columns:
        df = df.rename(columns={'acq_id': 'replicate_id'})
    if 'sample_id' in df.columns:
        df = df.rename(columns={'sample_id': 'sampleid'})
        
    if 'object_annotation_category' in df.columns:
        df = df.rename(columns={'object_annotation_category': 'taxonid'})
    elif 'annotation_category' in df.columns:
        df = df.rename(columns={'annotation_category': 'taxonid'})
        
    if 'object_date' in df.columns:
        df = df.rename(columns={'object_date': 'date'})
        
    keep_cols = ["replicate_id", "taxonid"]
    if "sampleid" in df.columns:
        keep_cols.append("sampleid")
    if "date" in df.columns:
        keep_cols.append("date")
    if "station" in df.columns:
        keep_cols.append("station")
        
    if "count" not in df.columns and "Count" not in df.columns:
        df["count"] = 1
        keep_cols.append("count")
    else:
        count_col = "count" if "count" in df.columns else "Count"
        df = df.rename(columns={count_col: "count"})
        keep_cols.append("count")
        
    df = df[keep_cols].dropna(subset=["replicate_id", "taxonid"])
    
    df["replicate_id"] = df["replicate_id"].astype(str).str.strip()
    if "sampleid" in df.columns:
        df["sampleid"] = df["sampleid"].astype(str).str.strip()
    else:
        df["sampleid"] = df["replicate_id"]
        
    df["taxonid"] = df["taxonid"].astype(str).str.strip()
    df["taxonid"] = df["taxonid"].replace(TAXON_GROUPS)
    df = df[df["taxonid"] != "Crustacea"]
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0)
    
    # Utilize explicit date and station columns if present for maximum statistical accuracy
    if "date" in df.columns:
        df["Date_Obj"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True).dt.date
        df["Date_Obj"] = df["Date_Obj"].fillna(df["replicate_id"].apply(sample_date))
    else:
        df["Date_Obj"] = df["replicate_id"].apply(sample_date)
        
    if "station" in df.columns:
        df["Station"] = df["station"].apply(sample_station)
    else:
        df["Station"] = df["replicate_id"].apply(sample_station)
    
    counts = df.groupby(["replicate_id", "sampleid", "Date_Obj", "Station", "taxonid"], as_index=False)["count"].sum()
    
    wide = counts.pivot_table(
        index=["replicate_id", "sampleid", "Date_Obj", "Station"],
        columns="taxonid",
        values="count",
        aggfunc="sum",
        fill_value=0,
    ).reset_index()
    
    wide["Date"] = wide["Date_Obj"].apply(lambda x: x.strftime("%d.%m.%Y") if pd.notnull(x) else "Unknown")
    wide = wide.sort_values(by=["Date_Obj", "Station"])
    wide = wide.drop(columns=["Date_Obj"])
    
    target_cols = [c for c in wide.columns if c not in ["replicate_id", "sampleid", "Station", "Date"]]
    
    return wide, target_cols, "Station"

def robust_permdisp(dist_matrix, labels, permutations=999):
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
        if get_f_stat(permuted) >= f_obs: greater_eq += 1
    return f_obs, greater_eq / (permutations + 1)

def robust_permanova(df, group_col, target_cols, permutations=999, blocks_col=None, seed=42):
    if seed is not None: np.random.seed(seed)
    row_sums = df[target_cols].sum(axis=1)
    valid_data = df[row_sums > 0].copy()
    labels = np.asarray(valid_data[group_col].astype(str), dtype=object)
    counts = valid_data[target_cols].values
    blocks = np.asarray(valid_data[blocks_col].astype(str), dtype=object) if blocks_col and blocks_col in valid_data.columns else None
    unique_labels, labels_counts = np.unique(labels, return_counts=True)
    res = {'F': np.nan, 'p': np.nan, 'R2': np.nan, 'dispersion_p': np.nan, 'zeros_removed': len(df) - len(valid_data), 'warning': None}
    if len(unique_labels) < 2 or np.any(labels_counts < 2):
        res['warning'] = "Not enough groups or reps."
        return res
    try: dist_matrix = squareform(pdist(counts, metric='braycurtis'))
    except: res['warning'] = "Distance matrix failed."; return res
    SST = np.sum(dist_matrix**2) / (2*len(labels))
    def get_pseudo_F(lbls):
        SSW = sum([(np.sum(dist_matrix[np.ix_(np.where(lbls == g)[0], np.where(lbls == g)[0])]**2)/2)/len(np.where(lbls == g)[0]) for g in np.unique(lbls) if len(np.where(lbls == g)[0]) > 1])
        df1, df2 = len(unique_labels) - 1, len(lbls) - len(unique_labels)
        if SSW <= 0 or df2 <= 0: return 0.0, SST - SSW, SSW
        return ((SST - SSW) / df1) / (SSW / df2), SST - SSW, SSW
    F_obs, SSA, _ = get_pseudo_F(labels)
    greater_eq = 1 + sum(1 for _ in range(permutations) if get_pseudo_F(np.random.permutation(labels) if blocks is None else np.concatenate([np.random.permutation(labels[blocks == b]) for b in np.unique(blocks)]))[0] >= F_obs)
    res.update({'F': F_obs, 'p': greater_eq / (permutations + 1), 'R2': SSA / SST if SST > 0 else np.nan})
    _, res['dispersion_p'] = robust_permdisp(dist_matrix, labels, permutations)
    return res

if __name__ == "__main__":
    file_path = r"c:\Users\ofri2\OneDrive - Ruppin Students and Teachers\פרוייקט מחקר\combined_plankton_data.csv"
    sheet = 'Sheet1'
    logger.info(f"Testing data preparation on {file_path}")
    wide_df, target_cols, station_col = _prepare_ecotaxa_data(file_path, sheet)
    logger.info(f"Data prepared successfully. Shape: {wide_df.shape}, Taxa found: {len(target_cols)}")