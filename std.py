import io
import warnings
from typing import List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Biochemistry Analytics Board",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🧬 Advanced Biochemistry Data Analysis & Visualization Board")
st.caption("Paste DNA/RNA/Protein sequences or upload omics data for instant analytics")

# ----------------------------
# Constants & Helpers
# ----------------------------
DNA_ALPHABET = set("ACGTN")
RNA_ALPHABET = set("ACGUN")
PROTEIN_ALPHABET = set("ACDEFGHIKLMNPQRSTVWYBXZJUO")

AA_GROUPS = {
    "Hydrophobic": set("AILMFWVPGC"),
    "Polar": set("STNQY"),
    "Acidic": set("DE"),
    "Basic": set("KRH"),
    "Special": set("CU"),
}

HYDROPATHY_KYTE_DOOLITTLE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

AA_MW = {
    "A": 89.09, "R": 174.20, "N": 132.12, "D": 133.10, "C": 121.15,
    "Q": 146.15, "E": 147.13, "G": 75.07, "H": 155.16, "I": 131.17,
    "L": 131.17, "K": 146.19, "M": 149.21, "F": 165.19, "P": 115.13,
    "S": 105.09, "T": 119.12, "W": 204.23, "Y": 181.19, "V": 117.15,
}

def safe_upper(s: str) -> str:
    return "" if s is None else str(s).strip().upper().replace(" ", "").replace("\n", "")

def clean_fasta(text: str) -> List[str]:
    """Extract sequences from FASTA or raw text"""
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    seqs = []
    current = []
    for line in lines:
        if line.startswith(">"):
            if current:
                seqs.append("".join(current).upper())
                current = []
        else:
            current.append("".join(ch for ch in line.upper() if ch.isalpha()))
    if current:
        seqs.append("".join(current).upper())
    if not seqs and lines:
        seqs = ["".join(ch for ch in "".join(lines).upper() if ch.isalpha())]
    return [s for s in seqs if s]

def detect_sequence_type(seq: str) -> str:
    s = safe_upper(seq)
    if not s:
        return "unknown"
    chars = set(s)
    if chars <= DNA_ALPHABET:
        return "dna"
    if chars <= RNA_ALPHABET:
        return "rna"
    if chars <= PROTEIN_ALPHABET:
        return "protein"
    return "mixed"

def gc_content(seq: str) -> float:
    s = safe_upper(seq)
    if not s: return np.nan
    gc = sum(1 for c in s if c in {"G", "C"})
    return 100.0 * gc / len(s)

def at_content(seq: str) -> float:
    s = safe_upper(seq)
    if not s: return np.nan
    at = sum(1 for c in s if c in {"A", "T", "U"})
    return 100.0 * at / len(s)

def molecular_weight_estimate(seq: str, seq_type: str) -> float:
    s = safe_upper(seq)
    if not s: return np.nan
    if seq_type == "protein":
        return sum(AA_MW.get(c, 0.0) for c in s) - (len(s) - 1) * 18.015
    if seq_type in {"dna", "rna"}:
        base_mw = {"A": 313.21, "C": 289.18, "G": 329.21, "T": 304.20, "U": 290.17, "N": 0.0}
        return sum(base_mw.get(c, 0.0) for c in s) - (len(s) - 1) * 18.015
    return np.nan

def mean_hydropathy(seq: str) -> float:
    s = safe_upper(seq)
    vals = [HYDROPATHY_KYTE_DOOLITTLE.get(c) for c in s if c in HYDROPATHY_KYTE_DOOLITTLE]
    return float(np.mean(vals)) if vals else np.nan

def longest_repeat_run(seq: str) -> int:
    s = safe_upper(seq)
    if not s: return 0
    best = cur = 1
    for i in range(1, len(s)):
        if s[i] == s[i - 1]:
            cur += 1
        else:
            best = max(best, cur)
            cur = 1
    return max(best, cur)

def sequence_composition(seq: str) -> pd.DataFrame:
    s = safe_upper(seq)
    if not s: return pd.DataFrame(columns=["symbol", "count", "percent"])
    counts = pd.Series(list(s)).value_counts().sort_index()
    df = counts.rename_axis("symbol").reset_index(name="count")
    df["percent"] = 100 * df["count"] / df["count"].sum()
    return df

def create_kmer_counts(seq: str, k: int = 2, top_n: int = 20) -> pd.DataFrame:
    s = safe_upper(seq)
    if len(s) < k or k <= 0:
        return pd.DataFrame(columns=["kmer", "count"])
    counts = {}
    for i in range(len(s) - k + 1):
        kmer = s[i:i + k]
        counts[kmer] = counts.get(kmer, 0) + 1
    df = pd.DataFrame(sorted(counts.items(), key=lambda x: x[1], reverse=True), columns=["kmer", "count"])
    return df.head(top_n)

def calc_metrics(seq: str) -> dict:
    seq_type = detect_sequence_type(seq)
    s = safe_upper(seq)
    n = len(s)
    if n == 0: return {}

    basic = {
        "Sequence type": seq_type,
        "Length": n,
        "GC content (%)": round(gc_content(s), 2),
        "AT/U content (%)": round(at_content(s), 2),
        "Molecular weight (Da)": round(molecular_weight_estimate(s, seq_type), 2),
        "Longest repeat run": longest_repeat_run(s),
        "Unique symbols": len(set(s)),
        "Complexity": round(len(set(s)) / n, 3),
    }

    if seq_type == "protein":
        basic.update({
            "Mean hydropathy": round(mean_hydropathy(s), 3),
            "Net charge proxy": sum(c in "KRH" for c in s) - sum(c in "DE" for c in s),
            "Aromatic (%)": round(100.0 * sum(c in "FYW" for c in s) / n, 2),
            "Positively charged (%)": round(100.0 * sum(c in "KRH" for c in s) / n, 2),
            "Negatively charged (%)": round(100.0 * sum(c in "DE" for c in s) / n, 2),
        })
    return basic

# ----------------------------
# Sidebar
# ----------------------------
st.sidebar.header("Data inputs")

input_mode = st.sidebar.radio("Input method", ["Paste Sequence", "Upload File"])

df = None
sequences = []

if input_mode == "Paste Sequence":
    seq_input = st.sidebar.text_area(
        "Paste DNA/RNA/Protein sequence",
        placeholder=">seq1\nATGCGATCGTAGCTAG\nor just raw sequence",
        height=200,
    )
    if seq_input:
        sequences = clean_fasta(seq_input)
else:
    file = st.sidebar.file_uploader("Upload CSV/TSV/XLSX/FASTA/TXT", type=["csv", "tsv", "txt", "xlsx", "fasta", "fa"])
    sep = st.sidebar.selectbox("Delimiter for text files", [",", "\t", ";", "|"])

    if file is not None:
        try:
            if file.name.endswith((".fasta", ".fa", ".txt")):
                raw = file.getvalue().decode("utf-8", errors="ignore")
                sequences = clean_fasta(raw)
            elif file.name.endswith(".xlsx"):
                df = pd.read_excel(file)
            else:
                raw = file.getvalue().decode("utf-8", errors="ignore")
                df = pd.read_csv(io.StringIO(raw), sep=sep)
            st.sidebar.success(f"Loaded {len(sequences) if sequences else len(df)} entries")
        except Exception as e:
            st.sidebar.error(f"Could not read file: {e}")

st.sidebar.markdown("---")
st.sidebar.subheader("Analysis options")
kmer_k = st.sidebar.slider("K-mer size", 1, 6, 2)
top_n = st.sidebar.slider("Top N k-mers", 5, 50, 20)

# ----------------------------
# Main Analysis
# ----------------------------
if sequences:
    st.subheader(f"Sequence Analysis: {len(sequences)} sequence(s)")

    if len(sequences) == 1:
        seq = sequences[0]
        metrics = calc_metrics(seq)

        # Metrics cards
        cols = st.columns(4)
        cols[0].metric("Type", metrics["Sequence type"].upper())
        cols[1].metric("Length", f"{metrics['Length']} bp")
        cols[2].metric("GC Content", f"{metrics['GC content (%)']}%")
        cols[3].metric("MW", f"{metrics['Molecular weight (Da)']:.0f} Da")

        tab1, tab2, tab3, tab4 = st.tabs(["Summary", "Composition", "K-mers", "Sequence"])

        with tab1:
            st.dataframe(pd.DataFrame(metrics.items(), columns=["Metric", "Value"]), use_container_width=True)

        with tab2:
            comp_df = sequence_composition(seq)
            fig = px.bar(comp_df, x="symbol", y="percent", title="Base/Residue Composition %")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(comp_df, use_container_width=True)

        with tab3:
            kmer_df = create_kmer_counts(seq, k=kmer_k, top_n=top_n)
            fig = px.bar(kmer_df, x="kmer", y="count", title=f"Top {top_n} {kmer_k}-mers")
            st.plotly_chart(fig, use_container_width=True)

        with tab4:
            st.code(seq[:1000] + ("..." if len(seq) > 1000 else ""), language=None)

    else:
        # Multi-sequence summary
        all_metrics = [calc_metrics(s) for s in sequences]
        metrics_df = pd.DataFrame(all_metrics)
        metrics_df.insert(0, "ID", [f"seq_{i+1}" for i in range(len(sequences))])

        st.dataframe(metrics_df, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(metrics_df, x="Length", title="Length Distribution")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            if "GC content (%)" in metrics_df.columns:
                fig = px.histogram(metrics_df, x="GC content (%)", title="GC Content Distribution")
                st.plotly_chart(fig, use_container_width=True)

        csv = metrics_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download Metrics CSV", csv, "sequence_metrics.csv", "text/csv")

elif df is not None:
    st.subheader("Omics Data Analysis")
    st.dataframe(df.head(500), use_container_width=True)

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) >= 2:
        tab1, tab2 = st.tabs(["PCA", "Correlation"])
        with tab1:
            X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[num_cols]))
            pca = PCA(n_components=2)
            coords = pca.fit_transform(X)
            pca_df = pd.DataFrame(coords, columns=["PC1", "PC2"])
            fig = px.scatter(pca_df, x="PC1", y="PC2", title=f"PCA - {pca.explained_variance_ratio_.sum():.1%} variance")
            st.plotly_chart(fig, use_container_width=True)
        with tab2:
            corr = df[num_cols].corr()
            fig = px.imshow(corr, text_auto=".2f", title="Correlation Matrix")
            st.plotly_chart(fig, use_container_width=True)

else:
    st.info("👈 Paste a sequence or upload a file to start analysis")
    with st.expander("Example sequences"):
        st.code(">DNA_example\nATGCGTACGTTAGCTAGCTAGCTA\n\n>Protein_example\nMVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR", language=None)
