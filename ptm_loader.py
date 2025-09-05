#!/usr/bin/env python3
"""
Collect PTM sites from Dataset/* into a normalized table, filtered to
glutathionylated proteins and positions that are plausible for each PTM.

Output: reports/artifacts/ptm_sites.filtered.csv with columns:
  UniProt_ID, PTM, Residue, Position

Notes
- Attempts to auto-detect delimiter and key columns.
- Recognizes and filters by residue-letter rules per PTM when determinable.
- Restricts to UniProt IDs present in cleaned_glutathionylation_sites.csv
  and with a local AlphaFold structure present.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import re
import sys
from pathlib import Path as _Path
# Ensure project root is on sys.path for 'scripts' imports when executed directly
_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from scripts.pdb_utils import load_residue_letters


PTM_FILES = [
    "Acetylation",
    "Malonylation",
    "Methylation",
    "N-linked Glycosylation",
    "O-linked Glycosylation",
    "Phosphorylation",
    "Succinylation",
    "Ubiquitination",
]

PTM_ALLOWED_AA = {
    "Acetylation": {"K"},
    "Malonylation": {"K"},
    "Methylation": {"K", "R"},
    "N-linked Glycosylation": {"N"},
    "O-linked Glycosylation": {"S", "T"},
    "Phosphorylation": {"S", "T", "Y"},
    "Succinylation": {"K"},
    "Ubiquitination": {"K"},
}


def infer_uniprot_column(df: pd.DataFrame) -> str | None:
    cols = list(df.columns)
    cand = [
        c
        for c in cols
        if any(k in c.lower() for k in ["uniprot", "accession", "acc", "entry"])
    ]
    return cand[0] if cand else None


def infer_site_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    aa_col = None
    pos_col = None
    for c in df.columns:
        lc = c.lower()
        if aa_col is None and any(k in lc for k in ["aa", "res", "amino"]):
            aa_col = c
        if pos_col is None and any(k in lc for k in ["position", "site", "pos"]):
            pos_col = c
    return aa_col, pos_col


def parse_site_fields(site_val: str) -> tuple[str | None, int | None]:
    """Parse strings like 'K123', 'S 45', '123', return (AA?, pos)."""
    if site_val is None or (isinstance(site_val, float) and pd.isna(site_val)):
        return None, None
    s = str(site_val).strip()
    m = re.match(r"^([A-Za-z])\s*-?\s*(\d+)$", s)
    if m:
        return m.group(1).upper(), int(m.group(2))
    m = re.match(r"^(\d+)$", s)
    if m:
        return None, int(m.group(1))
    return None, None


def load_ptm_table(path: Path, ptm: str) -> pd.DataFrame:
    # Try headerless TSV with 6 columns (common format)
    try:
        df = pd.read_csv(path, sep="\t", header=None)
        if df.shape[1] >= 3:
            df = df.rename(columns={1: "UniProt_ID", 2: "Position", 3: "PTM", 5: "Peptide"})
    except Exception:
        df = pd.read_csv(path, sep=None, engine="python")
    # Fast path: headerless inferred columns present
    if {"UniProt_ID", "Position"}.issubset(df.columns):
        ucol = "UniProt_ID"
        aa_col = None
        pos_col = "Position"
        # PTM column may not match filename; override with provided ptm label
        df["PTM"] = ptm
    else:
        ucol = infer_uniprot_column(df)
        aa_col, pos_col = infer_site_columns(df)
    if ucol is None or pos_col is None:
        # Try fallback for common spellings
        for c in df.columns:
            if ucol is None and c.strip() in {"UniProt_ID", "UniProt", "ACC_ID"}:
                ucol = c
            if pos_col is None and c.strip() in {"Position", "Site"}:
                pos_col = c
    if ucol is None or pos_col is None:
        # Minimal fallback: look for any integer-like column for position
        for c in df.columns:
            try:
                if df[c].dropna().astype(int).shape[0] > 0 and pos_col is None:
                    pos_col = c
            except Exception:
                pass
    if ucol is None or pos_col is None:
        raise ValueError(f"Could not infer columns from {path}")

    rows = []
    for _, r in df.iterrows():
        uid = str(r[ucol]).strip()
        aa = None
        pos = None
        # Prefer explicit columns
        if aa_col and (aa_col in df.columns) and pd.notna(r.get(aa_col)):
            try:
                aa = str(r[aa_col]).strip().upper()[:1]
            except Exception:
                pass
        if pos_col and (pos_col in df.columns) and pd.notna(r.get(pos_col)):
            try:
                pos = int(r[pos_col])
            except Exception:
                aa2, pos2 = parse_site_fields(r[pos_col])
                aa = aa or aa2
                pos = pos2
        if pos is None and "Site" in df.columns:
            aa2, pos2 = parse_site_fields(r["Site"])
            aa = aa or aa2
            pos = pos2
        if pos is None:
            continue
        rows.append((uid, ptm, aa, pos))
    out = pd.DataFrame(rows, columns=["UniProt_ID", "PTM", "Residue", "Position"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Dataset", help="Dataset directory")
    ap.add_argument(
        "--glut-file",
        default="Dataset/cleaned_glutathionylation_sites.csv",
        help="CSV of glutathionylation sites (must include UniProt_ID)",
    )
    ap.add_argument(
        "--out",
        default="reports/artifacts/ptm_sites.filtered.csv",
        help="Output CSV path",
    )
    args = ap.parse_args()

    ds = Path(args.dataset)
    gout = pd.read_csv(args.glut_file)
    if "UniProt_ID" not in gout.columns:
        raise ValueError("Glutathionylation CSV must have UniProt_ID column")
    target_ids = set(gout["UniProt_ID"].astype(str).str.strip())

    # Restrict to proteins with local AlphaFold PDBs
    af_dir = Path("alphafold_structures")
    have_af = set(
        p.name.split("-")[1]
        for p in af_dir.glob("AF-*-F1-model_v4.pdb")
        if p.is_file()
    )
    targets = target_ids & have_af

    all_rows = []
    for fname in PTM_FILES:
        fpath = ds / fname
        if not fpath.exists():
            continue
        try:
            df = load_ptm_table(fpath, fname)
        except Exception as e:
            print(f"Skip {fname}: {e}")
            continue
        # Filter to target proteins
        df = df[df["UniProt_ID"].isin(targets)].copy()
        # If Residue is unknown, attempt to infer from local PDB residue names
        cache_letters: dict[str, dict[int, str]] = {}
        for uid in df["UniProt_ID"].unique():
            pdb_path = Path("alphafold_structures") / f"AF-{uid}-F1-model_v4.pdb"
            if pdb_path.exists():
                cache_letters[uid] = load_residue_letters(pdb_path)
        def infer_res(row):
            if pd.notna(row["Residue"]) and str(row["Residue"]).strip():
                return str(row["Residue"]).strip().upper()[:1]
            letters = cache_letters.get(row["UniProt_ID"], {})
            return letters.get(int(row["Position"]), None)
        df["Residue"] = df.apply(infer_res, axis=1)
        # Filter by allowed residues when determinable
        allowed = PTM_ALLOWED_AA.get(fname)
        if allowed is not None:
            df = df[(df["Residue"].isna()) | (df["Residue"].isin(allowed))]
        all_rows.append(df)

    if not all_rows:
        print("No PTM files parsed.")
        return 0
    out_df = pd.concat(all_rows, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    print(f"Wrote {len(out_df)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
