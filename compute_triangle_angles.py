#!/usr/bin/env python3
"""
Compute angles between C-alpha vectors for residue triplets per row in Dataset/dataset_spatial.csv.

Default behavior: for each row, treat the glutathionylation site as the vertex and
compute the angle at that vertex formed by vectors to every unordered pair of other PTM sites.

Inputs:
- dataset CSV with columns: 'UniProt_ID', 'Glutathionylation_site', and multiple '*_sites' columns
  containing semicolon-separated residue indices.
- AlphaFold PDBs in alphafold_structures/ named 'AF-<UniProt>-F1-model_v4.pdb'.

Output:
- CSV with one row per angle computed: UniProt_ID, glut_site, site1_type, site1, site2_type, site2, angle_deg.

Usage:
  python scripts/compute_triangle_angles.py \
    --dataset Dataset/dataset_spatial.csv \
    --structures alphafold_structures \
    --out reports/triangle_angles_at_glut.csv

Notes:
- Only C-alpha ('CA') atoms are used.
- Rows with fewer than two other PTM sites (besides the glutathionylation site) are skipped.
- Residues missing in the PDB are skipped; angles require all three residues to exist.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from Bio.PDB import PDBParser
except Exception as e:  # pragma: no cover
    raise SystemExit(
        "Biopython is required. Install with `pip install biopython` and rerun."
    )


PTM_SUFFIX = "_sites"
GLUT_COL = "Glutathionylation_site"
UNIPROT_COL = "UniProt_ID"


def parse_site_list(val: object) -> List[int]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return []
    if isinstance(val, (int, np.integer)):
        return [int(val)]
    s = str(val).strip()
    if not s:
        return []
    parts = [p.strip() for p in s.split(";") if p.strip()]
    out: List[int] = []
    for p in parts:
        try:
            out.append(int(p))
        except ValueError:
            # silently skip non-integer tokens
            continue
    return out


def unit_vector(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n == 0:
        return v
    return v / n


def angle_between(u: np.ndarray, v: np.ndarray) -> float:
    """Angle in degrees between vectors u and v."""
    uu = unit_vector(u)
    vv = unit_vector(v)
    dot = float(np.clip(np.dot(uu, vv), -1.0, 1.0))
    return math.degrees(math.acos(dot))


@dataclass
class AngleRecord:
    uniprot: str
    glut_site: int
    site1_type: str
    site1: int
    site2_type: str
    site2: int
    angle_deg: float

    def as_row(self) -> Dict[str, object]:
        return {
            "UniProt_ID": self.uniprot,
            "Glutathionylation_site": self.glut_site,
            "site1_type": self.site1_type,
            "site1": self.site1,
            "site2_type": self.site2_type,
            "site2": self.site2,
            "angle_deg": self.angle_deg,
        }


def load_ca_coords(pdb_path: Path) -> Dict[int, np.ndarray]:
    parser = PDBParser(QUIET=True)
    struc = parser.get_structure("af", str(pdb_path))
    # AlphaFold models generally have a single model and chain; take first chain with residues
    for model in struc:
        for chain in model:
            coords: Dict[int, np.ndarray] = {}
            for res in chain:
                if not res.has_id("CA"):
                    continue
                resseq = res.id[1]  # (hetflag, resseq, icode)
                coords[resseq] = res["CA"].coord.astype(float)
            if coords:
                return coords
    return {}


def compute_angles_for_row(
    row: pd.Series, ca_coords: Dict[int, np.ndarray], ptm_cols: Sequence[str]
) -> List[AngleRecord]:
    uniprot = str(row[UNIPROT_COL]).strip()
    glut_site = int(row[GLUT_COL])
    if glut_site not in ca_coords:
        return []

    # Collect other PTM sites as (type, site)
    sites: List[Tuple[str, int]] = []
    for col in ptm_cols:
        for pos in parse_site_list(row.get(col)):
            if pos == glut_site:
                continue
            sites.append((col.replace(PTM_SUFFIX, ""), int(pos)))

    # Deduplicate by site number while preserving first seen type
    seen = set()
    dedup_sites: List[Tuple[str, int]] = []
    for t, s in sites:
        if s in seen:
            continue
        seen.add(s)
        dedup_sites.append((t, s))

    # Need at least two other sites to form an angle at the glut site
    if len(dedup_sites) < 2:
        return []

    g = ca_coords[glut_site]
    out: List[AngleRecord] = []
    for i in range(len(dedup_sites)):
        t1, s1 = dedup_sites[i]
        p1 = ca_coords.get(s1)
        if p1 is None:
            continue
        for j in range(i + 1, len(dedup_sites)):
            t2, s2 = dedup_sites[j]
            p2 = ca_coords.get(s2)
            if p2 is None:
                continue
            v1 = p1 - g
            v2 = p2 - g
            # skip degenerate cases
            if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
                continue
            ang = angle_between(v1, v2)
            out.append(
                AngleRecord(
                    uniprot=uniprot,
                    glut_site=glut_site,
                    site1_type=t1,
                    site1=s1,
                    site2_type=t2,
                    site2=s2,
                    angle_deg=ang,
                )
            )
    return out


def main():
    ap = argparse.ArgumentParser(description="Compute triangle angles at glutathionylation site using C-alpha coordinates.")
    ap.add_argument("--dataset", default="Dataset/dataset_spatial.csv", help="Input dataset CSV path")
    ap.add_argument("--structures", default="alphafold_structures", help="Directory with AlphaFold PDBs")
    ap.add_argument("--out", default="reports/triangle_angles_at_glut.csv", help="Output CSV path")
    args = ap.parse_args()

    dataset_path = Path(args.dataset)
    struct_dir = Path(args.structures)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_path)
    ptm_cols = [c for c in df.columns if c.endswith(PTM_SUFFIX) and c != GLUT_COL]

    records: List[AngleRecord] = []
    missing_structs = 0
    for idx, row in df.iterrows():
        uniprot = str(row[UNIPROT_COL]).strip()
        pdb_path = struct_dir / f"AF-{uniprot}-F1-model_v4.pdb"
        if not pdb_path.exists():
            missing_structs += 1
            continue
        ca_coords = load_ca_coords(pdb_path)
        if not ca_coords:
            continue
        recs = compute_angles_for_row(row, ca_coords, ptm_cols)
        records.extend(recs)

    if not records:
        print("No angles computed; check inputs.")
        return

    out_df = pd.DataFrame([r.as_row() for r in records])
    out_df.sort_values(["UniProt_ID", "Glutathionylation_site", "site1", "site2"], inplace=True)
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {len(out_df)} angles to {out_path}")
    if missing_structs:
        print(f"Note: {missing_structs} rows skipped due to missing PDB structures.")


if __name__ == "__main__":
    main()

