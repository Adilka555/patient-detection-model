"""Load pose keypoints and build the person-label table from `data_tracked`.

Self-contained helpers used by `train_export_patients.ipynb`:
  - person_csv_to_kpts_df: parse one person's raw COCO keypoint CSV.
  - build_person_labels_table: one row per person track (patient vs other).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_TRACKED = ROOT / "data_tracked"

MIN_FRAMES_AFTER_CLEAN = 12
ZERO_TOL = 1e-6

# keypoints that must be valid (non-zero, in-frame) for a frame to count
CORE_KPS = [
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
    "left_ankle",
    "right_ankle",
]

COCO17 = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

TRIPLET_RE = re.compile(r"\(?\s*([0-9eE+\-\.]+)\s*,\s*([0-9eE+\-\.]+)(?:\s*,\s*([0-9eE+\-\.]+))?\s*\)?")
PAIR_RE = re.compile(r"\(([^,]+),\s*([^,)]+)\)")


def deriv_dir(sub: str) -> Path:
    return DATA_TRACKED / sub / "ses-01" / "derivatives"


def resolve_single_csv(deriv: Path) -> Optional[Path]:
    pre = deriv / "raw_coco_sequence_precleaned.csv"
    raw = deriv / "raw_coco_sequence.csv"
    if pre.exists():
        return pre
    if raw.exists():
        return raw
    return None


def list_person_tracks(deriv: Path) -> List[Tuple[int, Path]]:
    person_files = sorted(deriv.glob("raw_coco_sequence_precleaned_person_*.csv"))
    if not person_files:
        person_files = sorted(deriv.glob("raw_coco_sequence_person_*.csv"))
    if person_files:
        out: List[Tuple[int, Path]] = []
        for f in person_files:
            pid = int(f.stem.split("_")[-1])
            out.append((pid, f))
        return out
    single = resolve_single_csv(deriv)
    if single is not None:
        return [(1, single)]
    return []


def _frame_pose_key(row: pd.Series) -> Tuple[float, ...]:
    vals: List[float] = []
    for kp in COCO17:
        vals.extend([float(row[f"{kp}_x"]), float(row[f"{kp}_y"])])
    return tuple(vals)


def _frame_is_zero(row: pd.Series, *, tol: float = ZERO_TOL) -> bool:
    for kp in CORE_KPS:
        x = float(row[f"{kp}_x"])
        y = float(row[f"{kp}_y"])
        if not np.isfinite(x) or not np.isfinite(y):
            return True
        if abs(x) <= tol and abs(y) <= tol:
            return True
        if x < -tol or y < -tol or x > 1.0 + tol or y > 1.0 + tol:
            return True
    lsh_x, lsh_y = float(row["left_shoulder_x"]), float(row["left_shoulder_y"])
    rsh_x, rsh_y = float(row["right_shoulder_x"]), float(row["right_shoulder_y"])
    lhip_x, lhip_y = float(row["left_hip_x"]), float(row["left_hip_y"])
    rhip_x, rhip_y = float(row["right_hip_x"]), float(row["right_hip_y"])
    scale = np.hypot(0.5 * (lsh_x + rsh_x) - 0.5 * (lhip_x + rhip_x), 0.5 * (lsh_y + rsh_y) - 0.5 * (lhip_y + rhip_y))
    if not np.isfinite(scale) or scale < 0.02:
        return True
    return False


def filter_bad_frames(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Drop zero/invalid frames and consecutive frozen (duplicate) frames."""
    if df.empty:
        return df.copy(), {"n_raw": 0, "n_zero": 0, "n_frozen": 0, "n_kept": 0}

    stats = {"n_raw": len(df), "n_zero": 0, "n_frozen": 0, "n_kept": 0}
    keep_idx: List[int] = []
    prev_pose: Optional[Tuple[float, ...]] = None

    for idx, row in df.iterrows():
        if _frame_is_zero(row):
            stats["n_zero"] += 1
            continue
        pose = _frame_pose_key(row)
        if prev_pose is not None and pose == prev_pose:
            stats["n_frozen"] += 1
            continue
        keep_idx.append(int(idx))
        prev_pose = pose

    out = df.loc[keep_idx].copy().reset_index(drop=True)
    if "frame_idx" in out.columns:
        out["frame_idx"] = np.arange(len(out))
    stats["n_kept"] = len(out)
    return out, stats


def csv_to_kpts_df(csv_path: Path, *, video: str, clean: bool = True) -> pd.DataFrame:
    seq = pd.read_csv(csv_path)
    rows: List[Dict[str, object]] = []
    for frame_idx, (_, frame) in enumerate(seq.iterrows()):
        row: Dict[str, object] = {"video": video, "frame_idx": frame_idx}
        for kp in COCO17:
            cell = str(frame[kp]).strip().strip('"')
            m3 = TRIPLET_RE.match(cell)
            if m3:
                row[f"{kp}_x"] = float(m3.group(1))
                row[f"{kp}_y"] = float(m3.group(2))
                row[f"{kp}_p"] = float(m3.group(3) or 1.0)
                continue
            m2 = PAIR_RE.match(cell)
            if m2:
                row[f"{kp}_x"] = float(m2.group(1))
                row[f"{kp}_y"] = float(m2.group(2))
                row[f"{kp}_p"] = 1.0
        rows.append(row)
    df = pd.DataFrame(rows)
    if clean:
        df, _ = filter_bad_frames(df)
    return df


def person_csv_to_kpts_df(
    csv_path: Path,
    *,
    video: str,
    person_id: int,
    clean: bool = True,
) -> pd.DataFrame:
    df = csv_to_kpts_df(csv_path, video=video, clean=clean)
    df["person_id"] = person_id
    return df


def max_frozen_run(df: pd.DataFrame) -> int:
    pts = list(zip(df["nose_x"], df["nose_y"]))
    max_run = run = 1
    for i in range(1, len(pts)):
        if pts[i] == pts[i - 1]:
            run += 1
        else:
            max_run = max(max_run, run)
            run = 1
    return max(max_run, run)


def build_person_labels_table() -> pd.DataFrame:
    """
    Master table: one row per person-track in data_tracked.

    Columns explain who is patient vs other, and whether the track is used for
    one-class training or two-person evaluation.
    """
    participants = pd.read_csv(DATA_TRACKED / "participants.tsv", sep="\t")
    src_map = dict(zip(participants.participant_id, participants.source_video))
    dp = pd.read_csv(DATA_TRACKED / "doctor_patient.csv")
    dp_map = {r.SUBJ: str(r.patient_id) for _, r in dp.iterrows()}

    eval_subs: Set[str] = set()
    for sub in sorted(p.name for p in DATA_TRACKED.glob("sub-*") if p.is_dir()):
        if dp_map.get(sub) == "EXCLUDE":
            continue
        if len(list_person_tracks(deriv_dir(sub))) == 2:
            eval_subs.add(sub)

    rows: List[Dict[str, object]] = []
    for sub in sorted(p.name for p in DATA_TRACKED.glob("sub-*") if p.is_dir()):
        deriv = deriv_dir(sub)
        tracks = list_person_tracks(deriv)
        if not tracks:
            continue

        n_persons = len(tracks)
        patient_tag = dp_map.get(sub)
        source_video = src_map.get(sub)

        for person_id, csv_path in tracks:
            kpts_raw = csv_to_kpts_df(csv_path, video=sub, clean=False)
            kpts, clean_stats = filter_bad_frames(kpts_raw)
            n_frames_raw = clean_stats["n_raw"]
            n_frames = clean_stats["n_kept"]
            frozen = max_frozen_run(kpts) if n_frames else 0
            quality_ok = n_frames >= MIN_FRAMES_AFTER_CLEAN

            if patient_tag == "EXCLUDE":
                role = "excluded"
                is_patient = np.nan
                split = "excluded"
                label_source = "doctor_patient_exclude"
            elif n_persons == 1:
                role = "patient"
                is_patient = 1
                split = "train"
                label_source = "single_person"
            elif patient_tag is not None and patient_tag != "EXCLUDE":
                gt_pid = int(patient_tag)
                is_patient = 1 if person_id == gt_pid else 0
                role = "patient" if is_patient else "other"
                split = "eval" if sub in eval_subs else ("train" if is_patient else "unused")
                label_source = "doctor_patient"
            else:
                role = "unknown"
                is_patient = np.nan
                split = "unused"
                label_source = "none"

            rows.append(
                {
                    "sub": sub,
                    "source_video": source_video,
                    "person_id": person_id,
                    "role": role,
                    "is_patient": is_patient,
                    "n_persons_in_video": n_persons,
                    "label_source": label_source,
                    "kpts_csv": str(csv_path),
                    "n_frames_raw": n_frames_raw,
                    "n_frames": n_frames,
                    "n_zero_dropped": clean_stats["n_zero"],
                    "n_frozen_dropped": clean_stats["n_frozen"],
                    "max_frozen_run": frozen,
                    "quality_ok": quality_ok,
                    "split": split,
                }
            )

    return pd.DataFrame(rows)
