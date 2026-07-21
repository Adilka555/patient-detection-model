"""Load the trained torso model and predict on a keypoint CSV.

Input is a raw per-person keypoint CSV in the same format used for training
(COCO-17 columns with "(x, y, conf)" cells). We parse it, build the torso
features, and predict P(patient).

Run:  python predict_demo.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pose_data import person_csv_to_kpts_df

MODEL_PATH = Path("torso_patient_model.joblib")
CSV_PATH = Path("data_tracked/sub-010/ses-01/derivatives/raw_coco_sequence_person_1.csv")
P_MIN = 0.3  # min keypoint confidence for a frame to count


def torso_features(kpts: pd.DataFrame) -> dict:
    """Turn parsed keypoints into the 12 torso features the model was trained on."""
    def xyp(name):
        return (kpts[f"{name}_x"].to_numpy(float),
                kpts[f"{name}_y"].to_numpy(float),
                kpts[f"{name}_p"].to_numpy(float))

    lsh_x, lsh_y, lsh_p = xyp("left_shoulder")
    rsh_x, rsh_y, rsh_p = xyp("right_shoulder")
    lhip_x, lhip_y, lhip_p = xyp("left_hip")
    rhip_x, rhip_y, rhip_p = xyp("right_hip")
    nose_x, nose_y, _ = xyp("nose")

    sh_x, sh_y = 0.5 * (lsh_x + rsh_x), 0.5 * (lsh_y + rsh_y)
    hip_x, hip_y = 0.5 * (lhip_x + rhip_x), 0.5 * (lhip_y + rhip_y)

    # normalize by torso size so features don't depend on distance to camera
    scale = np.sqrt((sh_x - hip_x) ** 2 + (sh_y - hip_y) ** 2)
    scale = np.where(scale > 1e-6, scale, np.nan)

    # keep frames where all four shoulder/hip points are confident
    g = (lsh_p >= P_MIN) & (rsh_p >= P_MIN) & (lhip_p >= P_MIN) & (rhip_p >= P_MIN) & np.isfinite(scale)

    sh_w = np.abs(lsh_x - rsh_x) / scale                                          # shoulder width
    hip_w = np.abs(lhip_x - rhip_x) / scale                                       # hip width
    sh_ang = np.degrees(np.arctan2(np.abs(lsh_y - rsh_y), np.abs(lsh_x - rsh_x) + 1e-6))  # shoulder tilt
    torso_h = (sh_y - hip_y) / scale                                              # torso height
    nose_off = (nose_x - sh_x) / scale                                            # nose offset

    return {
        "sh_w_med": np.nanmedian(sh_w[g]),
        "sh_w_std": np.nanstd(sh_w[g]),
        "hip_w_med": np.nanmedian(hip_w[g]),
        "hip_w_std": np.nanstd(hip_w[g]),
        "sh_ang_med": np.nanmedian(sh_ang[g]),
        "torso_h_med": np.nanmedian(torso_h[g]),
        "nose_off_med": np.nanmedian(nose_off[g]),
        "lsh_x_med": np.nanmedian(lsh_x[g]),
        "rsh_x_med": np.nanmedian(rsh_x[g]),
        "sh_y_med": np.nanmedian(sh_y[g]),
        "hip_y_med": np.nanmedian(hip_y[g]),
        "sh_hip_ratio": np.nanmedian(sh_w[g] / (hip_w[g] + 1e-6)),
    }


def main():
    bundle = joblib.load(MODEL_PATH)
    model, feature_cols = bundle["model"], bundle["feature_cols"]

    kpts = person_csv_to_kpts_df(CSV_PATH, video=CSV_PATH.stem, person_id=1)  # parse like training
    feats = torso_features(kpts)                                             # generate features
    X = np.array([[feats[c] for c in feature_cols]])                         # order columns like training

    prob = float(model.predict_proba(X)[0, 1])                              # P(patient)
    print("features:", {k: round(float(v), 3) for k, v in feats.items()})
    print(f"P(patient) = {prob:.3f} -> {'patient' if prob >= 0.5 else 'other'}")


if __name__ == "__main__":
    main()
