# Patient detection model

Given a clinical gait video with **two people** (a patient and a doctor/assistant),
decide which of the two tracked skeletons is the **patient**.

Input is COCO-17 pose keypoints per person track (one CSV per person).
The dataset is small: **~20 two-person videos**.

## What we tried

We went from a generic anomaly detector to a tiny, interpretable model.

| # | Approach | Idea | Accuracy (20 videos) |
|---|----------|------|----------------------|
| 1 | Isolation Forest | Train a one-class model on patient gait windows, pick the person with the lower anomaly score | **~20%** (4/20) |
| 2 | Shoulder-width rule | The patient faces the camera (wide shoulders); the doctor stands in profile (narrow shoulders). Pick the wider person | **100%** (20/20) |
| 3 | Logistic regression on torso features | Learn patient vs. other from engineered shoulder/hip features | **90%** LOOCV (18/20), 95% in-sample |

### 1. Isolation Forest (gait) — didn't work
We built sliding-window gait features (ankle/wrist motion, hip speed, cadence) and
trained an `IsolationForest` on patient-only tracks, then picked the less anomalous
person per video. On such a small set it landed at **~20%** — worse than chance —
because both people have similar, noisy gait signals.

### 2. Shoulder-width comparison — surprisingly strong
Simple observation: the **patient walks toward the camera** (both shoulders visible,
wide) while the **doctor is filmed in profile** (shoulders overlap, narrow). Comparing
the median normalized shoulder width of the two people and picking the wider one gives
**100%** on these 20 videos. It's a hand rule, though — no learning, no probabilities,
and it will break whenever that filming convention doesn't hold.

### 3. Logistic regression on shoulder/hip coordinates — the saved model
To turn the intuition into a proper, generalizable model we engineered features from
the shoulder/hip keypoints and trained `StandardScaler` + `LogisticRegression`.
Evaluated honestly with **leave-one-video-out** CV it reaches **90%** (18/20), and it
outputs a calibrated `P(patient)` per person instead of a hard rule. This is the model
saved in `torso_patient_model.joblib`.

## Engineered features

All features are computed per person track, on frames where the shoulder/hip keypoints
are confident (p ≥ 0.3), and **normalized by torso scale** (shoulder-center to
hip-center distance) so they don't depend on the person's size or distance to camera:

| Feature | Meaning |
|---------|---------|
| `sh_w_med`, `sh_w_std` | Shoulder width — median and stability |
| `hip_w_med`, `hip_w_std` | Hip width — median and stability |
| `sh_ang_med` | Shoulder-line tilt angle |
| `torso_h_med` | Torso height (shoulder-to-hip) |
| `nose_off_med` | Nose offset from the shoulder midpoint |
| `lsh_x_med`, `rsh_x_med` | Left / right shoulder x position |
| `sh_y_med`, `hip_y_med` | Shoulder / hip y position |
| `sh_hip_ratio` | Shoulder width / hip width |

Shoulder width dominates (front-facing vs. profile), the rest add robustness.

## Repository contents

- `train_export_patients.ipynb` — train the model, evaluate with LOOCV, save it, and
  export the predicted patient's keypoints to one CSV per video.
- `torso_patient_model.joblib` — the trained pipeline (`{"model", "feature_cols"}`).

> The notebook relies on helper functions (feature extraction, keypoint parsing) that
> are not included here yet. Patient keypoint data is **not** part of this repo.

## Prediction rule

Score both people, output `P(patient)` for each, and pick the higher one as the patient.
