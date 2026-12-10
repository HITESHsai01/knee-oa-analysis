# Knee Osteoarthritis (OA) Severity Analysis

Deep learning classification and explainability pipeline for grading knee X-ray images according to the **Kellgren–Lawrence (KL) severity scale** (Grades `0`–`4`), complete with Grad-CAM visualizations and a Streamlit web application for single-image inference and PDF report generation.

## Severity Grades

| Grade | Label | Description |
| --- | --- | --- |
| `0` | Healthy | No radiographic features of osteoarthritis |
| `1` | Doubtful | Doubtful joint space narrowing and possible osteophytic lipping |
| `2` | Minimal | Definite osteophytes and possible joint space narrowing |
| `3` | Moderate | Moderate multiple osteophytes, definite joint space narrowing, some sclerosis |
| `4` | Severe | Large osteophytes, marked joint space narrowing, severe sclerosis |

## Project Structure

```text
├── app/
│   ├── .streamlit/config.toml   # Streamlit theme/server configuration
│   └── app.py                   # Streamlit UI with Grad-CAM & PDF report export
├── assets/                      # Sample X-rays, confusion matrices, and charts
├── dataset/                     # Train / val / test / auto_test image folders (ignored in git)
├── src/
│   ├── 01_data_preparation.ipynb
│   ├── 02_model_xception.ipynb
│   ├── 02_model_resnet50.ipynb
│   ├── 02_model_inception_resnet_v2.ipynb
│   ├── 02_ensemble_models.ipynb
│   ├── 03_best_model_on_test_xception.ipynb
│   └── models/                  # Trained model weights (*.hdf5 ignored in git)
└── requirements.txt
```

## Dataset Split

Images are organized into subdirectories `0`–`4` under `dataset/`:

- **Train:** `5,778` images (Grade 0: 2,286 | Grade 1: 1,046 | Grade 2: 1,516 | Grade 3: 757 | Grade 4: 173)
- **Validation:** `826` images (Grade 0: 328 | Grade 1: 153 | Grade 2: 212 | Grade 3: 106 | Grade 4: 27)
- **Test:** `1,656` images (Grade 0: 639 | Grade 1: 296 | Grade 2: 447 | Grade 3: 223 | Grade 4: 51)
- **Auto Test:** `1,526` images (Grade 0: 604 | Grade 1: 275 | Grade 2: 403 | Grade 3: 200 | Grade 4: 44)

## Model Performance

### Deployed Xception Model (`src/models/model_Xception_ft.hdf5`)

| Split | Images | Accuracy | Balanced Accuracy | Loss | Macro F1 |
| --- | --- | --- | --- | --- | --- |
| Validation | 826 | 59.44% | 67.00% | 0.9326 | 0.63 |
| Test | 1,656 | 61.65% | 67.10% | 0.8618 | 0.6330 |
| Auto Test | 1,526 | 63.37% | 69.78% | 0.8371 | 0.6591 |

### Validation & Ensemble Comparison

- **ResNet50** (Validation): `61.50%` accuracy, `65%` balanced accuracy
- **InceptionResNetV2** (Validation): `60.65%` accuracy, `64%` balanced accuracy
- **Ensemble (`ensemble_f1` — Xception + ResNet50 + InceptionResNetV2)**:
  - Validation: `64.29%` accuracy, `68.70%` balanced accuracy
  - Test (`1,656` images): `68.72%` accuracy, `71.43%` balanced accuracy, `0.70` macro F1

## Setup & Usage

1. **Install dependencies** (project targets TensorFlow `2.10.0`):
   ```bash
   pip install -r requirements.txt
   ```

2. **Place model weights:**
   Ensure the trained Xception weights are saved at `src/models/model_Xception_ft.hdf5` (model files and `dataset/` are excluded from Git via `.gitignore`).

3. **Run the Streamlit app** (from inside the `app/` directory so relative model paths resolve):
   ```bash
   cd app
   streamlit run app.py
   ```
   Upload a knee X-ray image (`.jpg`, `.jpeg`, `.png`) to get the predicted KL severity grade, class probability distribution chart, Grad-CAM heatmap overlay, and a downloadable `report.pdf`.
