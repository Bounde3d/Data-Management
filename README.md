

## 📌 Project Overview

This repository provides a reproducible Python data engineering and privacy verification pipeline designed to evaluate the privacy-utility trade-off in video surveillance data. Using the **Market-1501** dataset (32,668 images, 1,501 identities across 6 camera views), the pipeline:

1. **Sanitises and Indexes Data**: Extracts pedestrian metadata (`PID`, `Camera ID`, `Sequence ID`, `Frame ID`), removes distractor/junk frames, and calculates SHA-256 integrity checksums.
2. **Applies Visual Anonymisation**: Obfuscates facial regions using upper 25% ROI Gaussian blurring ($31 \times 31$ kernel, $\sigma = 15.0$).
3. **Evaluates Cross-Camera Re-ID Utility vs. Privacy**: Extracts 512-dimensional $L_2$-normalized feature embeddings via a ResNet-50 / OSNet backbone and computes Cosine distance metrics for **Rank-1 Accuracy**, **mAP**, and **Residual Identity Leakage Rate**.
4. **Logs Compliance Audit Records**: Automatically writes structured audit trails into both an **SQLite Database** (`.db`) and **CSV files** (`.csv`) to prove compliance with **GDPR** (Articles 5, 6, 25, 32) and **Malaysia's PDPA** (Sections 6, 9).

---

## 🛠️ System Requirements & Environment Setup

### Prerequisites
* **Python**: Version 3.9 or higher (Python 3.10 / 3.11 / 3.12 supported)
* **Hardware**: CPU (Supported) or NVIDIA GPU with CUDA acceleration (Recommended for faster feature extraction)

### Installation

1. **Clone or Download Repository**:
   Ensure `market1501_pipeline.py` and this `README.md` are in your working project folder.

2. **Create and Activate Virtual Environment**:
   ```bash
   # On macOS / Linux:
   python3 -m venv venv
   source venv/bin/activate

   # On Windows (PowerShell / Command Prompt):
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install torch torchvision opencv-python pandas numpy pillow
   ```

---

## 📁 Dataset Folder Setup

Extract the **Market-1501** dataset (`Market-1501-v15.09.15.zip`) so that the `query/` and `bounding_box_test/` image folders are located directly inside `./market1501/`:

```text
project_root/
├── market1501_pipeline.py       # Main pipeline script
├── README.md                    # Setup and execution guide
└── market1501/                  # Market-1501 dataset directory
    ├── query/                   # Query images (e.g. 0001_c1s1_000151_00.jpg)
    ├── bounding_box_test/       # Gallery images (e.g. 0001_c2s1_000376_00.jpg)
    └── bounding_box_train/      # Training set (optional)
```

> ⚡ **Dry-Run Mode**: If `./market1501/` is empty or not yet unzipped, the pipeline automatically runs a **demonstration dry-run** on synthetic sample splits to verify your environment without throwing errors.

---

## 🚀 Running the Pipeline

Run the main execution script from your terminal:

```bash
python market1501_pipeline.py
```

### Execution Steps
When executed, the pipeline performs the following 4 stages automatically:
- **Step 1/4**: Parses filenames, filters junk (`-1`, `0000`), computes SHA-256 hashes, and populates the registry.
- **Step 2/4**: Batch processes images, applying upper-quadrant Gaussian facial obfuscation.
- **Step 3/4**: Extracts feature vectors and computes cross-camera Cosine distance evaluation matrices.
- **Step 4/4**: Writes final evaluation metrics and statutory compliance logs to output storage.

---

## 📊 Pipeline Output Artifacts

All processed images and audit logs are saved to `./output_results/`:

```text
output_results/
├── anonymised_images/           # Directory containing face-blurred images
├── market1501_audit.db          # SQLite Audit Database (Tables: image_registry, evaluation_metrics)
├── image_registry.csv           # CSV Export of metadata & SHA-256 checksums
└── evaluation_metrics.csv       # CSV Export of Rank-1, mAP, and Leakage Rate metrics
```

---

## 🔍 Inspecting Audit Logs (Python Example)

You can query the SQLite database or load the exported CSV files in Python:

```python
import pandas as pd
import sqlite3

# Option A: Read directly from exported CSV files
df_registry = pd.read_csv("./output_results/image_registry.csv")
df_metrics = pd.read_csv("./output_results/evaluation_metrics.csv")

print("--- Image Registry Sample ---")
print(df_registry.head())

print("\n--- Evaluation Metrics Log ---")
print(df_metrics)

# Option B: Query the SQLite Audit Database
conn = sqlite3.connect("./output_results/market1501_audit.db")
df_db = pd.read_sql_query("SELECT * FROM evaluation_metrics;", conn)
conn.close()
```

---
