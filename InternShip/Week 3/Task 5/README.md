# Module 6 — Customer Segmentation

This package contains one ready-to-run Jupyter notebook for all 18 Module 6 tasks.

## Project structure

```text
Module_6_Customer_Segmentation/
├── 01_Data/
│   └── customer_personality_cleaned.csv      <- you copy this here
├── 02_Notebook/
│   └── customer_segmentation_module6.ipynb
├── 03_Reports/                               <- generated automatically
├── 04_Visualizations/                        <- generated automatically
├── 05_Models/                                <- generated automatically
├── 06_Output/                                <- generated automatically
├── 07_Presentation/                          <- put final PPTX here
├── README.md
└── requirements.txt
```

## Exactly what to do

1. Extract this project folder.
2. Copy your final Module 5 file named `customer_personality_cleaned.csv` into `01_Data`.
3. Open the extracted folder in VS Code.
4. Open a terminal in VS Code and create a virtual environment:

   **Windows PowerShell**

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

   If PowerShell blocks activation, use Command Prompt:

   ```bat
   py -3.12 -m venv .venv
   .venv\Scripts\activate.bat
   python -m pip install -r requirements.txt
   ```

5. Install the VS Code **Python** and **Jupyter** extensions if VS Code asks.
6. Open `02_Notebook/customer_segmentation_module6.ipynb`.
7. Click **Select Kernel** and choose `.venv` / Python 3.12.
8. Keep `MANUAL_K = None` on the first run.
9. Click **Run All**.
10. Review the Elbow, Silhouette, and Davies–Bouldin chart.
11. If you want a different K after interpreting all three measures, set `MANUAL_K = 4` (or your selected K) and click **Restart & Run All**.
12. Review `cluster_profiles.csv` and edit suggested business names if the averages do not match the automatic labels.
13. Check the generated files in folders `03_Reports` through `06_Output`.
14. Use the listed screenshots and generated charts in the PDF report and presentation.

## Important notes

- Use the final **unscaled** Module 5 CSV. Module 6 compares StandardScaler and MinMaxScaler itself.
- If the CSV already contains engineered features, the notebook reuses them. If some common features are absent but the original columns exist, it derives only the missing ones.
- The notebook standardizes column names to snake_case automatically.
- Do not delete every statistical outlier: high-value customers may be a real business segment.
- DBSCAN metrics exclude noise points and the notebook states this in its comparison notes.
- t-SNE is a visualization only; clustering metrics are calculated in the full scaled feature space.

## Final report order

1. Problem Statement
2. Dataset Description and Validation
3. Selected Features
4. Scaling Comparison
5. Exploratory Cluster Analysis
6. Optimal K (Elbow, Silhouette, Davies–Bouldin)
7. K-Means, Hierarchical, GMM, and DBSCAN Results
8. Algorithm Comparison
9. Cluster Profiles and Business Names
10. Stability Analysis
11. Final Model Selection
12. Production Pipeline
13. Business Recommendations
14. Limitations, Future Work, and Conclusion
