# SKAB Dataset Analysis

This project performs anomaly detection analysis on the SKAB (Skoltech Anomaly Benchmark) dataset using machine learning models including XGBoost, Random Forest, and SVM.

## Overview

The analysis includes:
- Model performance comparison (XGBoost, Random Forest, SVM)
- Feature importance analysis using MDI, Gain, and SHAP values
- Evaluation of data leakage through different splitting strategies
- Comprehensive visualization of results

## Requirements

Install the required packages:

```bash
pip install pandas numpy matplotlib scikit-learn xgboost shap scipy
```

## Usage

Run the main analysis script:

```bash
python main.py
```

This will:
1. Load data from the `data/` directory
2. Train and evaluate multiple models
3. Generate visualizations and save them to the `results/` directory
4. Perform feature importance analysis

## Project Structure

```
SKAB/
├── data/                    # Dataset files
│   ├── anomaly-free/        # Normal data
│   ├── valve1/              # Valve 1 anomaly data
│   ├── valve2/              # Valve 2 anomaly data
│   └── other/               # Other anomaly data
├── results/                 # Generated plots and outputs
├── main.py                  # Main analysis script
├── SKAB_Analysis_Report.md  # Analysis report (Japanese)
└── SKAB_Analysis_Report_EN.md  # Analysis report (English)
```

## Documentation

Detailed analysis reports are available in both Japanese and English:

- **[日本語レポート (Japanese Report)](./SKAB_Analysis_Report.md)** - 詳細な分析結果と考察
- **[English Report](./SKAB_Analysis_Report_EN.md)** - Detailed analysis results and discussion

Both reports include:
- Experimental setup and methodology
- Model performance comparisons
- Feature importance analysis
- Additional experiments on data leakage and imbalanced data
- Conclusions and future work

## Results

All generated visualizations are saved in the `results/` directory:
- Model performance comparison charts
- Feature importance plots (Random Forest, XGBoost, SVM)
- SHAP summary plots
- Precision-Recall curves
- Split strategy comparison

## Key Findings

- **Best Model**: XGBoost and Random Forest showed superior performance (F1 > 0.90)
- **Key Feature**: Volume Flow RateRMS is the most important variable for anomaly detection
- **Data Leakage**: Random splitting overestimates performance; group-based splitting provides more reliable evaluation
- **SVM Limitations**: Linear SVM struggles with imbalanced data and nonlinear patterns

## License

This project is for research and educational purposes.

