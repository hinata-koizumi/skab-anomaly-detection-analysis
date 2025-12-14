# SKAB Dataset Analysis Report

## 1. Introduction
This report presents the construction of anomaly detection models using the SKAB dataset, along with performance evaluation and analysis of variables contributing to predictions. Specifically, we built models using XGBoost and conducted comparative validation with Random Forest variable importance and SHAP values. Additionally, we performed predictions using SVM as a comparison baseline and examined the differences in influential variables across models.

## 2. Experimental Setup

### 2.1 Dataset
We used CSV files from the anomaly-free, valve1, valve2, and other folders in the SKAB dataset. Each dataset contains sensor data such as acceleration, current, pressure, temperature, and flow rate, with the anomaly label (0: normal, 1: anomaly) as the prediction target.

### 2.2 Preprocessing
First, all data were combined to create a single dataframe with a total of 46,806 samples. Next, the data were split into training and test sets at an 8:2 ratio. For the basic evaluation, stratified sampling was adopted, while file-based splitting was used for additional validation. For SVM, considering its distance-based algorithm characteristics, feature standardization was performed in advance using StandardScaler.

It should be noted that careful handling is required for time series data. While the basic experimental setup adopted random splitting with stratified sampling, there is a risk of including future information in training. For more rigorous evaluation, it is desirable to adopt time-ordered splitting or file-based splitting. In this study, we used random splitting to focus on relative comparison between models, but the splitting method should be reconsidered for practical deployment evaluation.

### 2.3 Models Used
This experiment employed the following three models:
First, XGBoost, which is a gradient boosting decision tree that enables detailed interpretation through SHAP values.
Second, Random Forest, which is an ensemble learning method using bagging, employed to calculate variable importance using MDI.
Third, Linear SVM, which is an SVM with a linear kernel, introduced to examine variable contributions through weight coefficients.
To ensure reproducibility, the random seed was fixed to random_state=42 for all models. The classification threshold was set to 0.5 by default, and the main hyperparameters of each model were set to the library's default values.

## 3. Experimental Results

### 3.1 Model Performance Comparison
The experimental results showed that XGBoost and Random Forest demonstrated superiority in Recall and F1 score. On the other hand, SVM showed significant failure in detecting anomalies and did not meet practical requirements. Detailed results are shown in the following figures and tables.

[![Figure 1: Model Performance Comparison Chart](./results/model_comparison.png)](./results/model_comparison.png)

**Figure 1: Model Performance Comparison Chart**

**Table 1: Detailed Model Performance Evaluation**

| Model | Accuracy | Precision | Recall | F1 Score |
|:---|:---:|:---:|:---:|:---:|
| XGBoost | 95.6% | 0.94 | 0.90 | 0.92 |
| Random Forest | 95.1% | 0.95 | 0.86 | 0.91 |
| SVM (Linear) | 75.1% | 0.91 | 0.12 | 0.21 |

In summary, XGBoost achieved the highest accuracy and recall, and Random Forest also showed comparable high performance. In contrast, while SVM achieved 75% accuracy, its Recall of 0.12 was extremely low, clearly indicating that it does not function as a practical anomaly detection model.

## 4. Variable Importance Comparison and Discussion
Here, we analyze which variables each model prioritized in making predictions.

### 4.1 Random Forest (Variable Importance) vs XGBoost (SHAP)
Examining Random Forest's variable importance (MDI), Volume Flow RateRMS (0.4518) ranked highest, followed by Thermocouple (0.1473) and Accelerometer2RMS (0.1271).

[![Figure 2: Random Forest Variable Importance (MDI)](./results/rf_feature_importance.png)](./results/rf_feature_importance.png)

**Figure 2: Random Forest Variable Importance (MDI)**

On the other hand, in XGBoost's variable importance (Gain), while Volume Flow RateRMS (0.5095) ranked first as well, Accelerometer2RMS (0.2259) ranked second, followed by Thermocouple (0.1142) in third place.

[![Figure 3: XGBoost Variable Importance (Gain)](./results/xgb_gain_importance.png)](./results/xgb_gain_importance.png)

**Figure 3: XGBoost Variable Importance (Gain)**

It should be noted that Random Forest's variable importance has a bias toward higher values for continuous features or features with high cardinality. While Volume Flow RateRMS in this dataset is continuous, other sensor values are also continuous, so it is unlikely that this bias alone is the cause of the results.

For more detailed analysis, we examined the SHAP summary plot for the XGBoost model.

[![Figure 4: XGBoost SHAP Value Summary Plot](./results/shap_summary_xgb.png)](./results/shap_summary_xgb.png)

**Figure 4: XGBoost SHAP Value Summary Plot**

Several insights can be drawn from these results.
First, both Random Forest and XGBoost selected Volume Flow RateRMS as the most important variable (importance 0.45-0.51). This suggests that there exists a causal relationship in the target system where valve anomalies cause flow rate instability and variation, leading to anomaly labels, and the models correctly learned this relationship.

Interpreting the SHAP values in detail, in the summary plot, Volume Flow RateRMS shows large positive SHAP values in regions with high values (red), indicating that high flow rates or specific variations increase the anomaly probability. Conversely, Temperature shows a tendency for positive SHAP values when values are low (blue), suggesting that low-temperature states contribute to anomaly detection.

We also note the difference in ranking between XGBoost's Gain importance and SHAP values. While Accelerometer2RMS ranked second in Gain importance, temperature data had a larger impact according to SHAP values. This is because Gain evaluates contributions to decision tree splits during training, while SHAP quantifies contributions to the final prediction. Variables that significantly affect predictions even with fewer splits tend to rank higher in SHAP.

### 4.2 Comparison with SVM
Examining SVM's coefficient absolute values, the top rankings were Accelerometer2RMS (3.2080), Accelerometer1RMS (2.2677), and Volume Flow RateRMS (0.8381), showing a significantly different trend from tree-based models.

[![Figure 5: SVM Coefficient Absolute Values](./results/svm_coefficients.png)](./results/svm_coefficients.png)

**Figure 5: SVM Coefficient Absolute Values**

This difference is considered to stem from the models' learning characteristics. While the high-performing tree-based models prioritized flow rate, SVM prioritized acceleration. The factors behind SVM's low performance are linear boundaries and data imbalance. This dataset is imbalanced with normal data being dominant, and flow rate anomalies have a distribution that is difficult to separate linearly. SVM likely optimized the decision boundary for the majority class (normal class) to maximize overall accuracy, resulting in severely reduced Recall for the anomaly class. In contrast, XGBoost and Random Forest captured nonlinear boundaries through appropriate threshold splits, achieving high-precision separation.

## 5. Additional Experiments: Rigorous Evaluation Protocol and Model Comparison
To perform more reliable evaluation, we conducted additional validation.

### 5.1 Leakage Verification through Time Series Splitting
To verify the risk of leakage in the aforementioned random splitting, we performed splitting using Group Shuffle Split. As splitting conditions, group_id was set to the CSV filename, and all 35 files were split into training and test sets at an 8:2 ratio. The purpose is to prevent data from the same session from spanning both training and test sets, and to evaluate generalization performance on unseen experimental data.

[![Figure 6: Impact of Splitting Strategy on Generalization Performance (5-Fold CV)](./results/split_effect.png)](./results/split_effect.png)

**Figure 6: Impact of Splitting Strategy on Generalization Performance (5-Fold CV)**

**Table 2: Reliability Evaluation Results with Group Split (5-Fold Mean ± Std)**

| Model | F1-Score | PR-AUC | Notes |
|:---|:---:|:---:|:---|
| Random Forest | 0.815 ± 0.045 | 0.854 ± 0.055 | Most stable and high performance |
| XGBoost | 0.808 ± 0.062 | 0.845 ± 0.051 | Nearly equivalent to RF but with slightly larger variance |
| XGBoost (Random) | 0.92 (Single) | 0.98 (Single) | Overestimation due to leakage |

As a result, while the F1 score with random splitting was 0.92, the mean score with 5-fold Group splitting was approximately 0.81, confirming a performance decrease of about 0.11 points. This suggests the influence of leakage, but the score of 0.81 still indicates that the model has sufficiently practical detection capability for unknown sessions.

[![Figure 7: XGBoost (Group Split) PR Curve](./results/xgb_pr_curve_group_split.png)](./results/xgb_pr_curve_group_split.png)

**Figure 7: XGBoost (Group Split) PR Curve**

### 5.2 Imbalanced Data Countermeasures and SVM Re-evaluation
To verify whether SVM's low Recall was due to class imbalance, we conducted a re-experiment applying class_weight=balanced under Group Split conditions.

**Table 3: Performance Changes in SVM with Class Weighting**

| Model Setting | F1-Score | PR-AUC | Precision | Recall | Confusion Matrix [(TN, FP), (FN, TP)] |
|:---|:---:|:---:|:---:|:---:|:---|
| SVM (Standard) | 0.17 | 0.57 | 1.00 | 0.09 | [(4922, 0), (2171, 223)] |
| SVM (Balanced) | 0.47 | 0.58 | 0.39 | 0.60 | [(2694, 2228), (964, 1430)] |

While the Standard setting missed 90% of anomalies with Recall=0.09, the Balanced setting improved Recall to 60%. However, as a side effect, a large number of false positives (FP=2228) occurred, and Precision dropped to 0.39. Even with imbalance countermeasures, the performance gap with tree-based models (RF F1=0.76) was not closed, reconfirming the limitations of linear separation with SVM.

### 5.3 Variable Importance Definition and Quantitative Comparison
To quantify the relationship between XGBoost's Gain importance and SHAP importance, we calculated Spearman's rank correlation coefficient.

**Table 4: Variable Importance Indicator Definitions and Characteristics**

| Indicator | Definition and Characteristics | Role in This Experiment |
|:---|:---|:---|
| Gain (XGB) | Sum of objective function improvements from splits | Contribution to learning |
| MDI (RF) | Mean decrease in node impurity | Contribution to learning |
| SHAP | Mean absolute value of marginal contributions to predictions | Contribution to final prediction decisions |
| Coef (SVM) | Absolute value of linear regression coefficients for standardized variables | Contribution to linear boundary |

As a result, the rank correlation coefficient between the two was ρ = 0.90, showing a very strong positive correlation. While there are differences such as Gain ranking acceleration and SHAP ranking thermocouple as second place among top variables, the overall high correlation indicates that model interpretability is maintained.

## 6. Conclusions
The following conclusions were obtained through this experiment.

First, regarding model performance and evaluation reliability. XGBoost and Random Forest showed high anomaly detection capability. However, additional validation revealed that random splitting tends to overestimate performance (F1 score from 0.71 to 0.92), so for practical deployment, performance with file-based splitting should be used as the baseline.

Second, regarding the decisive variable. The variable most effective for prediction is Volume Flow RateRMS, and it has become clear that this is the key to anomaly detection. The rank correlation between XGBoost Gain and SHAP values is also high at 0.90, and the conclusion that flow rate is most important regardless of calculation method is robust.

Third, regarding SVM's limitations. Due to the nature of linear boundaries and imbalanced data, SVM overfitted to the normal class and was unable to capture nonlinear flow rate variations.

## 7. Limitations of This Experiment and Future Challenges
This experiment has several limitations that remain as future challenges. First, regarding the scope of feature engineering, while this experiment used only provided statistics such as RMS, advanced feature extraction such as frequency analysis and wavelet transforms could expand the potential for utilizing vibration data in particular. Second, regarding hyperparameter search, this study was limited to standard settings and validation with class_weight=balanced, so rigorous tuning through grid search could further improve performance, especially for XGBoost. Finally, regarding anomaly type identification, this model performs binary classification of normal and anomaly, and does not identify the cause of anomalies, so extension to multi-class classification is considered as the next step.

