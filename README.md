# Heart Disease Classification Metrics Analysis

An in-depth evaluation of a Logistic Regression model trained to predict heart disease. Moving beyond simple accuracy, this repository analyzes probability outputs using a confusion matrix heatmap, manual Precision/Recall/F1 calculations, ROC-AUC curves, and decision threshold tuning.

## Repository Structure

```text
heart-disease-classification-metrics/
├── 02_classification_metrics.ipynb   # Full evaluation pipeline, manual metric checks, and plots
├── confusion_matrix.png                         # Seaborn heatmap of TP, TN, FP, and FN at threshold 0.5
├── roc_auc_curve.png                            # ROC curve and Area Under the Curve (AUC) plot
├── threshold_tradeoff.png                       # Precision vs. Recall trade-off across thresholds (0.05–0.95)
└── README.md                                    # Project structure, metrics breakdown, and key takeaways
```

## Metrics Analysis

* **Probability Predictions & Confusion Matrix:** Using `predict_proba()` on the test set (184 patients) at the default `0.5` cutoff broke predictions down into True Positives (TP), True Negatives (TN), False Positives (FP), and False Negatives (FN), visualized via a Seaborn heatmap (`confusion_matrix.png`).
* **Manual Metric Verification:** Computed Precision, Recall, and F1-score manually from the confusion matrix counts, confirming an exact match with `scikit-learn`'s `classification_report` (~89.13% overall accuracy).
* **ROC-AUC Curve:** Plotted the True Positive Rate against the False Positive Rate across all possible thresholds (`roc_auc_curve.png`), confirming strong class separation well above the `0.50` random-guess baseline.
* **Threshold Tuning (`0.3` vs. `0.7`):**
  * **Threshold = 0.3:** Lowering the cutoff increases **Recall** and catches more actual heart disease patients (reducing False Negatives), at the expense of lower **Precision** (more False Positives / follow-up checks).
  * **Threshold = 0.7:** Raising the cutoff increases **Precision** (fewer false alarms) but drops **Recall**, allowing more positive cases to slip through undetected.

## Visual Outputs

### Confusion Matrix (Threshold = 0.5)
![Confusion Matrix](confusion_matrix.png)

### ROC-AUC Curve
![ROC Curve](roc_auc_curve.png)

### Precision vs. Recall Trade-Off
![Threshold Tradeoff](threshold_tradeoff.png)

## Key Takeaways

* **Accuracy Isn't Enough in Healthcare:** In medical screening, False Negatives (missing a patient with heart disease) carry a much higher risk than False Positives. Evaluating Recall and the confusion matrix is critical before deploying a model.
* **Thresholds Are Business Decisions:** A model's probability output stays the same, but shifting the decision threshold from `0.5` down to `0.3` adapts the classifier for high-sensitivity screening without retraining the underlying algorithm.
