"""
model_plots.py
==============
Visualization functions for model evaluation results.

Requires: model_training.py (for _build_estimator, MODEL_SEARCH_SPACES, RESAMPLER_REGISTRY)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.model_selection import StratifiedKFold

# Import pipeline builder and model map from model_training
from model_training import _build_estimator, MODEL_SEARCH_SPACES


# Reverse lookup: model name string → model class
MODEL_MAP = {cls.__name__: cls for cls in MODEL_SEARCH_SPACES}


def plot_confusion_matrices(results_df):
    """
    Plot Train and Test confusion matrices side by side for each model.
    If CV metrics are available (optimized models), display them as text above.
    """
    num_models = len(results_df)
    has_cv = "F1_CV_Val" in results_df.columns and results_df["F1_CV_Val"].notna().any()

    # Layout: 1 row per model, 2 columns (Train CM | Test CM)
    # If CV metrics exist, add a text row above
    if has_cv:
        fig, axes = plt.subplots(num_models, 3, figsize=(15, 4 * num_models))
    else:
        fig, axes = plt.subplots(num_models, 2, figsize=(10, 4 * num_models))

    if num_models == 1:
        axes = axes.reshape(1, -1)

    for i, (_, row) in enumerate(results_df.iterrows()):
        model_name = row["model"]
        col = 0

        # --- CV metrics text panel (only if available for this row) ---
        if has_cv:
            if pd.notna(row.get("F1_CV_Val")):
                cv_text = (
                    f"CV Train F1: {row['F1_CV_Train']:.3f} ± {row['F1_CV_Train_std']:.3f}\n"
                    f"CV Val   F1: {row['F1_CV_Val']:.3f} ± {row['F1_CV_Val_std']:.3f}\n\n"
                    f"CV Val Precision: {row['Precision_CV_Val']:.3f}\n"
                    f"CV Val Recall:    {row['Recall_CV_Val']:.3f}\n"
                    f"CV Val Accuracy:  {row['Accuracy_CV_Val']:.3f}"
                )
                axes[i, col].text(
                    0.5, 0.5, cv_text,
                    transform=axes[i, col].transAxes,
                    fontsize=11, verticalalignment="center",
                    horizontalalignment="center", fontfamily="monospace",
                    bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.3),
                )
                axes[i, col].set_title(f"{model_name} — CV Metrics")
            else:
                axes[i, col].text(
                    0.5, 0.5, "No CV (default params)",
                    transform=axes[i, col].transAxes,
                    fontsize=12, verticalalignment="center",
                    horizontalalignment="center", color="gray",
                )
                axes[i, col].set_title(f"{model_name} — CV Metrics")
            axes[i, col].axis("off")
            col += 1

        # --- Train confusion matrix ---
        cm_train = np.array([
            [int(row["TN_Train"]), int(row["FP_Train"])],
            [int(row["FN_Train"]), int(row["TP_Train"])],
        ])
        disp_train = ConfusionMatrixDisplay(
            confusion_matrix=cm_train, display_labels=[0, 1]
        )
        disp_train.plot(ax=axes[i, col], cmap=plt.cm.Blues, colorbar=False)
        axes[i, col].set_title(f"{model_name} — Train")
        col += 1

        # --- Test confusion matrix ---
        cm_test = np.array([
            [int(row["TN_Test"]), int(row["FP_Test"])],
            [int(row["FN_Test"]), int(row["TP_Test"])],
        ])
        disp_test = ConfusionMatrixDisplay(
            confusion_matrix=cm_test, display_labels=[0, 1]
        )
        disp_test.plot(ax=axes[i, col], cmap=plt.cm.Oranges, colorbar=False)
        axes[i, col].set_title(f"{model_name} — Test")

    plt.tight_layout()
    plt.show()


def plot_roc_pr_curves(results_df,
                       X_train,
                       y_train,
                       n_splits=5,
                       n_points=100,
                       threshold_df=None):
    """
    Plot ROC and PR curves for each model in results_df using cross-validation.

    Reads imbalance_strategy, model_parameters, and resampler_parameters
    from each row to rebuild the exact pipeline used during training.

    Parameters
    ----------
    results_df : pd.DataFrame
        Output of train_and_evaluate_models.
    X_train, y_train : array-like
        Training data (used for CV curve estimation).
    n_splits : int
        Number of CV folds.
    n_points : int
        Number of interpolation points for PR curves.
    threshold_df : pd.DataFrame, optional
        Existing DataFrame to append threshold metrics to.

    Returns
    -------
    pd.DataFrame
        Copy of results_df with added columns: optimal_threshold,
        optimal_precision, optimal_recall, optimal_f1, mean_ap, mean_auc.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    pos_ratio = y_train.mean()

    threshold_rows = []

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for _, model_result in results_df.iterrows():
        model_name = model_result["model"]
        model_class = MODEL_MAP[model_name]
        model_params = model_result.get("model_parameters", {})
        resampler_params = model_result.get("resampler_parameters")
        row_strategy = model_result.get("imbalance_strategy")

        feature_selection_threshold = model_result.get("feature_selection_threshold")

        # Collect fold-level metrics
        fprs, tprs, aucs, aps = [], [], [], []
        recall_interp = np.linspace(0, 1, n_points)
        interpolated_precisions = []
        interpolated_thresholds = []

        for train_idx, val_idx in skf.split(X_train, y_train):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]

            estimator = _build_estimator(
                model_class, model_params, row_strategy, y_tr,
                resampler_params, feature_selection_threshold,
            )
            estimator.fit(X_tr, y_tr)
            y_score = estimator.predict_proba(X_val)[:, 1]

            # ROC
            fpr, tpr, _ = roc_curve(y_val, y_score)
            fprs.append(fpr)
            tprs.append(tpr)
            aucs.append(auc(fpr, tpr))

            # PR
            precision, recall, thresholds = precision_recall_curve(y_val, y_score)
            aps.append(average_precision_score(y_val, y_score))

            precision_interp = np.interp(recall_interp, recall[::-1], precision[::-1])
            interpolated_precisions.append(precision_interp)

            threshold_interp = np.interp(
                recall_interp, recall[:-1][::-1], thresholds[::-1]
            )
            interpolated_thresholds.append(threshold_interp)

        # Aggregate across folds
        mean_roc_auc = np.mean(aucs)
        mean_precision = np.mean(interpolated_precisions, axis=0)
        mean_ap = np.mean(aps)
        std_ap = np.std(aps)
        mean_thresholds = np.mean(interpolated_thresholds, axis=0)

        # Optimal threshold from mean PR curve
        f1_per_point = (
            2 * (mean_precision * recall_interp)
            / (mean_precision + recall_interp + 1e-10)
        )
        optimal_idx = np.argmax(f1_per_point)
        optimal_recall = recall_interp[optimal_idx]
        optimal_precision = mean_precision[optimal_idx]
        optimal_threshold = mean_thresholds[optimal_idx]
        optimal_f1 = f1_per_point[optimal_idx]

        print(f"\n=== {model_name} ===")
        print(f"Mean AP: {mean_ap:.3f} ± {std_ap:.3f}")
        print(
            f"Optimal threshold: {optimal_threshold:.3f} → "
            f"Precision={optimal_precision:.3f}, "
            f"Recall={optimal_recall:.3f}, F1={optimal_f1:.3f}"
        )

        threshold_rows.append({
            "optimal_threshold": optimal_threshold,
            "optimal_precision": optimal_precision,
            "optimal_recall": optimal_recall,
            "optimal_f1": optimal_f1,
            "mean_ap": mean_ap,
            "mean_auc": mean_roc_auc,
        })

        # Plot last fold curves
        axes[0].plot(
            fprs[-1], tprs[-1], lw=2,
            label=f"{model_name} (AUC={mean_roc_auc:.2f})",
        )
        axes[1].plot(
            recall_interp, mean_precision, lw=2,
            label=f"{model_name} (AP={mean_ap:.2f})",
        )

    # Reference lines
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curves (CV)")
    axes[0].legend(loc="lower right")

    axes[1].hlines(
        y=pos_ratio, xmin=0, xmax=1,
        colors="gray", linestyles="--",
        label=f"Baseline (pos ratio={pos_ratio:.2f})",
    )
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision–Recall Curves (CV)")
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    plt.show()

    # Build output
    new_threshold_df = pd.DataFrame(threshold_rows, index=results_df.index)
    new_rows = pd.concat(
        [results_df.reset_index(drop=True), new_threshold_df.reset_index(drop=True)],
        axis=1,
    )

    if threshold_df is not None:
        return pd.concat([threshold_df, new_rows], ignore_index=True)
    return new_rows