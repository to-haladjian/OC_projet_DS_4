"""
model_training.py
=================
Module for training and evaluating classification models with optional:
- Optuna hyperparameter optimization (model + resampler params jointly)
- Class imbalance handling (class_weight, SMOTE, ADASYN, SMOTETomek, BorderlineSMOTE)
- Threshold-based feature selection (SelectFromModel)

All resampling and feature selection steps are wrapped inside imblearn Pipelines
to prevent data leakage during cross-validation.
"""

import pandas as pd
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    make_scorer,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    confusion_matrix,
)
from sklearn.feature_selection import SelectFromModel
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ======================================================================
# 1. MODEL SEARCH SPACES
# ======================================================================

def _params_logreg(trial):
    solver = trial.suggest_categorical("solver", ["lbfgs", "saga"])
    penalty = trial.suggest_categorical("penalty", ["l1", "l2", "elasticnet", "none"])

    params = {"max_iter": 5000}

    if penalty == "none":
        params["penalty"] = None
        return params

    params["penalty"] = penalty
    params["C"] = trial.suggest_float("C", 1e-3, 100, log=True)

    if penalty in ("elasticnet", "l1"):
        params["solver"] = "saga"
    else:
        params["solver"] = solver

    if penalty == "elasticnet":
        params["l1_ratio"] = trial.suggest_float("l1_ratio", 0.0, 1.0)

    return params


def _params_xgb(trial):
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 50, 150),
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 3, 15),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
    }


def _params_lgbm(trial):
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 50, 150),
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "num_leaves": trial.suggest_int("num_leaves", 10, 31),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
    }


def _params_rf(trial):
    cw = trial.suggest_categorical("class_weight", ["balanced", "balanced_subsample", "None"])
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 150),
        "max_depth": trial.suggest_int("max_depth", 3, 6),
        "max_features": trial.suggest_float("max_features", 0.1, 0.9),
        "min_samples_split": trial.suggest_int("min_samples_split", 5, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 50),
        "class_weight": None if cw == "None" else cw,
    }


def _params_gb(trial):
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 50, 150),
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "max_features": trial.suggest_float("max_features", 0.1, 0.9),
        "min_samples_split": trial.suggest_int("min_samples_split", 5, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 50),
    }


def _params_svc(trial):
    kernel = trial.suggest_categorical("kernel", ["linear", "rbf"])
    params = {
        "kernel": kernel,
        "C": trial.suggest_float("C", 1e-2, 10, log=True),
    }
    if kernel == "rbf":
        params["gamma"] = trial.suggest_float("gamma", 1e-4, 0.1, log=True)
    return params


MODEL_SEARCH_SPACES = {
    LogisticRegression: _params_logreg,
    XGBClassifier: _params_xgb,
    LGBMClassifier: _params_lgbm,
    RandomForestClassifier: _params_rf,
    GradientBoostingClassifier: _params_gb,
    SVC: _params_svc,
}

# Model-specific defaults that should always be set
_MODEL_DEFAULTS = {
    LGBMClassifier: {"verbosity": -1, "random_state": 42},
    XGBClassifier: {"verbosity": 0, "use_label_encoder": False, "random_state": 42},
    SVC: {"probability": True, "random_state": 42},
}
_DEFAULT_DEFAULTS = {"random_state": 42}


# ======================================================================
# 2. RESAMPLER SEARCH SPACES
# ======================================================================

def _params_smote(trial):
    return {
        "k_neighbors": trial.suggest_int("smote_k_neighbors", 3, 9),
        "sampling_strategy": trial.suggest_float("smote_sampling_strategy", 0.3, 1.0),
    }


# Maps imbalance_strategy string → (resampler class, optuna param fn)
RESAMPLER_REGISTRY = {
    "smote":            (SMOTE,            _params_smote)
}

# Strategies that don't use a resampler
_NON_RESAMPLER_STRATEGIES = {"class_weight", None}


# ======================================================================
# 3. CLASS IMBALANCE — class_weight injection
# ======================================================================

_CLASS_WEIGHT_MAP = {
    LogisticRegression: {"class_weight": "balanced"},
    SVC: {"class_weight": "balanced"},
    RandomForestClassifier: {"class_weight": "balanced"},
    LGBMClassifier: {"is_unbalance": True},
}


def _apply_class_weight(model_class, params, imbalance_strategy, y_train):
    """Inject class-imbalance params when strategy is 'class_weight'."""
    if imbalance_strategy != "class_weight":
        return params

    params = params.copy()

    if model_class in _CLASS_WEIGHT_MAP:
        params.update(_CLASS_WEIGHT_MAP[model_class])
    elif model_class == XGBClassifier:
        n_neg, n_pos = int((y_train == 0).sum()), int((y_train == 1).sum())
        params["scale_pos_weight"] = n_neg / n_pos

    return params


# ======================================================================
# 4. PIPELINE BUILDER
# ======================================================================

def _build_resampler(imbalance_strategy, resampler_params=None):
    """Instantiate a resampler from strategy name + optional params."""
    if imbalance_strategy not in RESAMPLER_REGISTRY:
        return None

    resampler_class, _ = RESAMPLER_REGISTRY[imbalance_strategy]
    params = resampler_params or {}
    params.setdefault("random_state", 42)
    return resampler_class(**params)


def _build_estimator(model_class, model_params, imbalance_strategy, y_train,
                     resampler_params=None, feature_selection_threshold=None):
    """
    Build a model or ImbPipeline with optional resampling and feature selection.

    Parameters
    ----------
    model_params : dict
        Parameters for the model constructor.
    resampler_params : dict or None
        Parameters for the resampler (derived from imbalance_strategy).
    feature_selection_threshold : str, float, or None
        Threshold for SelectFromModel. None = no feature selection.
    """
    model_params = _apply_class_weight(model_class, model_params, imbalance_strategy, y_train)
    model = model_class(**model_params)

    steps = []

    resampler = _build_resampler(imbalance_strategy, resampler_params)
    if resampler is not None:
        steps.append(("resampler", resampler))

    if feature_selection_threshold is not None:
        selector = SelectFromModel(
            estimator=LogisticRegression(max_iter=5000, random_state=42),
            threshold=feature_selection_threshold,
        ).set_output(transform="pandas")
        steps.append(("selector", selector))

    steps.append(("model", model))

    return ImbPipeline(steps) if len(steps) > 1 else model


# ======================================================================
# 5. OPTIMIZATION
# ======================================================================

def _optimize(model_class, model_param_fn, X_train, y_train,
              imbalance_strategy, feature_selection_threshold,
              scorer, n_trials):
    """
    Run Optuna HPO jointly on model + resampler params.

    Returns
    -------
    best_model_params : dict
    best_resampler_params : dict or None
    """
    resampler_param_fn = None
    if imbalance_strategy in RESAMPLER_REGISTRY:
        _, resampler_param_fn = RESAMPLER_REGISTRY[imbalance_strategy]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def objective(trial):
        model_params = model_param_fn(trial)
        resampler_params = resampler_param_fn(trial) if resampler_param_fn else None

        estimator = _build_estimator(
            model_class, model_params, imbalance_strategy, y_train,
            resampler_params, feature_selection_threshold,
        )
        scores = cross_validate(
            estimator, X_train, y_train,
            cv=skf, scoring=scorer, return_train_score=False,
        )
        return scores["test_score"].mean()

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_model_params = model_param_fn(study.best_trial)
    best_resampler_params = (
        resampler_param_fn(study.best_trial) if resampler_param_fn else None
    )

    print(f"\n{model_class.__name__} — Best CV score: {study.best_value:.4f}")
    print(f"  Best model params: {best_model_params}")
    if best_resampler_params:
        print(f"  Best resampler params ({imbalance_strategy}): {best_resampler_params}")

    return best_model_params, best_resampler_params


# ======================================================================
# 6. EVALUATION HELPERS
# ======================================================================

_CV_SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
}


def _cv_evaluate(estimator, X_train, y_train):
    """Cross-validate and return a dict of mean train/val metrics."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv = cross_validate(
        estimator, X_train, y_train,
        cv=skf, scoring=_CV_SCORING, return_train_score=True,
    )

    metrics = {}
    for split, prefix in [("train", "CV_Train"), ("test", "CV_Val")]:
        for metric in ("accuracy", "precision", "recall", "f1"):
            key = f"{split}_{metric}"
            metrics[f"{metric.title()}_{prefix}"] = cv[key].mean()
            if metric == "f1":
                metrics[f"F1_{prefix}_std"] = cv[key].std()
    return metrics


def _evaluate_set(y_true, y_pred, suffix):
    """Compute classification metrics + confusion matrix for a given set."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        f"TP_{suffix}": tp,
        f"FP_{suffix}": fp,
        f"TN_{suffix}": tn,
        f"FN_{suffix}": fn,
        f"Accuracy_{suffix}": accuracy_score(y_true, y_pred),
        f"Precision_{suffix}": precision_score(y_true, y_pred, zero_division=0),
        f"Recall_{suffix}": recall_score(y_true, y_pred, zero_division=0),
        f"F1_{suffix}": f1_score(y_true, y_pred, zero_division=0),
    }


# ======================================================================
# 7. MAIN TRAINIGNG FUNCTION
# ======================================================================

VALID_STRATEGIES = {None, "class_weight", "smote"}


def train_and_evaluate_models(
    models,
    X_train, y_train,
    X_test, y_test,
    imbalance_strategy=None,
    feature_selection_threshold=None,
    optimize=False,
    metric="f1",
    n_trials=200,
    results_df=None,
):
    """
    Train and evaluate multiple classification models.

    Parameters
    ----------
    models : list
        Model classes (e.g. [LogisticRegression, XGBClassifier]).
    X_train, y_train : array-like
        Training data.
    X_test, y_test : array-like
        Held-out test data.
    imbalance_strategy : str or None
        How to handle class imbalance:
        - None: no handling
        - "class_weight": inject class_weight / scale_pos_weight / is_unbalance
        - "smote": SMOTE oversampling
        - "adasyn": ADASYN adaptive oversampling
        - "borderline_smote": BorderlineSMOTE
        - "smotetomek": SMOTE + Tomek links cleaning
        When optimize=True, resampler hyperparameters are jointly optimized.
    feature_selection_threshold : str, float, or None
        Threshold for SelectFromModel (e.g. "mean", "median", 0.01).
        Applied inside the pipeline to avoid data leakage.
        None = no feature selection.
    optimize : bool
        If True, run Optuna HPO for model (and resampler) params.
    metric : str
        Scoring metric for optimization (default: "f1").
    n_trials : int
        Number of Optuna trials per model.
    results_df : pd.DataFrame or None
        Existing results to append to.

    Returns
    -------
    pd.DataFrame
        One row per model with train and test metrics.
        When optimize=True, also includes CV train/val metrics.
    """
    if imbalance_strategy not in VALID_STRATEGIES:
        raise ValueError(
            f"Unknown imbalance_strategy '{imbalance_strategy}'. "
            f"Valid options: {VALID_STRATEGIES}"
        )

    scorer = make_scorer(f1_score, zero_division=0) if metric == "f1" else metric
    rows = []

    for model_class in models:
        name = model_class.__name__

        # GradientBoosting doesn't support class_weight — skip
        if imbalance_strategy == "class_weight" and model_class == GradientBoostingClassifier:
            print(f"\n  Skipping {name} (incompatible with class_weight strategy)")
            continue

        print(f"\n{'='*60}\n  {name}\n{'='*60}")

        # --- Optuna yperparameter optimization  ---
        model_param_fn = MODEL_SEARCH_SPACES.get(model_class) if optimize else None
        best_resampler_params = None

        if model_param_fn is not None:
            best_model_params, best_resampler_params = _optimize(
                model_class, model_param_fn, X_train, y_train,
                imbalance_strategy, feature_selection_threshold,
                scorer, n_trials,
            )
        else:
            best_model_params = {}

        # --- Get default paremeters for each model ---
        defaults = _MODEL_DEFAULTS.get(model_class, _DEFAULT_DEFAULTS)
        for k, v in defaults.items():
            best_model_params.setdefault(k, v)

        # --- CV evaluation ---
        cv_metrics = {}
        if model_param_fn is not None:
            cv_estimator = _build_estimator(
                model_class, best_model_params, imbalance_strategy, y_train,
                best_resampler_params, feature_selection_threshold,
            )
            cv_metrics = _cv_evaluate(cv_estimator, X_train, y_train)
            print(f"  CV Train F1: {cv_metrics['F1_CV_Train']:.4f} "
                  f"± {cv_metrics['F1_CV_Train_std']:.4f}")
            print(f"  CV Val   F1: {cv_metrics['F1_CV_Val']:.4f} "
                  f"± {cv_metrics['F1_CV_Val_std']:.4f}")

        # --- Final fit on full training set ---
        final_estimator = _build_estimator(
            model_class, best_model_params, imbalance_strategy, y_train,
            best_resampler_params, feature_selection_threshold,
        )
        final_estimator.fit(X_train, y_train)

        # --- Train + Test metrics  ---
        train_metrics = _evaluate_set(y_train, final_estimator.predict(X_train), "Train")
        test_metrics = _evaluate_set(y_test, final_estimator.predict(X_test), "Test")

        print(f"  Train F1: {train_metrics['F1_Train']:.4f}")
        print(f"  Test  F1: {test_metrics['F1_Test']:.4f}")

        # --- Get selected features ---
        n_features = X_train.shape[1]
        if isinstance(final_estimator, ImbPipeline) and "selector" in final_estimator.named_steps:
            selector = final_estimator.named_steps["selector"]
            selected = selector.get_support()
            n_features = int(selected.sum())
            print(f"  Feature selection: {n_features}/{len(selected)} features kept")
            if hasattr(X_train, "columns"):
                print(f"  Selected: {list(X_train.columns[selected])}")

        # --- Extract fitted model params ---
        fitted_model = (
            final_estimator.named_steps["model"]
            if isinstance(final_estimator, ImbPipeline)
            else final_estimator
        )

        row = {
            "model": name,
            "nb_features": n_features,
            "nb_train_samples": X_train.shape[0],
            "imbalance_strategy": imbalance_strategy,
            "feature_selection_threshold": feature_selection_threshold,
            "hyperparams_optimized": optimize and model_param_fn is not None,
            "model_parameters": fitted_model.get_params(),
            "resampler_parameters": best_resampler_params,
        }
        row.update(cv_metrics)
        row.update(train_metrics)
        row.update(test_metrics)
        rows.append(row)

    new_df = pd.DataFrame(rows)

    if results_df is not None:
        return pd.concat([results_df, new_df], ignore_index=True)
    return new_df