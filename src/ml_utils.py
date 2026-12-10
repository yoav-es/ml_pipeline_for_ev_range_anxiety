import functools

import numpy as np
import pandas as pd
from sklearnex import config_context
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
#Global Variable of gpu acceleration
USE_GPU = False

def set_gpu_enabled(enabled: bool):

    global USE_GPU
    USE_GPU = enabled
    if USE_GPU:
        print("GPU acceleration enabled")
    
    
def create_pipeline(preprocessor, classifier, feature_selector=None):
    """Builds a pipeline conditionally handling optional feature selection."""
    steps = [('preprocessing', preprocessor)]
    if feature_selector is not None:
        steps.append(('feature_selection', feature_selector))
    steps.append(('classifier', classifier))
    return Pipeline(steps)

def gpu_acceleration(func):
    @functools.wraps(func)
    def inner(*args, **kwargs):
        if USE_GPU:
            try:
                with config_context(target_offload='gpu:0'):
                    result = func(*args, **kwargs)
                return result
            except Exception as e:
                print(f"GPU execution failed ({e}). Falling back to CPU...")        
        result = func(*args, **kwargs)
        return result
    return inner


@gpu_acceleration
def train_model(search_object, x_train, y_train):
    """Fits the search object using training data and returns it."""
    search_object.fit(x_train, y_train)
    return search_object



def tune_threshold(gs, x_train, y_train, cv=5):
    """Pick the decision threshold that maximises F1, using training data only.

    The probabilities come from cross-validation on the training set
    (out-of-fold predictions), so the test set is never used to choose it.
    """
    probabilities = cross_val_predict(
        gs.best_estimator_, x_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    thresholds = np.linspace(0.1, 0.9, 81)
    scores = [
        f1_score(y_train, (probabilities >= t).astype(int), zero_division=0)
        for t in thresholds
    ]
    return float(thresholds[int(np.argmax(scores))])


def evaluate_results(gs, x_test, y_test, threshold=0.5, pos_label=1):
    """Print and return test metrics for a fitted search object.

    threshold: probability above which a person is predicted to buy an EV
    (0.5 is the default; use tune_threshold to pick one from training data).
    """
    best_model = gs.best_estimator_
    classifier = best_model.named_steps.get('classifier', best_model)
    model_name = classifier.__class__.__name__

    probabilities = best_model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "model": model_name,
        "cv_f1": gs.best_score_,
        "threshold": threshold,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, pos_label=pos_label, zero_division=0),
        "recall": recall_score(y_test, predictions, pos_label=pos_label, zero_division=0),
        "f1": f1_score(y_test, predictions, pos_label=pos_label, zero_division=0),
        "roc_auc": roc_auc_score((y_test == pos_label).astype(int), probabilities),
    }
    cm = confusion_matrix(y_test, predictions)

    print(f"\n=== {model_name} | CV F1: {gs.best_score_:.4f} | threshold: {threshold:.2f} ===")
    print(f"Best params: {gs.best_params_}")
    print(
        f"Metrics  -> Acc: {metrics['accuracy']:.4f} | Prec: {metrics['precision']:.4f} | "
        f"Rec: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f} | AUC: {metrics['roc_auc']:.4f}"
    )
    print(f"Conf Mat -> [[{cm[0, 0]}, {cm[0, 1]}], [{cm[1, 0]}, {cm[1, 1]}]]")
    return metrics


def logistic_coefficients(gs):
    """Return the fitted logistic regression's coefficients by feature name.

    Features are standardised (numeric) or one-hot (categorical), so the size
    of a coefficient shows how strongly that feature moves the odds of buying
    an EV. Features that RFE dropped are listed with a coefficient of 0.
    """
    model = gs.best_estimator_
    names = model.named_steps["preprocessing"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    selector = model.named_steps.get("feature_selection")
    kept = selector.support_ if selector is not None else np.ones(len(names), bool)
    coefficients = np.zeros(len(names))
    coefficients[kept] = model.named_steps["classifier"].coef_[0]
    table = pd.DataFrame({"feature": names, "coefficient": coefficients, "kept_by_rfe": kept})
    return table.reindex(table["coefficient"].abs().sort_values(ascending=False).index)
