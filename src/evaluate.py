import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, classification_report


def log_classification_report(y_true, y_pred):
    report = classification_report(y_true, y_pred, output_dict=True)
    return report


def plot_confusion_matrix(y_true, y_pred, labels=None):
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=labels,
        cmap="Blues",
        ax=ax,
    )
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    return fig


def plot_roc_curve(model, X, y):
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_estimator(model, X, y, ax=ax)
    ax.set_title("ROC Curve")
    plt.tight_layout()
    return fig


def plot_churn_distribution(df, column):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(data=df, x=column, hue="Churn", palette="Set2", ax=ax)
    ax.set_title(f"Churn distribution by {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Count")
    plt.xticks(rotation=30)
    plt.tight_layout()
    return fig
