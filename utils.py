from __future__ import division, print_function
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve, f1_score, classification_report, auc
import os
import h5py
import seaborn as sns

plt.rcParams["font.family"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.unicode_minus"] = False


def loaddata(input_size, feature):
    """Load training and validation sets from preprocessed HDF5 files."""
    train_data_path = "dataset/processed/train.hdf5"
    train_label_path = "dataset/processed/trainlabel.hdf5"
    test_data_path = "dataset/processed/test.hdf5"
    test_label_path = "dataset/processed/testlabel.hdf5"

    with h5py.File(train_data_path, 'r') as f:
        X_train = f['data'][:]
    with h5py.File(train_label_path, 'r') as f:
        y_train = f['data'][:]

    with h5py.File(test_data_path, 'r') as f:
        X_val = f['data'][:]
    with h5py.File(test_label_path, 'r') as f:
        y_val = f['data'][:]

    X_train = np.float32(X_train)
    y_train = np.float32(y_train)
    X_val = np.float32(X_val)
    y_val = np.float32(y_val)

    print(f"Training set shape: {X_train.shape}, label shape: {y_train.shape}")
    print(f"Validation set shape: {X_val.shape}, label shape: {y_val.shape}")
    return (X_train, y_train, X_val, y_val)


def print_results(config, model, X, y_true, classes):
    """Print evaluation report and generate confusion matrix heatmap."""
    y_pred = model.predict(X)
    if len(y_pred.shape) > 1:
        y_pred_classes = np.argmax(y_pred, axis=1)
    else:
        y_pred_classes = y_pred

    if len(y_true.shape) > 1 and y_true.shape[1] > 1:
        y_true_classes = np.argmax(y_true, axis=1)
    else:
        y_true_classes = y_true

    print("=" * 50)
    print("Classification Report (Precision / Recall / F1 per class):")
    print(classification_report(y_true_classes, y_pred_classes, target_names=classes))

    cm = confusion_matrix(y_true_classes, y_pred_classes)
    print("=" * 50)
    print("Confusion Matrix (Rows: True Labels, Columns: Predicted Labels):")
    print(cm)

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes,
                annot_kws={'size': 30, 'weight': 'bold'})
    plt.xlabel('Predicted Label', fontsize=30)
    plt.ylabel('True Label', fontsize=30)
    plt.title('Confusion Matrix', fontsize=30)
    plt.gca().tick_params(axis='both', labelsize=30)
    cbar = plt.gca().collections[0].colorbar
    cbar.ax.tick_params(labelsize=30)
    plt.tight_layout()

    save_dir = config.vis_save_dir
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'confusion_matrix_heatmap.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"=" * 50)
    print(f"Confusion matrix heatmap saved to: {save_path}")

    a_idx = classes.index('A')
    a_tp = cm[a_idx, a_idx]
    a_fp = np.sum(cm[:, a_idx]) - a_tp
    a_fn = np.sum(cm[a_idx, :]) - a_tp
    a_precision = a_tp / (a_tp + a_fp) if (a_tp + a_fp) > 0 else 0
    a_recall = a_tp / (a_tp + a_fn) if (a_tp + a_fn) > 0 else 0
    a_f1 = 2 * a_precision * a_recall / (a_precision + a_recall) if (a_precision + a_recall) > 0 else 0

    v_idx = classes.index('V')
    v_tp = cm[v_idx, v_idx]
    v_fp = np.sum(cm[:, v_idx]) - v_tp
    v_fn = np.sum(cm[v_idx, :]) - v_tp
    v_precision = v_tp / (v_tp + v_fp) if (v_tp + v_fp) > 0 else 0
    v_recall = v_tp / (v_tp + v_fn) if (v_tp + v_fn) > 0 else 0
    v_f1 = 2 * v_precision * v_recall / (v_precision + v_recall) if (v_precision + v_recall) > 0 else 0

    print(f"=" * 50)
    print("Key Class Evaluation (Clinically Critical):")
    print(f"Class A (APC)  - Precision: {a_precision:.4f}, Recall: {a_recall:.4f}, F1: {a_f1:.4f}")
    print(f"Class V (PVC)  - Precision: {v_precision:.4f}, Recall: {v_recall:.4f}, F1: {v_f1:.4f}")
    print("=" * 50)


def plot_roc_curves(config, model, X, y_true, classes):
    """Plot multi-class ROC curves."""
    y_pred_proba = model.predict(X)
    n_classes = len(classes)

    if len(y_true.shape) == 2 and y_true.shape[1] == n_classes:
        y_true = np.argmax(y_true, axis=1)

    fpr = dict()
    tpr = dict()
    roc_auc = dict()

    for i in range(n_classes):
        y_true_binary = (y_true == i).astype(int)
        y_score = y_pred_proba[:, i]
        fpr[i], tpr[i], _ = roc_curve(y_true_binary, y_score)
        roc_auc[i] = auc(fpr[i], tpr[i])

    plt.figure(figsize=(12, 10))
    for i, cls in enumerate(classes):
        plt.plot(
            fpr[i], tpr[i], lw=3,
            label=f'{cls} (AUC = {roc_auc[i]:.4f})'
        )

    plt.plot([0, 1], [0, 1], 'k--', lw=3, label='Random Guess (AUC = 0.5000)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)', fontsize=20)
    plt.ylabel('True Positive Rate (TPR)', fontsize=20)
    plt.title('ROC Curve', fontsize=20)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.legend(loc='lower right', fontsize=16)
    plt.grid(alpha=0.3)

    save_dir = config.vis_save_dir
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'roc_curves.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print("=" * 50)
    print("Multi-class ROC AUC Summary:")
    for i, cls in enumerate(classes):
        print(f"Class {cls} - AUC: {roc_auc[i]:.4f}")
    print(f"ROC curves saved to: {save_path}")
    print("=" * 50)


def plot_training_history(history, config):
    """Plot loss and accuracy curves separately."""
    acc_metric = 'accuracy' if 'accuracy' in history.history else 'acc'
    val_acc_metric = 'val_accuracy' if 'val_accuracy' in history.history else 'val_acc'
    max_epoch = len(history.history['loss'])

    plt.figure(figsize=(10, 8))
    plt.plot(history.history['loss'], label='Train Loss', linewidth=4)
    plt.plot(history.history['val_loss'], label='Val Loss', linewidth=4)
    plt.title('Model Loss', fontsize=20)
    plt.xlabel('Epoch', fontsize=20)
    plt.ylabel('Loss', fontsize=20)
    plt.xticks(np.arange(0, max_epoch + 1, 5), fontsize=16)
    plt.yticks(fontsize=16)
    plt.legend(fontsize=16)

    save_dir = config.vis_save_dir
    os.makedirs(save_dir, exist_ok=True)
    loss_curve_path = os.path.join(save_dir, 'training_loss_curve.png')
    plt.tight_layout()
    plt.savefig(loss_curve_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Training loss curve saved to: {loss_curve_path}")

    plt.figure(figsize=(10, 8))
    plt.plot(history.history[acc_metric], label='Train Acc', linewidth=4)
    plt.plot(history.history[val_acc_metric], label='Val Acc', linewidth=4)
    plt.title('Model Accuracy', fontsize=20)
    plt.xlabel('Epoch', fontsize=20)
    plt.ylabel('Accuracy', fontsize=20)
    plt.xticks(np.arange(0, max_epoch + 1, 5), fontsize=16)
    plt.yticks(fontsize=16)
    plt.legend(fontsize=16)

    acc_curve_path = os.path.join(save_dir, 'training_accuracy_curve.png')
    plt.tight_layout()
    plt.savefig(acc_curve_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Training accuracy curve saved to: {acc_curve_path}")