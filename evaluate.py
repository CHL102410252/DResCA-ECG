#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
evaluate.py
Standalone evaluation script: load saved weights, run inference on the test set,
and generate four figures identical to those produced during training.

Generated figures (saved to the directory specified by config.vis_save_dir,
default: results/grad_cam/):
1. confusion_matrix_heatmap.png  (confusion matrix heatmap)
2. roc_curves.png              (multi-class ROC curves)
3. training_loss_curve.png     (training loss curve, requires history file)
4. training_accuracy_curve.png (training accuracy curve, requires history file)

Usage:
    python evaluate.py
    python evaluate.py --weights models/MLII-final.hdf5
"""

import os
import argparse
import numpy as np
import glob

from config import get_config
from graph import ECG_model
from utils import loaddata, print_results, plot_roc_curves, plot_training_history


def find_latest_weights(models_dir='models', feature='MLII'):
    """Auto-locate weight file: prefer feature-final.hdf5, otherwise the most recently modified hdf5."""
    target = os.path.join(models_dir, f"{feature}-final.hdf5")
    if os.path.exists(target):
        return target

    hdf5_files = glob.glob(os.path.join(models_dir, "*.hdf5"))
    if hdf5_files:
        return max(hdf5_files, key=os.path.getmtime)

    return None


def load_training_history(weights_path):
    """
    Attempt to load the training history file (training_history.npz).
    If train.py saved the history object, this function loads it and plots
    the loss and accuracy curves.
    """
    base_dir = os.path.dirname(weights_path) if os.path.dirname(weights_path) else 'models'
    candidates = [
        os.path.join(base_dir, 'training_history.npz'),
        os.path.join(base_dir, 'history.npz'),
        'training_history.npz',
        'history.npz'
    ]

    for path in candidates:
        if os.path.exists(path):
            print(f"Found training history: {path}")
            data = np.load(path)

            # Build a lightweight object compatible with Keras History
            class SimpleHistory:
                pass

            h = SimpleHistory()
            h.history = {k: data[k] for k in data.files}
            return h

    return None


def evaluate(config, weights_path=None):
    # ---------- 1. Load dataset ----------
    print("=" * 60)
    print("Loading dataset...")
    X_train, y_train, X_val, y_val = loaddata(config.input_size, config.feature)

    # Expand dimensions to match model input: (N, 330) -> (N, 330, 1)
    X_val_e = np.expand_dims(X_val, axis=2)
    print(f"Test set samples: {X_val_e.shape[0]}, input shape: {X_val_e.shape}")

    # ---------- 2. Build model ----------
    print("=" * 60)
    print("Building model architecture...")
    model = ECG_model(config)

    # ---------- 3. Load weights ----------
    if weights_path is None:
        weights_path = find_latest_weights('models', config.feature)

    if weights_path is None or not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Weight file not found: {weights_path}\n"
            f"Please ensure a .hdf5 file exists in the models/ directory, "
            f"or specify the path via --weights."
        )

    print(f"Loading weights: {os.path.abspath(weights_path)}")
    model.load_weights(weights_path)

    # ---------- 4. Prepare labels ----------
    if len(y_val.shape) > 1 and y_val.shape[1] > 1:
        y_val_classes = np.argmax(y_val, axis=1)
    else:
        y_val_classes = y_val

    # ---------- 5. Generate evaluation figures ----------
    print("=" * 60)
    print("Starting evaluation and generating visualizations...")

    # 5.1 Confusion matrix + classification report
    #     (print_results internally saves confusion_matrix_heatmap.png)
    print_results(config, model, X_val_e, y_val_classes, config.target_classes)

    # 5.2 ROC curves (saves roc_curves.png)
    plot_roc_curves(config, model, X_val_e, y_val_classes, config.target_classes)

    # ---------- 6. Training history curves (optional) ----------
    history = load_training_history(weights_path)
    if history is not None:
        print("=" * 60)
        print("Plotting training history curves...")
        plot_training_history(history, config)
        print("All four figures have been generated successfully.")
    else:
        print("-" * 60)
        print("[Note] training_history.npz not found; skipping loss / accuracy curves.")
        print("To generate the exact same training-history figures, add the following")
        print("code after model.fit() in train.py:")
        print()
        print("    import numpy as np")
        print("    np.savez('models/training_history.npz', **history.history)")
        print()
        print("Figures generated: confusion_matrix_heatmap.png + roc_curves.png")
        print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='ECG Model Evaluation Script')
    parser.add_argument('--weights', type=str, default=None,
                        help='Path to the weight file, e.g., models/MLII-final.hdf5')
    args, unparsed = parser.parse_known_args()

    config = get_config()
    evaluate(config, weights_path=args.weights)