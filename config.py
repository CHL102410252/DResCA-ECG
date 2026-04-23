#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse
import os

parser = argparse.ArgumentParser()


def add_argument_group(name):
    return parser.add_argument_group(name)


# Data Processing Parameters
data_processing_arg = add_argument_group('Data Processing')
data_processing_arg.add_argument('--split', type=bool, default=True,
                                 help='Whether to split into training and test sets')
data_processing_arg.add_argument('--downloading', type=bool, default=False,
                                 help='Whether to download raw data')
data_processing_arg.add_argument('--input_size', type=int, default=330,
                                 help='Input signal length for the model (total length around R-peak)')
data_processing_arg.add_argument('--pre_peak', type=int, default=150,
                                 help='Samples before R-peak (150 pts ~ 0.417s @360Hz), covering P-wave and PR interval')
data_processing_arg.add_argument('--post_peak', type=int, default=179,
                                 help='Samples after R-peak (179 pts ~ 0.497s @360Hz), covering ST segment and T-wave')
data_processing_arg.add_argument('--exclude_records', type=str, default='102,104,107,217',
                                 help='Record numbers to exclude (comma-separated); these contain paced beats')
data_processing_arg.add_argument('--target_classes', type=str, default='N,V,A,R,L',
                                 help='Target classes (comma-separated): N(Normal), V(PVC), A(APC), R(RBBB), L(LBBB)')
data_processing_arg.add_argument('--data_dir', type=str,
                                 default=os.path.join(os.path.dirname(__file__), 'dataset'),
                                 help='Path to raw data directory')
data_processing_arg.add_argument('--output_dir', type=str,
                                 default=os.path.join(os.path.dirname(__file__), 'dataset/processed'),
                                 help='Path to save processed data')
data_processing_arg.add_argument('--random_seed', type=int, default=42,
                                 help='Random seed for reproducible data splitting')
data_processing_arg.add_argument('--sample_rate', type=int, default=360,
                                 help='ECG sampling rate in Hz (MIT-BIH default is 360Hz)')
data_processing_arg.add_argument('--max_normal_samples', type=int, default=20000,
                                 help='Maximum number of Normal (N) beats for class balancing')
data_processing_arg.add_argument('--test_size', type=float, default=0.2,
                                 help='Test set ratio (0-1), default 0.2')

# Wavelet Denoising Parameters
data_processing_arg.add_argument('--wavelet_type', type=str, default='db4',
                                 help='Wavelet type for denoising (db4 recommended for ECG)')
data_processing_arg.add_argument('--wavelet_level', type=int, default=3,
                                 help='Wavelet decomposition level (3 balances denoising and feature preservation)')

# Data Augmentation Parameters
data_augmentation_arg = add_argument_group('Data Augmentation')
data_augmentation_arg.add_argument('--augment_noise', type=bool, default=False,
                                   help='Add Gaussian noise augmentation')
data_augmentation_arg.add_argument('--noise_snr', type=float, default=20.0,
                                   help='Noise SNR in dB (higher means less noise)')
data_augmentation_arg.add_argument('--augment_shift', type=bool, default=False,
                                   help='Add time-shift augmentation (simulates R-peak detection error)')
data_augmentation_arg.add_argument('--shift_range', type=int, default=5,
                                   help='Time shift range in samples (random +/- 5)')
data_augmentation_arg.add_argument('--augment_scale', type=bool, default=False,
                                   help='Add amplitude scaling augmentation')
data_augmentation_arg.add_argument('--scale_range', type=str, default='0.8,1.2',
                                   help='Amplitude scaling range (two comma-separated values)')
data_augmentation_arg.add_argument('--data_augment_ratio', type=float, default=0.2,
                                   help='Data augmentation ratio (0.0-1.0), proportion of samples to augment')

# Model Architecture Parameters
model_architecture_arg = add_argument_group('Model Architecture')
model_architecture_arg.add_argument('--model_type', type=str, default='resnet',
                                    help='Model type for comparative experiments')
model_architecture_arg.add_argument('--filter_length', type=int, default=16,
                                    help='Number of filters (channels) in convolution layers')
model_architecture_arg.add_argument('--kernel_size', type=int, default=16,
                                    help='1D convolution kernel size (16 pts ~ 0.044s @360Hz)')
model_architecture_arg.add_argument('--drop_rate', type=float, default=0.2,
                                    help='Dropout rate for overfitting prevention')
model_architecture_arg.add_argument('--n_blocks', type=int, default=8,
                                    help='Number of residual blocks (controls model depth)')
model_architecture_arg.add_argument('--fc_units', type=int, default=128,
                                    help='Number of units in fully-connected layer')

# Model Training Parameters
model_training_arg = add_argument_group('Model Training')
model_training_arg.add_argument('--feature', type=str, default="MLII",
                                help='Training feature lead (MLII/V1 etc., standard MIT-BIH lead)')
model_training_arg.add_argument('--epochs', type=int, default=35,
                                help='Training epochs')
model_training_arg.add_argument('--batch', type=int, default=256,
                                help='Training batch size')
model_training_arg.add_argument('--patience', type=int, default=10,
                                help='Early stopping patience')
model_training_arg.add_argument('--min_lr', type=float, default=0.00005,
                                help='Minimum learning rate')
model_training_arg.add_argument('--learning_rate', type=float, default=0.0003,
                                help='Optimizer initial learning rate')
model_training_arg.add_argument('--checkpoint_path', type=str,
                                default=os.path.join(os.path.dirname(__file__), 'models/checkpoints'),
                                help='Model checkpoint save path')
model_training_arg.add_argument('--resume_epoch', type=int, default=0,
                                help='Epoch to resume training from (0 means start from scratch)')
model_training_arg.add_argument('--trained_model', type=str, default=None,
                                help='Path to a trained model for evaluation')
model_training_arg.add_argument('--handle_imbalance', type=bool, default=True,
                                help='Handle class imbalance using class weights')
model_training_arg.add_argument('--save_best_only', type=bool, default=True,
                                help='Only save the model with best validation performance')
model_training_arg.add_argument('--save_results', type=bool, default=True,
                                help='Save evaluation results (accuracy, F1, etc.)')

# Explainability Parameters
explainability_arg = add_argument_group('Explainability')
explainability_arg.add_argument('--vis_samples', type=int, default=20,
                                help='Number of samples per class to visualize (for Grad-CAM, etc.)')
explainability_arg.add_argument('--vis_save_dir', type=str,
                                default=os.path.join(os.path.dirname(__file__), 'results/grad_cam'),
                                help='Directory to save Grad-CAM heatmaps')


def get_config():
    config, unparsed = parser.parse_known_args()

    # Parse comma-separated arguments
    config.exclude_records = config.exclude_records.split(',') if config.exclude_records else []
    config.target_classes = config.target_classes.split(',') if config.target_classes else []
    config.scale_range = tuple(map(float, config.scale_range.split(','))) if config.scale_range else (0.8, 1.2)

    # Core parameter validation
    assert len(config.target_classes) > 0, "Target classes cannot be empty. Specify at least one class."

    config.window_size = config.pre_peak + config.post_peak + 1
    assert config.window_size == config.input_size, \
        f"Window size mismatch: pre_peak({config.pre_peak})+post_peak({config.post_peak})+1 = {config.window_size} != input_size({config.input_size})"

    assert config.epochs >= 1, "Epochs must be >= 1"
    assert config.batch >= 1, "Batch size must be >= 1"
    assert 0 < config.drop_rate < 1, "Dropout rate must be in (0,1)"
    assert config.learning_rate > 0, "Learning rate must be > 0"
    assert config.min_lr <= config.learning_rate, "Minimum learning rate cannot exceed initial learning rate"
    assert 0 < config.test_size < 1, "Test size ratio must be in (0,1)"

    # Data augmentation validation
    assert 0 <= config.data_augment_ratio <= 1, "Data augmentation ratio must be in [0,1]"
    if config.augment_noise:
        assert config.noise_snr > 0, "Noise SNR must be > 0 dB"
    if config.augment_shift:
        assert config.shift_range >= 1, "Shift range must be >= 1"
    if config.augment_scale:
        assert len(config.scale_range) == 2 and config.scale_range[0] < config.scale_range[1], \
            "Scale range must be two values with left < right"

    # Create necessary directories
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(config.vis_save_dir, exist_ok=True)
    os.makedirs(config.checkpoint_path, exist_ok=True)

    # Auxiliary parameters (auto-computed)
    config.model_metrics = ['accuracy']
    config.class_to_idx = {cls: i for i, cls in enumerate(config.target_classes)}
    config.num_classes = len(config.target_classes)
    config.param_version = "v1.0"

    return config