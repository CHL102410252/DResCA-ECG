#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import division, print_function
from keras.models import Model
from keras.layers import Input, Conv1D, Dense, add, Dropout, MaxPooling1D, Activation, BatchNormalization, Flatten, Concatenate
from keras.optimizers import Adam
from keras import backend as K
from keras.layers import GlobalAveragePooling1D
from keras.layers import Multiply, Reshape


def multi_scale_first_conv(inputs, filter_length, kernel_size):
    """
    Multi-scale initial convolution layer.
    Captures ECG morphological patterns at varying receptive fields:
      - Branch 1: small kernel  (local fine details, e.g., P-wave onset)
      - Branch 2: standard kernel (primary receptive field, e.g., QRS complex)
      - Branch 3: large kernel (broad contextual patterns, e.g., T-wave)
    """
    # Branch 1: small kernel
    b1 = Conv1D(filters=max(1, filter_length // 2),
                kernel_size=max(1, kernel_size // 2),
                padding='same',
                strides=1,
                kernel_initializer='he_normal')(inputs)
    b1 = BatchNormalization()(b1)
    b1 = Activation('relu')(b1)

    # Branch 2: standard kernel
    b2 = Conv1D(filters=filter_length,
                kernel_size=kernel_size,
                padding='same',
                strides=1,
                kernel_initializer='he_normal')(inputs)
    b2 = BatchNormalization()(b2)
    b2 = Activation('relu')(b2)

    # Branch 3: large kernel
    b3 = Conv1D(filters=max(1, filter_length // 2),
                kernel_size=kernel_size * 2,
                padding='same',
                strides=1,
                kernel_initializer='he_normal')(inputs)
    b3 = BatchNormalization()(b3)
    b3 = Activation('relu')(b3)

    # Concatenate multi-scale features and project to target channels via 1x1 conv
    merged = Concatenate()([b1, b2, b3])
    out = Conv1D(filters=filter_length,
                 kernel_size=1,
                 padding='same',
                 strides=1,
                 kernel_initializer='he_normal')(merged)
    out = BatchNormalization()(out)
    out = Activation('relu')(out)
    return out


def first_conv_block(inputs, filter_length, kernel_size, drop_rate):
    """First residual block: multi-scale stem + two standard conv layers."""
    # Multi-scale feature extraction (replaces single-scale first layer)
    layer = multi_scale_first_conv(inputs, filter_length, kernel_size)

    # Shortcut: identity mapping (channels already match via 1x1 projection)
    shortcut = layer

    # Two subsequent standard convolution layers
    layer = Conv1D(filters=filter_length,
                   kernel_size=kernel_size,
                   padding='same',
                   strides=1,
                   kernel_initializer='he_normal')(layer)
    layer = BatchNormalization()(layer)
    layer = Activation('relu')(layer)
    layer = Dropout(drop_rate)(layer)
    layer = Conv1D(filters=filter_length,
                   kernel_size=kernel_size,
                   padding='same',
                   strides=1,
                   kernel_initializer='he_normal')(layer)

    return add([shortcut, layer])


def main_loop_blocks(input_layer, config):
    """
    Progressive Dynamic Residual Blocks.
    Features:
      - Stage-adaptive channel expansion (16 -> 32 -> 64)
      - Selective downsampling (only after 4th block, every 3 blocks)
      - Dynamic shortcut matching via 1x1 projection
    """
    layer = input_layer
    filter_length = config.filter_length
    n_blocks = config.n_blocks

    for block_index in range(n_blocks):
        # Selective downsampling: dynamic rhythm based on depth
        is_downsample = (block_index >= 4) and (block_index % 3 == 0)
        subsample_length = 2 if is_downsample else 1

        # Dynamic channel expansion: double every 4 blocks after stage 0
        shortcut = MaxPooling1D(pool_size=subsample_length)(layer)
        if block_index % 4 == 0 and block_index > 0:
            filter_length *= 2
            shortcut = Conv1D(filters=filter_length,
                              kernel_size=1,
                              padding='same',
                              kernel_initializer='he_normal')(shortcut)

        # Main path: two convolution layers
        layer = BatchNormalization()(layer)
        layer = Activation('relu')(layer)
        layer = Conv1D(filters=filter_length,
                       kernel_size=config.kernel_size,
                       padding='same',
                       strides=subsample_length,
                       kernel_initializer='he_normal',
                       name=f'res_conv_{block_index}_1')(layer)
        layer = BatchNormalization()(layer)
        layer = Activation('relu')(layer)
        layer = Dropout(config.drop_rate)(layer)
        layer = Conv1D(filters=filter_length,
                       kernel_size=config.kernel_size,
                       padding='same',
                       strides=1,
                       kernel_initializer='he_normal',
                       name=f'res_conv_{block_index}_2')(layer)

        # Residual connection with dynamically matched shortcut
        layer = add([shortcut, layer])

    return layer


def adaptive_channel_attention(input_layer, ratio=8):
    """
    Adaptive Channel Attention (ACA).
    Adaptively recalibrates channel-wise feature responses based on global statistics.
    The compression ratio auto-adjusts to the current channel dimension.
    """
    channel = input_layer.shape[-1].value
    # Ensure ratio does not exceed channel capacity
    actual_ratio = min(ratio, max(1, channel // 2))

    avg_pool = GlobalAveragePooling1D()(input_layer)
    dense1 = Dense(channel // actual_ratio, activation='relu', use_bias=False)(avg_pool)
    dense2 = Dense(channel, activation='sigmoid', use_bias=False)(dense1)
    attention = Reshape((1, channel))(dense2)
    output = Multiply()([input_layer, attention])
    return output


def output_block(input_layer, fc_units, drop_rate, num_classes):
    """Output block with posterior adaptive channel attention."""
    layer = BatchNormalization()(input_layer)
    layer = Activation('relu')(layer)
    # Posterior adaptive channel attention (placed exclusively after final residual stage)
    layer = adaptive_channel_attention(layer, ratio=8)
    layer = GlobalAveragePooling1D()(layer)
    layer = Dense(fc_units, activation='relu')(layer)
    layer = Dropout(drop_rate)(layer)
    outputs = Dense(num_classes, activation='softmax')(layer)
    return outputs


def ECG_model(config):
    """Build the complete DResCA model (Keras version)."""
    inputs = Input(shape=(config.input_size, 1), name='input')

    layer = first_conv_block(inputs,
                             filter_length=config.filter_length,
                             kernel_size=config.kernel_size,
                             drop_rate=config.drop_rate)
    layer = main_loop_blocks(layer, config)
    outputs = output_block(layer,
                           fc_units=config.fc_units,
                           drop_rate=config.drop_rate,
                           num_classes=config.num_classes)

    adam = Adam(
        lr=config.learning_rate,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-8,
        decay=config.min_lr / config.epochs,
        clipvalue=1.0
    )

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=adam,
        loss='categorical_crossentropy',
        metrics=config.model_metrics
    )

    print(f"Model input shape: {(config.input_size, 1)}")
    print(f"Total residual blocks: {config.n_blocks}")
    print(f"Target classes: {config.num_classes}")
    model.summary()

    return model
