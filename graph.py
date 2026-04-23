from __future__ import division, print_function
from keras.models import Model
from keras.layers import Input, Conv1D, Dense, add, Dropout, MaxPooling1D, Activation, BatchNormalization, Flatten
from keras.optimizers import Adam
from keras import backend as K
from keras.layers import GlobalAveragePooling1D
from keras.layers import Multiply, Reshape, Lambda


def first_conv_block(inputs, filter_length, kernel_size, drop_rate):
    """Initial convolution block without residual connection."""
    layer = Conv1D(filters=filter_length,
                   kernel_size=kernel_size,
                   padding='same',
                   strides=1,
                   kernel_initializer='he_normal')(inputs)
    layer = BatchNormalization()(layer)
    layer = Activation('relu')(layer)

    shortcut = MaxPooling1D(pool_size=1, strides=1)(layer)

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
    """Main residual blocks: 8 residual connections with downsampling."""
    layer = input_layer
    filter_length = config.filter_length
    n_blocks = config.n_blocks

    for block_index in range(n_blocks):
        is_downsample = (block_index >= 4) and (block_index % 3 == 0)
        subsample_length = 2 if is_downsample else 1

        shortcut = MaxPooling1D(pool_size=subsample_length)(layer)

        if block_index % 4 == 0 and block_index > 0:
            filter_length *= 2
            shortcut = Conv1D(filters=filter_length,
                              kernel_size=1,
                              padding='same',
                              kernel_initializer='he_normal')(shortcut)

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

        layer = add([shortcut, layer])

    return layer


def channel_attention(input_layer, ratio=8):
    """Channel attention mechanism to enhance key channel features."""
    channel = input_layer.shape[-1].value
    avg_pool = GlobalAveragePooling1D()(input_layer)
    dense1 = Dense(channel // ratio, activation='relu', use_bias=False)(avg_pool)
    dense2 = Dense(channel, activation='sigmoid', use_bias=False)(dense1)
    attention = Reshape((1, channel))(dense2)
    output = Multiply()([input_layer, attention])
    return output


def output_block(input_layer, fc_units, drop_rate, num_classes):
    layer = BatchNormalization()(input_layer)
    layer = Activation('relu')(layer)
    layer = channel_attention(layer)
    layer = GlobalAveragePooling1D()(layer)
    layer = Dense(fc_units, activation='relu')(layer)
    layer = Dropout(drop_rate)(layer)
    outputs = Dense(num_classes, activation='softmax')(layer)
    return outputs


def ECG_model(config):
    """Build the complete ECG classification model."""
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