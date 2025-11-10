import tensorflow as tf
from tensorflow.keras import layers, Model


class res_block(layers.Layer): 
    def __init__(self, filters, kernel_size):
        super(res_block, self).__init__()
        self.conv1 = layers.Conv2D(filters, kernel_size, padding='same')
        self.bn1 = layers.BatchNormalization()
        self.prelu = layers.PReLU(shared_axes=[1, 2])
        self.conv2 = layers.Conv2D(filters, kernel_size, padding='same')
        self.bn2 = layers.BatchNormalization()
    def call(self, inputs):
        x = self.conv1(inputs)
        x = self.bn1(x)
        x = self.prelu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        return x + inputs

class sub_pixel_conv2d(layers.Layer):
    def __init__(self, filters, kernel_size, scale):
        super(sub_pixel_conv2d, self).__init__()
        self.conv2d = layers.Conv2D(filters, kernel_size, padding='same')
        self.scale = scale
        self.prelu = layers.PReLU(shared_axes=[1, 2])
    def call(self, inputs):
        x = self.conv2d(inputs)
        x = tf.nn.depth_to_space(x, self.scale)
        x = self.prelu(x)
        return x


def build_generator(num_res_blocks):
    # input layer
    input_lr = layers.Input(shape=(None, None, 3))

    # initial conv layer
    x = layers.Conv2D(64, kernel_size=(9, 9), strides=(1, 1), padding='same')(input_lr)
    x = layers.PReLU(shared_axes=[1, 2])(x)

    # save the output of the first conv layer to add later
    x_skip = x

    # B residual blocks
    for _ in range(num_res_blocks):
        x = res_block(64, (3, 3))(x)

    # add the skip connection
    x = layers.Conv2D(64, kernel_size=(3, 3), strides=(1, 1), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Add()([x_skip, x])

    # upsampling blocks
    x = sub_pixel_conv2d(256, (3, 3), 2)(x)
    x = sub_pixel_conv2d(256, (3, 3), 2)(x)

    # output conv layer
    output_sr = layers.Conv2D(3, kernel_size=(9, 9), strides=(1, 1), padding='same')(x)

    # final model
    model = Model(inputs=input_lr, outputs=output_sr)
    return model

# Assuming B is the number of residual blocks
# B = 16  # Replace with the actual number of residual blocks you want to use
# generator_model = build_generator(num_res_blocks=B)
# generator_model.summary()
