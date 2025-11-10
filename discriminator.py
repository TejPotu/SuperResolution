import tensorflow as tf
from tensorflow.keras import layers, Model

# Define Conv2D block
class Conv2DBlock(layers.Layer):
    def __init__(self, filters, kernel_size, strides, padding='same'):
        super(Conv2DBlock, self).__init__()
        self.conv2d = layers.Conv2D(filters, kernel_size, strides, padding)
        self.bn = layers.BatchNormalization()
        self.lrelu = layers.LeakyReLU(alpha=0.2)
    def call(self, inputs):
        x = self.conv2d(inputs)
        x = self.bn(x)
        x = self.lrelu(x)
        return x

# Define the discriminator model
def build_discriminator():
    # Input layer
    input_hr = layers.Input(shape=(256, 256, 3))
    
    # Sequence of convolutional layers with increasing filters and strided convolutions
    x = layers.Conv2D(64, kernel_size=(3, 3), strides=(1, 1), padding='same')(input_hr)
    x = layers.LeakyReLU(alpha=0.2)(x)
    
    x = Conv2DBlock(64, (3, 3), (2, 2))(x)
    x = Conv2DBlock(128, (3, 3), (1, 1))(x)
    x = Conv2DBlock(128, (3, 3), (2, 2))(x)
    x = Conv2DBlock(256, (3, 3), (1, 1))(x)
    x = Conv2DBlock(256, (3, 3), (2, 2))(x)
    x = Conv2DBlock(512, (3, 3), (1, 1))(x)
    x = Conv2DBlock(512, (3, 3), (2, 2))(x)
    
    # Flatten the output of the last convolutional layer
    x = layers.Flatten()(x)
    
    # Dense layers
    x = layers.Dense(1024)(x)
    x = layers.LeakyReLU(alpha=0.2)(x)
    x = layers.Dense(1)(x)
    
    # Output layer with sigmoid activation
    output_probability = layers.Activation('sigmoid')(x)

    # Final model
    model = Model(inputs=input_hr, outputs=output_probability)
    return model

# Create the discriminator model
# discriminator_model = build_discriminator()
# discriminator_model.summary()