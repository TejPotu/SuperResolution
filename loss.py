import tensorflow.keras.backend as K
import tensorflow as tf
from tensorflow.keras.applications import VGG19
from tensorflow.keras.models import Model
from tensorflow.keras.applications.vgg19 import preprocess_input

class PerceptualLoss(tf.keras.losses.Loss):
    def __init__(self):
        super(PerceptualLoss, self).__init__()
        self.vgg = self.build_vgg()
    
    def build_vgg(self):
        # Load pre-trained VGG19 model and extract features from 'block5_conv4' layer
        vgg = VGG19(weights='imagenet', include_top=False)
        vgg.trainable = False  # Freeze the VGG19 model
        # Get output from 'block5_conv4' layer
        model = Model(inputs=vgg.input, outputs=vgg.get_layer('block5_conv4').output)
        return model
    
    def call(self, hr, sr):
        """
        Computes the perceptual loss between the high-resolution and super-resolved images.
        
        Parameters:
        hr (Tensor): High-resolution image tensor of shape (batch_size, height, width, channels)
        sr (Tensor): Super-resolved image tensor of shape (batch_size, height, width, channels)
        
        Returns:
        Tensor: Computed perceptual loss
        """
        # Compute feature representations
        hr_features = self.vgg(hr)
        sr_features = self.vgg(sr)
        
        # Compute mean squared error between feature representations
        loss = tf.reduce_mean(tf.square(hr_features - sr_features))
        return loss
    
def mse_content_loss(y_true, y_pred):
    return K.mean(K.square(y_pred - y_true))

def adversarial_loss_Gen(discriminator_output):
    # We will minimize -log(D(G(z))) instead of log(1 - D(G(z)))
    return -K.mean(K.log(discriminator_output))

def bce_loss(y_true, y_pred):
    return K.mean(K.binary_crossentropy(y_true, y_pred))

def perceptual_loss(y_true, y_pred, discriminator_output):
    # MSE content loss
    content_loss = PerceptualLoss()(y_true, y_pred)
    
    # Adversarial loss
    # gen_loss = adversarial_loss_Gen(discriminator_output)
    gen_loss = bce_loss(tf.ones_like(discriminator_output), discriminator_output)
    
    # Combined loss with weighting for the adversarial component
    combined_loss = 0.06 * content_loss + 1e-3 * gen_loss
    return combined_loss
