import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from generator import build_generator
from discriminator import build_discriminator
from loss import mse_content_loss, adversarial_loss_Gen, perceptual_loss, bce_loss
from data import load_dataset_pair
import os


def pretrain_generator(generator, optimizer, dataset, steps):
    step = 0
    for lr_images, hr_images in dataset:
        with tf.GradientTape() as tape:
            sr_images = generator(lr_images, training=True)
            loss = mse_content_loss(hr_images, sr_images)
        gradients = tape.gradient(loss, generator.trainable_variables)
        optimizer.apply_gradients(zip(gradients, generator.trainable_variables))
        if step % 100 == 0:
            print(f"Pre-training Step {step}/{steps}, Loss: {loss.numpy()}")
        step += 1
        if step >= steps:
            break
    generator.save_weights('models/pretrained_generator.weights.h5')  # Using .h5 extension


def train_srgan(generator, discriminator, generator_optimizer, discriminator_optimizer, dataset, steps, lower_lr_steps):
    total_steps = steps + lower_lr_steps
    step = 0
    for lr_images, hr_images in dataset:
        # Train the discriminator
        with tf.GradientTape() as disc_tape:
            sr_images = generator(lr_images, training=False)
            real_output = discriminator(hr_images, training=True)
            fake_output = discriminator(sr_images, training=True)
            d_loss_fake = bce_loss(tf.zeros_like(fake_output), fake_output)
            d_loss_real = bce_loss(tf.ones_like(real_output), real_output)
            
            d_loss = d_loss_fake + d_loss_real
            
        gradients_of_discriminator = disc_tape.gradient(d_loss, discriminator.trainable_variables)
        discriminator_optimizer.apply_gradients(zip(gradients_of_discriminator, discriminator.trainable_variables))

        # Train the generator
        with tf.GradientTape() as gen_tape:
            sr_images = generator(lr_images, training=True)
            fake_output = discriminator(sr_images, training=False)
            g_loss = perceptual_loss(hr_images, sr_images, fake_output)

        gradients_of_generator = gen_tape.gradient(g_loss, generator.trainable_variables)
        generator_optimizer.apply_gradients(zip(gradients_of_generator, generator.trainable_variables))

        if step % 100 == 0:
            print(f"Step {step}/{total_steps}, D Loss: {d_loss.numpy()}, G Loss: {g_loss.numpy()}, D Real: {d_loss_real.numpy()}, D Fake: {d_loss_fake.numpy()}")

        if step % 1000 == 0:
            # save the model
            generator.save_weights('models/generator' + '_epoch'+str(step)+'.weights.h5')
            
        if step == steps:
            # Adjust learning rates
            generator_optimizer.learning_rate.assign(1e-5)
            discriminator_optimizer.learning_rate.assign(1e-5)

        step += 1
        if step >= total_steps:
            break

    generator.save_weights('models/generator.weights.h5')
    discriminator.save_weights('models/discriminator.weights.h5')
    


def validate_generator(generator, val_dataset):
    psnr_values = []
    for lr_images, hr_images in val_dataset:
        sr_images = generator(lr_images, training=False)
        # Rescale images from [-1,1] to [0,1]
        hr_images_rescaled = (hr_images + 1.0) / 2.0
        sr_images_rescaled = (sr_images + 1.0) / 2.0
        current_psnr = tf.image.psnr(hr_images_rescaled, sr_images_rescaled, max_val=1.0)
        psnr_values.append(current_psnr)
    mean_psnr = tf.reduce_mean(tf.concat(psnr_values, axis=0))
    return mean_psnr.numpy()

def __main__():
    # Define directories and image sizes
    train_low_res_dir = 'dataset/train/low_res'
    train_high_res_dir = 'dataset/train/high_res'
    val_low_res_dir = 'dataset/val/low_res'
    val_high_res_dir = 'dataset/val/high_res'
    img_size_low = 64  # Example low-res dimension
    img_size_high = 256  # Example high-res dimension

    # Load training and validation datasets
    train_dataset = load_dataset_pair(train_low_res_dir, train_high_res_dir, img_size_low, img_size_high)
    val_dataset = load_dataset_pair(val_low_res_dir, val_high_res_dir, img_size_low, img_size_high)

    # Batch and prefetch the datasets
    BATCH_SIZE = 4
    train_dataset = train_dataset.batch(BATCH_SIZE).prefetch(buffer_size=tf.data.AUTOTUNE)
    val_dataset = val_dataset.batch(BATCH_SIZE).prefetch(buffer_size=tf.data.AUTOTUNE)

    # Build models
    generator = build_generator(num_res_blocks=16)
    discriminator = build_discriminator()

    # Optimizers with learning rates as variables
    generator_lr = 1e-4
    discriminator_lr = 1e-4
    generator_optimizer = Adam(learning_rate=generator_lr, beta_1=0.9)
    discriminator_optimizer = Adam(learning_rate=discriminator_lr, beta_1=0.9)

    # Pre-training
    pretrain_steps = 1000  # Total update iterations
    pretrain_generator(generator, generator_optimizer, train_dataset, pretrain_steps)

    # Load pre-trained weights
    generator.load_weights('models/pretrained_generator.weights.h5')

    # SRGAN Training
    steps = 10000  # First 100,000 update iterations at lr=1e-4
    lower_lr_steps = 1000  # Next 100,000 update iterations at lr=1e-5
    train_srgan(generator, discriminator, generator_optimizer, discriminator_optimizer, train_dataset, steps, lower_lr_steps)



if __name__ == "__main__":
    __main__()