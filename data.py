import tensorflow as tf
import os


# Function to decode, crop, and preprocess images
def preprocess_image(image_path, img_size):
    img = tf.io.read_file(image_path)
    img = tf.image.decode_png(img, channels=3)
    img = tf.image.convert_image_dtype(img, tf.float32)  # Scale to [0, 1]
    size = tf.convert_to_tensor([img_size, img_size], dtype=tf.int32)
    img = tf.image.resize(img, size)
    return img

# Function to randomly crop patches
def random_crop(hr_img, hr_crop_size=96, scale=4):
    # Randomly crop HR image
    hr_cropped = tf.image.random_crop(hr_img, size=[hr_crop_size, hr_crop_size, 3])
    # Downsample HR image to get LR image
    lr_cropped = tf.image.resize(hr_cropped, [hr_crop_size // scale, hr_crop_size // scale], method='bicubic')
    return lr_cropped, hr_cropped

# Function to load and prepare a dataset pair (low_res, high_res)
def load_dataset_pair(low_res_dir, high_res_dir, img_size_low, img_size_high):
    # List of image file paths
    low_res_images = [os.path.join(low_res_dir, img_name) for img_name in os.listdir(low_res_dir)]
    high_res_images = [os.path.join(high_res_dir, img_name) for img_name in os.listdir(high_res_dir)]

    # Create tf.data.Dataset from file paths
    low_res_ds = tf.data.Dataset.from_tensor_slices(low_res_images)
    high_res_ds = tf.data.Dataset.from_tensor_slices(high_res_images)

    # Map preprocessing function over dataset
    low_res_ds = low_res_ds.map(lambda x: preprocess_image(x, img_size_low), num_parallel_calls=tf.data.AUTOTUNE)
    high_res_ds = high_res_ds.map(lambda x: preprocess_image(x, img_size_high), num_parallel_calls=tf.data.AUTOTUNE)

    # Zip together low and high resolution datasets
    dataset = tf.data.Dataset.zip((low_res_ds, high_res_ds))

    return dataset


import matplotlib.pyplot as plt

def test_load_dataset_pair(low_res_dir, high_res_dir, img_size_low, img_size_high, num_samples=5):
    # Load the dataset
    dataset = load_dataset_pair(low_res_dir, high_res_dir, img_size_low, img_size_high)
    
    # Take a few samples from the dataset
    for lr_img, hr_img in dataset.take(num_samples):
        # Convert tensors to numpy arrays for plotting
        lr_img = lr_img.numpy()
        hr_img = hr_img.numpy()
        
        # Plot the images
        plt.figure(figsize=(10, 5))
        
        plt.subplot(1, 2, 1)
        plt.title('Low Resolution')
        plt.imshow(lr_img)
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.title('High Resolution')
        plt.imshow(hr_img)
        plt.axis('off')
        
        plt.show()

# Example usage
low_res_dir = 'dataset/train/low_res'
high_res_dir = 'dataset/train/high_res'
img_size_low = 64
img_size_high = 256

test_load_dataset_pair(low_res_dir, high_res_dir, img_size_low, img_size_high)

# Call the test function
test_load_dataset_pair()