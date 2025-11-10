# Super Resolution (SRGAN-style)

This repository implements an SRGAN-style super-resolution pipeline using TensorFlow / Keras. The project includes model definitions, data utilities, training loop code (in a notebook), and saved model checkpoints.

## Repository layout

- `data.py` — dataset utilities and preprocessing helpers.
- `generator.py` — generator architecture (residual blocks + sub-pixel upsampling).
- `discriminator.py` — discriminator architecture.
- `loss.py` — loss definitions (VGG perceptual loss wrapper and others).
- `train.py` — (script entrypoint, if present) training workflow.
- `SR_GAN_v1.ipynb`, `SR_GAN (1).ipynb` — notebooks that contain full model build and training loops.
- `models/` — saved weights (examples: `pretrained_generator.h5`, `generator_epoch_100.h5`, `generator_27.h5`).
- `dataset/` — put your data here (detailed layout below).
- `samples/` — generated outputs / sample visualizations.

## What this code (notebook) shows

The main notebook (`SR_GAN_v1.ipynb`) demonstrates:
- A generator that uses an initial Conv -> multiple residual blocks -> Conv -> sub-pixel upsampling (depth_to_space) -> final Conv.
- A discriminator composed of several Conv2D blocks with BatchNorm and LeakyReLU; final dense layers produce a scalar output.
- A VGGLoss implemented by extracting `block5_conv4` features from VGG19 and using MSE between features.
- A custom training loop that computes adversarial and perceptual (VGG) losses and updates generator and discriminator optimizers.
- Example evaluation helpers that compute PSNR and SSIM and plot LR / HR / SR triplets.

Key hyperparameters and defaults used in the notebook:
- Low (LR) input patch size: 128 px
- High (HR) target patch size: 256 px
- Learning rate: 3e-4
- Epochs (example): 30
- Batch size (example): 16
- Generator residual blocks: 8

These values are set in the notebook and can be changed for experiments.

## Dataset layout

Place your dataset under the `dataset/` directory with this structure:

```
dataset/
	Raw Data/
		high_res/
		low_res/    # optional if you supply LR images directly
	train/
		high_res/
		low_res/
	val/
		high_res/
		low_res/
```

If you only have high-res images, the notebook shows how to create low-res counterparts by downsampling.

## Quick start (macOS / zsh)

1. Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

2. Install core dependencies (recommended):

```bash
pip install --upgrade pip
pip install tensorflow numpy pillow opencv-python matplotlib h5py tqdm
```

Use the GPU-enabled TensorFlow build appropriate for your environment if you have a GPU.

3. Open the notebook `SR_GAN_v1.ipynb` in JupyterLab / Notebook to run the step-by-step workflow, or run `train.py` if you prefer a script-based run (check `train.py` for available CLI options).

## Training notes (from notebook)

- The notebook creates a tf.data pipeline that reads paired LR/HR image files, resizes them to the expected sizes, and zips LR/HR datasets into training pairs.
- The perceptual loss uses VGG19 features from the `block5_conv4` layer (VGGLoss wrapper in the notebook).
- Generator loss used in the notebook example:

	gen_loss = 0.006 * content_loss + 1e-3 * adv_loss

	where content_loss is the VGG perceptual MSE and adv_loss is binary cross-entropy against the discriminator.

- Discriminator loss is the sum of BCE losses for real and fake samples.
- Checkpointing: the notebook saves the generator each epoch to `models/generator_model_{epoch}.h5` and there are example checkpoints in `models/`.

## Inference example

Below is a minimal example that matches the notebook's expectations. Adapt preprocessing to match your pipeline (range and dtype):

```python
from tensorflow import keras
from PIL import Image
import numpy as np

# Load generator architecture and/or model
model = keras.models.load_model('models/pretrained_generator.h5', compile=False)

# Load LR image and preprocess (example assumes 0-255 uint8 inputs expected by the notebook helpers)
img = Image.open('dataset/val/low_res/example.png').convert('RGB')
lr = img.resize((128, 128), Image.BICUBIC)  # or match notebook pipeline
arr = np.array(lr).astype('float32')
arr = np.expand_dims(arr, axis=0)

# Predict
sr = model.predict(arr)

# Postprocess and save
sr_img = np.clip(sr[0], 0, 255).astype('uint8')
Image.fromarray(sr_img).save('samples/example_sr.png')
```

If the model file only contains weights (e.g., `generator_27.h5` saved via `model.save_weights()`), instantiate the architecture via `build_generator(num_res_blocks=8)` (see `SR_GAN_v1.ipynb`) and then call `model.load_weights('models/generator_27.h5')`.

## Evaluation (metrics)

The notebook provides `compute_metrics` / `evaluate` functions that compute PSNR and SSIM per sample using `tf.image.psnr` and `tf.image.ssim`. These expect images scaled to the same range (notably the notebook uses 0-255 range when computing metrics).

## Notebooks

- `SR_GAN_v1.ipynb` — primary step-by-step example: data loading, model build (`build_generator`, `build_discriminator_keras`), VGGLoss, training loop, checkpointing, and evaluation plots.
