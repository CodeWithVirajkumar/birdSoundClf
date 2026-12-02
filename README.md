# Bird Sound Classification Using VGG16

A deep learning project that classifies bird species from audio recordings using **Mel spectrograms** and **VGG16 transfer learning** with TensorFlow/Keras.

The notebook reads audio files and their `.svl` annotation files, extracts labeled audio segments, converts each segment into a Mel spectrogram image, and trains a VGG16-based classifier to predict the bird species.

## Project Overview

Bird vocalizations contain useful patterns for identifying species. This project converts annotated audio segments into visual time-frequency representations and uses a convolutional neural network to classify them.

### Workflow

1. Read audio files and corresponding `.svl` annotation files.
2. Match annotation files to their audio recordings.
3. Extract each labeled segment using its start time and duration.
4. Load audio as mono at **22,050 Hz** using Librosa.
5. Generate a **128-band Mel spectrogram** and convert it to decibels.
6. Normalize the spectrogram and resize it to **224 × 224**.
7. Convert the single-channel spectrogram into three channels and apply VGG16 preprocessing.
8. Train a VGG16-based classifier using the species labels.
9. Save the best checkpoint according to validation accuracy.

## Model Architecture

The notebook uses **VGG16 pretrained on ImageNet** as its feature extractor, with `include_top=False`.

The model head is:

- Global Average Pooling 2D
- Batch Normalization
- Dense layer with 1,026 units and ReLU activation
- Batch Normalization
- Dropout (0.5)
- Dense layer with 512 units and ReLU activation
- Batch Normalization
- Dropout (0.5)
- Output Dense layer with softmax activation, sized to the number of species classes

The notebook freezes most VGG16 layers and marks `block5_conv1`, `block5_conv2`, and `block5_conv3` as trainable. This is a transfer-learning setup with partial fine-tuning.

**Training configuration**

| Setting | Value |
|---|---|
| Input spectrogram size | 224 × 224 × 3 |
| Sample rate | 22,050 Hz |
| Mel bands | 128 |
| FFT size | 2,048 |
| Hop length | 512 |
| Batch size | 32 |
| Maximum epochs | 40 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Loss | Sparse categorical cross-entropy |
| Metric | Accuracy |
| Best checkpoint | `best_vgg16.keras` |

Training uses `ModelCheckpoint` to save the best validation-accuracy checkpoint, `ReduceLROnPlateau` to reduce the learning rate when validation loss stops improving, and `EarlyStopping` to stop training when validation accuracy does not improve for six epochs.

## Dataset Structure

The notebook expects a dataset with separate `Training` and `Validation` directories for both audio and annotations.

```text
birdSound/
├── audio/
│   ├── Training/
│   │   └── audio files (.wav, .mp3, .flac, .ogg)
│   └── Validation/
│       └── audio files (.wav, .mp3, .flac, .ogg)
└── annotation/
    ├── Training/
    │   └── annotation files (.svl)
    └── Validation/
        └── annotation files (.svl)
```

Each `.svl` annotation file should correspond to an audio file with the same filename stem. The notebook reads annotation points from the XML structure and uses their `frame`, `duration`, and `label` attributes to create labeled segments.

The species classes are derived from the labels present in the training and validation annotations. Therefore, the class names and number of classes depend on the dataset.

> **Dataset note:** The notebook currently uses a Kaggle-specific path. Update `AUDIO_DIR`, `ANNOTATION_DIR`, and `DATASET_DIR` to match your environment. Make sure the annotation frame/time units in your dataset are consistent with the conversion used in `read_annotations()`.

## Requirements

- Python
- TensorFlow
- NumPy
- Librosa
- A Jupyter Notebook environment
- The annotated bird audio dataset

The notebook imports the following main libraries:

```text
numpy
librosa
tensorflow
```

It also uses Python's built-in `os` and `xml.etree.ElementTree` modules.

## Installation

1. Clone or download this repository.

   ```bash
   git clone <your-repository-url>
   cd <your-repository-folder>
   ```

2. Create and activate a virtual environment (optional but recommended).

   **Windows:**
   ```bash
   py -m venv .venv
   .venv\Scripts\activate
   ```

   **Linux/macOS:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the dependencies.

   ```bash
   pip install numpy librosa tensorflow jupyter
   ```

4. Place the dataset in the expected directory structure and update the dataset paths in the notebook.

5. Launch Jupyter Notebook.

   ```bash
   jupyter notebook
   ```

6. Open `clf5(5).ipynb` and run the cells in order.

Use a TensorFlow-compatible Python version and install a TensorFlow build suitable for your operating system and hardware. GPU training requires compatible GPU drivers and libraries; CPU training may take longer.

## Training

The notebook:

- Loads and parses the annotations.
- Creates a mapping between species names and integer class IDs.
- Generates spectrograms from annotated audio segments.
- Builds TensorFlow datasets from Python generators.
- Shuffles and batches the training data.
- Trains the VGG16-based model for up to 40 epochs, with early stopping and learning-rate reduction.
- Saves the best checkpoint to `best_vgg16.keras`.

The notebook uses `tf.distribute.MirroredStrategy()` to support training across multiple compatible GPUs. On a machine with only one GPU or CPU, check the TensorFlow device configuration and adapt the distribution strategy if needed.

## Model Output

The model predicts a probability distribution over the bird species classes using a softmax output layer. The predicted class is the class with the highest probability.

The checkpoint filename is:

```text
best_vgg16.keras
```

The notebook configures a best-validation-accuracy checkpoint, but it does not currently include a separate evaluation report, confusion matrix, or standalone inference script. These can be added to assess performance on held-out recordings and predict species for new audio files.

## Important Notes

- Audio segments that fail to load or are too short are skipped.
- The dataset must contain matching audio and annotation files.
- Keep the same class-to-index mapping when interpreting predictions from a saved model.
- For a reliable final evaluation, use a test set that was not used for training or model selection.
- The notebook derives classes from both training and validation annotations. For a stricter experimental setup, define the class mapping from training data and handle unseen validation labels explicitly.
- Confirm the annotation timing conversion in the notebook matches the `.svl` format and dataset.
- The notebook imports `MIN_DURATION`, but the current spectrogram-generation function checks audio length rather than applying that constant as a duration filter.

## Future Improvements

- Add a separate test set and report accuracy, precision, recall, and F1-score.
- Generate a confusion matrix to identify species that are difficult to distinguish.
- Add a script for inference on new audio recordings.
- Save the class mapping alongside the model.
- Improve robustness to noisy recordings and class imbalance.
- Cache preprocessed spectrograms if repeated audio decoding slows training.
- Document the dataset source, license, and species list in the repository.

## Repository Contents

```text
.
├── clf5(5).ipynb       # Data preparation, spectrogram generation, and model training
├── best_vgg16.keras    # Generated best checkpoint (after training)
└── README.md           # Project documentation
```

The model file is generated during training and may not be present in the repository until you save or download it.

## License

Add a license to this repository if you intend to distribute or reuse the project. Also check the dataset's license and attribution requirements before sharing the audio or annotations.
