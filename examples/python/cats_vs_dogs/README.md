# Cats versus dogs

Train a small RGB image classifier using NNW. The dataset comes from
[microsoft/cats_vs_dogs on Hugging Face](https://huggingface.co/datasets/microsoft/cats_vs_dogs).
The script streams a shuffled, balanced subset; Hugging Face manages its download cache.
The first run requires internet access.

From the repository root, install the Python binding and example dependencies:

```sh
python -m pip install -e bindings/python
python -m pip install -r examples/python/cats_vs_dogs/requirements.txt
python examples/python/cats_vs_dogs/train.py --samples 1000 --epochs 10
```

For a source checkout, compile and copy the current native library before running:

```sh
cmake -S . -B build-python -DCMAKE_BUILD_TYPE=Release
cmake --build build-python -j
python bindings/python/prepare_runtime.py build-python
```

Repeat these steps after native API changes, even with an editable Python install.
An editable install updates Python code but does not rebuild the native library.
Release wheels already include the native library and do not require compilation.
If the library is
outside the standard build directories, set `NNW_LIBRARY_PATH` to its absolute path.

The model uses two Conv2D/ReLU/MaxPool2D blocks, Flatten, a dense hidden layer and
one sigmoid output. Images are center cropped, resized to 32×32 RGB, normalized to
[0, 1], and stored in channel-first order. Label 0 is cat; label 1 is dog.
`--samples` controls training images only. Validation and test each use 900
images by default, configurable with `--validation-samples` and `--test-samples`.
Each set is balanced. With the same seed and evaluation counts, increasing
`--samples` preserves validation and test images. Evaluation images are reserved
before training images from the same shuffled dataset stream. No augmentation is applied.
Each epoch reports training loss and validation accuracy; the best validation model
is saved as `model.nnw`. Only after training finishes is that model evaluated on
the test set. `predictions.jpg` shows test images. This is a learning example; accuracy depends on
sample count, training duration and initialization. `--seed` controls data selection,
not native model initialization.

Outputs go to `cats-vs-dogs-output/model.nnw` and `predictions.jpg`. The latter shows
held-out test images, true labels and predictions. Use a saved model on your own image:

```sh
python examples/python/cats_vs_dogs/train.py --model cats-vs-dogs-output/model.nnw --image photo.jpg
```

This example uses Python for dataset access and visualization. All model operations
are available in the other bindings. Load `model.nnw` there and apply the same RGB
crop, resize, normalization and channel ordering to reproduce inference.

For a larger run (training and final testing happen in the same command):

```sh
python examples/python/cats_vs_dogs/train.py --samples 6000 --epochs 20 --batch-size 32
```

Keep the same seed and validation/test counts when comparing runs to preserve the evaluation sets.
Selecting settings repeatedly from final test results makes that set part of
model selection; use validation accuracy for those decisions.
