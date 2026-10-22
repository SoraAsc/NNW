"""Train a small NNW CNN on cats and dogs, or classify a local image."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import nnw

SIZE = 32
LABELS = ("cat", "dog")


def prepare(image):
    image = ImageOps.fit(image.convert("RGB"), (SIZE, SIZE))
    return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0


def load_samples(count, seed):
    from datasets import load_dataset

    dataset = load_dataset("microsoft/cats_vs_dogs", split="train", streaming=True)
    dataset = dataset.shuffle(seed=seed, buffer_size=2000)
    samples, labels = [], []
    per_class = [0, 0]
    for item in dataset:
        label = int(item["labels"])
        if per_class[label] >= count // 2:
            continue
        samples.append(prepare(item["image"]))
        labels.append(label)
        per_class[label] += 1
        if len(labels) == count:
            break
    if len(labels) != count:
        raise RuntimeError("Dataset did not provide enough images for both classes")
    return np.asarray(samples), np.asarray(labels, dtype=np.float32)[:, None]


def evaluate(model, inputs, targets, batch_size):
    predictions = np.concatenate([
        model.predict(inputs[start:start + batch_size])
        for start in range(0, len(inputs), batch_size)
    ])
    return float(np.mean((predictions >= 0.5) == targets)), predictions


def gallery(inputs, targets, predictions, path):
    canvas = Image.new("RGB", (4 * 160, 3 * 190), "white")
    draw = ImageDraw.Draw(canvas)
    for i in range(min(12, len(inputs))):
        x, y = (i % 4) * 160, (i // 4) * 190
        pixels = (inputs[i].transpose(1, 2, 0) * 255).astype(np.uint8)
        canvas.paste(Image.fromarray(pixels).resize((160, 160)), (x, y))
        probability = float(predictions[i, 0])
        draw.text((x + 4, y + 162), f"True: {LABELS[int(targets[i, 0])]}", fill="black")
        draw.text((x + 4, y + 176), f"Pred: {LABELS[int(probability >= .5)]} ({probability:.2f} dog)", fill="black")
    canvas.save(path)


def split_samples(inputs, targets, training_count, validation_count, test_count):
    """Reserve evaluation samples first; increasing training_count preserves them."""
    partitions = [[], [], []]
    for label in range(2):
        indices = np.flatnonzero(targets[:, 0] == label)
        validation_end = validation_count // 2
        test_end = validation_end + test_count // 2
        partitions[1].extend(indices[:validation_end])
        partitions[2].extend(indices[validation_end:test_end])
        partitions[0].extend(indices[test_end:test_end + training_count // 2])
    return [(inputs[indices], targets[indices]) for indices in partitions]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1000, help="Number of training images")
    parser.add_argument("--validation-samples", type=int, default=900)
    parser.add_argument("--test-samples", type=int, default=900)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("cats-vs-dogs-output"))
    parser.add_argument("--model", type=Path, help="Load a model for --image")
    parser.add_argument("--image", type=Path, help="Classify a local image instead of training")
    args = parser.parse_args()
    if args.image:
        if not args.model:
            parser.error("--image requires --model")
        with Image.open(args.image) as image, nnw.Sequential.load(args.model) as model:
            probability = float(model.predict(prepare(image)[None])[0, 0])
            print(f"Prediction: {LABELS[int(probability >= .5)]}; dog score: {probability:.4f}")
        return
    counts = (args.samples, args.validation_samples, args.test_samples)
    if any(count < 2 or count % 2 for count in counts) or args.epochs < 1 or args.batch_size < 1:
        parser.error("Sample counts must be positive even integers >= 2; epochs and batch size must be positive")
    inputs, targets = load_samples(sum(counts), args.seed)
    (train_x, train_y), (validation_x, validation_y), (test_x, test_y) = split_samples(
        inputs, targets, *counts)
    print(f"Images: train={len(train_x)}, validation={len(validation_x)}, test={len(test_x)}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with nnw.Sequential(input_shape=(3, SIZE, SIZE)) as model:
        model.conv2d(8, 3, "relu", padding=1).max_pool2d(2)
        model.conv2d(16, 3, "relu", padding=1).max_pool2d(2)
        model.flatten().dense(32, "relu").dense(1, "sigmoid")
        model.compile(optimizer=nnw.AdamW(0.001), loss=nnw.BinaryCrossEntropy(),
                      epochs=1, batch_size=args.batch_size)
        best_accuracy = -1.0
        best_epoch = 0
        for epoch in range(args.epochs):
            history = model.fit(train_x, train_y)
            accuracy, _ = evaluate(model, validation_x, validation_y, args.batch_size)
            print(f"Epoch {epoch + 1}/{args.epochs}: loss={history.losses[-1]:.4f}, validation accuracy={accuracy:.1%}", flush=True)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_epoch = epoch + 1
                model.save(args.output / "model.nnw")
    # Consult the test set only after selecting the model using validation.
    with nnw.Sequential.load(args.output / "model.nnw") as best_model:
        accuracy, predictions = evaluate(best_model, test_x, test_y, args.batch_size)
        print(f"Best epoch: {best_epoch}; final test accuracy: {accuracy:.1%}")
        gallery(test_x, test_y, predictions, args.output / "predictions.jpg")
    print(f"Saved model and prediction gallery to {args.output}")


if __name__ == "__main__":
    main()
