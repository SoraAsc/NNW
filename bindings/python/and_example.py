"""Minimal NNW example: learn the AND logic gate."""

from pathlib import Path

import numpy as np

from nnw import AdamW, BinaryCrossEntropy, sequential


def main():
    # Each row is one sample: [input_a, input_b].
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
    y = np.array([[0], [0], [0], [1]], dtype=np.float32)

    # Build, compile, train, and predict with the shortest recommended API.
    model = (
        sequential(2)
        .dense(1, "sigmoid")
        .compile(
            optimizer=AdamW(learning_rate=0.01),
            loss=BinaryCrossEntropy(),
            epochs=3000,
            batch_size=4,
        )
    )

    history = model.fit(X, y)

    checkpoint = Path("and_model.nnw")
    model.save(checkpoint)
    restored = model.load(checkpoint)
    predictions = restored.predict(X)

    print(f"Final loss: {history.losses[-1]:.5f}")
    print("AND predictions:")
    for sample, prediction in zip(X, predictions):
        print(f"  {sample.astype(int).tolist()} -> {prediction[0]:.4f}")

    restored.close()
    model.close()
    # Comment this line if you want to reuse the trained model later.
    checkpoint.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
