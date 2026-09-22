"""Detailed NNW example: train and inspect a nonlinear XOR classifier.

This version intentionally exposes more of the API for users who want control
over training, callbacks, inspection, and parameter persistence.
"""

import numpy as np

import nnw


def main():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
    y = np.array([[0], [1], [1], [0]], dtype=np.float32)

    # XOR is nonlinear, so this model needs a hidden layer.
    # Detailed form: the architecture is declared as a reusable layer list.
    with nnw.Sequential(
        layers=[
            nnw.layers.Dense(4, activation="tanh"),
            nnw.layers.Dense(1, activation="sigmoid"),
        ],
        input_shape=(2,),
    ) as model:
        model.compile(
            optimizer=nnw.optimizers.AdamW(learning_rate=0.03),
            loss=nnw.losses.BinaryCrossEntropy(),
            epochs=3000,
            batch_size=4,
            shuffle=True,
        )

        # The callback receives a TrainingUpdate with loss and model state.
        def report(update: nnw.TrainingUpdate):
            if (update.epoch + 1) % 1000 == 0:
                first_layer = update.state.layers[0]
                weights = first_layer.parameters[0]
                gradient = weights.gradient
                gradient_mean = float(gradient.mean()) if gradient is not None else 0.0
                print(
                    f"epoch {update.epoch + 1:4d} | loss {update.loss:.5f} | "
                    f"weight_mean={weights.stats.mean:.5f} | "
                    f"gradient_mean={gradient_mean:.5f}"
                )

        history = model.fit(X, y, callback=report)
        predictions = model.predict(X)

        print("\nXOR predictions:")
        for sample, expected, prediction in zip(X, y, predictions):
            print(
                f"  {sample.astype(int).tolist()} -> "
                f"probability={prediction[0]:.4f}, "
                f"class={int(prediction[0] >= 0.5)}, "
                f"expected={int(expected[0])}"
            )

        print(f"\nInitial loss: {history.losses[0]:.5f}")
        print(f"Final loss:   {history.losses[-1]:.5f}")

        # Inspect layer names, parameter names, shapes, and statistics.
        inspection = model.inspect()
        print(f"\nLayers: {len(inspection.layers)}")
        for index, layer in enumerate(inspection.layers):
            print(f"  layer {index}: {layer.name}")
            for parameter in layer.parameters:
                print(
                    f"    {parameter.name}: shape={parameter.shape}, "
                    f"gradient={parameter.gradient_name}"
                )

        # Save and restore weights. The architecture must be recreated first
        # when loading these parameters into another model.
        saved_parameters = model.export_parameters()
        print(f"Total parameters: {saved_parameters.size}")
        model.reset_parameters()
        model.import_parameters(saved_parameters)
        print("Parameters restored successfully.")


if __name__ == "__main__":
    main()
