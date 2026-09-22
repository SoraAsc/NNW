import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import nnw


class PythonBindingTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
        self.y = np.array([[0], [1], [1], [0]], dtype=np.float32)

    def test_minimal_api_trains_and_predicts(self):
        model = (nnw.sequential(2)
                 .dense(2, "tanh")
                 .dense(1, "sigmoid")
                 .compile(optimizer=nnw.AdamW(0.03),
                          loss=nnw.BinaryCrossEntropy(),
                          epochs=3, batch_size=4))
        try:
            history = model.fit(self.x, self.y)
            prediction = model.predict(self.x)
            self.assertEqual(prediction.shape, (4, 1))
            self.assertEqual(len(history.losses), 1)
            self.assertTrue(np.isfinite(prediction).all())
        finally:
            model.close()

    def test_detailed_api_and_callback_state(self):
        model = nnw.Sequential(
            layers=[nnw.layers.Dense(2, "tanh"),
                    nnw.layers.Dense(1, "sigmoid")],
            input_shape=(2,),
        )
        updates = []
        try:
            model.compile(optimizer=nnw.optimizers.SGD(0.05),
                          loss=nnw.losses.BinaryCrossEntropy(),
                          epochs=2, batch_size=4, shuffle=False)
            history = model.fit(self.x, self.y,
                                callback=updates.append)
            self.assertEqual(len(updates), 2)
            self.assertEqual(len(history.losses), 2)
            update = updates[-1]
            self.assertIsInstance(update, nnw.TrainingUpdate)
            self.assertIsInstance(update.state, nnw.ModelState)
            self.assertEqual(len(update.state.layers), 2)
            layer = update.state.layers[0]
            self.assertIsInstance(layer, nnw.LayerState)
            self.assertEqual(len(layer.parameters), 2)
            self.assertIsInstance(layer.parameters[0].stats, nnw.TensorStats)
            self.assertIsNotNone(layer.parameters[0].gradient_stats)
        finally:
            model.close()

    def test_inspection_and_parameter_round_trip(self):
        model = nnw.sequential(2).dense(1, "sigmoid")
        try:
            before = model.export_parameters().copy()
            state = model.inspect()
            self.assertEqual(state.total_parameters, 3)
            self.assertEqual(state.layers[0].parameters[0].name, "weights")
            self.assertEqual(state.layers[0].parameters[1].shape, (1,))

            changed = before + 1.0
            model.import_parameters(changed)
            np.testing.assert_allclose(model.export_parameters(), changed)
            model.import_parameters(before)
            np.testing.assert_allclose(model.export_parameters(), before)
        finally:
            model.close()

    def test_inspector_snapshots_are_complete_and_read_only(self):
        model = (nnw.sequential(2)
                 .dense(2, nnw.Activation.RELU)
                 .dense(1, nnw.Activation.SIGMOID)
                 .compile(optimizer=nnw.SGD(0.01), loss=nnw.MSE(),
                          epochs=1, batch_size=4, shuffle=False))
        try:
            model.fit(self.x, self.y)
            state = model.inspect()
            self.assertEqual(state.total_parameters, 9)
            first = state.layers[0]
            self.assertIn("Dense Layer", first.name)
            self.assertIsNotNone(first.input)
            self.assertIsNotNone(first.output)
            self.assertEqual(first.input.shape, (4, 2))
            self.assertEqual(first.output.shape, (4, 2))
            self.assertEqual(first.input_stats.count, 8)
            self.assertEqual(first.output_stats.count, 8)
            self.assertEqual(first.parameters[0].gradient_name, "weights")
            self.assertEqual(first.parameters[0].gradient_stats.count, 4)
            with self.assertRaises(ValueError):
                first.parameters[0].data[0] = 0.0
            with self.assertRaises(ValueError):
                first.output.data[0] = 0.0
        finally:
            model.close()

    def test_context_manager_and_public_validation(self):
        with nnw.Sequential(layers=[nnw.Dense(1, "sigmoid")],
                            input_shape=(2,)) as model:
            with self.assertRaises(TypeError):
                model.add("not a layer")
            with self.assertRaises(TypeError):
                model.compile(optimizer=object())
            with self.assertRaises(TypeError):
                model.compile(loss=object())
            with self.assertRaises(ValueError):
                nnw.Dense(0)
            with self.assertRaises(ValueError):
                nnw.sequential(0)
            model.compile(loss=nnw.MSE())
            with self.assertRaises(TypeError):
                model.fit(self.x, self.y, callback=object())

    def test_full_checkpoint_round_trip(self):
        model = (nnw.sequential(2)
                 .dense(3, "tanh")
                 .dense(1, "sigmoid"))
        try:
            expected = model.predict(self.x)
            with TemporaryDirectory() as directory:
                path = Path(directory) / "model.nnw"
                model.save(path)
                restored = nnw.Sequential.load(path)
                try:
                    np.testing.assert_allclose(restored.predict(self.x), expected)
                    self.assertEqual(restored.input_dim, 2)
                    self.assertEqual(len(restored.inspect().layers), 2)
                finally:
                    restored.close()
                path.write_bytes(b"not an nnw checkpoint")
                with self.assertRaises(nnw.NNError):
                    nnw.Sequential.load(path)
        finally:
            model.close()

    def test_validation_errors(self):
        model = nnw.sequential(2)
        try:
            with self.assertRaises(RuntimeError):
                model.predict(self.x)
            model.dense(1, "sigmoid").compile(loss=nnw.MSE(), epochs=1)
            with self.assertRaises(ValueError):
                model.fit(np.zeros((2, 3), dtype=np.float32),
                          np.zeros((2, 1), dtype=np.float32))
            with self.assertRaises(ValueError):
                model.import_parameters(np.zeros(2, dtype=np.float32))
        finally:
            model.close()


if __name__ == "__main__":
    unittest.main()
