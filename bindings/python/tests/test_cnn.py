import tempfile
import unittest
from pathlib import Path

import numpy as np
import nnw


class CNNTests(unittest.TestCase):
    def test_training_and_serialization(self):
        inputs = np.ones((2, 1, 6, 6), dtype=np.float32)
        targets = np.array([[0], [1]], dtype=np.float32)
        with nnw.Sequential(input_shape=(1, 6, 6)) as model:
            model.conv2d(2, 3, "relu").max_pool2d(2).flatten().dense(1, "sigmoid")
            model.compile(optimizer=nnw.SGD(), epochs=1, batch_size=2)
            history = model.fit(inputs, targets)
            self.assertTrue(np.isfinite(history.losses).all())
            prediction = model.predict(inputs)
            self.assertEqual(prediction.shape, (2, 1))
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "cnn.nnw"
                model.save(path)
                with nnw.Sequential.load(path) as restored:
                    np.testing.assert_array_equal(restored.predict(inputs), prediction)
            with self.assertRaises(ValueError):
                model.predict(np.ones((2, 6, 6, 1)))
