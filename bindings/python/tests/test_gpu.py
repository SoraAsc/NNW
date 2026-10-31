import unittest

import numpy as np
import nnw


def build_cnn(activations=("relu", "tanh"), head="sigmoid"):
    """A small convolutional network with deterministic weights."""
    model = nnw.Sequential(input_shape=(2, 42, 42))
    model.conv2d(16, 5, activations[0], stride=2)
    model.conv2d(32, 3, activations[1], stride=2)
    model.flatten().dense(64, head).dense(4)
    count = model.export_parameters().size
    weights = np.random.default_rng(3).standard_normal(count) * 0.05
    model.import_parameters(weights.astype(np.float32))
    return model


class GpuDefaultsTests(unittest.TestCase):
    def test_cpu_is_the_default_and_the_switch_is_explicit(self):
        if not nnw.gpu_available():
            self.assertFalse(nnw.gpu_enabled())
            self.assertIsNone(nnw.gpu_device())
            return
        self.assertIsInstance(nnw.gpu_device(), str)
        previous = nnw.gpu_enabled()
        try:
            nnw.set_gpu_enabled(True)
            self.assertTrue(nnw.gpu_enabled())
            nnw.set_gpu_enabled(False)
            self.assertFalse(nnw.gpu_enabled())
        finally:
            nnw.set_gpu_enabled(previous)


@unittest.skipUnless(nnw.gpu_available(), "no GPU build/device available")
class GpuResultsMatchCpuTests(unittest.TestCase):
    """With the GPU switched on, results must match the CPU kernels."""

    def setUp(self):
        self.previous = nnw.gpu_enabled()

    def tearDown(self):
        nnw.set_gpu_enabled(self.previous)

    def run_on(self, gpu, function):
        nnw.set_gpu_enabled(gpu)
        with build_cnn() as model:
            return function(model)

    def test_training_matches_cpu(self):
        rng = np.random.default_rng(0)
        x = rng.random((64, 2, 42, 42), dtype=np.float32)
        y = rng.random((64, 4), dtype=np.float32)

        def train(model):
            before = model.predict(x)
            model.compile(
                optimizer=nnw.SGD(learning_rate=0.01), epochs=2, batch_size=64, shuffle=False
            )
            model.fit(x, y)
            return before, model.predict(x)

        cpu = self.run_on(False, train)
        gpu = self.run_on(True, train)
        for expected, actual in zip(cpu, gpu):
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)

    def test_inspect_matches_cpu_after_a_gpu_forward(self):
        x = np.random.default_rng(0).random((64, 2, 42, 42), dtype=np.float32)

        def run(model):
            output = model.predict(x)
            layers = model.inspect().layers
            return output, [(l.input_stats.mean, l.output_stats.mean) for l in layers]

        cpu_output, cpu_stats = self.run_on(False, run)
        gpu_output, gpu_stats = self.run_on(True, run)
        np.testing.assert_allclose(gpu_output, cpu_output, atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(gpu_stats, cpu_stats, atol=1e-5, rtol=1e-4)

    def test_repeated_forward_and_small_batches(self):
        x = np.random.default_rng(1).random((64, 2, 42, 42), dtype=np.float32)
        with build_cnn() as model:
            nnw.set_gpu_enabled(False)
            expected = model.predict(x)
            nnw.set_gpu_enabled(True)
            for _ in range(2):  # reusing pooled buffers must not corrupt results
                np.testing.assert_allclose(model.predict(x), expected, atol=1e-5, rtol=1e-4)
            # Too little work for the GPU: the CPU path answers.
            np.testing.assert_allclose(model.predict(x[:1]), expected[:1], atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
