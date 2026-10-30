import unittest

import numpy as np
import nnw


@unittest.skipUnless(nnw.gpu_device(), "no GPU build/device available")
class GPUTests(unittest.TestCase):
    def test_gpu_matches_cpu_for_conv_and_dense(self):
        rng = np.random.default_rng(0)
        x = rng.random((64, 2, 42, 42), dtype=np.float32)
        y = rng.random((64, 4), dtype=np.float32)

        def run(gpu):
            nnw.set_gpu_enabled(gpu)
            with nnw.Sequential(input_shape=(2, 42, 42)) as model:
                model.conv2d(32, 5, "relu", stride=2).conv2d(64, 3, "relu", stride=2, padding=1)
                model.flatten().dense(128, "relu").dense(4)
                n = model.export_parameters().size
                weights = np.random.default_rng(1).standard_normal(n).astype(np.float32) * 0.05
                model.import_parameters(weights)
                before = model.predict(x)
                model.compile(optimizer=nnw.SGD(learning_rate=0.01), epochs=2, batch_size=64,
                              shuffle=False)
                model.fit(x, y)
                return before, model.predict(x)

        try:
            cpu = run(False)
            gpu = run(True)
        finally:
            nnw.set_gpu_enabled(True)
        for expected, actual in zip(cpu, gpu):
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)


@unittest.skipUnless(nnw.gpu_device(), "no GPU build/device available")
class GPUResidentTests(unittest.TestCase):
    """The whole network runs on the device; host-side views must still be correct."""

    def build(self):
        model = nnw.Sequential(input_shape=(2, 42, 42))
        model.conv2d(16, 5, "relu", stride=2).conv2d(32, 3, "tanh", stride=2).flatten()
        model.dense(64, "sigmoid").dense(4)
        n = model.export_parameters().size
        model.import_parameters(
            (np.random.default_rng(3).standard_normal(n) * 0.05).astype(np.float32)
        )
        return model

    def test_inspect_matches_cpu_after_gpu_forward(self):
        x = np.random.default_rng(0).random((64, 2, 42, 42), dtype=np.float32)

        def stats(gpu):
            nnw.set_gpu_enabled(gpu)
            with self.build() as model:
                out = model.predict(x)
                state = model.inspect()
                return out, [
                    (layer.input_stats.mean, layer.output_stats.mean) for layer in state.layers
                ]

        try:
            cpu_out, cpu_stats = stats(False)
            gpu_out, gpu_stats = stats(True)
        finally:
            nnw.set_gpu_enabled(True)
        np.testing.assert_allclose(gpu_out, cpu_out, atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(gpu_stats, cpu_stats, atol=1e-5, rtol=1e-4)

    def test_forward_twice_and_cpu_fallback_for_small_batches(self):
        x = np.random.default_rng(1).random((64, 2, 42, 42), dtype=np.float32)
        with self.build() as model:
            nnw.set_gpu_enabled(False)
            expected = model.predict(x)
            nnw.set_gpu_enabled(True)
            for _ in range(2):  # reuse of pooled buffers must not corrupt results
                np.testing.assert_allclose(model.predict(x), expected, atol=1e-5, rtol=1e-4)
            small = model.predict(x[:1])  # below the GPU threshold: CPU path
            np.testing.assert_allclose(small, expected[:1], atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
