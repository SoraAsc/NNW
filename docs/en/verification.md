# Verification

[Português](../pt/verification.md) | **English**

Run the test suites using `just`:

```sh
just test                 # C++ core tests (20 suites)
just python-test          # Python binding tests (16 tests)
just typescript-test      # TypeScript WASM + Unity WebGL bridge tests
just csharp-test          # C# and Unity runtime tests (.NET 8)
just cross-language-test  # Checkpoint exchange across all bindings
just benchmark 500        # CPU scalar vs SIMD benchmarks
```
