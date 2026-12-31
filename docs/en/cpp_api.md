# C ABI from C++

[Português](../pt/cpp_api.md) | **English**

You can link against `nn.so` / `nn.dll` and include [`include/api_nn.h`](../../include/api_nn.h) directly from C++ when you need a stable C ABI across compilers or shared libraries.

For idiomatic C++17 (RAII, `std::vector`, exceptions), prefer [`include/nnw/nnw.h`](../../include/nnw/nnw.h) — see [C++ Guide](cpp_guide.md).
