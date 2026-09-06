#pragma once

#if defined(NNW_ENABLE_SIMD)
  #if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(__i386__))

    #include <immintrin.h>

    #define NNW_HAS_AVX_DISPATCH 1
    #define NNW_AVX_TARGET __attribute__((target("avx,fma")))

  #elif defined(__SSE2__)
    #include <emmintrin.h>

    #define NNW_HAS_AVX_DISPATCH 0
    #define NNW_AVX_TARGET

  #else
      #define NNW_HAS_AVX_DISPATCH 0
      #define NNW_AVX_TARGET
  #endif

#else
  #define NNW_HAS_AVX_DISPATCH 0
  #define NNW_AVX_TARGET
#endif