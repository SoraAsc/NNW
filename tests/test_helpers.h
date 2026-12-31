#pragma once

#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

inline bool check_true(bool condition, const char *message) {
  if (condition) return true;
  std::cerr << "FAIL: " << message << '\n';
  return false;
}

inline bool check_close(float actual, float expected, float tolerance, const char *message) {
  if (std::isfinite(actual) && std::fabs(actual - expected) <= tolerance) return true;
  std::cerr << "FAIL: " << message << " (actual=" << actual << ", expected=" << expected << ")\n";
  return false;
}

inline bool check_shape(const std::vector<size_t> &actual, const std::vector<size_t> &expected,
                        const char *message) {
  if (actual == expected) return true;
  std::cerr << "FAIL: " << message << " (shape mismatch)\n";
  return false;
}

template <typename Exception, typename Fn> inline bool check_throws(Fn &&fn, const char *message) {
  try {
    fn();
  } catch (const Exception &) {
    return true;
  } catch (...) {
    std::cerr << "FAIL: " << message << " (threw unexpected exception type)\n";
    return false;
  }
  std::cerr << "FAIL: " << message << " (expected exception was not thrown)\n";
  return false;
}

inline int finish_tests(int failures) {
  if (failures != 0) {
    std::cerr << failures << " test(s) failed\n";
    return 1;
  }
  std::cout << "All tests passed\n";
  return 0;
}
