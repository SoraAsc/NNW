#pragma once
#include <cmath>
#include <iostream>

inline bool check_close(float actual, float expected, float tolerance, const char* message) {
  if (std::isfinite(actual) && std::fabs(actual - expected) <= tolerance) return true;
  std::cerr << "FAIL: " << message << " (actual=" << actual << ", expected=" << expected << ")\n";
  return false;
}

inline int finish_tests(int failures) {
  if (failures != 0) { std::cerr << failures << " test(s) failed\n"; return 1; }
  std::cout << "All tests passed\n";
  return 0;
}
