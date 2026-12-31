#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>

#if !defined(__EMSCRIPTEN__)
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#endif

namespace nnw::backend::cpu {

#if defined(__EMSCRIPTEN__)

inline std::size_t thread_count() { return 1; }

template <typename Fn> inline void parallel_for(std::size_t count, Fn &&fn) {
  for (std::size_t i = 0; i < count; ++i) fn(i);
}

#else

class ThreadPool {
public:
  static ThreadPool &instance() {
    static ThreadPool pool;
    return pool;
  }

  std::size_t num_threads() const { return m_workers.size() + 1; }

  template <typename Fn> void parallel_for(std::size_t count, Fn &&fn) {
    if (count <= 1 || m_workers.empty() || m_busy.exchange(true, std::memory_order_acquire)) {
      for (std::size_t i = 0; i < count; ++i) fn(i);
      return;
    }

    struct BusyGuard {
      std::atomic<bool> &flag;
      ~BusyGuard() { flag.store(false, std::memory_order_release); }
    } guard{m_busy};

    std::atomic<std::size_t> next_index{0};
    auto worker_fn = [&]() {
      while (true) {
        const std::size_t idx = next_index.fetch_add(1, std::memory_order_relaxed);
        if (idx >= count) break;
        fn(idx);
      }
    };

    {
      std::lock_guard<std::mutex> lock(m_mutex);
      m_task = worker_fn;
      m_active_workers = m_workers.size();
      ++m_generation;
    }
    m_cv_start.notify_all();

    worker_fn();

    std::unique_lock<std::mutex> lock(m_mutex);
    m_cv_done.wait(lock, [&]() { return m_active_workers == 0; });
  }

private:
  ThreadPool() {
    std::size_t target = std::thread::hardware_concurrency();
    if (target == 0) target = 1;
    target = std::min<std::size_t>(target, 8);
#if defined(_MSC_VER)
    char *env_buf = nullptr;
    std::size_t env_len = 0;
    if (_dupenv_s(&env_buf, &env_len, "NNW_THREADS") == 0 && env_buf) {
      const long parsed = std::strtol(env_buf, nullptr, 10);
      if (parsed >= 1 && parsed <= 64) target = static_cast<std::size_t>(parsed);
      std::free(env_buf);
    }
#else
    if (const char *env = std::getenv("NNW_THREADS")) {
      const long parsed = std::strtol(env, nullptr, 10);
      if (parsed >= 1 && parsed <= 64) target = static_cast<std::size_t>(parsed);
    }
#endif
    for (std::size_t i = 1; i < target; ++i) {
      m_workers.emplace_back([this]() { worker_loop(); });
    }
  }

  ~ThreadPool() {
#if defined(_WIN32)
    // Joining std::thread inside a Windows DLL static destructor deadlocks on the loader lock.
    for (std::thread &worker : m_workers) {
      if (worker.joinable()) worker.detach();
    }
#else
    {
      std::lock_guard<std::mutex> lock(m_mutex);
      m_stop = true;
      ++m_generation;
    }
    m_cv_start.notify_all();
    for (std::thread &worker : m_workers) worker.join();
#endif
  }

  void worker_loop() {
    std::size_t seen_generation = 0;
    while (true) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_cv_start.wait(lock, [&]() { return m_generation != seen_generation; });
        if (m_stop) return;
        seen_generation = m_generation;
        task = m_task;
      }
      if (task) task();
      {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (--m_active_workers == 0) m_cv_done.notify_one();
      }
    }
  }

  std::atomic<bool> m_busy{false};

  std::vector<std::thread> m_workers;
  std::mutex m_mutex;
  std::condition_variable m_cv_start;
  std::condition_variable m_cv_done;
  std::function<void()> m_task;
  std::size_t m_generation = 0;
  std::size_t m_active_workers = 0;
  bool m_stop = false;
};

inline std::size_t thread_count() { return ThreadPool::instance().num_threads(); }

template <typename Fn> inline void parallel_for(std::size_t count, Fn &&fn) {
  ThreadPool::instance().parallel_for(count, std::forward<Fn>(fn));
}

#endif

} // namespace nnw::backend::cpu
