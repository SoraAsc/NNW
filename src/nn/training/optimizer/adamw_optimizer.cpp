#include "nn/training/optimizer/adamw_optimizer.h"
#include "nn/backend/optimizer_backend.h"
#include <cmath>
#include <stdexcept>

AdamW::AdamW(Model &model, float lr, float beta1, float beta2, float eps, float weight_decay)
    : m_model(model), m_learning_rate(lr), m_beta1(beta1), m_beta2(beta2), m_eps(eps),
      m_weight_decay(weight_decay), m_t(0) {
  if (m_learning_rate <= 0.0f) throw std::invalid_argument("AdamW: lr must be > 0");
}

void AdamW::ensure_moments(Tensor *param) {
  if (m_moments.find(param) == m_moments.end())
    m_moments.emplace(param, AdamWMoments(param->shape()));
}

void AdamW::zero_grad() { m_model.clear_state(); }

void AdamW::moments_to_host() {
  namespace gpu = nnw::backend::gpu;
  bool stale = false;
  for (auto &[parameter, moments] : m_moments) {
    if (!moments.on_device) continue;
    stale = true;
    gpu::schedule_download(moments.device_m, moments.m.data(), moments.m.numel());
    gpu::schedule_download(moments.device_v, moments.v.data(), moments.v.numel());
  }
  if (!stale) return;
  if (!gpu::flush_downloads()) throw std::runtime_error("AdamW: GPU readback failed");
  for (auto &[parameter, moments] : m_moments) moments.on_device = false;
}

void AdamW::finish_on_device() {
#ifdef __EMSCRIPTEN__
  // A later step may run in a call that cannot wait for the GPU, so do not leave anything there.
  moments_to_host();
#endif
}

void AdamW::step_on_device() {
  namespace gpu = nnw::backend::gpu;
  std::vector<GpuParameter *> parameters;
  std::vector<AdamWMoments *> states;
  std::vector<gpu::TrainedArray> arrays;
  for (const auto &layer : m_model.layers()) {
    const auto host = layer->get_parameters();
    const auto device = layer->gpu_parameters();
    for (size_t i = 0; i < device.size(); ++i) {
      ensure_moments(host[i].first);
      AdamWMoments &moments = m_moments.at(host[i].first);
      if (!moments.on_device) {
        moments.device_m = gpu::upload(moments.m.data(), moments.m.numel());
        moments.device_v = gpu::upload(moments.v.data(), moments.v.numel());
      }
      parameters.push_back(device[i]);
      states.push_back(&moments);
      arrays.push_back({device[i]->value, device[i]->gradient, moments.device_m, moments.device_v});
    }
  }
  m_t += 1;
  const gpu::AdamWSettings settings{m_learning_rate,
                                    m_beta1,
                                    m_beta2,
                                    static_cast<float>(1.0f - std::pow(m_beta1, (double)m_t)),
                                    static_cast<float>(1.0f - std::pow(m_beta2, (double)m_t)),
                                    m_eps,
                                    m_weight_decay};
  if (!gpu::adamw_step(arrays, settings)) throw std::runtime_error("AdamW: GPU step failed");
  for (size_t i = 0; i < parameters.size(); ++i) {
    parameters[i]->value = arrays[i].value;
    parameters[i]->value_stale = true;
    states[i]->device_m = arrays[i].first_moment;
    states[i]->device_v = arrays[i].second_moment;
    states[i]->on_device = true;
  }
}

void AdamW::step() {
  moments_to_host();
  m_t += 1;
  const float one_minus_beta1 = 1.0f - m_beta1;
  const float one_minus_beta2 = 1.0f - m_beta2;
  // bias correction denominators
  const float bias_correction1 =
      static_cast<float>(1.0 - std::pow(static_cast<double>(m_beta1), static_cast<double>(m_t)));
  const float bias_correction2 =
      static_cast<float>(1.0 - std::pow(static_cast<double>(m_beta2), static_cast<double>(m_t)));

  for (const auto &layer_ptr : m_model.layers()) {
    auto *layer = layer_ptr.get();
    auto params = layer->get_parameters();
    for (auto &pg : params) {
      Tensor *p = pg.first;
      Tensor *g = pg.second;
      if (!p || !g) continue;
      size_t n = p->numel();
      if (n == 0) continue;
      if (g->numel() != n) continue;

      ensure_moments(p);
      AdamWMoments &mom = m_moments.at(p);

      float *p_data = p->data();
      float *g_data = g->data();
      float *m_data = mom.m.data();
      float *v_data = mom.v.data();

      nnw::backend::cpu::adamw_update(p_data, g_data, m_data, v_data, n, m_beta1, m_beta2,
                                      one_minus_beta1, one_minus_beta2, bias_correction1,
                                      bias_correction2, m_eps, m_learning_rate, m_weight_decay);
    }
  }
}
