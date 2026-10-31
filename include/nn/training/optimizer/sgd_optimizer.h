#pragma once
#include "nn/training/optimizer/optimizer.h"

class SGD : public Optimizer {
public:
  SGD(Model& model, float learning_rate);
  void step() override;
  void zero_grad() override;
  float learning_rate() const override { return m_learning_rate; }
  void set_learning_rate(float learning_rate) override { m_learning_rate = learning_rate; }

private:
  Model& m_model;
  float m_learning_rate;
};
