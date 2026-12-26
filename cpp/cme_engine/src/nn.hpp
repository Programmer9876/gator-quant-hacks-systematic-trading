// nn.hpp -- a small neural-network kit: dense layers, an LSTM, Adam, and the "maximise the Sharpe ratio" loss.
//
// Written for this project (no library). All weights of a network live in one list, so the optimiser, copying the best
// version and averaging are one-liners. Everything is single precision and single threaded: train several networks at the
// same time (one per core) instead of one network on several cores, then the result never depends on the core count.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <vector>

#include "rng.hpp"

namespace cme::nn {

using std::size_t;
using FVec = std::vector<float>;

// ---------------------------------------------------------------- weights and optimiser
struct Weights {
    FVec w, g;                                 // values and gradients
    size_t add(int n) { const size_t at = w.size(); w.resize(at + static_cast<size_t>(n), 0.0f); g.resize(w.size(), 0.0f); return at; }
    void clear() { std::fill(g.begin(), g.end(), 0.0f); }
};

inline std::atomic<long> skipped_steps{0};     // steps of all networks since the last reset that were left out because the slope was no number

class Adam {
public:
    explicit Adam(double rate = 1e-3, double decay = 0.0) : rate_(rate), decay_(decay) {}
    // One step against the gradient; `clip` limits the length of the whole gradient.
    void step(Weights& p, double clip = 1.0) {
        m_.resize(p.w.size(), 0.0f); v_.resize(p.w.size(), 0.0f);
        double q = 0.0;
        for (float x : p.g) q += static_cast<double>(x) * static_cast<double>(x);
        q = std::sqrt(q);
        if (!std::isfinite(q)) { ++skipped_steps; return; }                // a broken batch changes nothing
        const float k = q > clip ? static_cast<float>(clip / q) : 1.0f;
        ++t_;
        const double c1 = 1.0 - std::pow(0.9, t_), c2 = 1.0 - std::pow(0.999, t_);
        const auto a = static_cast<float>(rate_ * std::sqrt(c2) / c1), d = static_cast<float>(rate_ * decay_);
        for (size_t i = 0; i < p.w.size(); ++i) {
            const float g = p.g[i] * k;
            m_[i] = 0.9f * m_[i] + 0.1f * g;
            v_[i] = 0.999f * v_[i] + 0.001f * g * g;
            p.w[i] -= a * m_[i] / (std::sqrt(v_[i]) + 1e-8f) + d * p.w[i];
        }
    }

private:
    double rate_, decay_;
    int t_ = 0;
    FVec m_, v_;
};

inline float dot(const float* a, const float* b, int n) {
    float s = 0.0f;
    #pragma omp simd reduction(+ : s)
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
inline void axpy(float k, const float* x, float* y, int n) {
    #pragma omp simd
    for (int i = 0; i < n; ++i) y[i] += k * x[i];
}

// ---------------------------------------------------------------- layers (one example at a time; call back() right after)
// y = W x + b
struct Dense {
    int in = 0, out = 0;
    size_t at = 0;                             // place in the weight list: out x in matrix, then out biases
    Dense() = default;
    Dense(Weights& p, int in_, int out_, Rng& r, double gain = 1.0) : in(in_), out(out_), at(p.add((in_ + 1) * out_)) {
        const double s = gain * std::sqrt(2.0 / (in + out));
        for (int i = 0; i < in * out; ++i) p.w[at + static_cast<size_t>(i)] = static_cast<float>(s * r.normal());
    }
    void run(const Weights& p, const float* x, float* y) const {
        const float* w = p.w.data() + at;
        for (int o = 0; o < out; ++o) y[o] = dot(w + static_cast<std::ptrdiff_t>(o) * in, x, in) + w[static_cast<std::ptrdiff_t>(in) * out + o];
    }
    // dy: slope of the loss by y; adds to the weight gradients and (if dx is given) to the slope by x.
    void back(Weights& p, const float* x, const float* dy, float* dx) const {
        float* g = p.g.data() + at;
        const float* w = p.w.data() + at;
        for (int o = 0; o < out; ++o) {
            if (dy[o] == 0.0f) continue;
            axpy(dy[o], x, g + static_cast<std::ptrdiff_t>(o) * in, in);
            g[static_cast<std::ptrdiff_t>(in) * out + o] += dy[o];
            if (dx) axpy(dy[o], w + static_cast<std::ptrdiff_t>(o) * in, dx, in);
        }
    }
};

// Several dense layers with tanh between them and one plain number at the end.
class Mlp {
public:
    Mlp(Weights& p, int in, const std::vector<int>& hidden, Rng& r) {
        int n = in;
        for (int h : hidden) { layer_.emplace_back(p, n, h, r); n = h; }
        layer_.emplace_back(p, n, 1, r, 0.1);
        for (const Dense& d : layer_) value_.emplace_back(static_cast<size_t>(d.out), 0.0f);
        slope_ = value_;
        mask_.assign(layer_.size(), {});
    }
    // drop > 0 (training only): switches off that share of the hidden units at random.
    float run(const Weights& p, const float* x, double drop = 0.0, Rng* r = nullptr) {
        const float* v = x;
        for (size_t l = 0; l < layer_.size(); ++l) {
            layer_[l].run(p, v, value_[l].data());
            if (l + 1 < layer_.size()) {
                for (float& q : value_[l]) q = std::tanh(q);
                mask_[l].clear();
                if (drop > 0.0 && r) for (float& q : value_[l]) { const float m = r->uniform() < drop ? 0.0f : static_cast<float>(1.0 / (1.0 - drop)); mask_[l].push_back(m); q *= m; }
            }
            v = value_[l].data();
        }
        return value_.back()[0];
    }
    // For the example of the last run(): slope of the loss by the output -> adds to the weight gradients.
    void back(Weights& p, const float* x, float d) {
        slope_.back()[0] = d;
        for (size_t l = layer_.size(); l-- > 0;) {
            if (l > 0) std::fill(slope_[l - 1].begin(), slope_[l - 1].end(), 0.0f);
            layer_[l].back(p, l ? value_[l - 1].data() : x, slope_[l].data(), l ? slope_[l - 1].data() : nullptr);
            if (l == 0) break;
            for (size_t i = 0; i < slope_[l - 1].size(); ++i) {
                const float m = mask_[l - 1].empty() ? 1.0f : mask_[l - 1][i];
                const float raw = m > 0.0f ? value_[l - 1][i] / m : 0.0f;                 // tanh before the mask
                slope_[l - 1][i] *= m * (1.0f - raw * raw);
            }
        }
    }

private:
    std::vector<Dense> layer_;
    std::vector<FVec> value_, slope_, mask_;
};

// A long short-term memory layer over a sequence of L steps. Input L x in, state after every step L x H.
class Lstm {
public:
    int in = 0, H = 0;
    Lstm() = default;
    Lstm(Weights& p, int in_, int hidden, Rng& r) : in(in_), H(hidden), gate_(p, in_ + hidden, 4 * hidden, r) {
        for (int i = 0; i < H; ++i) p.w[gate_.at + static_cast<size_t>((in + H) * 4 * H + H + i)] = 1.0f;      // remember by default
    }
    const float* run(const Weights& p, const float* x, int L) {
        L_ = L;
        const auto uH = static_cast<size_t>(H), uI = static_cast<size_t>(in + H), uL = static_cast<size_t>(L);
        z_.assign(uL * uI, 0.0f); a_.assign(uL * 4 * uH, 0.0f); c_.assign((uL + 1) * uH, 0.0f); h_.assign((uL + 1) * uH, 0.0f);
        for (size_t t = 0; t < uL; ++t) {
            float* z = z_.data() + t * uI;
            std::copy(x + t * static_cast<size_t>(in), x + (t + 1) * static_cast<size_t>(in), z);
            std::copy(h_.data() + t * uH, h_.data() + (t + 1) * uH, z + in);
            float* a = a_.data() + t * 4 * uH;                                 // input gate, forget gate, output gate, candidate
            gate_.run(p, z, a);
            for (size_t i = 0; i < 3 * uH; ++i) a[i] = 1.0f / (1.0f + std::exp(-a[i]));
            for (size_t i = 3 * uH; i < 4 * uH; ++i) a[i] = std::tanh(a[i]);
            for (size_t i = 0; i < uH; ++i) {
                const float c = a[uH + i] * c_[t * uH + i] + a[i] * a[3 * uH + i];
                c_[(t + 1) * uH + i] = c;
                h_[(t + 1) * uH + i] = a[2 * uH + i] * std::tanh(c);
            }
        }
        return h_.data() + uH;                                                 // L x H
    }
    // dh: L x H slopes of the loss by the states of the last run().
    void back(Weights& p, const float* dh) {
        const auto uH = static_cast<size_t>(H), uI = static_cast<size_t>(in + H);
        FVec sh(uH, 0.0f), sc(uH, 0.0f), da(4 * uH), dz(uI);
        for (size_t t = static_cast<size_t>(L_); t-- > 0;) {
            const float* a = a_.data() + t * 4 * uH;
            for (size_t i = 0; i < uH; ++i) {
                const float c = c_[(t + 1) * uH + i], tc = std::tanh(c), d = sh[i] + dh[t * uH + i];
                const float dc = sc[i] + d * a[2 * uH + i] * (1.0f - tc * tc);
                da[i] = dc * a[3 * uH + i] * a[i] * (1.0f - a[i]);
                da[uH + i] = dc * c_[t * uH + i] * a[uH + i] * (1.0f - a[uH + i]);
                da[2 * uH + i] = d * tc * a[2 * uH + i] * (1.0f - a[2 * uH + i]);
                da[3 * uH + i] = dc * a[i] * (1.0f - a[3 * uH + i] * a[3 * uH + i]);
                sc[i] = dc * a[uH + i];
            }
            std::fill(dz.begin(), dz.end(), 0.0f);
            gate_.back(p, z_.data() + t * uI, da.data(), dz.data());
            std::copy(dz.begin() + in, dz.end(), sh.begin());
        }
    }

private:
    Dense gate_;
    int L_ = 0;
    FVec z_, a_, c_, h_;
};

// ---------------------------------------------------------------- loss
// r = profit of every day in a batch. Returns the Sharpe ratio per day and writes the slope of (-Sharpe) by every r.
inline double sharpe_loss(const std::vector<double>& r, std::vector<double>& slope) {
    const auto n = static_cast<double>(r.size());
    double m = 0.0, v = 0.0;
    for (double x : r) m += x;
    m /= n;
    for (double x : r) v += (x - m) * (x - m);
    v = v / n + 1e-12;
    const double s = std::sqrt(v);
    slope.resize(r.size());
    for (size_t i = 0; i < r.size(); ++i) slope[i] = -(1.0 / s - m * (r[i] - m) / (v * s)) / n;
    return m / s;
}

}  // namespace cme::nn
