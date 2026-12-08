#include "../src/llama-graph-looped.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr float kEps = 1.0e-6f;

struct Case {
    int64_t embd;
    int64_t streams;
    int64_t tokens;
    int64_t rank;
    int64_t passes;
    float state_scale;
    bool zero_gates;
};

struct Inputs {
    std::vector<float> curr;
    std::vector<float> anchor;
    std::vector<float> prev;
    std::vector<float> norm_curr;
    std::vector<float> norm_anchor;
    std::vector<float> norm_prev;
    std::vector<float> down_curr;
    std::vector<float> down_anchor;
    std::vector<float> down_prev;
    std::vector<float> up_transition;
    std::vector<float> up_mixer;
    std::vector<float> g_state;
    std::vector<float> g_mix;
    std::vector<float> gamma;
    std::vector<float> eps;
};

float patterned(size_t i, int salt) {
    const int value = (int)((i * 17 + (size_t)salt * 11) % 31);
    return (float)(value - 15) / 15.0f;
}

Inputs make_inputs(const Case & c) {
    const size_t state_size = (size_t)(c.embd * c.streams * c.tokens);
    const size_t norm_size = (size_t)(c.embd * c.streams);
    const size_t down_size = (size_t)(c.embd * c.streams * c.rank);
    const size_t up_size = (size_t)(c.rank * c.embd * c.streams);
    Inputs x;
    x.curr.resize(state_size);
    x.anchor.resize(state_size);
    x.prev.resize(state_size);
    x.norm_curr.resize(norm_size);
    x.norm_anchor.resize(norm_size);
    x.norm_prev.resize(norm_size);
    x.down_curr.resize(down_size);
    x.down_anchor.resize(down_size);
    x.down_prev.resize(down_size);
    x.up_transition.resize(up_size);
    x.up_mixer.resize(up_size);
    x.g_state.resize((size_t)(c.streams * c.passes));
    x.g_mix.resize((size_t)(c.streams * c.passes));
    x.gamma.resize((size_t)c.streams);
    x.eps = { kEps };

    for (size_t i = 0; i < state_size; ++i) {
        x.curr[i] = c.state_scale * (0.35f + patterned(i, 1));
        x.anchor[i] = c.state_scale * (-0.10f + patterned(i, 7));
        x.prev[i] = c.state_scale * (0.20f + patterned(i, 13));
    }
    for (size_t i = 0; i < norm_size; ++i) {
        x.norm_curr[i] = 0.78f + 0.19f * patterned(i, 2);
        x.norm_anchor[i] = 0.91f + 0.16f * patterned(i, 5);
        x.norm_prev[i] = 0.87f + 0.13f * patterned(i, 9);
    }
    for (size_t i = 0; i < down_size; ++i) {
        x.down_curr[i] = 0.055f * patterned(i, 3);
        x.down_anchor[i] = 0.061f * patterned(i, 8);
        x.down_prev[i] = 0.049f * patterned(i, 14);
    }
    for (size_t i = 0; i < up_size; ++i) {
        x.up_transition[i] = 0.095f * patterned(i, 4);
        x.up_mixer[i] = 0.083f * patterned(i, 10);
    }
    for (int64_t p = 0; p < c.passes; ++p) {
        for (int64_t s = 0; s < c.streams; ++s) {
            const size_t i = (size_t)(s + c.streams * p);
            x.g_state[i] = c.zero_gates ? 0.0f : -0.24f + 0.17f * (float)p + 0.09f * (float)s;
            x.g_mix[i] = c.zero_gates ? 0.0f : 0.19f - 0.11f * (float)p + 0.07f * (float)s;
        }
    }
    for (int64_t s = 0; s < c.streams; ++s) {
        x.gamma[(size_t)s] = c.zero_gates ? 0.0f : -0.16f + 0.12f * (float)s;
    }
    return x;
}

size_t state_index(const Case & c, int64_t e, int64_t s, int64_t t) {
    return (size_t)(e + c.embd * s + c.embd * c.streams * t);
}

size_t norm_index(const Case & c, int64_t e, int64_t s) {
    return (size_t)(e + c.embd * s);
}

std::vector<float> scalar_group_norm(
        const Case & c, const std::vector<float> & x, const std::vector<float> & weight) {
    std::vector<float> out(x.size());
    for (int64_t t = 0; t < c.tokens; ++t) {
        for (int64_t s = 0; s < c.streams; ++s) {
            float sum = 0.0f;
            for (int64_t e = 0; e < c.embd; ++e) {
                const float v = x[state_index(c, e, s, t)];
                sum += v * v;
            }
            const float inv_rms = 1.0f / std::sqrt(sum / (float)c.embd + kEps);
            for (int64_t e = 0; e < c.embd; ++e) {
                const size_t i = state_index(c, e, s, t);
                out[i] = (x[i] * inv_rms) * weight[norm_index(c, e, s)];
            }
        }
    }
    return out;
}

std::vector<float> scalar_per_stream_rms(
        const Case & c, const std::vector<float> & x) {
    std::vector<float> out((size_t)(c.streams * c.tokens));
    for (int64_t t = 0; t < c.tokens; ++t) {
        for (int64_t s = 0; s < c.streams; ++s) {
            float sum = 0.0f;
            for (int64_t e = 0; e < c.embd; ++e) {
                const float v = x[state_index(c, e, s, t)];
                sum += v * v;
            }
            out[(size_t)(s + c.streams * t)] = std::sqrt(sum / (float)c.embd + kEps);
        }
    }
    return out;
}

std::vector<float> scalar_rms_match(
        const Case & c, const std::vector<float> & x, const std::vector<float> & target_rms) {
    const std::vector<float> current_rms = scalar_per_stream_rms(c, x);
    std::vector<float> out(x.size());
    for (int64_t t = 0; t < c.tokens; ++t) {
        for (int64_t s = 0; s < c.streams; ++s) {
            const size_t si = (size_t)(s + c.streams * t);
            const float scale = target_rms[si] / current_rms[si];
            for (int64_t e = 0; e < c.embd; ++e) {
                const size_t i = state_index(c, e, s, t);
                out[i] = x[i] * scale;
            }
        }
    }
    return out;
}

std::vector<float> scalar_delta(
        const Case & c,
        const std::vector<float> & curr,
        const std::vector<float> & other,
        const std::vector<float> & norm_curr,
        const std::vector<float> & norm_other,
        const std::vector<float> & down_curr,
        const std::vector<float> & down_other,
        const std::vector<float> & up) {
    const std::vector<float> curr_norm = scalar_group_norm(c, curr, norm_curr);
    const std::vector<float> other_norm = scalar_group_norm(c, other, norm_other);
    const int64_t flat_dim = c.embd * c.streams;
    std::vector<float> delta((size_t)(flat_dim * c.tokens), 0.0f);
    for (int64_t t = 0; t < c.tokens; ++t) {
        std::vector<float> hidden((size_t)c.rank, 0.0f);
        for (int64_t r = 0; r < c.rank; ++r) {
            float sum = 0.0f;
            for (int64_t s = 0; s < c.streams; ++s) {
                for (int64_t e = 0; e < c.embd; ++e) {
                    const int64_t f = e + c.embd * s;
                    const size_t wi = (size_t)(f + flat_dim * r);
                    const size_t xi = state_index(c, e, s, t);
                    sum += down_curr[wi] * curr_norm[xi] + down_other[wi] * other_norm[xi];
                }
            }
            hidden[(size_t)r] = sum / (1.0f + std::exp(-sum));
        }
        for (int64_t s = 0; s < c.streams; ++s) {
            for (int64_t e = 0; e < c.embd; ++e) {
                const int64_t f = e + c.embd * s;
                float sum = 0.0f;
                for (int64_t r = 0; r < c.rank; ++r) {
                    const size_t wi = (size_t)(r + c.rank * f);
                    sum += up[wi] * hidden[(size_t)r];
                }
                delta[(size_t)(f + flat_dim * t)] = sum;
            }
        }
    }
    return delta;
}

std::vector<float> scalar_transition(const Case & c, const Inputs & x, int64_t pass) {
    const std::vector<float> delta = scalar_delta(c, x.curr, x.anchor,
            x.norm_curr, x.norm_anchor, x.down_curr, x.down_anchor, x.up_transition);
    const std::vector<float> target = scalar_per_stream_rms(c, x.anchor);
    const std::vector<float> curr_matched = scalar_rms_match(c, x.curr, target);
    const std::vector<float> delta_matched = scalar_rms_match(c, delta, target);
    std::vector<float> out(x.anchor.size());
    for (int64_t t = 0; t < c.tokens; ++t) {
        for (int64_t s = 0; s < c.streams; ++s) {
            const size_t gi = (size_t)(s + c.streams * pass);
            const float state_gate = std::tanh(x.g_state[gi]);
            const float mix_gate = std::tanh(x.g_mix[gi]);
            for (int64_t e = 0; e < c.embd; ++e) {
                const size_t i = state_index(c, e, s, t);
                const float state_term = state_gate * (curr_matched[i] - x.anchor[i]);
                const float mix_term = mix_gate * delta_matched[i];
                out[i] = (x.anchor[i] + state_term) + mix_term;
            }
        }
    }
    return out;
}

std::vector<float> scalar_mixer(const Case & c, const Inputs & x) {
    const std::vector<float> delta = scalar_delta(c, x.curr, x.prev,
            x.norm_curr, x.norm_prev, x.down_curr, x.down_prev, x.up_mixer);
    const std::vector<float> target = scalar_per_stream_rms(c, x.curr);
    const std::vector<float> delta_matched = scalar_rms_match(c, delta, target);
    std::vector<float> out(x.curr.size());
    for (int64_t t = 0; t < c.tokens; ++t) {
        for (int64_t s = 0; s < c.streams; ++s) {
            const float gate = std::tanh(x.gamma[(size_t)s]);
            for (int64_t e = 0; e < c.embd; ++e) {
                const size_t i = state_index(c, e, s, t);
                out[i] = x.curr[i] + gate * delta_matched[i];
            }
        }
    }
    return out;
}

void require(bool ok, const std::string & message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

struct TensorInput {
    ggml_tensor * tensor;
    const std::vector<float> * values;
    const char * name;
};

void add_input(
        std::vector<TensorInput> & inputs,
        const char * name,
        ggml_tensor * tensor,
        const std::vector<float> & values) {
    GGML_ASSERT(tensor != nullptr);
    ggml_set_name(tensor, name);
    GGML_ASSERT((size_t)ggml_nelements(tensor) == values.size());
    inputs.push_back({ tensor, &values, name });
}

void upload_inputs(const std::vector<TensorInput> & inputs) {
    for (const TensorInput & input : inputs) {
        ggml_backend_tensor_set(input.tensor, input.values->data(), 0,
                input.values->size() * sizeof(float));
    }
}

bool run_graph_and_compare(
        ggml_context * ctx,
        ggml_backend_t backend,
        const std::vector<TensorInput> & inputs,
        const std::vector<ggml_tensor *> & outputs,
        const std::vector<std::vector<float>> & expected,
        const std::vector<std::string> & labels,
        const std::vector<bool> & exact_identity) {
    GGML_ASSERT(outputs.size() == expected.size() && outputs.size() == labels.size());
    ggml_cgraph * graph = ggml_new_graph(ctx);
    for (ggml_tensor * output : outputs) {
        ggml_build_forward_expand(graph, output);
    }

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buffer == nullptr) {
        std::fprintf(stderr, "looped math test: backend tensor allocation failed\n");
        return false;
    }
    upload_inputs(inputs);
    const ggml_status status = ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "looped math test: graph compute failed: %s\n", ggml_status_to_string(status));
        ggml_backend_buffer_free(buffer);
        return false;
    }

    bool ok = true;
    for (size_t n = 0; n < outputs.size(); ++n) {
        if ((size_t)ggml_nelements(outputs[n]) != expected[n].size()) {
            std::fprintf(stderr, "%s: output size mismatch\n", labels[n].c_str());
            ok = false;
            continue;
        }
        std::vector<float> actual(expected[n].size());
        ggml_backend_tensor_get(outputs[n], actual.data(), 0, actual.size() * sizeof(float));
        float max_abs = 0.0f;
        float max_rel = 0.0f;
        for (size_t i = 0; i < actual.size(); ++i) {
            const float error = std::fabs(actual[i] - expected[n][i]);
            const float relative = error / std::max(1.0e-7f, std::fabs(expected[n][i]));
            if (error > max_abs) {
                max_abs = error;
            }
            max_rel = std::max(max_rel, relative);
            const float tolerance = exact_identity[n] ? 0.0f : (3.0e-5f + 4.0e-4f * std::fabs(expected[n][i]));
            if (!std::isfinite(actual[i]) || !std::isfinite(expected[n][i]) || error > tolerance) {
                std::fprintf(stderr,
                        "%s: mismatch at %zu actual %.9g expected %.9g abs %.3g rel %.3g\n",
                        labels[n].c_str(), i, actual[i], expected[n][i], error, relative);
                ok = false;
                break;
            }
        }
        if (ok) {
            std::printf("  %-30s max_abs=%.3g max_rel=%.3g\n", labels[n].c_str(), max_abs, max_rel);
        }
    }
    ggml_backend_buffer_free(buffer);
    return ok;
}

ggml_tensor * make_state(ggml_context * ctx, const Case & c) {
    return ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.embd, c.streams, c.tokens);
}

ggml_tensor * make_norm(ggml_context * ctx, const Case & c) {
    return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.embd, c.streams);
}

ggml_tensor * make_down(ggml_context * ctx, const Case & c) {
    return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.embd * c.streams, c.rank);
}

ggml_tensor * make_up(ggml_context * ctx, const Case & c) {
    return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.rank, c.embd * c.streams);
}

bool run_case(ggml_backend_t backend, const Case & c, const char * name) {
    std::printf("%s: embd=%lld streams=%lld tokens=%lld rank=%lld zero_gates=%s\n",
            name, (long long)c.embd, (long long)c.streams, (long long)c.tokens,
            (long long)c.rank, c.zero_gates ? "yes" : "no");
    Inputs values = make_inputs(c);
    ggml_init_params params = {
        /* .mem_size   = */ 32 * 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(params);
    require(ctx != nullptr, "ggml_init failed");

    std::vector<TensorInput> inputs;
    ggml_tensor * curr = make_state(ctx, c);
    ggml_tensor * anchor = make_state(ctx, c);
    ggml_tensor * prev = make_state(ctx, c);
    ggml_tensor * norm_curr = make_norm(ctx, c);
    ggml_tensor * norm_anchor = make_norm(ctx, c);
    ggml_tensor * norm_prev = make_norm(ctx, c);
    ggml_tensor * down_curr = make_down(ctx, c);
    ggml_tensor * down_anchor = make_down(ctx, c);
    ggml_tensor * down_prev = make_down(ctx, c);
    ggml_tensor * up_transition = make_up(ctx, c);
    ggml_tensor * up_mixer = make_up(ctx, c);
    ggml_tensor * g_state = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, c.streams, c.passes);
    ggml_tensor * g_mix = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, c.streams, c.passes);
    ggml_tensor * gamma = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, c.streams);
    ggml_tensor * eps = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    add_input(inputs, "curr", curr, values.curr);
    add_input(inputs, "anchor", anchor, values.anchor);
    add_input(inputs, "prev", prev, values.prev);
    add_input(inputs, "norm_curr", norm_curr, values.norm_curr);
    add_input(inputs, "norm_anchor", norm_anchor, values.norm_anchor);
    add_input(inputs, "norm_prev", norm_prev, values.norm_prev);
    add_input(inputs, "down_curr", down_curr, values.down_curr);
    add_input(inputs, "down_anchor", down_anchor, values.down_anchor);
    add_input(inputs, "down_prev", down_prev, values.down_prev);
    add_input(inputs, "up_transition", up_transition, values.up_transition);
    add_input(inputs, "up_mixer", up_mixer, values.up_mixer);
    add_input(inputs, "g_state", g_state, values.g_state);
    add_input(inputs, "g_mix", g_mix, values.g_mix);
    add_input(inputs, "gamma", gamma, values.gamma);
    add_input(inputs, "eps", eps, values.eps);

    ggml_tensor * grouped = llama_looped::grouped_stream_rms_norm(ctx, curr, norm_curr);
    ggml_tensor * anchor_rms = llama_looped::per_stream_rms(ctx, anchor, eps);
    ggml_tensor * curr_matched = llama_looped::rms_match_streams(ctx, curr, anchor_rms, eps);
    ggml_tensor * transition_p0 = llama_looped::transition(ctx, curr, anchor,
            norm_curr, norm_anchor, down_curr, down_anchor, up_transition, g_state, g_mix, 0, eps);
    ggml_tensor * transition_p1 = llama_looped::transition(ctx, curr, anchor,
            norm_curr, norm_anchor, down_curr, down_anchor, up_transition, g_state, g_mix, 1, eps);
    ggml_tensor * mixed = llama_looped::mixer(ctx, curr, prev,
            norm_curr, norm_prev, down_curr, down_prev, up_mixer, gamma, eps);

    const std::vector<float> anchor_rms_ref = scalar_per_stream_rms(c, values.anchor);
    const std::vector<ggml_tensor *> outputs = {
        grouped, anchor_rms, curr_matched, transition_p0, transition_p1, mixed,
    };
    const std::vector<std::vector<float>> expected = {
        scalar_group_norm(c, values.curr, values.norm_curr),
        anchor_rms_ref,
        scalar_rms_match(c, values.curr, anchor_rms_ref),
        scalar_transition(c, values, 0),
        scalar_transition(c, values, 1),
        scalar_mixer(c, values),
    };
    const std::vector<std::string> labels = {
        "grouped RMS and stream layout", "anchor RMS target", "RMS-match current",
        "transition gate pass 0", "transition gate pass 1", "cross-pass mixer",
    };
    const std::vector<bool> exact_identity = { false, false, false, c.zero_gates, c.zero_gates, c.zero_gates };
    const bool ok = run_graph_and_compare(ctx, backend, inputs, outputs, expected, labels, exact_identity);
    ggml_free(ctx);
    return ok;
}

} // namespace

int main() {
    try {
        // Use the public registry and dynamic backend loader. This avoids a
        // link-time dependency on ggml-cpu symbols when GGML_BACKEND_DL=ON.
        ggml_backend_load_all();
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        require(cpu != nullptr, "CPU backend was not found after ggml_backend_load_all");
        ggml_backend_t backend = ggml_backend_dev_init(cpu, nullptr);
        require(backend != nullptr, "failed to initialize CPU backend");

        bool ok = true;
        ok &= run_case(backend, { 5, 3, 2, 4, 2, 0.8f, false }, "mixed scales / odd dims");
        ok &= run_case(backend, { 8, 2, 3, 3, 2, 1.25f, false }, "multiple tokens / distinct streams");
        ok &= run_case(backend, { 3, 1, 1, 2, 2, 2.0e-5f, false }, "small-magnitude epsilon path");
        ok &= run_case(backend, { 7, 4, 2, 5, 2, 0.7f, true }, "zero-init identity gates");

        ggml_backend_free(backend);
        if (!ok) {
            return 1;
        }
        std::puts("LoopedAdapterV2.1 GGML math tests passed.");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "looped adapter test failed: %s\n", e.what());
        return 1;
    }
}
