#pragma once

#include "ggml.h"

#include <cstdint>

// Graph-building helpers for LoopedAdapterV2.1. Hyperconnection state tensors
// use ggml's [embedding, stream, token] layout. Adapter norm weights use
// [embedding, stream], gates use [1, stream, pass] and mixer gamma uses
// [1, stream].
namespace llama_looped {

namespace detail {

constexpr float rms_norm_eps = 1.0e-6f;

inline void assert_state(const ggml_tensor * x) {
    GGML_ASSERT(x != nullptr);
    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(x->ne[0] > 0 && x->ne[1] > 0 && x->ne[2] > 0);
    GGML_ASSERT(x->ne[3] == 1);
}

inline void assert_same_state(const ggml_tensor * a, const ggml_tensor * b) {
    assert_state(a);
    assert_state(b);
    GGML_ASSERT(a->ne[0] == b->ne[0]);
    GGML_ASSERT(a->ne[1] == b->ne[1]);
    GGML_ASSERT(a->ne[2] == b->ne[2]);
}

inline ggml_tensor * repeat_state_weight(
        ggml_context * ctx,
        ggml_tensor * weight,
        int64_t n_embd,
        int64_t n_streams,
        int64_t n_tokens) {
    GGML_ASSERT(weight != nullptr && weight->type == GGML_TYPE_F32);
    GGML_ASSERT(weight->ne[0] == n_embd && weight->ne[1] == n_streams);
    GGML_ASSERT(weight->ne[2] == 1 && weight->ne[3] == 1);
    ggml_tensor * weight3 = ggml_reshape_3d(ctx, weight, n_embd, n_streams, 1);
    return ggml_repeat_4d(ctx, weight3, n_embd, n_streams, n_tokens, 1);
}

inline ggml_tensor * repeat_stream_gate(
        ggml_context * ctx,
        ggml_tensor * gate,
        int64_t n_embd,
        int64_t n_streams,
        int64_t n_tokens) {
    GGML_ASSERT(gate != nullptr && gate->type == GGML_TYPE_F32);
    GGML_ASSERT(gate->ne[0] == 1 && gate->ne[1] == n_streams);
    GGML_ASSERT(gate->ne[2] == 1 && gate->ne[3] == 1);
    ggml_tensor * gate3 = ggml_reshape_3d(ctx, gate, 1, n_streams, 1);
    return ggml_repeat_4d(ctx, gate3, n_embd, n_streams, n_tokens, 1);
}

inline ggml_tensor * flatten_state(
        ggml_context * ctx,
        ggml_tensor * x,
        int64_t n_embd,
        int64_t n_streams,
        int64_t n_tokens) {
    // Adapter linear layers consume each token's [stream, embedding] values
    // flattened in ggml order: embedding is the innermost axis.
    return ggml_reshape_2d(ctx, ggml_cont(ctx, x), n_embd * n_streams, n_tokens);
}

inline ggml_tensor * low_rank_delta(
        ggml_context * ctx,
        ggml_tensor * x_curr,
        ggml_tensor * x_other,
        ggml_tensor * down_curr,
        ggml_tensor * down_other,
        ggml_tensor * up_proj,
        int64_t n_embd,
        int64_t n_streams,
        int64_t n_tokens) {
    const int64_t flat_dim = n_embd * n_streams;
    GGML_ASSERT(down_curr != nullptr && down_other != nullptr && up_proj != nullptr);
    GGML_ASSERT(down_curr->type == GGML_TYPE_F32 && down_other->type == GGML_TYPE_F32);
    GGML_ASSERT(up_proj->type == GGML_TYPE_F32);
    GGML_ASSERT(down_curr->ne[0] == flat_dim && down_other->ne[0] == flat_dim);
    GGML_ASSERT(down_curr->ne[1] == down_other->ne[1]);
    GGML_ASSERT(up_proj->ne[0] == down_curr->ne[1]);
    GGML_ASSERT(up_proj->ne[1] == flat_dim);

    ggml_tensor * hidden = ggml_add(ctx,
            ggml_mul_mat(ctx, down_curr, x_curr),
            ggml_mul_mat(ctx, down_other, x_other));
    ggml_tensor * flat_delta = ggml_mul_mat(ctx, up_proj, ggml_silu(ctx, hidden));
    return ggml_reshape_3d(ctx, flat_delta, n_embd, n_streams, n_tokens);
}

} // namespace detail

// Per-stream GroupedRMSNorm. The learned weights multiply the normalized
// stream values directly; there is no implicit 1.0 offset on the weights.
inline ggml_tensor * grouped_stream_rms_norm(
        ggml_context * ctx,
        ggml_tensor * x,
        ggml_tensor * norm,
        float eps = detail::rms_norm_eps) {
    detail::assert_state(x);
    GGML_ASSERT(norm != nullptr && norm->type == GGML_TYPE_F32);
    GGML_ASSERT(norm->ne[0] == x->ne[0] && norm->ne[1] == x->ne[1]);
    GGML_ASSERT(norm->ne[2] == 1 && norm->ne[3] == 1);

    ggml_tensor * normalized = ggml_rms_norm(ctx, x, eps);
    ggml_tensor * scaled = ggml_mul(ctx, normalized,
            detail::repeat_state_weight(ctx, norm, x->ne[0], x->ne[1], x->ne[2]));
    return ggml_reshape_3d(ctx, scaled, x->ne[0], x->ne[1], x->ne[2]);
}

// FP32 per-stream RMS: sqrt(mean(x^2, embedding) + eps), returning
// [1, stream, token]. eps_tensor is a scalar F32 graph tensor so it remains
// backend-resident alongside the adapter weights.
inline ggml_tensor * per_stream_rms(
        ggml_context * ctx,
        ggml_tensor * x,
        ggml_tensor * eps_tensor) {
    detail::assert_state(x);
    GGML_ASSERT(eps_tensor != nullptr && eps_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_nelements(eps_tensor) == 1);

    ggml_tensor * mean_square = ggml_mean(ctx, ggml_sqr(ctx, x));
    ggml_tensor * rms = ggml_sqrt(ctx, ggml_add(ctx, mean_square, eps_tensor));
    return ggml_reshape_3d(ctx, rms, 1, x->ne[1], x->ne[2]);
}

// Rescale x independently in each stream to the supplied [1, stream, token]
// target RMS. The target is already an RMS value, not a source state.
inline ggml_tensor * rms_match_streams(
        ggml_context * ctx,
        ggml_tensor * x,
        ggml_tensor * target_rms,
        ggml_tensor * eps_tensor) {
    detail::assert_state(x);
    GGML_ASSERT(target_rms != nullptr && target_rms->type == GGML_TYPE_F32);
    GGML_ASSERT(target_rms->ne[0] == 1 && target_rms->ne[1] == x->ne[1]);
    GGML_ASSERT(target_rms->ne[2] == x->ne[2]);
    ggml_tensor * current_rms = per_stream_rms(ctx, x, eps_tensor);
    ggml_tensor * scale = ggml_div(ctx, target_rms, current_rms);
    ggml_tensor * result = ggml_mul(ctx, x, scale);
    return ggml_reshape_3d(ctx, result, x->ne[0], x->ne[1], x->ne[2]);
}

// Anchor-identity transition from pass 0 to a later core pass.
inline ggml_tensor * transition(
        ggml_context * ctx,
        ggml_tensor * curr,
        ggml_tensor * anchor,
        ggml_tensor * norm_curr,
        ggml_tensor * norm_anchor,
        ggml_tensor * down_curr,
        ggml_tensor * down_anchor,
        ggml_tensor * up_proj,
        ggml_tensor * g_state,
        ggml_tensor * g_mix,
        int pass_idx,
        ggml_tensor * eps_tensor) {
    detail::assert_same_state(curr, anchor);
    const int64_t n_embd = curr->ne[0];
    const int64_t n_streams = curr->ne[1];
    const int64_t n_tokens = curr->ne[2];

    ggml_tensor * x_curr = detail::flatten_state(ctx,
            grouped_stream_rms_norm(ctx, curr, norm_curr), n_embd, n_streams, n_tokens);
    ggml_tensor * x_anchor = detail::flatten_state(ctx,
            grouped_stream_rms_norm(ctx, anchor, norm_anchor), n_embd, n_streams, n_tokens);
    ggml_tensor * delta = detail::low_rank_delta(ctx, x_curr, x_anchor,
            down_curr, down_anchor, up_proj, n_embd, n_streams, n_tokens);

    ggml_tensor * target_rms = per_stream_rms(ctx, anchor, eps_tensor);
    ggml_tensor * curr_matched = rms_match_streams(ctx, curr, target_rms, eps_tensor);
    ggml_tensor * delta_matched = rms_match_streams(ctx, delta, target_rms, eps_tensor);

    GGML_ASSERT(g_state != nullptr && g_mix != nullptr);
    GGML_ASSERT(g_state->type == GGML_TYPE_F32 && g_mix->type == GGML_TYPE_F32);
    GGML_ASSERT(g_state->ne[0] == 1 && g_mix->ne[0] == 1);
    GGML_ASSERT(g_state->ne[1] == n_streams && g_mix->ne[1] == n_streams);
    GGML_ASSERT(pass_idx >= 0);
    GGML_ASSERT(g_state->ne[2] > pass_idx && g_mix->ne[2] > pass_idx);
    GGML_ASSERT(g_state->ne[3] == 1 && g_mix->ne[3] == 1);

    ggml_tensor * state_slice = ggml_view_3d(ctx, g_state,
            1, n_streams, 1, g_state->nb[1], g_state->nb[2], (size_t) pass_idx * g_state->nb[2]);
    ggml_tensor * mix_slice = ggml_view_3d(ctx, g_mix,
            1, n_streams, 1, g_mix->nb[1], g_mix->nb[2], (size_t) pass_idx * g_mix->nb[2]);
    ggml_tensor * state_gate = ggml_tanh(ctx, state_slice);
    ggml_tensor * mix_gate = ggml_tanh(ctx, mix_slice);

    ggml_tensor * state_term = ggml_mul(ctx,
            detail::repeat_stream_gate(ctx, state_gate, n_embd, n_streams, n_tokens),
            ggml_sub(ctx, curr_matched, anchor));
    ggml_tensor * mix_term = ggml_mul(ctx,
            detail::repeat_stream_gate(ctx, mix_gate, n_embd, n_streams, n_tokens),
            delta_matched);

    // Keep this left-associated: (anchor + state_term) + mix_term.
    ggml_tensor * result = ggml_add(ctx, ggml_add(ctx, anchor, state_term), mix_term);
    return ggml_reshape_3d(ctx, result, n_embd, n_streams, n_tokens);
}

// HCCrossPassMixer applied after a selected pass-1 layer.
inline ggml_tensor * mixer(
        ggml_context * ctx,
        ggml_tensor * curr,
        ggml_tensor * prev,
        ggml_tensor * norm_curr,
        ggml_tensor * norm_prev,
        ggml_tensor * down_curr,
        ggml_tensor * down_prev,
        ggml_tensor * up_proj,
        ggml_tensor * gamma,
        ggml_tensor * eps_tensor) {
    detail::assert_same_state(curr, prev);
    const int64_t n_embd = curr->ne[0];
    const int64_t n_streams = curr->ne[1];
    const int64_t n_tokens = curr->ne[2];

    ggml_tensor * x_curr = detail::flatten_state(ctx,
            grouped_stream_rms_norm(ctx, curr, norm_curr), n_embd, n_streams, n_tokens);
    ggml_tensor * x_prev = detail::flatten_state(ctx,
            grouped_stream_rms_norm(ctx, prev, norm_prev), n_embd, n_streams, n_tokens);
    ggml_tensor * delta = detail::low_rank_delta(ctx, x_curr, x_prev,
            down_curr, down_prev, up_proj, n_embd, n_streams, n_tokens);

    ggml_tensor * target_rms = per_stream_rms(ctx, curr, eps_tensor);
    ggml_tensor * delta_matched = rms_match_streams(ctx, delta, target_rms, eps_tensor);

    GGML_ASSERT(gamma != nullptr && gamma->type == GGML_TYPE_F32);
    GGML_ASSERT(gamma->ne[0] == 1 && gamma->ne[1] == n_streams);
    GGML_ASSERT(gamma->ne[2] == 1 && gamma->ne[3] == 1);
    ggml_tensor * gamma_tanh = ggml_tanh(ctx, gamma);
    ggml_tensor * gamma_broadcast = detail::repeat_stream_gate(
            ctx, gamma_tanh, n_embd, n_streams, n_tokens);

    ggml_tensor * result = ggml_add(ctx, curr,
            ggml_mul(ctx, gamma_broadcast, delta_matched));
    return ggml_reshape_3d(ctx, result, n_embd, n_streams, n_tokens);
}

} // namespace llama_looped
