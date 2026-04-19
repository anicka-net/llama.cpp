#pragma once

#include "llama.h"

#include "ggml-cpp.h"

#include <string>
#include <unordered_map>
#include <vector>

// TODO: pimpl

//
// llama_adapter_cvec
//

struct llama_adapter_cvec {
    ggml_tensor * tensor_for(int il) const;

    ggml_tensor * apply_to(ggml_context * ctx, ggml_tensor * cur, int  il) const;

    bool apply(
            const llama_model & model,
            const float * data,
            size_t len,
            int32_t n_embd,
            int32_t il_start,
            int32_t il_end);

private:
    bool init(const llama_model & model);

    int32_t layer_start = -1;
    int32_t layer_end   = -1;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    std::vector<ggml_tensor *> tensors; // per layer
};

using llama_adapter_cvec_ptr = std::shared_ptr<llama_adapter_cvec>;

//
// llama_adapter_acap (activation capping)
//

struct llama_adapter_acap {
    enum class target_type {
        residual,
        attn_out,
    };

    ggml_tensor * tensor_for(int il) const;

    // builds project-clamp-subtract subgraph (or pure projection-out subgraph
    // when proj_out == true: subtract the entire projection along the axis
    // regardless of any threshold).
    ggml_tensor * apply_to(ggml_context * ctx, ggml_tensor * cur, int il, target_type target) const;

    // set per-layer threshold (overrides global --acap-threshold for this layer)
    void set_per_layer_threshold(int il, float tau);

    // toggle projection-out mode: when true, the kernel subtracts the entire
    // projection of `cur` onto the axis at every layer in the slab. The
    // threshold and per-layer-threshold maps are ignored. Used by --proj-out
    // for V-Chip removal where we want a hard "kill all activation along
    // this direction" rather than the one-sided clamp of acap.
    void set_proj_out(bool enabled);

    // toggle steering mode: when true, the kernel adds alpha * axis to cur
    // at every layer in the slab. This is the additive steering intervention
    // from ungag: h_new = h + alpha * v_hat. The threshold and proj_out
    // flags are ignored when steer is true.
    void set_steer(bool enabled, float alpha);

    // select whether the intervention applies to the carried residual stream
    // or the attention output before the residual add.
    void set_target(target_type target);

    bool is_proj_out() const { return proj_out; }
    bool is_steer() const { return steer; }
    float get_steer_alpha() const { return steer_alpha; }
    target_type get_target() const { return target; }

    bool apply(
            const llama_model & model,
            const float * data,
            size_t len,
            int32_t n_embd,
            int32_t il_start,
            int32_t il_end,
            float threshold);

private:
    bool init(const llama_model & model);

    int32_t layer_start = -1;
    int32_t layer_end   = -1;
    float   threshold   = 0.0f;
    bool    proj_out    = false;
    bool    steer       = false;
    float   steer_alpha = 0.0f;
    target_type target  = target_type::residual;

    std::unordered_map<int, float> per_layer_thresholds; // layer_idx -> tau (overrides global)

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    std::vector<ggml_tensor *> tensors; // per layer
};

//
// llama_adapter_h_suppress (H-Neuron suppression)
//
// Per-neuron scaling in FFN intermediate activations.
// Suppresses hallucination-associated neurons identified via
// Gao et al. (2025) "H-Neurons" (arXiv:2512.01797).
//

struct llama_adapter_h_suppress {
    ggml_tensor * tensor_for(int il) const;

    // elementwise multiply: z_t *= scales[il]
    ggml_tensor * apply_to(ggml_context * ctx, ggml_tensor * cur, int il) const;

    bool apply(
            const llama_model & model,
            const float * data,
            size_t len,
            int32_t d_m,
            int32_t il);

private:
    bool init(const llama_model & model);

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    std::vector<ggml_tensor *> tensors; // per layer, [d_m] scaling vector (NULL if no suppression)
};

//
// llama_adapter_lora
//

struct llama_adapter_lora_weight {
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;

    // get actual scale based on rank and alpha
    float get_scale(float alpha, float adapter_scale) const {
        const float rank  = (float) b->ne[0];
        const float scale = alpha ? adapter_scale * alpha / rank : adapter_scale;
        return scale;
    }

    llama_adapter_lora_weight() = default;
    llama_adapter_lora_weight(ggml_tensor * a, ggml_tensor * b) : a(a), b(b) {}
};

struct llama_adapter_lora {
    // map tensor name to lora_a_b
    std::unordered_map<std::string, llama_adapter_lora_weight> ab_map;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    float alpha;

    // gguf metadata
    std::unordered_map<std::string, std::string> gguf_kv;

    // activated lora (aLoRA)
    std::vector<llama_token> alora_invocation_tokens;

    llama_adapter_lora() = default;
    ~llama_adapter_lora() = default;

    llama_adapter_lora_weight * get_weight(ggml_tensor * w);

    uint32_t get_n_nodes() const {
        return ab_map.size() * 6u; // a, b, scale, add, 2 x mul_mat
    }
};

using llama_adapter_loras = std::unordered_map<llama_adapter_lora *, float>;
using llama_adapter_loras_ptr = std::unique_ptr<llama_adapter_loras>;
