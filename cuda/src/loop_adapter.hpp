#pragma once
// Looped Qwen3.8-Flash-Next (qwen4_exp) recurrent core adapter for sFNX (multi-GPU tensor parallel).
// Opt-in (--loop-adapter <ckpt.safetensors> [--loop-passes N] [--loop-cd-omega F]):
// When unloaded, zero overhead and byte-identical to stock sFNX.

#include <cstdint>
#include <string>
#include <vector>

namespace fnx {

enum class LoopTarget : int {
    kGdnQkv = 0,
    kGdnZ = 1,
    kGdnA = 2,
    kGdnB = 3,
    kGdnOut = 4,
    kQsaQ = 5,
    kQsaK = 6,
    kQsaV = 7,
    kQsaO = 8,
    kMoeGate = 9,
    kShGate = 10,
    kShUp = 11,
    kShDown = 12,
    kCount = 13,
};

struct LoopLoraPair {
    const float* a = nullptr;      // device [rank, in_dim] FP32 row-major (TP-sliced cols for row-parallel)
    const float* b_eff = nullptr;  // device [out_dim, rank] FP32 row-major (TP-sliced rows for col-parallel, gate*scale pre-folded)
    int in_dim = 0;
    int out_dim = 0;
    int rank = 0;
    bool valid() const { return a != nullptr && b_eff != nullptr && rank > 0; }
};

struct LoopCardMap {
    int dev = 0;
    std::vector<int> qkv_rows;   // conv_rows into in_proj_qkv
    std::vector<int> z_rows;     // zrows into in_proj_z and out_proj input cols
    std::vector<int> vheads;     // value head indices into in_proj_a / in_proj_b
    int q_col0 = 0;              // o_proj input col start (c.q0 * HD)
    int q_cols = 0;              // o_proj input col count (c.nq * HD)
    int ff0 = 0;                 // shared expert row/col start
    int ff1 = 0;                 // shared expert row/col end
};

struct LoopStep {
    int layer = 0;                 // physical layer 0..NL-1
    int pass = 0;                  // 0 = prelude / core pass 0 / coda; 1..T-1 = extra core passes
    int core_step = -1;            // 0..(core_len-1) on pass >= 1, else -1
    int state_slot = 0;            // virtual state slot 0..(NL + extra_slots - 1), preserves is_attn(state_slot) == is_attn(layer)
    bool save_anchor_after = false;
    bool save_mprev_after = false;
    bool run_workspace_entry = false;
    bool run_cross_pass_mixer = false;
    bool materialize_after = false;
    bool pending_before = false;
};

struct LoopAdapter {
    bool is_loaded = false;
    int num_passes = 1;            // T (1 = off, 2..8 = looped)
    int core_start = 16;           // inclusive
    int core_end = 32;             // exclusive
    int coda_lora_layers = 8;      // layers [core_end, core_end + coda_lora_layers)
    int t_max = 3;                 // checkpoint trained T_max (for slot clamping)
    float lora_alpha = 32.0f;
    float cd_omega = 0.0f;
    int n_layers = 48;
    int n_embd = 2560;
    int hc = 4;
    int hc_dim = 10240;
    int entry_rank = 128;
    int mixer_rank = 128;
    int total_lora_hooks = 0;
    std::string mode = "gated_workspace";
    std::string ckpt_path;

    bool loaded() const { return is_loaded && num_passes >= 2; }
    int core_len() const { return core_end - core_start; }
    int extra_passes() const { return loaded() ? (num_passes - 1) : 0; }
    int extra_slots() const { return loaded() ? extra_passes() * core_len() : 0; }
    int total_state_slots() const { return n_layers + extra_slots(); }
    int extra_qsa_slots() const {
        if (!loaded()) return 0;
        int q = 0;
        for (int l = core_start; l < core_end; ++l) if ((l & 3) == 3) ++q;
        return q * extra_passes();
    }

    const LoopLoraPair* lora(int pass, int layer, LoopTarget target) const;
    bool has_lora(int pass, int layer, LoopTarget target) const { return lora(pass, layer, target) != nullptr; }
    bool has_sh_lora(int pass, int layer) const {
        return has_lora(pass, layer, LoopTarget::kShGate) || has_lora(pass, layer, LoopTarget::kShUp) ||
               has_lora(pass, layer, LoopTarget::kShDown);
    }
};

const LoopAdapter& loop_adapter();

// Load safetensors + optional sidecar json, pre-fold pass gates, and upload TP-sliced FP32 weights to every card.
bool loop_adapter_load(const std::string& safetensors_path, int num_passes, float cd_omega, int n_layers,
                       int n_embd, int hc, const std::vector<LoopCardMap>& cards, std::string& summary,
                       std::string& err);

void loop_adapter_free();

// Ordered execution schedule for all layers 0..NL-1.
std::vector<LoopStep> build_loop_schedule(int n_layers);

// Anchor-grounded 4-stream HCWorkspaceEntry for pass_idx = pass - 1 (0 .. T-2).
void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream);

// 4-stream HCCrossPassMixer for pass_idx = pass - 1, core_step = 0 .. core_len - 1.
void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream);

// Add LoRA delta y += (x @ A^T) @ B_eff^T for n_tok rows with arbitrary input/output row strides.
void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int layer, LoopTarget target,
                   int n_tok, void* stream);

// Same as loop_lora_add, reading IEEE FP16 (uint16_t) activations x_f16 (prefill shared-expert down path).
void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int layer,
                       LoopTarget target, int n_tok, void* stream);

// Optional ratio-preserving LoopCD-Hidden on [n_tok, hc_dim] when omega != 0.0f.
void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream);

}  // namespace fnx
