# Qwen4 LoopedAdapterV2.1

This fork runs the phase_b Anchor-Identity adapter with two visits to L16..L27. The prelude L0..L15 and coda L28..L39 run once. The transition anchors to the prelude output, and cross-pass mixers use the pass-0 outputs at L19, L23 and L27.

## Export

Use a Python environment with PyTorch and NumPy:

~~~powershell
python export_phase_b_gguf.py --ckpt "E:\qwen4\checkpoints\phase_b_v21\ckpt_best.pt" --out "E:\qwen4\checkpoints\phase_b_v21\phase_b_v21_adapter.gguf"
~~~

The exporter accepts the checkpoint's adapter_state and lora_state dictionaries. The step-30 checkpoint produces 199 F32 tensors: 25 transition/mixer tensors and 174 LoRA tensors. Both core and router LoRA have alpha/rank baked into B; adapter.lora.alpha is zero. GDN V-head rows and columns are converted to GGUF order. No expert weights or model weights are merged into this file.

Required metadata:

| Key | Value |
| --- | --- |
| general.architecture | qwen4exp_loop |
| general.type | adapter |
| adapter.type | lora |
| adapter.looped.version | 21 |
| adapter.looped.core_start | 16 |
| adapter.looped.core_end | 28 |
| adapter.looped.pass_count | 2 |
| adapter.looped.eps | 0.000001 |
| adapter.lora.alpha | 0.0 |

LoRA tensor names append .lora_a or .lora_b to the complete model tensor name, such as blk.16.attn_qkv.weight.lora_a. Matrix dimensions use the regular GGUF order. Transition and mixer weights are under looped_adapter.*; grouped norms multiply their weights directly without adding one.

## Run

Download the llama-looped-win-cuda-13.5-x64 artifact from build-looped-win-cuda135 on the qwen4-looped-v21 branch. The CUDA backend is compiled for sm_89 (RTX 4050). Use all DLLs from the same build. The added model-parameter field changes the C ABI, so mixing an existing llama.dll with these executables is unsupported.

Keep the existing server arguments and append only:

~~~text
--looped-adapter E:\qwen4\checkpoints\phase_b_v21\phase_b_v21_adapter.gguf
~~~

Without this option the model uses its stock graph and allocates no pass-1 state. With the option, pass 1 uses separate attention KV, QSA indexer and recurrent cache slots in the same hybrid memory manager. Model weights are shared across visits. The physical layer count and the MTP count stay unchanged.

## Validation

The workflow builds Clang 22.1.8 executables and CPU backends plus the CUDA 13.5 backend. It runs test-looped-adapter against a separate scalar reference and the existing test-gguf suite. Its runtime package includes the required CUDA and Visual C++ runtime DLLs and validates that the server exposes the new option.

The GGML unit tests verify grouped RMS, per-stream matching, pass-indexed gates, transition anchoring, mixers and zero-gate identity. These tests do not establish full-model greedy parity; compare generated token IDs against the Python reference separately, using identical prompt token IDs and greedy requests. Capture the Python reference and run the native server in separate processes on memory-constrained machines.
