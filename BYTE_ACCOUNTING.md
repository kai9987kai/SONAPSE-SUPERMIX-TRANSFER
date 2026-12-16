# Full-System Byte Accounting Specification

Every arm's total system size is accounted for under the following strict rules (target: **≤ 64 KB = 65,536 bytes**):

1. **Weights (`bytes_weights`)**:
   - All encoder, recurrent core, and policy head parameters in their deployed representation (INT4 packed = 0.5 bytes/param + FP32 scale/zero-point per tensor, or FP32 = 4 bytes/param).
2. **Adapter (`bytes_adapter`)**:
   - Linear adapter matrix `W_ad` + bias `b_ad` (e.g., `12 × 12 + 12 = 156` params × 4 bytes = `624` bytes, or INT4 packed).
3. **Activations (`bytes_activations`)**:
   - Peak scratchpad buffer required for a single forward step (input buffer + hidden/latent buffers + output logits).
4. **State (`bytes_state`)**:
   - Persistent recurrent hidden state + delay-bank ring buffer (`lag ∈ {0, 1, 2}` for M01).
5. **Runtime (`bytes_runtime`)**:
   - Compiled C99 inference binary `.text` + `.rodata` footprint (or static runtime overhead).

`total_system_bytes = bytes_weights + bytes_adapter + bytes_activations + bytes_state + bytes_runtime`
