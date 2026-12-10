# KVarN KV cache on Intel XPU

Use `--kv-cache-dtype kvarn_k4v4_g128_compact` for compact K4V4/G128 storage,
or `--kv-cache-dtype kvarn_k4v2_g128_compact` for compact K4V2/G128 storage.
Native Xe2 DPAS cache layout, ID18 decoder, adaptive splits and the Sinkhorn
writer are selected by the cache dtype. Request-stable model operations retain
their existing model eligibility checks.
Historical `KVARN_*` experiment selectors are retired and rejected at startup;
do not use old factory-ablation instructions to configure a server.

At head dimension 256, a 128-token record for one KV head occupies 35,072
bytes in compact K4V4 and 26,880 bytes in compact K4V2. K4V2 keeps four-bit
keys and packs four two-bit values per byte. This reduces paged attention
storage by 23.36%, allowing about 30.48% more attention tokens within the same
allocation. Weights, recurrent states, activations and resident FP16 windows
are separate allocations. Concurrent requests share the available cache.

Compact K4V2 keeps a minimum of eight full recent-history blocks (1,024
tokens) in FP16 during decode, flushing older blocks when the window exceeds
sixteen blocks. Compact K4V4 retains its four-block high-water mark and
zero-block low-water mark. Both use the existing sixteen-block prefill
reservation, so K4V2 does not allocate a larger FP16 pool. The additional
FP16 reads and changed flush frequency are part of its performance tradeoff.
K4V2 uses sixteen native splits for three decode rows at context extents from
4,096 through 8,192 tokens, including the causal virtual rows used by MTP2.
Other batch/context choices and the thirty-two-split scratch capacity retain
the established B70 policy.

Both formats use lossy quantization. Numerical agreement and task accuracy
depend on the model and workload; neither format is mathematically lossless.
Use the paired release's quality and performance results when choosing one.
The older padded `kvarn_k4v2_g128` format does not provide the compact record's
storage savings. K4V2 requires a paired native library whose width-sensitive
operations expose the `value_bits` argument; old libraries cannot read it.

## Qwen images and speculative decoding

The serving profile uses the Qwen3.5-family W4A16 checkpoint
`RedHatAI/Qwen3.8-27B-INT4`, revision
`bf08f3dbd9a324e53956920aad378a1f1b6dd24a`, with BF16 activations, TP1/PP1,
eager execution, up to four scheduler slots, a 2,048-token prefill
budget, and up to two 448x448 images with video disabled. Consult the paired
packaging release for the exact tested cache format, context and runtime.

Add `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`
to use two-token bundled MTP on the v0.34 model runner. Set
`num_speculative_tokens` to 1 for one proposal. Eligible verification uses
the native packed-cache reader with a separate causal bound per query, without
materializing the entire history. Rejected proposals cannot commit permanent
cache pages. No tuning overrides are required.

The MTP startup guard does not impose a separate context-length ceiling.
Use `--max-model-len` to select the combined input/output context; the model's
position limit and vLLM's profiled KV-cache capacity determine whether it fits.
Passing those startup checks does not replace long-context correctness testing.

Compact K4V2 also supports an external DFlash2 drafter with one to seven proposals and a separate
BF16, 2,048-token sliding draft cache. The draft cache is bounded by admitted
requests, in-flight work and lookahead; its reservation does not grow with the
target context. Causal target verification uses native calls of at most twelve
query rows, copying each result before the next call reuses scratch.
The drafter retains its own quantization configuration and packed-weight mapping.
Each additional proposal reserves a recurrent rollback state for every admitted
request. Choose the proposal count together with context and concurrency budgets;
the checkpoint's training block size does not require seven runtime proposals.
Use the paired packaging release's exact drafter revision and measured results;
source configuration acceptance alone does not establish quality or speed.

Single-token batches above twelve rows use successive native decoder launches with bounded scratch.
On XPU, KVarN inherits PyTorch's oneDNN deterministic setting. Set
`KVARN_ONEDNN_DETERMINISTIC=1` to request deterministic primitives or
`KVARN_ONEDNN_DETERMINISTIC=0` to allow oneDNN to select its fastest implementation.
Global deterministic algorithms and batch-invariant execution take precedence.

Hybrid prefix caching uses independent attention/recurrent block pools. The
`IndependentCPUOffloadingSpec` connector can retain prefixes in a bounded RAM
byte pool. The worker queues packed pages and resident sinks on the model stream.
Each job has a completion event. GPU page reuse and expedited restores wait for their owning jobs.
RAM offload stores complete committed pages in their packed representation and
preserves the resident FP16 sink when present. It does not snapshot the recent
non-sink FP16 window: restored history uses packed pages until newly computed
tokens populate that window. Free-form generation is not guaranteed to be
bitwise identical across cold, restored or differently batched execution.
Async-load reservations are accounted for in each physical pool separately.
For independent pools, `--num-gpu-blocks-override` sets the physical block count
(including its null block) in each full-attention pool. Recurrent and sliding
pools retain their concurrency reservations. Overrides exceeding the profiled
memory budget fail before allocation.

### Extensible KV cache

On an Intel XPU that supports SYCL virtual memory, pass
`--enable-extensible-kv-cache` to size the physical cache after warmup.
The worker reserves a stable address range per pool and commits the pages that
fit within its measured memory budget. Full-attention capacity grows with
available memory. Recurrent and sliding-window pools keep their reservations
for the configured concurrency and speculative lookahead. The in-process
`IndependentCPUOffloadingSpec` connector receives the committed extents.
Use the fixed allocator for connectors that need exported GPU memory handles
or for an explicit `--num-gpu-blocks-override`.

Unsupported speculative methods, draft counts and serving combinations fail
the XPU KVarN guard. Graph execution remains unsupported for this XPU profile.
Use `--kv-cache-dtype bfloat16` for an explicit unquantized cache control at a
context length that fits, or omit the speculative config to disable MTP.
`auto` follows checkpoint metadata; this RedHat checkpoint selects FP8.
The bounded synthetic image gate is not a general vision
benchmark or a qualification of other models, video or broader concurrency.

Release results and remaining work:
[KVarN B70 megaissue](https://git.sunnycareboo.com/jasonbk/vllm-xpu-nix/issues/5).
