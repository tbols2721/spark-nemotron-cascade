# Spark Nemotron Cascade

An independent research foundation for a native inference implementation of
[NVIDIA Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)
on a single DGX Spark. **This initial milestone is not an inference engine.**
It contains a bounded, dependency-free CPU reference for the hybrid cache
payload and a small numerical recurrence oracle. No model is loaded,
downloaded, served or benchmarked.

## Architecture to investigate

Cascade-3 is based on Nemotron-H. NVIDIA reports 31,577,937,344 total parameters
and about 3 billion active per token. The 52-layer stack contains:

- 23 Mamba layers (recurrent state space processing).
- 23 mixture-of-experts (MoE) layers: 128 routed experts, 6 selected per token,
  and 1 shared expert.
- 6 attention layers: 32 query heads and 2 key/value heads.
- Hidden width 2,688. The config specifies attention head width 128, independent
  of hidden width divided by 32. It also specifies 64 Mamba heads of width 64,
  state size 128, 8 groups and convolution kernel width 4.
- Configured context limit 1,048,576 tokens, not proof of usable capacity.

The target platform is the GB10 Grace Blackwell system with Arm64 CPU and
128 GB shared physical memory, as specified by NVIDIA. CPU and GPU compete for
that memory. It is not dedicated GPU memory and not a guaranteed allocation.

## Run the first milestone (any supported Python 3.11+ CPU)

```sh
python3 cascade_reference.py plan --tokens 262144
python3 cascade_reference.py plan --tokens 1048576 --kv-bytes 1 --weight-bits 8
python3 cascade_reference.py oracle
python3 -m unittest discover -s tests -v
```

The second plan is an **illustrative precision scenario**; it does not assert
that a particular compressed weight format or 1-byte KV mode works with this
model. The CLI emits JSON with integer bytes, assumptions, exclusions and
`hardware_fit: not_assessed`. No package install is required.

The analytical ledger uses these formulas for batch size B and context T:

| Payload | Byte calculation |
|---|---|
| weights | ceil(31,577,937,344 × bits per parameter / 8) |
| attention cache | B × T × 6 × 2 (K and V) × 2 KV heads × 128 × KV bytes |
| recurrence | B × 23 × 64 × 64 × 128 × recurrence bytes |
| convolution hypothesis | B × 23 × 4 × (64 × 64 + 2 × 8 × 128) × convolution bytes |

The parameter budget assumes all weights resident once, including experts
not chosen by the router. The recurrent/convolution shape assumptions are
logical payloads, not an engine allocator contract. Prefix caching may retain
additional recurrent checkpoints. Packed quantized weights need scales and
other metadata. CUDA workspace, paging, fragmentation, OS, serving framework
and driver memory are absent. The sum is not a fit estimate.

The `oracle` command evaluates the **synthetic** diagonal recurrence
`s_next[i] = decay[i] × s[i] + gain[i] × x`. It compares two prefill chunks
with a one-pass calculation using the same fixed fixture. This is useful
for testing recurrence carry and future kernel plumbing, but omits the
learned projections, selectivity, convolution, normalization, MoE and sampling
of the real model. It provides no evidence of numerical equivalence to
Nemotron-H.

## Milestones towards a native engine

1. **Provenance and format.** Pin an exact upstream checkpoint revision,
   enumerate tensor metadata without model-code execution, verify the model's
   license and safetensors integrity. Define dtype, layout and manifest
   contracts; reject unexpected shapes and extra tensor keys.
2. **Reference correctness.** Independently implement the exact architecture's
   CPU reference for rotary positions, grouped-query attention, Mamba
   convolution/state-space scan, expert routing/activation and shared expert,
   with small synthetic tensors first. Check token-by-token decode against
   chunked prefill, cache eviction/reset boundaries, numerical stability and
   deterministic expert routing. Then compare small reference tensors and
   logits to a separately reviewed upstream implementation.
3. **Native kernels.** Develop C++/CUDA (GB10-targeted) kernels for the proven
   reference operations. Check BF16/FP32 tolerances and empty/unaligned
   dimensions. Compare each kernel against its CPU oracle before fusion.
   Profile memory access, occupancy, and bandwidth rather than assuming
   theoretical peak throughput.
4. **Engine.** Introduce weight loading, bounded cache allocation, scheduling,
   prefill/decode separation, tokenizer and sampling. No remote-code execution
   by default. Make context limits, memory budgets, cancellation and invalid
   inputs explicit. Validate against the exact model revision.
5. **Controlled baseline.** Only after correctness and authorization, evaluate
   native against vLLM on the same isolated Spark using the procedure below.

## Future controlled vLLM comparison (not performed)

The public [local-llm-lab example](https://github.com/tbols2721/local-llm-lab/tree/ee0710c8a224118f334a96a87025d749d4fa5751/file.nemotron-labs-cascade-3-30b-a3b)
is the baseline configuration reference. It records an Arm64 image digest,
BF16, Mamba cache alignment, FP32 SSM cache, and a batch limit of one.
It also requests model-supplied Python execution. Do not run that option here
or infer its safety from the digest alone.

For an authorized run, record exact model/config/tokenizer hashes, software
versions, kernel build options, machine architecture, memory budget and
thermal state. Inspect all remote code before testing it. Use synthetic fixed
token ID inputs, never private prompts. Separate cold initialization, warmed
uncached prefill, decode and explicitly tested prefix-cache cases. Compare
matching precision and cache dtype, template/token IDs and generation limits.
Run the same deterministic correctness cases first; for timing use paired
trials with warmups, batch 1 and several increasing context lengths. Stop
before exceeding the agreed memory limits.

Record time to first token, prefill and decode throughput, generation latency,
failure count, observed memory and temperature. Report medians and dispersion,
sample count and configuration, not a selected best result. An OOM, unsupported
configuration or output mismatch is a result to document, not silently exclude.
See [vLLM serving benchmark documentation](https://docs.vllm.ai/en/latest/cli/bench/serve/).
The current repo has **no measured throughput, memory fit, GPU execution or
equivalence results**.

## Sources and limits

- [NVIDIA Cascade-3 model card](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B#model-architecture)
  and [upstream config](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/main/config.json),
  reviewed 2026-12-31. The config view was on `main`, not an immutable
  revision. The public baseline's `revision.txt` records
  `69f8b672dd1512d2c3025183798d2276ef400c52`; that revision's config could not
  be independently retrieved in this review. Do not claim the numeric
  assumptions are verified against that exact snapshot.
- [DGX Spark hardware overview](https://docs.nvidia.com/dgx/dgx-spark/hardware.html).
- [Local LLM example, exact public commit](https://github.com/tbols2721/local-llm-lab/tree/ee0710c8a224118f334a96a87025d749d4fa5751/file.nemotron-labs-cascade-3-30b-a3b).

No NVIDIA affiliation or endorsement is implied. This initial source-only
repository does not redistribute any model file or third-party model code.
The upstream model card identifies OpenMDW 1.1 as its license; obtain and
review its terms before any future use or redistribution. No general
redistribution license for new repository source is asserted here.

## Verification

The read-only CI workflow checks tracked text inventory and syntax, scans the
committed source snapshot with checksum-pinned Gitleaks 8.30.1 (redacted;
no repository allowlists), and runs the offline unit and subprocess CLI tests.
There are no third-party Python dependencies to audit in this milestone.
These are bounded checks; they do not replace a security review, establish
GPU compatibility or validate future dependencies.
