# Pipeline, architecture and maintenance guide

## Scope and architecture

Spark Nemotron Cascade. Original CPU planning reference for a future Cascade-3/Nemotron-H hybrid engine. `cascade_reference.py` estimates logical bytes for all-resident weights, six attention-layer KV caches, 23 recurrent Mamba states and illustrative convolution state; `oracle` uses a toy diagonal recurrence, comparing prefill chunks and a single-pass result. `tests/test_reference.py` tests synthetic numbers, boundary handling and CLI subprocesses. [README.md](README.md) retains model-card geometry, formula conventions and a controlled future vLLM comparison.

Independent research, not a delivered inference engine. Read [README.md](README.md) and [AGENTS.md](AGENTS.md). Configuration reviewed 2027-01-01 at [cf5c61098b3d](https://github.com/tbols2721/spark-nemotron-cascade/tree/cf5c61098b3d8689c4b69d2b6fe711d3db547a48). Preserve source/terms and explicit distinction between arithmetic, synthetic correctness and measured hardware evidence.

## Current CI

[Offline reference checks](.github/workflows/check.yml) runs on pull requests, pushes to main and manual workflow dispatch. One job `reference` (Ubuntu 24.04, 10 min). Pinned checkout with no stored credential → `python3 .github/ci/check_source.py` → redacted Gitleaks snapshot → `python3 -m unittest discover -s tests -v`.

Default permissions are `contents: read`; Actions are pinned to complete SHAs. No publisher, GPU runner, deploy or model download job exists. Manual dispatch only repeats offline checks. No custom secret is referenced; the built-in checkout token is short-lived and not persisted. Do not configure PATs, model API keys or credentials for this pipeline.

## Local verification

Python 3.11+ standard library, Git and Bash; local CPU reference requires no package manager or network. Use an isolated source checkout. The Gitleaks step separately needs Bash, curl, tar, SHA-256 tooling and access to its public tool release. Run the existing CPU-only commands on synthetic data:

```sh
python3 .github/ci/check_source.py
python3 -m unittest discover -s tests -v
python3 cascade_reference.py plan --tokens 262144
python3 cascade_reference.py plan --tokens 1048576 --kv-bytes 1 --weight-bits 8
python3 cascade_reference.py oracle
git diff --check
```

The offline unit and CLI tests validate modeled byte totals and toy recurrence carry with synthetic inputs. The toy recurrence omits learned projections, selectivity, convolution, normalization, MoE and sampling: no numerical equivalence to the actual model, CUDA or hardware test is demonstrated.

## Security checks and trust boundaries

Inventory checks all tracked paths for real regular text files, constrained suffixes (`.md`, `.py`, `.yml`, `.sh` and `.gitignore`), at most 128 KiB, not symlinks and no NUL. It parses Python AST and shell syntax, checks a limited known credential-pattern list and withholds values. It is not a comprehensive scanner.

`bash .github/ci/secret-scan.sh` downloads Gitleaks 8.30.1 over HTTPS, verifies its pinned archive SHA-256, uses default rules with no repository allow/inline suppressions and scans a clean committed snapshot with 100% redaction. It does not scan ignored data, local environments or complete Git history. Stop on acquisition, integrity or scanner error. Do not expose matched values, copy private files, or relax the exact source boundary. There is no third-party Python dependency graph in this milestone, and no dedicated CodeQL, package-advisory or OS vulnerability scan is configured.

No credentials, host identifiers, real prompts, user configurations, logs, model weights, checkpoints or compiled runtime binaries belong in Git, tests or CI artifacts. Do not inspect real model files, caches or local GPU state when documenting or testing this project. Rotate or revoke a confirmed leaked token and review historical exposure separately. Upstream artifacts and licenses are external; a source URL/model card or public project does not grant redistribution rights. Preserve origin citations and current independent-source license posture.

## Numerical limits and staged future work

The exact pinned local-llm-lab baseline revision's config could not independently be retrieved in the existing README review; numeric geometry uses a floating source view and must not be represented as exact checkpoint manifest evidence. Precision and cache examples are hypothetical (no supported FP8 assertion); total byte ledger omits runtime allocation, scales, fragmentation and driver memory; shared 128 decimal GB is not dedicated GPU RAM. Preserve current upstream OpenMDW term reference and actual license review.

Before any separately approved actual model experiment, review exact model/tokenizer/config/runtime revisions and license, model-supplied code risk, bounded metadata-first loading, actual numerical tolerance and small CPU oracle agreement. Plan explicit resource limits and abort conditions. Match actual tokens, precision and context to a separately reviewed baseline; report failures, measured memory, sample count and uncertainty rather than predicted or selected best-case results. Do not execute that work via this routine documentation/test pipeline.

## Change control, release and rollback

Active main rules require pull requests with resolved review threads, up-to-date successful status contexts `reference`, and no bypass actors; required approval count is zero, independent review remains project practice. Default-branch deletion/non-fast-forward and version-tag updates/deletion are blocked. Use normal reviewed PRs, not administrative bypass or forced changes.

Main merge publishes source only. No build artifact, model package, registry, benchmark or endpoint is released or deployed. Verify exact head and main checks. Do not update tags, overwrite an asset or mint a release for a documentation-only change. Future GPU or model runtime deployment is separate work requiring explicit approval; no built runtime can be rolled back by this pipeline.

If a bounded source gate, test or scanner fails, inspect exact job and redacted output, fix the underlying source or numerical issue, and rerun. Preserve original source and exact reviewed provenance. Revert changes through a reviewed PR rather than retagging or rewriting history. Keep synthetic plan results separate from operating device evidence and preserve user local data.
