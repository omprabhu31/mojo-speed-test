# ML timing study project instructions

Compare Python, Go and Mojo on CPU and GPU by training and running inference on the same multilayer perceptron. Produce a reproducible timing study with public source, locked environments, raw timing records and an analysis that states which implementations each result compares.

## Sources of truth

1. Current user instructions govern scope and authorisation.
2. This file governs project workflow. [README.md](README.md) defines the study design, benchmark configurations and public reproduction workflow.
3. The checked-in environment lock, study configuration and fixture and result schemas define the exact inputs to any published run. If these disagree with the README, reconcile them and record the change before collecting or publishing timings.

## Roles and review

- Codex leads the study, owns the protocol and integrates implementation. Grok independently reviews benchmark code and the reproduction workflow. All subagents use medium reasoning effort (user instruction, 2026-12-20).
- Keep reviews read-only. Give Grok the exact revision or patch, verification commands and the configurations affected. Ask for findings ranked by severity and a sign-off verdict. Verify findings locally and recheck fixes before reporting sign-off.
- Group review by benchmark milestone so numerical correctness and measurement validity can be checked before a full run. Codex can make routine, reversible implementation decisions using the reviewed protocol.

## Environment and file layout

- Run study tasks through the project-local Pixi launcher and locked `cpu`, `metal` or `cuda` profile. Keep the launcher, language toolchains, dependencies, caches and temporary files inside the project. Use project-local absolute paths for Pixi, Go and MAX caches. Keep host SDKs, drivers and frameworks as checked prerequisites.
- Apple silicon macOS is the local CPU and Metal validation target. Linux x86-64 CPU and NVIDIA CUDA support require their own verification. Assert the selected device with a minimal kernel launch and record unavailable configurations explicitly.
- Use `.study/` for the launcher, caches and temporary files, `.pixi/` for environments, `fixtures/generated/` for generated inputs, `build/` for binaries and `runs/` for run outputs. Keep these machine-generated paths out of Git. Publish selected small, reviewed results and the scripts and configuration needed to regenerate them.

## Numerical and measurement controls

- Share identical fixture bytes, initial weights, labels and batch order across drivers. Require matching checksums and independent numerical verification before timing. Fix FP32 accumulation, contraction and rounding rules, stable loss and the Adam update before tuning. Freeze the fixture and per-tensor tolerances before the timed study.
- Keep scalar, native parallel, shared-library and native GPU results identifiable. For matched rows, verify arithmetic policy, thread count and backend selection. For shared rows, ensure all drivers call the same library build with matching buffer and batching rules.
- Measure build, startup, steady-state wall time, device work, transfer and end-to-end time according to their documented boundaries. Synchronise GPU timing where required. Keep reference validation and profiler instrumentation outside steady-state samples.
- Use a new output directory for each session. Preserve raw trials, validation outcomes, skips and failures. Record source revision, lock and fixture digests, hardware and software versions, build flags, precision, thread settings, timing schedule, seeds and the full invocation. Use paired timing comparisons only within the same host, device, workload and timing boundary.
- Use a pilot to establish executable cases, timed block length, warm-up and memory headroom. Freeze the trial schedule and analysis rules before collecting reported results. Mark partial runs as partial.

## Verification and publication

- Once implemented, run the documented `doctor`, `fixtures`, `verify` and `smoke` tasks for changed profiles. Include the exact commands and outcomes in the handoff.
- Before publication, reproduce the documented workflow from a clean checkout at the study revision. Mark profiles according to the platforms actually tested, and list deployment prerequisites and any known constraints in the README.
- Before a public push, inspect the entire set of staged or outgoing paths for machine-local paths, private metadata, credentials, caches and generated binaries. Publish only user-authorised commits.
