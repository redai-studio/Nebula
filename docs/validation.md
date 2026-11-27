# Validation scope

Use the matching forks in [versions.json](../requirements/versions.json).
Tests and measured results have distinct scopes; a passing import or unit test is not a GPU accuracy or performance result.

## Local checks

[tests/README.md](../tests/README.md) owns the test commands and dependencies: unit checks, SGLang/Dynamo integrations, GPU kernels and opt-in real-model tests.
Default pytest collection excludes `tests/kernels` and `tests/e2e`.
Some SGLang integration cases execute CUDA kernels when a GPU is available and otherwise skip; default pytest is therefore not strictly CPU-only.
There is no automatic cross-repository CI job in Nebula.

## Coverage and limitations

- Unit and Rust core tests cover algorithm selection, composition, segmentation, routing and cache policy.
  Installer unit tests use local Git repositories, mocked package metadata and a dry run to check pinning, source preservation, library paths and failure propagation; they do not build the native runtime.
  Engine integration tests cover execution, storage, scheduler and transport contracts, including CUDA prefix restoration, attention and stream ordering where available; they require the matching runtime imports but do not establish real-model accuracy.
- GPU kernel tests compare attention, rotary and recurrent-state operations with references and check host/device pool round trips.
  They do not validate a complete serving deployment.
- Opt-in real-model tests cover RedKnot dense/global equivalence and local-head smoke, CacheBlend/A³ serial/concurrent parity, and UniCache prefix parity.
  These constructed cases do not establish equivalence for every model, prompt, algorithm configuration or distributed deployment.
- The serving smoke compares baseline/PIC output and requires PIC latency below 60% of baseline latency for one constructed case.
  This assertion is not a general throughput, latency or accuracy guarantee.
- The distributed examples use HYPIC.
  They do not establish distributed accuracy or speedup for every algorithm.
  Routing, remote transfer and prompt formatting must be included when evaluating a distributed deployment.
- RedKnot mixed radix/PIC execution remains unsupported by the example recipe.

Run the relevant tests on the sources and runtime being evaluated.
Results from another revision or request recipe do not certify the current deployment.
