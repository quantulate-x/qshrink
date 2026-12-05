# Quantulate-X QShrink

QShrink minimizes QCI circuits while preserving a caller-defined failure oracle. It now has an opt-in proof-aware reduction family backed by the shared QProof v1 catalog. These rewrites remain separate from ordinary deletion and still require the failure oracle to reproduce FAIL.

## Current status

<https://github.com/quantulate-x/qshrink/actions/runs/47481016147> — Rust CI passes formatting, Clippy with warnings denied, and all-target tests, including proof-backed rewrite, controlled-gate, oracle-gating, and unsupported-context cases.

A sample regression fixture is available at [fixtures/differential/qsim-injected-mismatch.toml](fixtures/differential/qsim-injected-mismatch.toml).

The initial implementation targets the QCI 1.0 straight-line core only:

- `Gate`
- `Measure`
- `Reset`
- `Barrier`

It provides sequential oracle evaluation, operation/range deletion, unused-qubit removal, optional QProof-backed exact-equivalence rewrites, SHA-256 circuit fingerprints, optional trace output, call/time budgets, cooperative cancellation, and explicit 1-minimal versus incomplete status. Proof rewrites are disabled by default and can be enabled with `config.operators.proof_rewrites = true`; their trace and result metadata record the QProof catalog/source revision, stable rule ID/version, and context theorem reference. The result also reports whether the complete circuit was inside the currently verified proof context. Its property-based test generator exercises Gate, Measure, Reset, and Barrier circuits. A dev-only QSim integration test adapts the seeded trajectory reference and CPU stabilizer backend to normalized outcome distributions, detects a deterministic test-injected mismatch, and passes that oracle to QShrink; the production crate still has no QSim dependency. The test loads a versioned TOML regression fixture containing the original and expected-minimal QCI circuits, seed, oracle settings, and pinned tool revisions.

QShrink does not execute circuits. The caller supplies a `FailureOracle`; QShrink does not depend on QSim.

## Example

```rust
use quantulate_x_qci::{Circuit, Gate, GateOperation, Operation};
use quantulate_x_qshrink::{shrink, OracleOutcome, ShrinkConfig, ShrinkRequest};

fn main() -> Result<(), Box<dyn std::error::Error>> {
let mut circuit = Circuit::new(1);
circuit.operations.push(Operation::Gate(GateOperation::new(Gate::H, vec![0])));
circuit.operations.push(Operation::Gate(GateOperation::new(Gate::T, vec![0])));

let mut oracle = |candidate: &Circuit| {
    if candidate.operations.iter().any(|op| matches!(
        op,
        Operation::Gate(gate) if gate.gate == Gate::T
    )) {
        OracleOutcome::Fail
    } else {
        OracleOutcome::Pass
    }
};

let result = shrink(ShrinkRequest {
    circuit: &circuit,
    oracle: &mut oracle,
    config: ShrinkConfig::default(),
    cancellation: None,
})?;

assert_eq!(result.circuit.operations.len(), 1);
Ok(())
}
```

## Validation

```sh
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-targets
```

A `OneMinimal` result means every enabled atomic reduction from the final circuit was checked and rejected by the configured oracle. It does not mean globally minimum. If a budget, cancellation, or unresolved inconclusive observation prevents full verification, the result is `Incomplete`.
