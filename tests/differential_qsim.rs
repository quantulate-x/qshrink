use std::collections::{BTreeMap, BTreeSet};

use quantulate_x_qci::{Circuit, Gate, GateOperation, Operation};
use quantulate_x_qshrink::{
    shrink, CompletionStatus, FailureOracle, OracleMetadata, OracleOutcome, ShrinkConfig,
    ShrinkRequest,
};
use quantulate_x_qsim::{run_trajectory, StabilizerSimulator};

type Distribution = BTreeMap<Vec<bool>, f64>;

trait DifferentialAdapter {
    fn id(&self) -> &'static str;
    fn run(
        &self,
        circuit: &Circuit,
        shots: usize,
        seed: u64,
    ) -> Result<Distribution, String>;
}

struct QSimTrajectoryAdapter {
    inject_x_measurement_fault: bool,
}

impl DifferentialAdapter for QSimTrajectoryAdapter {
    fn id(&self) -> &'static str {
        "qsim.reference.trajectory"
    }

    fn run(
        &self,
        circuit: &Circuit,
        shots: usize,
        seed: u64,
    ) -> Result<Distribution, String> {
        let inject_fault = self.inject_x_measurement_fault
            && circuit.operations.iter().any(
                |operation| matches!(operation, Operation::Gate(gate) if gate.gate == Gate::X),
            )
            && circuit
                .operations
                .iter()
                .any(|operation| matches!(operation, Operation::Measure { .. }));

        let mut counts = BTreeMap::<Vec<bool>, usize>::new();
        for shot in 0..shots {
            let mut result = run_trajectory(circuit, seed.wrapping_add(shot as u64))
                .map_err(|error| error.to_string())?;
            if inject_fault && !result.classical_bits.is_empty() {
                result.classical_bits[0] = !result.classical_bits[0];
            }
            *counts.entry(result.classical_bits).or_default() += 1;
        }
        Ok(normalize(counts, shots))
    }
}

struct QSimStabilizerAdapter;

impl DifferentialAdapter for QSimStabilizerAdapter {
    fn id(&self) -> &'static str {
        "qsim.cpu.stabilizer"
    }

    fn run(
        &self,
        circuit: &Circuit,
        shots: usize,
        seed: u64,
    ) -> Result<Distribution, String> {
        let result = StabilizerSimulator::run_shots_counts(circuit, shots, seed)
            .map_err(|error| error.to_string())?;
        Ok(normalize(result.counts, result.shots))
    }
}

fn normalize(counts: BTreeMap<Vec<bool>, usize>, shots: usize) -> Distribution {
    if shots == 0 {
        return Distribution::new();
    }
    counts
        .into_iter()
        .map(|(bits, count)| (bits, count as f64 / shots as f64))
        .collect()
}

fn total_variation_distance(left: &Distribution, right: &Distribution) -> f64 {
    let keys = left.keys().chain(right.keys()).collect::<BTreeSet<_>>();
    0.5 * keys
        .into_iter()
        .map(|key| {
            (left.get(key).copied().unwrap_or(0.0)
                - right.get(key).copied().unwrap_or(0.0))
            .abs()
        })
        .sum::<f64>()
}

struct DifferentialOracle<'a> {
    left: &'a dyn DifferentialAdapter,
    right: &'a dyn DifferentialAdapter,
    shots: usize,
    seed: u64,
    max_total_variation_distance: f64,
}

impl FailureOracle for DifferentialOracle<'_> {
    fn evaluate(&mut self, circuit: &Circuit) -> OracleOutcome {
        let left = match self.left.run(circuit, self.shots, self.seed) {
            Ok(distribution) => distribution,
            Err(error) => {
                return OracleOutcome::Inconclusive {
                    reason: format!("{} adapter failed: {error}", self.left.id()),
                };
            }
        };
        let right = match self.right.run(circuit, self.shots, self.seed) {
            Ok(distribution) => distribution,
            Err(error) => {
                return OracleOutcome::Inconclusive {
                    reason: format!("{} adapter failed: {error}", self.right.id()),
                };
            }
        };

        if total_variation_distance(&left, &right) > self.max_total_variation_distance {
            OracleOutcome::Fail
        } else {
            OracleOutcome::Pass
        }
    }
}

#[test]
fn qsim_differential_mismatch_is_reduced_to_a_minimal_regression_case() {
    let mut circuit = Circuit::new(1);
    circuit.num_clbits = 1;
    circuit
        .operations
        .push(Operation::Gate(GateOperation::new(Gate::X, vec![0])));
    circuit.operations.push(Operation::Measure {
        qubit: 0,
        target: 0,
        op_id: None,
    });

    let trajectory = QSimTrajectoryAdapter {
        // Test-only fault injection verifies that the differential oracle can
        // detect and shrink a reproducible implementation mismatch.
        inject_x_measurement_fault: true,
    };
    let stabilizer = QSimStabilizerAdapter;
    let mut oracle = DifferentialOracle {
        left: &trajectory,
        right: &stabilizer,
        shots: 64,
        seed: 0x5144_4946_4654_4553,
        max_total_variation_distance: 0.0,
    };

    assert_eq!(oracle.evaluate(&circuit), OracleOutcome::Fail);

    let result = shrink(ShrinkRequest {
        circuit: &circuit,
        oracle: &mut oracle,
        config: ShrinkConfig {
            oracle_metadata: Some(OracleMetadata {
                id: format!("{} vs {}", trajectory.id(), stabilizer.id()),
                version: "qsim-differential-test-v1".into(),
                configuration_fingerprint: None,
            }),
            ..ShrinkConfig::default()
        },
        cancellation: None,
    })
    .expect("the differential test circuit is valid");

    assert_eq!(result.status, CompletionStatus::OneMinimal);
    assert_eq!(result.final_outcome, Some(OracleOutcome::Fail));
    assert_eq!(result.circuit.num_qubits, 1);
    assert_eq!(result.circuit.operations.len(), 2);
    assert!(matches!(
        result.circuit.operations[0],
        Operation::Gate(ref gate) if gate.gate == Gate::X
    ));
    assert!(matches!(
        result.circuit.operations[1],
        Operation::Measure { qubit: 0, target: 0, .. }
    ));
}
