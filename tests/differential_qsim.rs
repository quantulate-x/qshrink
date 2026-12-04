use std::collections::{BTreeMap, BTreeSet};

use quantulate_x_qci::{
    Circuit, Control, Gate, GateOperation, Operation, Parameter, ParameterType,
};
use quantulate_x_qshrink::{
    shrink, CompletionStatus, FailureOracle, OracleMetadata, OracleOutcome, ShrinkConfig,
    ShrinkRequest,
};
use quantulate_x_qsim::{run_trajectory, StabilizerSimulator};
use sha2::{Digest, Sha256};

type Distribution = BTreeMap<Vec<bool>, f64>;

trait DifferentialAdapter {
    fn id(&self) -> &'static str;
    fn run(&self, circuit: &Circuit, shots: usize, seed: u64) -> Result<Distribution, String>;
}

struct QSimTrajectoryAdapter {
    inject_x_measurement_fault: bool,
}

impl DifferentialAdapter for QSimTrajectoryAdapter {
    fn id(&self) -> &'static str {
        "qsim.reference.trajectory"
    }

    fn run(&self, circuit: &Circuit, shots: usize, seed: u64) -> Result<Distribution, String> {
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

    fn run(&self, circuit: &Circuit, shots: usize, seed: u64) -> Result<Distribution, String> {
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
            (left.get(key).copied().unwrap_or(0.0) - right.get(key).copied().unwrap_or(0.0)).abs()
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

fn required<'a>(value: &'a toml::Value, key: &str) -> &'a toml::Value {
    value
        .get(key)
        .unwrap_or_else(|| panic!("missing fixture key: {key}"))
}

fn string(value: &toml::Value) -> &str {
    value.as_str().expect("fixture value must be a string")
}

fn integer(value: &toml::Value) -> u64 {
    value
        .as_integer()
        .and_then(|value| u64::try_from(value).ok())
        .expect("fixture value must be a non-negative integer")
}

fn number(value: &toml::Value) -> f64 {
    value
        .as_float()
        .or_else(|| value.as_integer().map(|value| value as f64))
        .expect("fixture value must be numeric")
}

fn strings(value: &toml::Value) -> Vec<String> {
    value
        .as_array()
        .expect("fixture value must be an array")
        .iter()
        .map(|value| string(value).to_owned())
        .collect()
}

fn distribution(value: &toml::Value) -> Distribution {
    value
        .as_array()
        .expect("distribution must be an array")
        .iter()
        .map(|entry| {
            let bits = required(entry, "classical_bits")
                .as_array()
                .expect("classical_bits must be an array")
                .iter()
                .map(|bit| bit.as_bool().expect("classical bit must be boolean"))
                .collect();
            let probability = number(required(entry, "probability"));
            (bits, probability)
        })
        .collect()
}

fn gate(value: &str) -> Gate {
    match value {
        "I" => Gate::I,
        "X" => Gate::X,
        "Y" => Gate::Y,
        "Z" => Gate::Z,
        "H" => Gate::H,
        "S" => Gate::S,
        "Sdg" => Gate::Sdg,
        "T" => Gate::T,
        "Tdg" => Gate::Tdg,
        "Rx" => Gate::Rx,
        "Ry" => Gate::Ry,
        "Rz" => Gate::Rz,
        "Cz" => Gate::Cz,
        "Swap" => Gate::Swap,
        other => panic!("unknown QCI gate in fixture: {other}"),
    }
}

fn circuit(value: &toml::Value) -> Circuit {
    let mut circuit = Circuit::new(integer(required(value, "num_qubits")) as u32);
    circuit.ir_version = string(required(value, "ir_version")).to_owned();
    circuit.num_clbits = integer(required(value, "num_clbits")) as u32;
    circuit.required_features = strings(required(value, "required_features"));
    circuit.optional_features = strings(required(value, "optional_features"));

    for operation in required(value, "operations")
        .as_array()
        .expect("operations must be an array")
    {
        let op_id = operation.get("op_id").map(string).map(str::to_owned);
        let parsed = match string(required(operation, "kind")) {
            "gate" => {
                let params = operation
                    .get("params")
                    .map(|params| {
                        params
                            .as_array()
                            .expect("params must be an array")
                            .iter()
                            .map(|parameter| Parameter {
                                parameter_type: match string(required(parameter, "type")) {
                                    "angle_f64_rad" => ParameterType::AngleF64Rad,
                                    other => panic!("unknown QCI parameter type: {other}"),
                                },
                                value: number(required(parameter, "value")),
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let controls = operation
                    .get("controls")
                    .map(|controls| {
                        controls
                            .as_array()
                            .expect("controls must be an array")
                            .iter()
                            .map(|control| Control {
                                qubit: integer(required(control, "qubit")) as u32,
                                value: required(control, "value")
                                    .as_bool()
                                    .expect("control value must be boolean"),
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                Operation::Gate(GateOperation {
                    gate: gate(string(required(operation, "gate"))),
                    targets: required(operation, "targets")
                        .as_array()
                        .expect("targets must be an array")
                        .iter()
                        .map(|target| integer(target) as u32)
                        .collect(),
                    params,
                    controls,
                    op_id,
                })
            }
            "measure" => Operation::Measure {
                qubit: integer(required(operation, "qubit")) as u32,
                target: integer(required(operation, "target")) as u32,
                op_id,
            },
            "reset" => Operation::Reset {
                qubit: integer(required(operation, "qubit")) as u32,
                op_id,
            },
            "barrier" => Operation::Barrier {
                qubits: required(operation, "qubits")
                    .as_array()
                    .expect("barrier qubits must be an array")
                    .iter()
                    .map(|qubit| integer(qubit) as u32)
                    .collect(),
                op_id,
            },
            other => panic!("unknown QCI operation in fixture: {other}"),
        };
        circuit.operations.push(parsed);
    }

    circuit
        .validate()
        .expect("fixture circuit must be valid QCI");
    circuit
}

fn configuration_fingerprint(
    shots: usize,
    seed: u64,
    max_total_variation_distance: f64,
    inject_x_measurement_fault: bool,
) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"qshrink-differential-config-v1\0");
    digest.update((shots as u64).to_le_bytes());
    digest.update(seed.to_le_bytes());
    digest.update(max_total_variation_distance.to_bits().to_le_bytes());
    digest.update([u8::from(inject_x_measurement_fault)]);
    digest.finalize().into()
}

#[test]
fn qsim_differential_fixture_reproduces_and_shrinks_a_mismatch() {
    let fixture: toml::Value = toml::from_str(include_str!(
        "../fixtures/differential/qsim-injected-mismatch.toml"
    ))
    .expect("regression fixture must parse as TOML");
    assert_eq!(
        string(required(&fixture, "format")),
        "quantulate-x.qshrink-regression"
    );
    assert_eq!(integer(required(&fixture, "format_version")), 1);

    let tools = required(&fixture, "tools");
    assert_eq!(string(required(tools, "qci_ir_version")), "1.0");
    assert_eq!(
        string(required(tools, "qci_revision")),
        "b2e271783bd74fdbdab45001892e1e78ffbc14de"
    );
    assert_eq!(string(required(tools, "qsim_version")), "0.1.0");
    assert_eq!(
        string(required(tools, "qsim_revision")),
        "251b7bd139fe17531d204d025a7e97f5358f8c30"
    );
    assert_eq!(string(required(tools, "qshrink_version")), "0.1.0");
    assert_eq!(
        string(required(tools, "qshrink_revision")),
        "5950fd0e67b919b9d649ca3eb763fdcc6e09066e"
    );

    let environment = required(&fixture, "environment");
    assert_eq!(string(required(environment, "rustc_version")), "1.100.1");
    assert_eq!(
        string(required(environment, "target")),
        "x86_64-unknown-linux-gnu"
    );
    assert_eq!(
        string(required(environment, "runner_image")),
        "ubuntu-latest"
    );

    let original = circuit(required(&fixture, "original"));
    let expected_minimal = circuit(required(&fixture, "expected_minimal"));
    let oracle_config = required(&fixture, "oracle");
    let shots = integer(required(oracle_config, "shots")) as usize;
    let seed = integer(required(oracle_config, "seed"));
    let max_tvd = number(required(oracle_config, "max_total_variation_distance"));
    let inject_fault = required(oracle_config, "inject_x_measurement_fault")
        .as_bool()
        .expect("fault injection setting must be boolean");

    let trajectory = QSimTrajectoryAdapter {
        inject_x_measurement_fault: inject_fault,
    };
    let stabilizer = QSimStabilizerAdapter;
    let mut oracle = DifferentialOracle {
        left: &trajectory,
        right: &stabilizer,
        shots,
        seed,
        max_total_variation_distance: max_tvd,
    };

    let original_left = trajectory.run(&original, shots, seed).unwrap();
    let original_right = stabilizer.run(&original, shots, seed).unwrap();
    let diagnostics = required(&fixture, "diagnostics");
    assert_eq!(
        string(required(diagnostics, "kind")),
        "measurement_distribution_mismatch"
    );
    assert_eq!(
        string(required(diagnostics, "left_adapter")),
        trajectory.id()
    );
    assert_eq!(
        string(required(diagnostics, "right_adapter")),
        stabilizer.id()
    );
    assert_eq!(
        original_left,
        distribution(required(diagnostics, "left_distribution"))
    );
    assert_eq!(
        original_right,
        distribution(required(diagnostics, "right_distribution"))
    );

    let original_tvd = total_variation_distance(&original_left, &original_right);
    assert_eq!(
        original_tvd,
        number(required(
            required(&fixture, "expected"),
            "original_total_variation_distance"
        ))
    );
    assert_eq!(oracle.evaluate(&original), OracleOutcome::Fail);

    let result = shrink(ShrinkRequest {
        circuit: &original,
        oracle: &mut oracle,
        config: ShrinkConfig {
            oracle_metadata: Some(OracleMetadata {
                id: string(required(oracle_config, "id")).to_owned(),
                version: string(required(oracle_config, "version")).to_owned(),
                configuration_fingerprint: Some(configuration_fingerprint(
                    shots,
                    seed,
                    max_tvd,
                    inject_fault,
                )),
            }),
            ..ShrinkConfig::default()
        },
        cancellation: None,
    })
    .expect("the differential test circuit is valid");

    assert_eq!(
        string(required(required(&fixture, "expected"), "status")),
        "one_minimal"
    );
    assert_eq!(result.status, CompletionStatus::OneMinimal);
    assert_eq!(result.final_outcome, Some(OracleOutcome::Fail));
    assert_eq!(result.circuit, expected_minimal);
    assert_eq!(
        total_variation_distance(
            &trajectory.run(&result.circuit, shots, seed).unwrap(),
            &stabilizer.run(&result.circuit, shots, seed).unwrap(),
        ),
        number(required(
            required(&fixture, "expected"),
            "minimized_total_variation_distance"
        ))
    );
    assert_eq!(
        result.config.oracle_metadata.as_ref().unwrap().id,
        string(required(oracle_config, "id"))
    );
    assert_eq!(
        result.config.oracle_metadata.as_ref().unwrap().version,
        string(required(oracle_config, "version"))
    );
    assert_eq!(
        result
            .config
            .oracle_metadata
            .as_ref()
            .unwrap()
            .configuration_fingerprint,
        Some(configuration_fingerprint(
            shots,
            seed,
            max_tvd,
            inject_fault
        ))
    );
}
