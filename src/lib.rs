use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use quantulate_x_qci::{Circuit, Gate, GateOperation, Operation, ValidationError};
use quantulate_x_qproof_catalog::{match_pattern, GateSymbol, RuleId};
use sha2::{Digest, Sha256};
use thiserror::Error;

pub const FINGERPRINT_VERSION: u32 = 1;
pub const SHRINK_ALGORITHM_VERSION: u32 = 2;
pub const QPROOF_CATALOG_SOURCE_REVISION: &str = "41052b302702683631adcfedce1253d2185d2e20";

/// Caller-owned predicate that decides whether a candidate preserves the target failure.
pub trait FailureOracle {
    fn evaluate(&mut self, candidate: &Circuit) -> OracleOutcome;
}

impl<F> FailureOracle for F
where
    F: FnMut(&Circuit) -> OracleOutcome,
{
    fn evaluate(&mut self, candidate: &Circuit) -> OracleOutcome {
        self(candidate)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OracleOutcome {
    Fail,
    Pass,
    Inconclusive { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OracleMetadata {
    pub id: String,
    pub version: String,
    pub configuration_fingerprint: Option<[u8; 32]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceMode {
    None,
    Full,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReductionOperators {
    pub operation_deletion: bool,
    pub unused_qubit_removal: bool,
    /// Apply exact-equivalence rewrites from the pinned QProof catalog.
    pub proof_rewrites: bool,
}

impl Default for ReductionOperators {
    fn default() -> Self {
        Self {
            operation_deletion: true,
            unused_qubit_removal: true,
            proof_rewrites: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ShrinkConfig {
    pub operators: ReductionOperators,
    /// Includes the baseline evaluation and any configured retries.
    pub max_oracle_calls: Option<usize>,
    pub wall_time_limit: Option<Duration>,
    /// Additional calls after an INCONCLUSIVE result for the same candidate.
    pub inconclusive_retries: usize,
    pub trace_mode: TraceMode,
    pub oracle_metadata: Option<OracleMetadata>,
}

impl Default for ShrinkConfig {
    fn default() -> Self {
        Self {
            operators: ReductionOperators::default(),
            max_oracle_calls: Some(10_000),
            wall_time_limit: None,
            inconclusive_retries: 0,
            trace_mode: TraceMode::Full,
            oracle_metadata: None,
        }
    }
}

pub struct ShrinkRequest<'a> {
    pub circuit: &'a Circuit,
    pub oracle: &'a mut dyn FailureOracle,
    pub config: ShrinkConfig,
    /// Cancellation is checked between oracle calls; it cannot interrupt an in-flight call.
    pub cancellation: Option<&'a AtomicBool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletionStatus {
    OneMinimal,
    Incomplete,
    BaselineNotFailing,
    BaselineInconclusive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminationReason {
    Completed,
    OracleCallBudget,
    WallTimeBudget,
    Cancelled,
    BaselineNotFailing,
    BaselineInconclusive,
    InconclusiveDuringFinalCheck,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReductionKind {
    Baseline,
    DeleteRange {
        start: usize,
        end: usize,
    },
    DeleteOperation {
        index: usize,
    },
    RemoveUnusedQubit {
        qubit: u32,
    },
    ProofRewrite {
        source_indices: [usize; 2],
        rule_id: RuleId,
        rule_version: u32,
        catalog_revision: &'static str,
        source_revision: &'static str,
        theorem_ref: &'static str,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CandidateOutcome {
    Oracle(OracleOutcome),
    Invalid(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceEntry {
    pub candidate_fingerprint: [u8; 32],
    pub reduction: ReductionKind,
    pub outcome: CandidateOutcome,
    pub accepted: bool,
}

#[derive(Debug, Clone)]
pub struct ShrinkResult {
    pub circuit: Circuit,
    pub algorithm_version: u32,
    pub fingerprint_version: u32,
    pub config: ShrinkConfig,
    pub status: CompletionStatus,
    pub termination_reason: TerminationReason,
    pub baseline_outcome: Option<OracleOutcome>,
    pub final_outcome: Option<OracleOutcome>,
    pub original_fingerprint: [u8; 32],
    pub final_fingerprint: [u8; 32],
    pub original_num_qubits: u32,
    pub final_num_qubits: u32,
    pub original_operation_count: usize,
    pub final_operation_count: usize,
    pub oracle_calls: usize,
    pub accepted_candidates: usize,
    pub rejected_candidates: usize,
    pub inconclusive_candidates: usize,
    pub elapsed: Duration,
    pub trace: Vec<TraceEntry>,
    /// Context eligibility observed when the proof-rewrite operator was enabled.
    pub proof_context_status: Option<ProofContextStatus>,
    pub proof_catalog_revision: Option<&'static str>,
    pub proof_catalog_source_revision: Option<&'static str>,
}

#[derive(Debug, Error)]
pub enum ShrinkError {
    #[error("invalid input circuit: {0}")]
    InvalidInput(#[from] ValidationError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StopReason {
    OracleCallBudget,
    WallTimeBudget,
    Cancelled,
}

struct RunState<'a> {
    oracle: &'a mut dyn FailureOracle,
    config: ShrinkConfig,
    cancellation: Option<&'a AtomicBool>,
    started: Instant,
    oracle_calls: usize,
    accepted_candidates: usize,
    rejected_candidates: usize,
    inconclusive_candidates: usize,
    trace: Vec<TraceEntry>,
    proof_context_status: Option<ProofContextStatus>,
    original_num_qubits: u32,
    original_operation_count: usize,
}

impl RunState<'_> {
    fn stop_reason(&self) -> Option<StopReason> {
        if self
            .cancellation
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            return Some(StopReason::Cancelled);
        }
        if self
            .config
            .wall_time_limit
            .is_some_and(|limit| self.started.elapsed() >= limit)
        {
            return Some(StopReason::WallTimeBudget);
        }
        if self
            .config
            .max_oracle_calls
            .is_some_and(|limit| self.oracle_calls >= limit)
        {
            return Some(StopReason::OracleCallBudget);
        }
        None
    }

    fn evaluate(&mut self, candidate: &Circuit) -> Result<OracleOutcome, StopReason> {
        for attempt in 0..=self.config.inconclusive_retries {
            if let Some(reason) = self.stop_reason() {
                return Err(reason);
            }
            self.oracle_calls += 1;
            let outcome = self.oracle.evaluate(candidate);
            if self
                .cancellation
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
            {
                return Err(StopReason::Cancelled);
            }
            if self
                .config
                .wall_time_limit
                .is_some_and(|limit| self.started.elapsed() >= limit)
            {
                return Err(StopReason::WallTimeBudget);
            }
            if !matches!(outcome, OracleOutcome::Inconclusive { .. })
                || attempt == self.config.inconclusive_retries
            {
                return Ok(outcome);
            }
        }
        unreachable!("the retry loop always evaluates at least once")
    }

    fn test_candidate(
        &mut self,
        candidate: &Circuit,
        reduction: ReductionKind,
    ) -> Result<OracleOutcome, StopReason> {
        if let Err(error) = candidate.validate() {
            self.rejected_candidates += 1;
            self.record(
                candidate,
                reduction,
                CandidateOutcome::Invalid(error.to_string()),
                false,
            );
            return Ok(OracleOutcome::Pass);
        }

        let outcome = self.evaluate(candidate)?;
        let accepted = outcome == OracleOutcome::Fail;
        match &outcome {
            OracleOutcome::Fail => self.accepted_candidates += 1,
            OracleOutcome::Pass => self.rejected_candidates += 1,
            OracleOutcome::Inconclusive { .. } => self.inconclusive_candidates += 1,
        }
        self.record(
            candidate,
            reduction,
            CandidateOutcome::Oracle(outcome.clone()),
            accepted,
        );
        Ok(outcome)
    }

    fn record(
        &mut self,
        candidate: &Circuit,
        reduction: ReductionKind,
        outcome: CandidateOutcome,
        accepted: bool,
    ) {
        if self.config.trace_mode == TraceMode::Full {
            self.trace.push(TraceEntry {
                candidate_fingerprint: circuit_fingerprint(candidate),
                reduction,
                outcome,
                accepted,
            });
        }
    }
}

/// Whether the complete circuit is within the pinned QProof v1 context theorem scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProofContextStatus {
    Verified,
    Unavailable,
}

/// A deterministic local rewrite proposal backed by the pinned QProof catalog.
#[derive(Debug, Clone, PartialEq)]
pub struct ProofRewriteCandidate {
    pub source_indices: [usize; 2],
    pub rule_id: RuleId,
    pub rule_version: u32,
    pub catalog_revision: &'static str,
    pub source_revision: &'static str,
    pub theorem_ref: &'static str,
    pub context_theorem_ref: &'static str,
    pub replacement: GateOperation,
}

/// Result of scanning a circuit for QProof-backed local rewrite proposals.
#[derive(Debug, Clone, PartialEq)]
pub struct ProofRewriteScan {
    pub context_status: ProofContextStatus,
    pub candidates: Vec<ProofRewriteCandidate>,
}

/// Generate proof-backed candidates without invoking an oracle or mutating the circuit.
///
/// Candidates are available only when the entire circuit is in QProof's currently
/// formalized context subset. The caller must still run its failure oracle before
/// accepting any candidate.
pub fn proof_rewrite_candidates(circuit: &Circuit) -> Result<ProofRewriteScan, ShrinkError> {
    circuit.validate()?;
    if !supports_qproof_v1_context(circuit) {
        return Ok(ProofRewriteScan {
            context_status: ProofContextStatus::Unavailable,
            candidates: Vec::new(),
        });
    }

    let controlled = circuit
        .operations
        .iter()
        .any(|operation| matches!(operation, Operation::Gate(gate) if !gate.controls.is_empty()));
    let mut candidates = Vec::new();

    for index in 0..circuit.operations.len().saturating_sub(1) {
        let (Operation::Gate(left), Operation::Gate(right)) =
            (&circuit.operations[index], &circuit.operations[index + 1])
        else {
            continue;
        };
        if left.targets.len() != 1
            || right.targets.len() != 1
            || left.targets[0] != right.targets[0]
            || left.controls != right.controls
            || !left.params.is_empty()
            || !right.params.is_empty()
        {
            continue;
        }

        let (Some(left_symbol), Some(right_symbol)) = (
            qproof_gate_symbol(left.gate),
            qproof_gate_symbol(right.gate),
        ) else {
            continue;
        };
        let Some((descriptor, replacement_symbol)) = match_pattern(left_symbol, right_symbol)
        else {
            continue;
        };
        let Some(replacement_gate) = qci_gate(replacement_symbol) else {
            continue;
        };
        let context_theorem_ref = if controlled {
            descriptor.controlled_circuit_context_theorem_ref
        } else {
            descriptor.circuit_context_theorem_ref
        };
        if context_theorem_ref.is_empty() {
            continue;
        }

        let mut replacement = GateOperation::new(replacement_gate, vec![left.targets[0]]);
        replacement.controls = left.controls.clone();
        candidates.push(ProofRewriteCandidate {
            source_indices: [index, index + 1],
            rule_id: descriptor.id,
            rule_version: descriptor.version,
            catalog_revision: quantulate_x_qproof_catalog::CATALOG_REVISION,
            source_revision: QPROOF_CATALOG_SOURCE_REVISION,
            theorem_ref: descriptor.theorem_ref,
            context_theorem_ref,
            replacement,
        });
    }

    Ok(ProofRewriteScan {
        context_status: ProofContextStatus::Verified,
        candidates,
    })
}

fn supports_qproof_v1_context(circuit: &Circuit) -> bool {
    circuit.num_qubits > 0
        && circuit.num_clbits == 0
        && circuit.required_features.is_empty()
        && circuit.optional_features.is_empty()
        && circuit.operations.iter().all(|operation| {
            let Operation::Gate(gate) = operation else {
                return false;
            };
            gate.targets.len() == 1
                && gate.params.is_empty()
                && matches!(
                    gate.gate,
                    Gate::I | Gate::X | Gate::Y | Gate::Z | Gate::H | Gate::S | Gate::Sdg
                )
        })
}

fn qproof_gate_symbol(gate: Gate) -> Option<GateSymbol> {
    Some(match gate {
        Gate::I => GateSymbol::I,
        Gate::X => GateSymbol::X,
        Gate::Y => GateSymbol::Y,
        Gate::Z => GateSymbol::Z,
        Gate::H => GateSymbol::H,
        Gate::S => GateSymbol::S,
        Gate::Sdg => GateSymbol::Sdg,
        _ => return None,
    })
}

fn qci_gate(gate: GateSymbol) -> Option<Gate> {
    Some(match gate {
        GateSymbol::I => Gate::I,
        GateSymbol::X => Gate::X,
        GateSymbol::Y => Gate::Y,
        GateSymbol::Z => Gate::Z,
        GateSymbol::H => Gate::H,
        GateSymbol::S => Gate::S,
        GateSymbol::Sdg => Gate::Sdg,
    })
}

/// Shrinks a QCI 1.0 straight-line circuit while preserving the caller's FAIL outcome.
///
/// Range deletion is a search heuristic. A completed result additionally checks every
/// single-operation deletion and every single currently-unused-qubit removal.
pub fn shrink(request: ShrinkRequest<'_>) -> Result<ShrinkResult, ShrinkError> {
    request.circuit.validate()?;
    let original = request.circuit.clone();
    let original_fingerprint = circuit_fingerprint(&original);
    let original_num_qubits = original.num_qubits;
    let original_operation_count = original.operations.len();
    let mut state = RunState {
        oracle: request.oracle,
        config: request.config,
        cancellation: request.cancellation,
        started: Instant::now(),
        oracle_calls: 0,
        accepted_candidates: 0,
        rejected_candidates: 0,
        inconclusive_candidates: 0,
        trace: Vec::new(),
        proof_context_status: None,
        original_num_qubits,
        original_operation_count,
    };

    let baseline = match state.evaluate(&original) {
        Ok(outcome) => outcome,
        Err(reason) => {
            return Ok(finish(
                original,
                original_fingerprint,
                None,
                None,
                CompletionStatus::Incomplete,
                stop_to_termination(reason),
                state,
            ));
        }
    };
    state.record(
        &original,
        ReductionKind::Baseline,
        CandidateOutcome::Oracle(baseline.clone()),
        baseline == OracleOutcome::Fail,
    );
    if matches!(&baseline, OracleOutcome::Inconclusive { .. }) {
        state.inconclusive_candidates += 1;
    }

    match &baseline {
        OracleOutcome::Pass => {
            return Ok(finish(
                original,
                original_fingerprint,
                Some(OracleOutcome::Pass),
                Some(OracleOutcome::Pass),
                CompletionStatus::BaselineNotFailing,
                TerminationReason::BaselineNotFailing,
                state,
            ));
        }
        OracleOutcome::Inconclusive { .. } => {
            return Ok(finish(
                original,
                original_fingerprint,
                Some(baseline.clone()),
                Some(baseline.clone()),
                CompletionStatus::BaselineInconclusive,
                TerminationReason::BaselineInconclusive,
                state,
            ));
        }
        OracleOutcome::Fail => {}
    }

    let mut current = original;

    if state.config.operators.operation_deletion {
        match reduce_ranges(&mut state, &mut current) {
            Ok(()) => {}
            Err(reason) => {
                return Ok(finish(
                    current,
                    original_fingerprint,
                    Some(OracleOutcome::Fail),
                    Some(OracleOutcome::Fail),
                    CompletionStatus::Incomplete,
                    stop_to_termination(reason),
                    state,
                ));
            }
        }
    }

    // Re-check both atomic neighborhoods until neither can reduce the current circuit.
    loop {
        let mut changed = false;

        let mut unresolved = false;
        if state.config.operators.operation_deletion {
            for index in 0..current.operations.len() {
                let mut candidate = current.clone();
                candidate.operations.remove(index);
                match state.test_candidate(&candidate, ReductionKind::DeleteOperation { index }) {
                    Ok(OracleOutcome::Fail) => {
                        current = candidate;
                        changed = true;
                        break;
                    }
                    Ok(OracleOutcome::Pass) => {}
                    Ok(OracleOutcome::Inconclusive { .. }) => unresolved = true,
                    Err(reason) => {
                        return Ok(finish(
                            current,
                            original_fingerprint,
                            Some(OracleOutcome::Fail),
                            Some(OracleOutcome::Fail),
                            CompletionStatus::Incomplete,
                            stop_to_termination(reason),
                            state,
                        ));
                    }
                }
            }
            if changed {
                continue;
            }
        }

        if state.config.operators.unused_qubit_removal {
            for qubit in 0..current.num_qubits {
                if is_qubit_referenced(&current, qubit) {
                    continue;
                }
                let candidate = remove_qubit(&current, qubit);
                match state.test_candidate(&candidate, ReductionKind::RemoveUnusedQubit { qubit }) {
                    Ok(OracleOutcome::Fail) => {
                        current = candidate;
                        changed = true;
                        break;
                    }
                    Ok(OracleOutcome::Pass) => {}
                    Ok(OracleOutcome::Inconclusive { .. }) => unresolved = true,
                    Err(reason) => {
                        return Ok(finish(
                            current,
                            original_fingerprint,
                            Some(OracleOutcome::Fail),
                            Some(OracleOutcome::Fail),
                            CompletionStatus::Incomplete,
                            stop_to_termination(reason),
                            state,
                        ));
                    }
                }
            }
            if changed {
                continue;
            }
        }

        if state.config.operators.proof_rewrites {
            let scan = proof_rewrite_candidates(&current)?;
            state.proof_context_status = Some(scan.context_status);
            if scan.context_status == ProofContextStatus::Verified {
                for proposal in scan.candidates {
                    let [start, end] = proposal.source_indices;
                    let mut candidate = current.clone();
                    candidate
                        .operations
                        .splice(start..=end, [Operation::Gate(proposal.replacement.clone())]);
                    let reduction = ReductionKind::ProofRewrite {
                        source_indices: proposal.source_indices,
                        rule_id: proposal.rule_id,
                        rule_version: proposal.rule_version,
                        catalog_revision: proposal.catalog_revision,
                        source_revision: proposal.source_revision,
                        theorem_ref: proposal.context_theorem_ref,
                    };
                    match state.test_candidate(&candidate, reduction) {
                        Ok(OracleOutcome::Fail) => {
                            current = candidate;
                            changed = true;
                            break;
                        }
                        Ok(OracleOutcome::Pass) => {}
                        Ok(OracleOutcome::Inconclusive { .. }) => unresolved = true,
                        Err(reason) => {
                            return Ok(finish(
                                current,
                                original_fingerprint,
                                Some(OracleOutcome::Fail),
                                Some(OracleOutcome::Fail),
                                CompletionStatus::Incomplete,
                                stop_to_termination(reason),
                                state,
                            ));
                        }
                    }
                }
            }
            if changed {
                continue;
            }
        }

        if unresolved {
            return Ok(finish(
                current,
                original_fingerprint,
                Some(OracleOutcome::Fail),
                Some(OracleOutcome::Fail),
                CompletionStatus::Incomplete,
                TerminationReason::InconclusiveDuringFinalCheck,
                state,
            ));
        }

        break;
    }

    Ok(finish(
        current,
        original_fingerprint,
        Some(OracleOutcome::Fail),
        Some(OracleOutcome::Fail),
        CompletionStatus::OneMinimal,
        TerminationReason::Completed,
        state,
    ))
}

fn reduce_ranges(state: &mut RunState<'_>, current: &mut Circuit) -> Result<(), StopReason> {
    let mut granularity = 2usize;
    loop {
        let count = current.operations.len();
        if count < 2 {
            return Ok(());
        }
        granularity = granularity.min(count).max(2);
        let chunk_size = count.div_ceil(granularity);
        let mut reduced = false;

        for start in (0..count).step_by(chunk_size) {
            let end = (start + chunk_size).min(count);
            let mut candidate = current.clone();
            candidate.operations.drain(start..end);
            if state.test_candidate(&candidate, ReductionKind::DeleteRange { start, end })?
                == OracleOutcome::Fail
            {
                *current = candidate;
                granularity = granularity.saturating_sub(1).max(2);
                reduced = true;
                break;
            }
        }

        if reduced {
            continue;
        }
        if granularity >= count {
            return Ok(());
        }
        granularity = (granularity * 2).min(count);
    }
}

fn is_qubit_referenced(circuit: &Circuit, qubit: u32) -> bool {
    circuit.operations.iter().any(|operation| match operation {
        Operation::Gate(gate) => {
            gate.targets.contains(&qubit)
                || gate.controls.iter().any(|control| control.qubit == qubit)
        }
        Operation::Measure { qubit: used, .. } | Operation::Reset { qubit: used, .. } => {
            *used == qubit
        }
        Operation::Barrier { qubits, .. } => qubits.is_empty() || qubits.contains(&qubit),
    })
}

fn remove_qubit(circuit: &Circuit, removed: u32) -> Circuit {
    let mut candidate = circuit.clone();
    candidate.num_qubits -= 1;
    for operation in &mut candidate.operations {
        match operation {
            Operation::Gate(gate) => {
                for target in &mut gate.targets {
                    if *target > removed {
                        *target -= 1;
                    }
                }
                for control in &mut gate.controls {
                    if control.qubit > removed {
                        control.qubit -= 1;
                    }
                }
            }
            Operation::Measure { qubit, .. } | Operation::Reset { qubit, .. } => {
                if *qubit > removed {
                    *qubit -= 1;
                }
            }
            Operation::Barrier { qubits, .. } => {
                for qubit in qubits {
                    if *qubit > removed {
                        *qubit -= 1;
                    }
                }
            }
        }
    }
    candidate
}

fn stop_to_termination(reason: StopReason) -> TerminationReason {
    match reason {
        StopReason::OracleCallBudget => TerminationReason::OracleCallBudget,
        StopReason::WallTimeBudget => TerminationReason::WallTimeBudget,
        StopReason::Cancelled => TerminationReason::Cancelled,
    }
}

fn finish(
    circuit: Circuit,
    original_fingerprint: [u8; 32],
    baseline_outcome: Option<OracleOutcome>,
    final_outcome: Option<OracleOutcome>,
    status: CompletionStatus,
    termination_reason: TerminationReason,
    state: RunState<'_>,
) -> ShrinkResult {
    let final_fingerprint = circuit_fingerprint(&circuit);
    let final_num_qubits = circuit.num_qubits;
    let final_operation_count = circuit.operations.len();
    let elapsed = state.started.elapsed();
    let proof_catalog_revision = state
        .config
        .operators
        .proof_rewrites
        .then_some(quantulate_x_qproof_catalog::CATALOG_REVISION);
    let proof_catalog_source_revision = state
        .config
        .operators
        .proof_rewrites
        .then_some(QPROOF_CATALOG_SOURCE_REVISION);
    ShrinkResult {
        circuit,
        algorithm_version: SHRINK_ALGORITHM_VERSION,
        fingerprint_version: FINGERPRINT_VERSION,
        config: state.config,
        status,
        termination_reason,
        baseline_outcome,
        final_outcome,
        original_fingerprint,
        final_fingerprint,
        original_num_qubits: state.original_num_qubits,
        final_num_qubits,
        original_operation_count: state.original_operation_count,
        final_operation_count,
        oracle_calls: state.oracle_calls,
        accepted_candidates: state.accepted_candidates,
        rejected_candidates: state.rejected_candidates,
        inconclusive_candidates: state.inconclusive_candidates,
        elapsed,
        trace: state.trace,
        proof_context_status: state.proof_context_status,
        proof_catalog_revision,
        proof_catalog_source_revision,
    }
}

/// Computes a versioned SHA-256 fingerprint over QCI fields in their stored order.
/// This is an identity digest, not a semantic-equivalence proof or a wire format.
pub fn circuit_fingerprint(circuit: &Circuit) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(FINGERPRINT_VERSION.to_le_bytes());
    put_string(&mut hash, &circuit.ir_version);
    hash.update(circuit.num_qubits.to_le_bytes());
    hash.update(circuit.num_clbits.to_le_bytes());
    put_strings(&mut hash, &circuit.required_features);
    put_strings(&mut hash, &circuit.optional_features);
    hash.update((circuit.operations.len() as u64).to_le_bytes());

    for operation in &circuit.operations {
        match operation {
            Operation::Gate(gate) => {
                hash.update([0]);
                hash.update([gate_id(gate.gate)]);
                put_u32s(&mut hash, &gate.targets);
                hash.update((gate.params.len() as u64).to_le_bytes());
                for parameter in &gate.params {
                    hash.update([match parameter.parameter_type {
                        quantulate_x_qci::ParameterType::AngleF64Rad => 0,
                    }]);
                    hash.update(parameter.value.to_bits().to_le_bytes());
                }
                hash.update((gate.controls.len() as u64).to_le_bytes());
                for control in &gate.controls {
                    hash.update(control.qubit.to_le_bytes());
                    hash.update([u8::from(control.value)]);
                }
                put_optional_string(&mut hash, gate.op_id.as_deref());
            }
            Operation::Measure {
                qubit,
                target,
                op_id,
            } => {
                hash.update([1]);
                hash.update(qubit.to_le_bytes());
                hash.update(target.to_le_bytes());
                put_optional_string(&mut hash, op_id.as_deref());
            }
            Operation::Reset { qubit, op_id } => {
                hash.update([2]);
                hash.update(qubit.to_le_bytes());
                put_optional_string(&mut hash, op_id.as_deref());
            }
            Operation::Barrier { qubits, op_id } => {
                hash.update([3]);
                put_u32s(&mut hash, qubits);
                put_optional_string(&mut hash, op_id.as_deref());
            }
        }
    }
    hash.finalize().into()
}

fn gate_id(gate: Gate) -> u8 {
    match gate {
        Gate::I => 0,
        Gate::X => 1,
        Gate::Y => 2,
        Gate::Z => 3,
        Gate::H => 4,
        Gate::S => 5,
        Gate::Sdg => 6,
        Gate::T => 7,
        Gate::Tdg => 8,
        Gate::Rx => 9,
        Gate::Ry => 10,
        Gate::Rz => 11,
        Gate::Cz => 12,
        Gate::Swap => 13,
    }
}

fn put_string(hash: &mut Sha256, value: &str) {
    hash.update((value.len() as u64).to_le_bytes());
    hash.update(value.as_bytes());
}

fn put_optional_string(hash: &mut Sha256, value: Option<&str>) {
    match value {
        Some(value) => {
            hash.update([1]);
            put_string(hash, value);
        }
        None => hash.update([0]),
    }
}

fn put_strings(hash: &mut Sha256, values: &[String]) {
    hash.update((values.len() as u64).to_le_bytes());
    for value in values {
        put_string(hash, value);
    }
}

fn put_u32s(hash: &mut Sha256, values: &[u32]) {
    hash.update((values.len() as u64).to_le_bytes());
    for value in values {
        hash.update(value.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use quantulate_x_qci::{Control, GateOperation, Parameter};

    fn fail_if_nonempty(circuit: &Circuit) -> OracleOutcome {
        if circuit.operations.is_empty() {
            OracleOutcome::Pass
        } else {
            OracleOutcome::Fail
        }
    }

    fn run(circuit: &Circuit, oracle: &mut dyn FailureOracle) -> ShrinkResult {
        shrink(ShrinkRequest {
            circuit,
            oracle,
            config: ShrinkConfig::default(),
            cancellation: None,
        })
        .unwrap()
    }

    #[test]
    fn operation_deletion_reaches_one_minimal_result() {
        let mut circuit = Circuit::new(1);
        for _ in 0..3 {
            circuit
                .operations
                .push(Operation::Gate(GateOperation::new(Gate::X, vec![0])));
        }
        let mut oracle = fail_if_nonempty;
        let result = run(&circuit, &mut oracle);
        assert_eq!(result.status, CompletionStatus::OneMinimal);
        assert_eq!(result.circuit.operations.len(), 1);
        assert_eq!(result.final_outcome, Some(OracleOutcome::Fail));
    }

    #[test]
    fn baseline_pass_is_not_reported_as_a_shrink() {
        let circuit = Circuit::new(0);
        let mut oracle = |_circuit: &Circuit| OracleOutcome::Pass;
        let result = run(&circuit, &mut oracle);
        assert_eq!(result.status, CompletionStatus::BaselineNotFailing);
        assert_eq!(result.circuit, circuit);
    }

    #[test]
    fn baseline_inconclusive_is_not_accepted() {
        let circuit = Circuit::new(0);
        let mut oracle = |_circuit: &Circuit| OracleOutcome::Inconclusive {
            reason: "unstable".into(),
        };
        let result = run(&circuit, &mut oracle);
        assert_eq!(result.status, CompletionStatus::BaselineInconclusive);
    }

    #[test]
    fn unresolved_atomic_candidate_prevents_one_minimal_claim() {
        let mut circuit = Circuit::new(1);
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::X, vec![0])));
        let mut oracle = |candidate: &Circuit| {
            if candidate.operations.is_empty() {
                OracleOutcome::Inconclusive {
                    reason: "intermittent".into(),
                }
            } else {
                OracleOutcome::Fail
            }
        };
        let result = run(&circuit, &mut oracle);
        assert_eq!(result.status, CompletionStatus::Incomplete);
        assert_eq!(
            result.termination_reason,
            TerminationReason::InconclusiveDuringFinalCheck
        );
    }

    #[test]
    fn unused_qubits_are_removed_and_indices_are_remapped() {
        let mut circuit = Circuit::new(3);
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::X, vec![2])));
        let mut oracle = |candidate: &Circuit| {
            if candidate.num_qubits >= 1 && !candidate.operations.is_empty() {
                OracleOutcome::Fail
            } else {
                OracleOutcome::Pass
            }
        };
        let result = run(&circuit, &mut oracle);
        assert_eq!(result.status, CompletionStatus::OneMinimal);
        assert_eq!(result.circuit.num_qubits, 1);
        let Operation::Gate(gate) = &result.circuit.operations[0] else {
            panic!("expected gate");
        };
        assert_eq!(gate.targets, vec![0]);
    }

    #[test]
    fn empty_barrier_references_all_qubits() {
        let mut circuit = Circuit::new(2);
        circuit.operations.push(Operation::Barrier {
            qubits: vec![],
            op_id: None,
        });
        let mut oracle = |candidate: &Circuit| {
            if candidate.operations.iter().any(|operation| {
                matches!(operation, Operation::Barrier { qubits, .. } if qubits.is_empty())
            }) {
                OracleOutcome::Fail
            } else {
                OracleOutcome::Pass
            }
        };
        let result = run(&circuit, &mut oracle);
        assert_eq!(result.status, CompletionStatus::OneMinimal);
        assert_eq!(result.circuit.num_qubits, 2);
    }

    #[test]
    fn oracle_call_budget_returns_best_known_failing_circuit() {
        let mut circuit = Circuit::new(1);
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::X, vec![0])));
        let mut oracle = fail_if_nonempty;
        let result = shrink(ShrinkRequest {
            circuit: &circuit,
            oracle: &mut oracle,
            config: ShrinkConfig {
                max_oracle_calls: Some(1),
                ..ShrinkConfig::default()
            },
            cancellation: None,
        })
        .unwrap();
        assert_eq!(result.status, CompletionStatus::Incomplete);
        assert_eq!(result.oracle_calls, 1);
        assert_eq!(result.circuit, circuit);
    }

    #[test]
    fn cancellation_before_baseline_does_not_call_oracle() {
        let circuit = Circuit::new(0);
        let cancellation = AtomicBool::new(true);
        let mut oracle = |_candidate: &Circuit| -> OracleOutcome {
            panic!("oracle must not be called after cancellation")
        };
        let result = shrink(ShrinkRequest {
            circuit: &circuit,
            oracle: &mut oracle,
            config: ShrinkConfig::default(),
            cancellation: Some(&cancellation),
        })
        .unwrap();
        assert_eq!(result.status, CompletionStatus::Incomplete);
        assert_eq!(result.termination_reason, TerminationReason::Cancelled);
        assert_eq!(result.oracle_calls, 0);
    }

    #[test]
    fn inconclusive_retries_are_counted_in_oracle_call_budget() {
        let circuit = Circuit::new(0);
        let calls = std::cell::Cell::new(0usize);
        let mut oracle = |_candidate: &Circuit| {
            let next = calls.get() + 1;
            calls.set(next);
            if next == 1 {
                OracleOutcome::Inconclusive {
                    reason: "retry".into(),
                }
            } else {
                OracleOutcome::Fail
            }
        };
        let result = shrink(ShrinkRequest {
            circuit: &circuit,
            oracle: &mut oracle,
            config: ShrinkConfig {
                max_oracle_calls: Some(2),
                inconclusive_retries: 1,
                ..ShrinkConfig::default()
            },
            cancellation: None,
        })
        .unwrap();
        assert_eq!(calls.get(), 2);
        assert_eq!(result.status, CompletionStatus::OneMinimal);
        assert_eq!(result.oracle_calls, 2);
    }

    #[test]
    fn wall_time_budget_before_baseline_does_not_call_oracle() {
        let circuit = Circuit::new(0);
        let mut oracle = |_candidate: &Circuit| -> OracleOutcome {
            panic!("oracle must not be called after the wall-time budget expires")
        };
        let result = shrink(ShrinkRequest {
            circuit: &circuit,
            oracle: &mut oracle,
            config: ShrinkConfig {
                wall_time_limit: Some(Duration::ZERO),
                ..ShrinkConfig::default()
            },
            cancellation: None,
        })
        .unwrap();
        assert_eq!(result.status, CompletionStatus::Incomplete);
        assert_eq!(result.termination_reason, TerminationReason::WallTimeBudget);
        assert_eq!(result.oracle_calls, 0);
    }

    #[test]
    fn call_budget_returns_the_best_known_failing_candidate() {
        let mut circuit = Circuit::new(1);
        for _ in 0..2 {
            circuit
                .operations
                .push(Operation::Gate(GateOperation::new(Gate::X, vec![0])));
        }
        let mut oracle = |candidate: &Circuit| {
            if candidate.operations.is_empty() {
                OracleOutcome::Pass
            } else {
                OracleOutcome::Fail
            }
        };
        let result = shrink(ShrinkRequest {
            circuit: &circuit,
            oracle: &mut oracle,
            config: ShrinkConfig {
                max_oracle_calls: Some(2),
                ..ShrinkConfig::default()
            },
            cancellation: None,
        })
        .unwrap();
        assert_eq!(result.status, CompletionStatus::Incomplete);
        assert_eq!(result.circuit.operations.len(), 1);
        assert_eq!(result.final_outcome, Some(OracleOutcome::Fail));
    }

    #[test]
    fn invalid_input_is_rejected_before_oracle_execution() {
        let mut circuit = Circuit::new(1);
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::X, vec![1])));
        let mut oracle = |_candidate: &Circuit| -> OracleOutcome {
            panic!("invalid circuits must not reach the oracle")
        };
        let result = shrink(ShrinkRequest {
            circuit: &circuit,
            oracle: &mut oracle,
            config: ShrinkConfig::default(),
            cancellation: None,
        });
        assert!(matches!(result, Err(ShrinkError::InvalidInput(_))));
    }

    proptest::proptest! {
        #[test]
        fn generated_qci_core_circuits_shrink_to_the_preserved_failure(
            num_qubits in 1u32..8,
            generated_ops in proptest::collection::vec((0u8..4, 0u8..7, any::<u32>()), 0..32),
            sentinel_qubit in any::<u32>(),
        ) {
                        let sentinel = sentinel_qubit % num_qubits;
            let mut circuit = Circuit::new(num_qubits);
            circuit.num_clbits = 1;

            for (operation_kind, gate_kind, raw_qubit) in generated_ops {
                let qubit = raw_qubit % num_qubits;
                match operation_kind {
                    0 => {
                        let gate = match gate_kind {
                            0 => Gate::I,
                            1 => Gate::X,
                            2 => Gate::Y,
                            3 => Gate::Z,
                            4 => Gate::H,
                            5 => Gate::S,
                            _ => Gate::Sdg,
                        };
                        circuit.operations.push(Operation::Gate(GateOperation::new(gate, vec![qubit])));
                    }
                    1 => circuit.operations.push(Operation::Measure {
                        qubit,
                        target: 0,
                        op_id: None,
                    }),
                    2 => circuit.operations.push(Operation::Reset {
                        qubit,
                        op_id: None,
                    }),
                    _ => circuit.operations.push(Operation::Barrier {
                        qubits: vec![qubit],
                        op_id: None,
                    }),
                }
            }

            circuit.operations.push(Operation::Gate(GateOperation::new(Gate::T, vec![sentinel])));
            prop_assert!(circuit.validate().is_ok());

            let mut oracle = |candidate: &Circuit| {
                if candidate.operations.iter().any(|operation| {
                    matches!(operation, Operation::Gate(gate) if gate.gate == Gate::T)
                }) {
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
            }).expect("generated QCI circuit must be accepted");

            prop_assert_eq!(result.status, CompletionStatus::OneMinimal);
            prop_assert!(result.circuit.validate().is_ok());
            prop_assert_eq!(result.circuit.num_qubits, 1);
            prop_assert_eq!(result.circuit.operations.len(), 1);
            match &result.circuit.operations[0] {
                Operation::Gate(gate) => {
                    prop_assert_eq!(gate.gate, Gate::T);
                    prop_assert_eq!(gate.targets.as_slice(), &[0]);
                }
                _ => prop_assert!(false, "the sentinel T gate must remain"),
            }
        }
    }

    #[test]
    fn proof_rewrite_scan_uses_the_shared_qproof_catalog() {
        let mut circuit = Circuit::new(2);
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::X, vec![0])));
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::X, vec![0])));
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::S, vec![1])));
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::S, vec![1])));

        let scan = proof_rewrite_candidates(&circuit).unwrap();
        assert_eq!(scan.context_status, ProofContextStatus::Verified);
        assert_eq!(scan.candidates.len(), 2);
        assert_eq!(scan.candidates[0].rule_id, RuleId::PauliXInvolution);
        assert_eq!(scan.candidates[0].replacement.gate, Gate::I);
        assert_eq!(scan.candidates[1].rule_id, RuleId::PhaseSSquareZ);
        assert_eq!(scan.candidates[1].replacement.gate, Gate::Z);
        assert_eq!(
            scan.candidates[0].catalog_revision,
            quantulate_x_qproof_catalog::CATALOG_REVISION
        );
        assert_eq!(
            scan.candidates[0].source_revision,
            QPROOF_CATALOG_SOURCE_REVISION
        );
    }

    #[test]
    fn proof_rewrite_scan_preserves_identical_positive_and_negative_controls() {
        let mut circuit = Circuit::new(3);
        let mut first = GateOperation::new(Gate::X, vec![0]);
        first.controls.push(Control {
            qubit: 1,
            value: true,
        });
        first.controls.push(Control {
            qubit: 2,
            value: false,
        });
        let second = first.clone();
        circuit.operations.push(Operation::Gate(first));
        circuit.operations.push(Operation::Gate(second));

        let scan = proof_rewrite_candidates(&circuit).unwrap();
        assert_eq!(scan.context_status, ProofContextStatus::Verified);
        assert_eq!(scan.candidates.len(), 1);
        assert_eq!(scan.candidates[0].replacement.gate, Gate::I);
        assert_eq!(scan.candidates[0].replacement.controls.len(), 2);
        assert!(scan.candidates[0].replacement.controls[0].value);
        assert!(!scan.candidates[0].replacement.controls[1].value);
        assert!(scan.candidates[0]
            .context_theorem_ref
            .contains("controlled"));
    }

    #[test]
    fn proof_rewrite_scan_reports_unsupported_context_as_unavailable() {
        let mut circuit = Circuit::new(1);
        circuit.num_clbits = 1;
        circuit.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        let scan = proof_rewrite_candidates(&circuit).unwrap();
        assert_eq!(scan.context_status, ProofContextStatus::Unavailable);
        assert!(scan.candidates.is_empty());
    }

    #[test]
    fn proof_rewrite_is_accepted_only_after_failure_oracle_returns_fail() {
        let mut circuit = Circuit::new(1);
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::X, vec![0])));
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::X, vec![0])));
        let mut oracle = |_candidate: &Circuit| OracleOutcome::Fail;
        let result = shrink(ShrinkRequest {
            circuit: &circuit,
            oracle: &mut oracle,
            config: ShrinkConfig {
                operators: ReductionOperators {
                    operation_deletion: false,
                    unused_qubit_removal: false,
                    proof_rewrites: true,
                },
                ..ShrinkConfig::default()
            },
            cancellation: None,
        })
        .unwrap();

        assert_eq!(result.status, CompletionStatus::OneMinimal);
        assert_eq!(result.oracle_calls, 2);
        assert_eq!(
            result.proof_context_status,
            Some(ProofContextStatus::Verified)
        );
        assert_eq!(
            result.proof_catalog_revision,
            Some(quantulate_x_qproof_catalog::CATALOG_REVISION)
        );
        assert_eq!(
            result.proof_catalog_source_revision,
            Some(QPROOF_CATALOG_SOURCE_REVISION)
        );
        assert_eq!(result.circuit.operations.len(), 1);
        assert!(matches!(
            &result.circuit.operations[0],
            Operation::Gate(gate) if gate.gate == Gate::I
        ));
        assert!(result.trace.iter().any(|entry| matches!(
            &entry.reduction,
            ReductionKind::ProofRewrite {
                rule_id: RuleId::PauliXInvolution,
                rule_version: 1,
                ..
            }
        )));
    }

    #[test]
    fn shrink_reports_unavailable_proof_context_without_claiming_proof_coverage() {
        let mut circuit = Circuit::new(1);
        circuit.num_clbits = 1;
        circuit.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        let mut oracle = |_candidate: &Circuit| OracleOutcome::Fail;
        let result = shrink(ShrinkRequest {
            circuit: &circuit,
            oracle: &mut oracle,
            config: ShrinkConfig {
                operators: ReductionOperators {
                    operation_deletion: false,
                    unused_qubit_removal: false,
                    proof_rewrites: true,
                },
                ..ShrinkConfig::default()
            },
            cancellation: None,
        })
        .unwrap();

        assert_eq!(
            result.proof_context_status,
            Some(ProofContextStatus::Unavailable)
        );
        assert!(result.proof_catalog_revision.is_some());
        assert_eq!(result.oracle_calls, 1);
        assert_eq!(result.status, CompletionStatus::OneMinimal);
    }

    #[test]
    fn proof_rewrite_rejects_candidate_when_failure_is_not_preserved() {
        let mut circuit = Circuit::new(1);
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::X, vec![0])));
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::X, vec![0])));
        let mut oracle = |candidate: &Circuit| {
            if candidate.operations.len() == 2 {
                OracleOutcome::Fail
            } else {
                OracleOutcome::Pass
            }
        };
        let result = shrink(ShrinkRequest {
            circuit: &circuit,
            oracle: &mut oracle,
            config: ShrinkConfig {
                operators: ReductionOperators {
                    operation_deletion: false,
                    unused_qubit_removal: false,
                    proof_rewrites: true,
                },
                ..ShrinkConfig::default()
            },
            cancellation: None,
        })
        .unwrap();

        assert_eq!(result.status, CompletionStatus::OneMinimal);
        assert_eq!(result.circuit.operations.len(), 2);
        assert_eq!(result.accepted_candidates, 0);
    }

    #[test]
    fn fingerprint_preserves_target_order_and_parameters() {
        let mut left = Circuit::new(2);
        left.operations
            .push(Operation::Gate(GateOperation::new(Gate::Swap, vec![0, 1])));
        let mut right = Circuit::new(2);
        right
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::Swap, vec![1, 0])));
        assert_ne!(circuit_fingerprint(&left), circuit_fingerprint(&right));

        let mut parameterized_a = Circuit::new(1);
        let mut rotation_a = GateOperation::new(Gate::Rx, vec![0]);
        rotation_a.params.push(Parameter::angle_radians(0.5));
        parameterized_a.operations.push(Operation::Gate(rotation_a));
        let mut parameterized_b = Circuit::new(1);
        let mut rotation_b = GateOperation::new(Gate::Rx, vec![0]);
        rotation_b.params.push(Parameter::angle_radians(0.75));
        parameterized_b.operations.push(Operation::Gate(rotation_b));
        assert_ne!(
            circuit_fingerprint(&parameterized_a),
            circuit_fingerprint(&parameterized_b)
        );
    }
}
