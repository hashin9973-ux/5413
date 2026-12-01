// 5413 — standalone, single-file Rust build
//
// Embeds every engine-core module, the complete public crate API, and all
// seven original demos. The autonomous research cycle runs by default.
//
// Build: rustc --edition=2021 -O 5413.rs -o 5413
// Run:   ./5413 [demo]
// Help:  ./5413 --help
// Tests: rustc --edition=2021 --test 5413.rs -o 5413-tests && ./5413-tests
//
// Demos: autonomous-research, active-exploration, experience-journal,
//        finite-state, representation-discovery, simulator, world-model
// No third-party crates are required. Rust 1.74+ is the project baseline.

#![forbid(unsafe_code)]

// ---- module: action ----
pub mod action {
use crate::environment::EnvironmentDescriptor;
use crate::schema::SchemaValidationError;
use crate::value::DataValue;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ActionRisk {
    ReadOnly,
    Reversible,
    Irreversible,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActionDescriptor {
    pub id: String,
    pub arguments: crate::schema::SchemaDefinition,
    pub risk: ActionRisk,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ActionProposal {
    pub action_id: String,
    pub arguments: DataValue,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActionAuthorizationPolicy {
    pub maximum_risk: ActionRisk,
}

impl ActionAuthorizationPolicy {
    pub fn new(maximum_risk: ActionRisk) -> Self {
        Self { maximum_risk }
    }
}

impl Default for ActionAuthorizationPolicy {
    fn default() -> Self {
        Self::new(ActionRisk::ReadOnly)
    }
}

#[derive(Debug, PartialEq)]
pub struct AuthorizedAction {
    environment_id: String,
    environment_version: String,
    action_id: String,
    arguments: DataValue,
    risk: ActionRisk,
}

impl AuthorizedAction {
    pub fn environment_id(&self) -> &str {
        &self.environment_id
    }

    pub fn environment_version(&self) -> &str {
        &self.environment_version
    }

    pub fn action_id(&self) -> &str {
        &self.action_id
    }

    pub fn arguments(&self) -> &DataValue {
        &self.arguments
    }

    pub fn risk(&self) -> ActionRisk {
        self.risk
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ActionAuthorizer {
    policy: ActionAuthorizationPolicy,
}

impl ActionAuthorizer {
    pub fn new(policy: ActionAuthorizationPolicy) -> Self {
        Self { policy }
    }

    pub fn authorize(
        &self,
        environment: &EnvironmentDescriptor,
        proposal: ActionProposal,
    ) -> Result<AuthorizedAction, AuthorizationError> {
        let descriptor = environment
            .actions
            .iter()
            .find(|action| action.id == proposal.action_id)
            .ok_or_else(|| AuthorizationError::UnknownAction(proposal.action_id.clone()))?;

        if descriptor.risk > self.policy.maximum_risk {
            return Err(AuthorizationError::RiskExceedsPolicy {
                requested: descriptor.risk,
                maximum: self.policy.maximum_risk,
            });
        }

        descriptor
            .arguments
            .validate(&proposal.arguments)
            .map_err(AuthorizationError::InvalidArguments)?;

        Ok(AuthorizedAction {
            environment_id: environment.id.clone(),
            environment_version: environment.version.clone(),
            action_id: proposal.action_id,
            arguments: proposal.arguments,
            risk: descriptor.risk,
        })
    }
}

impl Default for ActionAuthorizer {
    fn default() -> Self {
        Self::new(ActionAuthorizationPolicy::default())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuthorizationError {
    UnknownAction(String),
    RiskExceedsPolicy {
        requested: ActionRisk,
        maximum: ActionRisk,
    },
    InvalidArguments(SchemaValidationError),
}

impl std::fmt::Display for AuthorizationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownAction(action) => write!(formatter, "unknown action: {action}"),
            Self::RiskExceedsPolicy { requested, maximum } => write!(
                formatter,
                "action risk {requested:?} exceeds policy maximum {maximum:?}"
            ),
            Self::InvalidArguments(error) => {
                write!(formatter, "action arguments are invalid: {error}")
            }
        }
    }
}

impl std::error::Error for AuthorizationError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::environment::{EnvironmentDescriptor, EnvironmentError};
    use crate::schema::{FieldSpec, SchemaDefinition, ValueKind};

    fn descriptor() -> EnvironmentDescriptor {
        EnvironmentDescriptor {
            id: "test-environment".to_owned(),
            version: "1".to_owned(),
            observation_schemas: Vec::new(),
            actions: vec![ActionDescriptor {
                id: "mutate".to_owned(),
                arguments: SchemaDefinition {
                    id: "mutate-args".to_owned(),
                    version: 1,
                    fields: vec![FieldSpec {
                        name: "amount".to_owned(),
                        kind: ValueKind::Integer,
                        required: true,
                    }],
                    allow_additional_fields: false,
                },
                risk: ActionRisk::Reversible,
            }],
            supports_reset: false,
        }
    }

    #[test]
    fn rejects_actions_above_policy_risk() {
        let authorizer = ActionAuthorizer::default();
        let proposal = ActionProposal {
            action_id: "mutate".to_owned(),
            arguments: DataValue::object([("amount".to_owned(), DataValue::Integer(1))]),
        };
        assert!(matches!(
            authorizer.authorize(&descriptor(), proposal),
            Err(AuthorizationError::RiskExceedsPolicy { .. })
        ));
    }

    #[test]
    fn authorizes_declared_action_with_valid_arguments() {
        let authorizer =
            ActionAuthorizer::new(ActionAuthorizationPolicy::new(ActionRisk::Reversible));
        let proposal = ActionProposal {
            action_id: "mutate".to_owned(),
            arguments: DataValue::object([("amount".to_owned(), DataValue::Integer(1))]),
        };
        assert!(authorizer.authorize(&descriptor(), proposal).is_ok());
    }

    #[test]
    fn authorized_action_cannot_be_used_with_another_environment() {
        let authorizer =
            ActionAuthorizer::new(ActionAuthorizationPolicy::new(ActionRisk::Reversible));
        let proposal = ActionProposal {
            action_id: "mutate".to_owned(),
            arguments: DataValue::object([("amount".to_owned(), DataValue::Integer(1))]),
        };
        let authorized = authorizer
            .authorize(&descriptor(), proposal)
            .expect("authorization should succeed for the declared environment");
        let mut other_environment = descriptor();
        other_environment.id = "other-environment".to_owned();

        assert!(matches!(
            other_environment.validate_authorized_action(&authorized),
            Err(EnvironmentError::InvalidAction(_))
        ));
    }
}
}

// ---- module: active_exploration ----
pub mod active_exploration {
//! Dynamic model-disagreement exploration over fresh runtime observations.

use crate::environment::EnvironmentAdapter;
use crate::experience_journal::ExperienceJournal;
use crate::experiment_selection::{
    rank_model_disagreement_actions, ExperimentSelectionError, ModelExplorationCandidate,
    ModelExplorationPolicy, ModelExplorationRanking,
};
use crate::runtime::{
    run_receding_horizon_with_selector, RuntimeConfig, RuntimeError, RuntimeReport,
};
use crate::value::DataValue;
use crate::world_model::EnsembleWorldModel;
use std::collections::BTreeSet;

#[derive(Clone, Debug)]
pub struct ActiveExplorationRequest {
    pub candidate_actions: Vec<ModelExplorationCandidate>,
    pub maximum_actions_per_plan: usize,
    pub selection_policy: ModelExplorationPolicy,
    pub runtime: RuntimeConfig,
}

impl ActiveExplorationRequest {
    pub fn validate(&self, model: &EnsembleWorldModel) -> Result<(), ActiveExplorationError> {
        self.runtime
            .validate()
            .map_err(|_| ActiveExplorationError::InvalidRequest)?;
        self.selection_policy
            .validate()
            .map_err(ActiveExplorationError::Selection)?;
        if self.runtime.maximum_steps == 0 || self.candidate_actions.is_empty() || model.len() < 2 {
            return Err(ActiveExplorationError::InvalidRequest);
        }
        let mut ids = BTreeSet::new();
        for candidate in &self.candidate_actions {
            candidate
                .validate()
                .map_err(ActiveExplorationError::Selection)?;
            if !ids.insert(candidate.id.as_str()) {
                return Err(ActiveExplorationError::Selection(
                    ExperimentSelectionError::DuplicateCandidate,
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct ActiveExplorationReport {
    /// Complete ranking snapshot for each state at which an action was selected.
    pub rankings: Vec<ModelExplorationRanking>,
    pub runtime: RuntimeReport,
}

/// Runs a bounded episode, selecting an action from ensemble disagreement at
/// every fresh observation. The runtime journals intent before executing each
/// selected action, re-authorizes it immediately before execution, measures the
/// observed transition, and then invokes the selector again on the new state.
pub fn run_model_disagreement_exploration<A, F>(
    adapter: &mut A,
    model: &EnsembleWorldModel,
    request: ActiveExplorationRequest,
    journal: &mut ExperienceJournal,
    utility: F,
) -> Result<ActiveExplorationReport, ActiveExplorationError>
where
    A: EnvironmentAdapter,
    F: Fn(&DataValue) -> f64,
{
    request.validate(model)?;
    let ActiveExplorationRequest {
        candidate_actions,
        maximum_actions_per_plan,
        selection_policy,
        runtime,
    } = request;
    let authorizer = runtime.authorizer;
    let mut rankings = Vec::with_capacity(runtime.maximum_steps);
    let mut selection_error = None;

    let execution = run_receding_horizon_with_selector(
        adapter,
        model,
        runtime,
        journal,
        |environment, state| match rank_model_disagreement_actions(
            environment,
            authorizer,
            model,
            state,
            &candidate_actions,
            selection_policy,
            &utility,
        ) {
            Ok(ranking) => {
                let shortlisted = ranking
                    .ranked_actions
                    .iter()
                    .take(maximum_actions_per_plan)
                    .map(|candidate| candidate.action.clone())
                    .collect::<Vec<_>>();
                if shortlisted.is_empty() {
                    return Err("no exploration candidate was eligible".to_owned());
                }
                rankings.push(ranking);
                Ok(shortlisted)
            }
            Err(error) => {
                selection_error = Some(error);
                Err("model-disagreement ranking failed".to_owned())
            }
        },
        &utility,
    );

    let runtime = match execution {
        Ok(report) => report,
        Err(RuntimeError::ActionSelection(_)) => {
            if let Some(error) = selection_error {
                return Err(ActiveExplorationError::Selection(error));
            }
            return Err(ActiveExplorationError::NoEligibleActions);
        }
        Err(error) => return Err(ActiveExplorationError::Runtime(error)),
    };
    Ok(ActiveExplorationReport { rankings, runtime })
}

#[derive(Debug)]
pub enum ActiveExplorationError {
    InvalidRequest,
    NoEligibleActions,
    Selection(ExperimentSelectionError),
    Runtime(RuntimeError),
}

impl std::fmt::Display for ActiveExplorationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidRequest => write!(formatter, "active-exploration request is invalid"),
            Self::NoEligibleActions => {
                write!(formatter, "no active-exploration action was eligible")
            }
            Self::Selection(error) => {
                write!(formatter, "active-exploration selection failed: {error}")
            }
            Self::Runtime(error) => write!(formatter, "active-exploration runtime failed: {error}"),
        }
    }
}

impl std::error::Error for ActiveExplorationError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::{
        ActionAuthorizationPolicy, ActionAuthorizer, ActionDescriptor, ActionProposal, ActionRisk,
        AuthorizedAction,
    };
    use crate::environment::{
        ActionOutcome, EnvironmentDescriptor, EnvironmentError, ObservationFrame,
    };
    use crate::experiment_selection::ModelExplorationCandidate;
    use crate::learning::TransitionSample;
    use crate::planning::PlanningConfig;
    use crate::schema::{FieldSpec, SchemaDefinition, ValueKind};
    use crate::world_model::{ActionDeltaModel, PredictiveModel};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_PATH: AtomicU64 = AtomicU64::new(0);

    fn path() -> std::path::PathBuf {
        let id = NEXT_PATH.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "5413-active-exploration-{}-{id}.bin",
            std::process::id()
        ))
    }

    struct CounterEnvironment {
        descriptor: EnvironmentDescriptor,
        position: f64,
        sequence: u64,
        executed: usize,
    }

    impl CounterEnvironment {
        fn new() -> Self {
            Self {
                descriptor: EnvironmentDescriptor {
                    id: "active-counter".to_owned(),
                    version: "v1".to_owned(),
                    observation_schemas: vec![SchemaDefinition {
                        id: "counter-state".to_owned(),
                        version: 1,
                        fields: vec![FieldSpec {
                            name: "position".to_owned(),
                            kind: ValueKind::Number,
                            required: true,
                        }],
                        allow_additional_fields: false,
                    }],
                    actions: vec![
                        ActionDescriptor {
                            id: "advance".to_owned(),
                            arguments: SchemaDefinition {
                                id: "empty".to_owned(),
                                version: 1,
                                fields: Vec::new(),
                                allow_additional_fields: false,
                            },
                            risk: ActionRisk::Reversible,
                        },
                        ActionDescriptor {
                            id: "wait".to_owned(),
                            arguments: SchemaDefinition {
                                id: "empty-wait".to_owned(),
                                version: 1,
                                fields: Vec::new(),
                                allow_additional_fields: false,
                            },
                            risk: ActionRisk::ReadOnly,
                        },
                    ],
                    supports_reset: false,
                },
                position: 0.0,
                sequence: 0,
                executed: 0,
            }
        }

        fn frame(&mut self) -> ObservationFrame {
            let frame = ObservationFrame {
                environment_id: "active-counter".to_owned(),
                session_id: "active-session".to_owned(),
                episode_id: "active-episode".to_owned(),
                sequence: self.sequence,
                observed_at_millis: self.sequence,
                schema_id: "counter-state".to_owned(),
                schema_version: 1,
                payload: DataValue::object([(
                    "position".to_owned(),
                    DataValue::Number(self.position),
                )]),
            };
            self.sequence += 1;
            frame
        }
    }

    impl EnvironmentAdapter for CounterEnvironment {
        fn descriptor(&self) -> &EnvironmentDescriptor {
            &self.descriptor
        }

        fn observe(&mut self) -> Result<ObservationFrame, EnvironmentError> {
            Ok(self.frame())
        }

        fn execute(&mut self, action: AuthorizedAction) -> Result<ActionOutcome, EnvironmentError> {
            match action.action_id() {
                "advance" => self.position += 1.0,
                "wait" => {}
                action_id => {
                    return Err(EnvironmentError::InvalidAction(format!(
                        "unsupported action {action_id}"
                    )))
                }
            }
            self.executed += 1;
            Ok(ActionOutcome {
                action_id: action.action_id().to_owned(),
                completed: true,
                observations: Vec::new(),
                feedback: DataValue::Null,
            })
        }
    }

    fn model() -> EnsembleWorldModel {
        let sample = |action: &str, before: f64, after: f64| TransitionSample {
            action_id: action.to_owned(),
            before: DataValue::object([("position".to_owned(), DataValue::Number(before))]),
            after: DataValue::object([("position".to_owned(), DataValue::Number(after))]),
        };
        let mut first = ActionDeltaModel::new("active-model-a", 1).expect("first");
        first
            .fit(
                "active-training-a",
                &[
                    sample("advance", 0.0, 1.0),
                    sample("advance", 10.0, 11.0),
                    sample("wait", 0.0, 0.0),
                    sample("wait", 10.0, 10.0),
                ],
            )
            .expect("fit first");
        let mut second = ActionDeltaModel::new("active-model-b", 1).expect("second");
        second
            .fit(
                "active-training-b",
                &[
                    sample("advance", 0.0, 3.0),
                    sample("advance", 10.0, 13.0),
                    sample("wait", 0.0, 0.0),
                    sample("wait", 10.0, 10.0),
                ],
            )
            .expect("fit second");
        EnsembleWorldModel::new(vec![
            Box::new(first) as Box<dyn PredictiveModel>,
            Box::new(second) as Box<dyn PredictiveModel>,
        ])
        .expect("ensemble")
    }

    #[test]
    fn reselects_from_each_fresh_observation_and_executes_within_step_budget() {
        let file_path = path();
        let mut journal = ExperienceJournal::open(&file_path).expect("journal");
        let mut environment = CounterEnvironment::new();
        let request = ActiveExplorationRequest {
            candidate_actions: vec![
                ModelExplorationCandidate {
                    id: "advance".to_owned(),
                    action: ActionProposal {
                        action_id: "advance".to_owned(),
                        arguments: DataValue::object(std::iter::empty()),
                    },
                    resource_cost: 0.0,
                },
                ModelExplorationCandidate {
                    id: "wait".to_owned(),
                    action: ActionProposal {
                        action_id: "wait".to_owned(),
                        arguments: DataValue::object(std::iter::empty()),
                    },
                    resource_cost: 0.0,
                },
            ],
            maximum_actions_per_plan: 2,
            selection_policy: ModelExplorationPolicy {
                maximum_resource_cost: 1.0,
                maximum_action_risk: ActionRisk::Reversible,
                task_utility_weight: 0.0,
                disagreement_weight: 1.0,
                resource_cost_weight: 0.0,
                risk_weight: 0.0,
            },
            runtime: RuntimeConfig {
                execution_id: "active-exploration-run-1".to_owned(),
                episode_id: "active-episode".to_owned(),
                maximum_steps: 2,
                authorizer: ActionAuthorizer::new(ActionAuthorizationPolicy::new(
                    ActionRisk::Reversible,
                )),
                planning: PlanningConfig {
                    horizon: 2,
                    beam_width: 4,
                    uncertainty_penalty: 0.0,
                    uncalibrated_prediction_penalty: 0.0,
                },
            },
        };

        let report = run_model_disagreement_exploration(
            &mut environment,
            &model(),
            request,
            &mut journal,
            |_| 0.0,
        )
        .expect("active exploration");
        assert_eq!(report.runtime.steps.len(), 2);
        assert_eq!(report.rankings.len(), 2);
        assert!(report.rankings.iter().all(|ranking| {
            ranking
                .ranked_actions
                .first()
                .is_some_and(|action| action.candidate_id == "advance")
        }));
        assert_eq!(environment.executed, 2);
        assert_eq!(environment.position, 2.0);
        drop(journal);
        std::fs::remove_file(file_path).expect("cleanup");
    }
}
}

// ---- module: benchmark ----
pub mod benchmark {
//! Cross-environment knowledge-transfer benchmark records.
//!
//! This module measures supplied baseline and transferred-model evaluations.
//! It does not train, execute, or infer transfer from schema compatibility.

use crate::value::DataValue;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreDirection {
    HigherIsBetter,
    LowerIsBetter,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TransferEvaluation {
    pub case_id: String,
    pub source_environment_id: String,
    pub target_environment_id: String,
    pub source_training_dataset_id: String,
    pub target_evaluation_dataset_id: String,
    pub model_artifact_ref: String,
    pub metric_id: String,
    pub direction: ScoreDirection,
    pub baseline_score: f64,
    pub transferred_score: f64,
    pub sample_count: usize,
    pub resource_cost: f64,
}

impl TransferEvaluation {
    pub fn validate(&self) -> Result<(), BenchmarkError> {
        if self.case_id.trim().is_empty()
            || self.source_environment_id.trim().is_empty()
            || self.target_environment_id.trim().is_empty()
            || self.source_training_dataset_id.trim().is_empty()
            || self.target_evaluation_dataset_id.trim().is_empty()
            || self.model_artifact_ref.trim().is_empty()
            || self.metric_id.trim().is_empty()
            || self.sample_count == 0
            || !self.baseline_score.is_finite()
            || !self.transferred_score.is_finite()
            || !self.resource_cost.is_finite()
            || self.resource_cost < 0.0
        {
            return Err(BenchmarkError::InvalidEvaluation);
        }
        if self.source_environment_id == self.target_environment_id {
            return Err(BenchmarkError::NotCrossEnvironment);
        }
        if self.source_training_dataset_id == self.target_evaluation_dataset_id {
            return Err(BenchmarkError::DatasetLeakage);
        }
        Ok(())
    }

    pub fn improvement(&self) -> f64 {
        match self.direction {
            ScoreDirection::HigherIsBetter => self.transferred_score - self.baseline_score,
            ScoreDirection::LowerIsBetter => self.baseline_score - self.transferred_score,
        }
    }

    pub fn is_positive_transfer(&self) -> bool {
        self.improvement() > 0.0
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TransferBenchmark {
    evaluations: BTreeMap<String, TransferEvaluation>,
}

impl TransferBenchmark {
    pub fn record(&mut self, evaluation: TransferEvaluation) -> Result<(), BenchmarkError> {
        evaluation.validate()?;
        if self.evaluations.contains_key(&evaluation.case_id) {
            return Err(BenchmarkError::DuplicateCase);
        }
        self.evaluations
            .insert(evaluation.case_id.clone(), evaluation);
        Ok(())
    }

    pub fn get(&self, case_id: &str) -> Option<&TransferEvaluation> {
        self.evaluations.get(case_id)
    }

    pub fn iter(&self) -> impl Iterator<Item = &TransferEvaluation> {
        self.evaluations.values()
    }

    pub fn len(&self) -> usize {
        self.evaluations.len()
    }

    pub fn is_empty(&self) -> bool {
        self.evaluations.is_empty()
    }

    /// Summarizes cases for one metric without mixing metric definitions or directions.
    pub fn summarize(&self, metric_id: &str) -> Result<TransferSummary, BenchmarkError> {
        if metric_id.trim().is_empty() {
            return Err(BenchmarkError::InvalidMetric);
        }
        let selected: Vec<&TransferEvaluation> = self
            .evaluations
            .values()
            .filter(|evaluation| evaluation.metric_id == metric_id)
            .collect();
        if selected.is_empty() {
            return Err(BenchmarkError::NoMatchingCases);
        }
        let direction = selected[0].direction;
        if selected
            .iter()
            .any(|evaluation| evaluation.direction != direction)
        {
            return Err(BenchmarkError::InconsistentMetricDirection);
        }
        let improvements: Vec<f64> = selected
            .iter()
            .map(|evaluation| evaluation.improvement())
            .collect();
        let count = improvements.len() as f64;
        let mean_improvement = improvements.iter().sum::<f64>() / count;
        let wins = improvements
            .iter()
            .filter(|improvement| **improvement > 0.0)
            .count();
        let sample_variance = if improvements.len() > 1 {
            improvements
                .iter()
                .map(|improvement| (improvement - mean_improvement).powi(2))
                .sum::<f64>()
                / (count - 1.0)
        } else {
            0.0
        };
        let standard_error = if improvements.len() > 1 {
            Some((sample_variance / count).sqrt())
        } else {
            None
        };
        let mean_resource_cost = selected
            .iter()
            .map(|evaluation| evaluation.resource_cost)
            .sum::<f64>()
            / count;
        let total_samples = selected.iter().try_fold(0usize, |sum, evaluation| {
            sum.checked_add(evaluation.sample_count)
                .ok_or(BenchmarkError::NumericalOverflow)
        })?;
        if !mean_improvement.is_finite()
            || !mean_resource_cost.is_finite()
            || standard_error.is_some_and(|value| !value.is_finite())
        {
            return Err(BenchmarkError::NumericalOverflow);
        }
        Ok(TransferSummary {
            metric_id: metric_id.to_owned(),
            direction,
            case_count: improvements.len(),
            total_evaluation_samples: total_samples,
            mean_improvement,
            standard_error,
            positive_transfer_rate: wins as f64 / count,
            mean_resource_cost,
        })
    }

    pub fn to_artifact_value(&self) -> DataValue {
        DataValue::object([
            ("artifact_version".to_owned(), DataValue::Integer(1)),
            (
                "evaluations".to_owned(),
                DataValue::Sequence(self.evaluations.values().map(evaluation_to_value).collect()),
            ),
        ])
    }

    pub fn from_artifact_value(value: &DataValue) -> Result<Self, BenchmarkError> {
        let fields = value
            .as_object()
            .ok_or(BenchmarkError::InvalidSerializedState)?;
        if fields.len() != 2 || fields.get("artifact_version") != Some(&DataValue::Integer(1)) {
            return Err(BenchmarkError::InvalidSerializedState);
        }
        let values = match fields.get("evaluations") {
            Some(DataValue::Sequence(values)) => values,
            _ => return Err(BenchmarkError::InvalidSerializedState),
        };
        let mut benchmark = Self::default();
        for value in values {
            let evaluation = evaluation_from_value(value)?;
            if benchmark
                .evaluations
                .insert(evaluation.case_id.clone(), evaluation)
                .is_some()
            {
                return Err(BenchmarkError::InvalidSerializedState);
            }
        }
        Ok(benchmark)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TransferSummary {
    pub metric_id: String,
    pub direction: ScoreDirection,
    pub case_count: usize,
    pub total_evaluation_samples: usize,
    pub mean_improvement: f64,
    /// Unavailable for a single case; otherwise standard error across case-level improvements.
    pub standard_error: Option<f64>,
    pub positive_transfer_rate: f64,
    pub mean_resource_cost: f64,
}

fn direction_name(direction: ScoreDirection) -> &'static str {
    match direction {
        ScoreDirection::HigherIsBetter => "higher",
        ScoreDirection::LowerIsBetter => "lower",
    }
}

fn parse_direction(value: &str) -> Result<ScoreDirection, BenchmarkError> {
    match value {
        "higher" => Ok(ScoreDirection::HigherIsBetter),
        "lower" => Ok(ScoreDirection::LowerIsBetter),
        _ => Err(BenchmarkError::InvalidSerializedState),
    }
}

fn evaluation_to_value(value: &TransferEvaluation) -> DataValue {
    DataValue::object([
        ("case_id".to_owned(), DataValue::Text(value.case_id.clone())),
        (
            "source_environment_id".to_owned(),
            DataValue::Text(value.source_environment_id.clone()),
        ),
        (
            "target_environment_id".to_owned(),
            DataValue::Text(value.target_environment_id.clone()),
        ),
        (
            "source_training_dataset_id".to_owned(),
            DataValue::Text(value.source_training_dataset_id.clone()),
        ),
        (
            "target_evaluation_dataset_id".to_owned(),
            DataValue::Text(value.target_evaluation_dataset_id.clone()),
        ),
        (
            "model_artifact_ref".to_owned(),
            DataValue::Text(value.model_artifact_ref.clone()),
        ),
        (
            "metric_id".to_owned(),
            DataValue::Text(value.metric_id.clone()),
        ),
        (
            "direction".to_owned(),
            DataValue::Text(direction_name(value.direction).to_owned()),
        ),
        (
            "baseline_score".to_owned(),
            DataValue::Number(value.baseline_score),
        ),
        (
            "transferred_score".to_owned(),
            DataValue::Number(value.transferred_score),
        ),
        (
            "sample_count".to_owned(),
            DataValue::Text(value.sample_count.to_string()),
        ),
        (
            "resource_cost".to_owned(),
            DataValue::Number(value.resource_cost),
        ),
    ])
}

fn evaluation_from_value(value: &DataValue) -> Result<TransferEvaluation, BenchmarkError> {
    let fields = value
        .as_object()
        .ok_or(BenchmarkError::InvalidSerializedState)?;
    if fields.len() != 12 {
        return Err(BenchmarkError::InvalidSerializedState);
    }
    let text = |name: &str| match fields.get(name) {
        Some(DataValue::Text(value)) => Ok(value.clone()),
        _ => Err(BenchmarkError::InvalidSerializedState),
    };
    let number = |name: &str| {
        fields
            .get(name)
            .and_then(DataValue::as_f64)
            .filter(|value| value.is_finite())
            .ok_or(BenchmarkError::InvalidSerializedState)
    };
    let sample_count = text("sample_count")?
        .parse()
        .map_err(|_| BenchmarkError::InvalidSerializedState)?;
    let evaluation = TransferEvaluation {
        case_id: text("case_id")?,
        source_environment_id: text("source_environment_id")?,
        target_environment_id: text("target_environment_id")?,
        source_training_dataset_id: text("source_training_dataset_id")?,
        target_evaluation_dataset_id: text("target_evaluation_dataset_id")?,
        model_artifact_ref: text("model_artifact_ref")?,
        metric_id: text("metric_id")?,
        direction: parse_direction(&text("direction")?)?,
        baseline_score: number("baseline_score")?,
        transferred_score: number("transferred_score")?,
        sample_count,
        resource_cost: number("resource_cost")?,
    };
    evaluation
        .validate()
        .map_err(|_| BenchmarkError::InvalidSerializedState)?;
    Ok(evaluation)
}

#[derive(Clone, Debug, PartialEq)]
pub struct TransferAdaptationPoint {
    pub adaptation_samples: usize,
    pub baseline_score: f64,
    pub transferred_score: f64,
    pub resource_cost: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FewShotTransferCurve {
    pub source_environment_id: String,
    pub target_environment_id: String,
    pub source_training_dataset_id: String,
    pub target_evaluation_dataset_id: String,
    pub model_artifact_ref: String,
    pub metric_id: String,
    pub direction: ScoreDirection,
    pub evaluation_sample_count: usize,
    pub points: Vec<TransferAdaptationPoint>,
}

impl FewShotTransferCurve {
    pub fn validate(&self) -> Result<(), BenchmarkError> {
        if self.source_environment_id.trim().is_empty()
            || self.target_environment_id.trim().is_empty()
            || self.source_training_dataset_id.trim().is_empty()
            || self.target_evaluation_dataset_id.trim().is_empty()
            || self.model_artifact_ref.trim().is_empty()
            || self.metric_id.trim().is_empty()
            || self.evaluation_sample_count == 0
            || self.points.len() < 2
            || self.source_environment_id == self.target_environment_id
            || self.source_training_dataset_id == self.target_evaluation_dataset_id
        {
            return Err(BenchmarkError::InvalidAdaptationCurve);
        }
        let mut previous_samples = None;
        for point in &self.points {
            if point.adaptation_samples == 0
                || previous_samples.is_some_and(|previous| point.adaptation_samples <= previous)
                || !point.baseline_score.is_finite()
                || !point.transferred_score.is_finite()
                || !point.resource_cost.is_finite()
                || point.resource_cost < 0.0
            {
                return Err(BenchmarkError::InvalidAdaptationCurve);
            }
            previous_samples = Some(point.adaptation_samples);
        }
        Ok(())
    }

    pub fn improvements(&self) -> Result<Vec<f64>, BenchmarkError> {
        self.validate()?;
        let values: Vec<f64> = self
            .points
            .iter()
            .map(|point| match self.direction {
                ScoreDirection::HigherIsBetter => point.transferred_score - point.baseline_score,
                ScoreDirection::LowerIsBetter => point.baseline_score - point.transferred_score,
            })
            .collect();
        if values.iter().any(|value| !value.is_finite()) {
            return Err(BenchmarkError::NumericalOverflow);
        }
        Ok(values)
    }

    /// Trapezoidal area under the improvement-vs-adaptation-sample curve.
    pub fn area_under_improvement_curve(&self) -> Result<f64, BenchmarkError> {
        let improvements = self.improvements()?;
        let mut area = 0.0;
        for (index, pair) in self.points.windows(2).enumerate() {
            let width = (pair[1].adaptation_samples - pair[0].adaptation_samples) as f64;
            area += width * (improvements[index] + improvements[index + 1]) / 2.0;
            if !area.is_finite() {
                return Err(BenchmarkError::NumericalOverflow);
            }
        }
        Ok(area)
    }

    pub fn to_artifact_value(&self) -> DataValue {
        DataValue::object([
            ("artifact_version".to_owned(), DataValue::Integer(1)),
            (
                "source_environment_id".to_owned(),
                DataValue::Text(self.source_environment_id.clone()),
            ),
            (
                "target_environment_id".to_owned(),
                DataValue::Text(self.target_environment_id.clone()),
            ),
            (
                "source_training_dataset_id".to_owned(),
                DataValue::Text(self.source_training_dataset_id.clone()),
            ),
            (
                "target_evaluation_dataset_id".to_owned(),
                DataValue::Text(self.target_evaluation_dataset_id.clone()),
            ),
            (
                "model_artifact_ref".to_owned(),
                DataValue::Text(self.model_artifact_ref.clone()),
            ),
            (
                "metric_id".to_owned(),
                DataValue::Text(self.metric_id.clone()),
            ),
            (
                "direction".to_owned(),
                DataValue::Text(direction_name(self.direction).to_owned()),
            ),
            (
                "evaluation_sample_count".to_owned(),
                DataValue::Text(self.evaluation_sample_count.to_string()),
            ),
            (
                "points".to_owned(),
                DataValue::Sequence(
                    self.points
                        .iter()
                        .map(|point| {
                            DataValue::object([
                                (
                                    "adaptation_samples".to_owned(),
                                    DataValue::Text(point.adaptation_samples.to_string()),
                                ),
                                (
                                    "baseline_score".to_owned(),
                                    DataValue::Number(point.baseline_score),
                                ),
                                (
                                    "transferred_score".to_owned(),
                                    DataValue::Number(point.transferred_score),
                                ),
                                (
                                    "resource_cost".to_owned(),
                                    DataValue::Number(point.resource_cost),
                                ),
                            ])
                        })
                        .collect(),
                ),
            ),
        ])
    }

    pub fn from_artifact_value(value: &DataValue) -> Result<Self, BenchmarkError> {
        let fields = value
            .as_object()
            .ok_or(BenchmarkError::InvalidAdaptationCurve)?;
        if fields.len() != 10 || fields.get("artifact_version") != Some(&DataValue::Integer(1)) {
            return Err(BenchmarkError::InvalidAdaptationCurve);
        }
        let text = |name: &str| match fields.get(name) {
            Some(DataValue::Text(value)) => Ok(value.clone()),
            _ => Err(BenchmarkError::InvalidAdaptationCurve),
        };
        let direction = match text("direction")?.as_str() {
            "higher" => ScoreDirection::HigherIsBetter,
            "lower" => ScoreDirection::LowerIsBetter,
            _ => return Err(BenchmarkError::InvalidAdaptationCurve),
        };
        let evaluation_sample_count = text("evaluation_sample_count")?
            .parse()
            .map_err(|_| BenchmarkError::InvalidAdaptationCurve)?;
        let points = match fields.get("points") {
            Some(DataValue::Sequence(points)) => points
                .iter()
                .map(|value| {
                    let point = value
                        .as_object()
                        .ok_or(BenchmarkError::InvalidAdaptationCurve)?;
                    if point.len() != 4 {
                        return Err(BenchmarkError::InvalidAdaptationCurve);
                    }
                    let adaptation_samples = match point.get("adaptation_samples") {
                        Some(DataValue::Text(value)) => value
                            .parse()
                            .map_err(|_| BenchmarkError::InvalidAdaptationCurve)?,
                        _ => return Err(BenchmarkError::InvalidAdaptationCurve),
                    };
                    let number = |name: &str| {
                        point
                            .get(name)
                            .and_then(DataValue::as_f64)
                            .filter(|value| value.is_finite())
                            .ok_or(BenchmarkError::InvalidAdaptationCurve)
                    };
                    Ok(TransferAdaptationPoint {
                        adaptation_samples,
                        baseline_score: number("baseline_score")?,
                        transferred_score: number("transferred_score")?,
                        resource_cost: number("resource_cost")?,
                    })
                })
                .collect::<Result<Vec<_>, _>>()?,
            _ => return Err(BenchmarkError::InvalidAdaptationCurve),
        };
        let curve = Self {
            source_environment_id: text("source_environment_id")?,
            target_environment_id: text("target_environment_id")?,
            source_training_dataset_id: text("source_training_dataset_id")?,
            target_evaluation_dataset_id: text("target_evaluation_dataset_id")?,
            model_artifact_ref: text("model_artifact_ref")?,
            metric_id: text("metric_id")?,
            direction,
            evaluation_sample_count,
            points,
        };
        curve
            .validate()
            .map_err(|_| BenchmarkError::InvalidAdaptationCurve)?;
        Ok(curve)
    }
}

/// One repeated-seed comparison of a learning strategy against a reference
/// strategy at increasing training-sample budgets.
#[derive(Clone, Debug, PartialEq)]
pub struct LearningEfficiencyPoint {
    pub training_samples: usize,
    pub learner_score: f64,
    pub reference_score: f64,
    pub learner_resource_cost: f64,
    pub reference_resource_cost: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LearningEfficiencyCurve {
    pub curve_id: String,
    pub environment_id: String,
    pub environment_version: String,
    pub task_id: String,
    pub learner_strategy_id: String,
    pub reference_strategy_id: String,
    pub learner_artifact_ref: String,
    pub training_dataset_id: String,
    pub evaluation_dataset_id: String,
    pub metric_id: String,
    pub direction: ScoreDirection,
    pub seed: u64,
    pub evaluation_sample_count: usize,
    pub points: Vec<LearningEfficiencyPoint>,
}

impl LearningEfficiencyCurve {
    pub fn validate(&self) -> Result<(), BenchmarkError> {
        if self.curve_id.trim().is_empty()
            || self.environment_id.trim().is_empty()
            || self.environment_version.trim().is_empty()
            || self.task_id.trim().is_empty()
            || self.learner_strategy_id.trim().is_empty()
            || self.reference_strategy_id.trim().is_empty()
            || self.learner_strategy_id == self.reference_strategy_id
            || self.learner_artifact_ref.trim().is_empty()
            || self.training_dataset_id.trim().is_empty()
            || self.evaluation_dataset_id.trim().is_empty()
            || self.training_dataset_id == self.evaluation_dataset_id
            || self.metric_id.trim().is_empty()
            || self.evaluation_sample_count == 0
            || self.points.len() < 2
        {
            return Err(BenchmarkError::InvalidLearningEfficiencyCurve);
        }
        let mut previous_samples = None;
        for point in &self.points {
            if previous_samples.is_some_and(|previous| point.training_samples <= previous)
                || !point.learner_score.is_finite()
                || !point.reference_score.is_finite()
                || !point.learner_resource_cost.is_finite()
                || !point.reference_resource_cost.is_finite()
                || point.learner_resource_cost < 0.0
                || point.reference_resource_cost < 0.0
            {
                return Err(BenchmarkError::InvalidLearningEfficiencyCurve);
            }
            previous_samples = Some(point.training_samples);
        }
        if self
            .improvements_unchecked()
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err(BenchmarkError::NumericalOverflow);
        }
        Ok(())
    }

    fn improvements_unchecked(&self) -> Vec<f64> {
        self.points
            .iter()
            .map(|point| match self.direction {
                ScoreDirection::HigherIsBetter => point.learner_score - point.reference_score,
                ScoreDirection::LowerIsBetter => point.reference_score - point.learner_score,
            })
            .collect()
    }

    pub fn improvements(&self) -> Result<Vec<f64>, BenchmarkError> {
        self.validate()?;
        Ok(self.improvements_unchecked())
    }

    /// Raw trapezoidal area under improvement versus training samples.
    pub fn area_under_improvement_curve(&self) -> Result<f64, BenchmarkError> {
        let improvements = self.improvements()?;
        let mut area = 0.0;
        for (index, pair) in self.points.windows(2).enumerate() {
            let width = (pair[1].training_samples - pair[0].training_samples) as f64;
            area += width * (improvements[index] + improvements[index + 1]) / 2.0;
            if !area.is_finite() {
                return Err(BenchmarkError::NumericalOverflow);
            }
        }
        Ok(area)
    }

    /// Returns the first training budget at which the learner reaches a
    /// caller-defined improvement threshold against the reference strategy.
    pub fn samples_to_target_improvement(
        &self,
        target_improvement: f64,
    ) -> Result<Option<usize>, BenchmarkError> {
        if !target_improvement.is_finite() || target_improvement < 0.0 {
            return Err(BenchmarkError::InvalidLearningEfficiencyTarget);
        }
        let improvements = self.improvements()?;
        Ok(self
            .points
            .iter()
            .zip(improvements)
            .find_map(|(point, improvement)| {
                (improvement >= target_improvement).then_some(point.training_samples)
            }))
    }

    pub fn to_artifact_value(&self) -> DataValue {
        DataValue::object([
            ("artifact_version".to_owned(), DataValue::Integer(1)),
            (
                "curve_id".to_owned(),
                DataValue::Text(self.curve_id.clone()),
            ),
            (
                "environment_id".to_owned(),
                DataValue::Text(self.environment_id.clone()),
            ),
            (
                "environment_version".to_owned(),
                DataValue::Text(self.environment_version.clone()),
            ),
            ("task_id".to_owned(), DataValue::Text(self.task_id.clone())),
            (
                "learner_strategy_id".to_owned(),
                DataValue::Text(self.learner_strategy_id.clone()),
            ),
            (
                "reference_strategy_id".to_owned(),
                DataValue::Text(self.reference_strategy_id.clone()),
            ),
            (
                "learner_artifact_ref".to_owned(),
                DataValue::Text(self.learner_artifact_ref.clone()),
            ),
            (
                "training_dataset_id".to_owned(),
                DataValue::Text(self.training_dataset_id.clone()),
            ),
            (
                "evaluation_dataset_id".to_owned(),
                DataValue::Text(self.evaluation_dataset_id.clone()),
            ),
            (
                "metric_id".to_owned(),
                DataValue::Text(self.metric_id.clone()),
            ),
            (
                "direction".to_owned(),
                DataValue::Text(direction_name(self.direction).to_owned()),
            ),
            ("seed".to_owned(), DataValue::Text(self.seed.to_string())),
            (
                "evaluation_sample_count".to_owned(),
                DataValue::Text(self.evaluation_sample_count.to_string()),
            ),
            (
                "points".to_owned(),
                DataValue::Sequence(
                    self.points
                        .iter()
                        .map(|point| {
                            DataValue::object([
                                (
                                    "training_samples".to_owned(),
                                    DataValue::Text(point.training_samples.to_string()),
                                ),
                                (
                                    "learner_score".to_owned(),
                                    DataValue::Number(point.learner_score),
                                ),
                                (
                                    "reference_score".to_owned(),
                                    DataValue::Number(point.reference_score),
                                ),
                                (
                                    "learner_resource_cost".to_owned(),
                                    DataValue::Number(point.learner_resource_cost),
                                ),
                                (
                                    "reference_resource_cost".to_owned(),
                                    DataValue::Number(point.reference_resource_cost),
                                ),
                            ])
                        })
                        .collect(),
                ),
            ),
        ])
    }

    pub fn from_artifact_value(value: &DataValue) -> Result<Self, BenchmarkError> {
        let fields = value
            .as_object()
            .ok_or(BenchmarkError::InvalidLearningEfficiencyCurve)?;
        if fields.len() != 15 || fields.get("artifact_version") != Some(&DataValue::Integer(1)) {
            return Err(BenchmarkError::InvalidLearningEfficiencyCurve);
        }
        let text = |name: &str| match fields.get(name) {
            Some(DataValue::Text(value)) => Ok(value.clone()),
            _ => Err(BenchmarkError::InvalidLearningEfficiencyCurve),
        };
        let parse_usize = |name: &str| {
            text(name)?
                .parse::<usize>()
                .map_err(|_| BenchmarkError::InvalidLearningEfficiencyCurve)
        };
        let direction = match text("direction")?.as_str() {
            "higher" => ScoreDirection::HigherIsBetter,
            "lower" => ScoreDirection::LowerIsBetter,
            _ => return Err(BenchmarkError::InvalidLearningEfficiencyCurve),
        };
        let points = match fields.get("points") {
            Some(DataValue::Sequence(values)) => values
                .iter()
                .map(|value| {
                    let point = value
                        .as_object()
                        .ok_or(BenchmarkError::InvalidLearningEfficiencyCurve)?;
                    if point.len() != 5 {
                        return Err(BenchmarkError::InvalidLearningEfficiencyCurve);
                    }
                    let text = |name: &str| match point.get(name) {
                        Some(DataValue::Text(value)) => Ok(value.clone()),
                        _ => Err(BenchmarkError::InvalidLearningEfficiencyCurve),
                    };
                    let number = |name: &str| {
                        point
                            .get(name)
                            .and_then(DataValue::as_f64)
                            .filter(|value| value.is_finite())
                            .ok_or(BenchmarkError::InvalidLearningEfficiencyCurve)
                    };
                    Ok(LearningEfficiencyPoint {
                        training_samples: text("training_samples")?
                            .parse()
                            .map_err(|_| BenchmarkError::InvalidLearningEfficiencyCurve)?,
                        learner_score: number("learner_score")?,
                        reference_score: number("reference_score")?,
                        learner_resource_cost: number("learner_resource_cost")?,
                        reference_resource_cost: number("reference_resource_cost")?,
                    })
                })
                .collect::<Result<Vec<_>, _>>()?,
            _ => return Err(BenchmarkError::InvalidLearningEfficiencyCurve),
        };
        let curve = Self {
            curve_id: text("curve_id")?,
            environment_id: text("environment_id")?,
            environment_version: text("environment_version")?,
            task_id: text("task_id")?,
            learner_strategy_id: text("learner_strategy_id")?,
            reference_strategy_id: text("reference_strategy_id")?,
            learner_artifact_ref: text("learner_artifact_ref")?,
            training_dataset_id: text("training_dataset_id")?,
            evaluation_dataset_id: text("evaluation_dataset_id")?,
            metric_id: text("metric_id")?,
            direction,
            seed: text("seed")?
                .parse()
                .map_err(|_| BenchmarkError::InvalidLearningEfficiencyCurve)?,
            evaluation_sample_count: parse_usize("evaluation_sample_count")?,
            points,
        };
        curve.validate()?;
        Ok(curve)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct LearningEfficiencyBenchmark {
    curves: BTreeMap<String, LearningEfficiencyCurve>,
}

impl LearningEfficiencyBenchmark {
    pub fn record(&mut self, curve: LearningEfficiencyCurve) -> Result<(), BenchmarkError> {
        curve.validate()?;
        if self.curves.contains_key(&curve.curve_id) {
            return Err(BenchmarkError::DuplicateLearningCurve);
        }
        let key = learning_efficiency_group_key(&curve);
        if self.curves.values().any(|existing| {
            learning_efficiency_group_key(existing) == key && existing.seed == curve.seed
        }) {
            return Err(BenchmarkError::DuplicateLearningSeed);
        }
        self.curves.insert(curve.curve_id.clone(), curve);
        Ok(())
    }

    pub fn get(&self, curve_id: &str) -> Option<&LearningEfficiencyCurve> {
        self.curves.get(curve_id)
    }

    pub fn iter(&self) -> impl Iterator<Item = &LearningEfficiencyCurve> {
        self.curves.values()
    }

    pub fn len(&self) -> usize {
        self.curves.len()
    }

    pub fn is_empty(&self) -> bool {
        self.curves.is_empty()
    }

    /// Aggregates only repeated runs with exactly matching task, strategies,
    /// metric direction, evaluation size, and training-sample budgets.
    pub fn summarize(
        &self,
        metric_id: &str,
        target_improvement: f64,
    ) -> Result<Vec<LearningEfficiencySummary>, BenchmarkError> {
        if metric_id.trim().is_empty() {
            return Err(BenchmarkError::InvalidMetric);
        }
        if !target_improvement.is_finite() || target_improvement < 0.0 {
            return Err(BenchmarkError::InvalidLearningEfficiencyTarget);
        }
        let mut groups: BTreeMap<LearningEfficiencyGroupKey, Vec<&LearningEfficiencyCurve>> =
            BTreeMap::new();
        for curve in self
            .curves
            .values()
            .filter(|curve| curve.metric_id == metric_id)
        {
            groups
                .entry(learning_efficiency_group_key(curve))
                .or_default()
                .push(curve);
        }
        if groups.is_empty() {
            return Err(BenchmarkError::NoMatchingCases);
        }

        let mut summaries = Vec::with_capacity(groups.len());
        for (key, curves) in groups {
            let first = curves
                .first()
                .copied()
                .ok_or(BenchmarkError::InvalidLearningEfficiencyCurve)?;
            let budgets: Vec<usize> = first
                .points
                .iter()
                .map(|point| point.training_samples)
                .collect();
            let mut mean_improvement_by_budget = Vec::with_capacity(budgets.len());
            let mut standard_error_by_budget = Vec::with_capacity(budgets.len());
            for index in 0..budgets.len() {
                let values: Vec<f64> = curves
                    .iter()
                    .map(|curve| curve.improvements_unchecked()[index])
                    .collect();
                let (mean, standard_error) = mean_and_standard_error(&values)?;
                mean_improvement_by_budget.push(mean);
                standard_error_by_budget.push(standard_error);
            }
            let areas = curves
                .iter()
                .map(|curve| curve.area_under_improvement_curve())
                .collect::<Result<Vec<_>, _>>()?;
            let (mean_area_under_curve, standard_error_area_under_curve) =
                mean_and_standard_error(&areas)?;
            let target_budgets: Vec<usize> = curves
                .iter()
                .map(|curve| curve.samples_to_target_improvement(target_improvement))
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .flatten()
                .collect();
            let target_reach_rate = target_budgets.len() as f64 / curves.len() as f64;
            let mean_samples_to_target = if target_budgets.is_empty() {
                None
            } else {
                Some(
                    target_budgets
                        .iter()
                        .map(|value| *value as f64)
                        .sum::<f64>()
                        / target_budgets.len() as f64,
                )
            };
            summaries.push(LearningEfficiencySummary {
                environment_id: key.environment_id,
                environment_version: key.environment_version,
                task_id: key.task_id,
                learner_strategy_id: key.learner_strategy_id,
                reference_strategy_id: key.reference_strategy_id,
                metric_id: key.metric_id,
                direction: first.direction,
                evaluation_sample_count: key.evaluation_sample_count,
                seed_count: curves.len(),
                sample_budgets: budgets,
                mean_improvement_by_budget,
                standard_error_by_budget,
                mean_area_under_curve,
                standard_error_area_under_curve,
                target_improvement,
                target_reach_rate,
                mean_samples_to_target,
            });
        }
        Ok(summaries)
    }

    pub fn to_artifact_value(&self) -> DataValue {
        DataValue::object([
            ("artifact_version".to_owned(), DataValue::Integer(1)),
            (
                "curves".to_owned(),
                DataValue::Sequence(
                    self.curves
                        .values()
                        .map(LearningEfficiencyCurve::to_artifact_value)
                        .collect(),
                ),
            ),
        ])
    }

    pub fn from_artifact_value(value: &DataValue) -> Result<Self, BenchmarkError> {
        let fields = value
            .as_object()
            .ok_or(BenchmarkError::InvalidLearningEfficiencyBenchmark)?;
        if fields.len() != 2 || fields.get("artifact_version") != Some(&DataValue::Integer(1)) {
            return Err(BenchmarkError::InvalidLearningEfficiencyBenchmark);
        }
        let encoded = match fields.get("curves") {
            Some(DataValue::Sequence(values)) => values,
            _ => return Err(BenchmarkError::InvalidLearningEfficiencyBenchmark),
        };
        let mut benchmark = Self::default();
        for value in encoded {
            let curve = LearningEfficiencyCurve::from_artifact_value(value)
                .map_err(|_| BenchmarkError::InvalidLearningEfficiencyBenchmark)?;
            benchmark
                .record(curve)
                .map_err(|_| BenchmarkError::InvalidLearningEfficiencyBenchmark)?;
        }
        Ok(benchmark)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct LearningEfficiencyGroupKey {
    environment_id: String,
    environment_version: String,
    task_id: String,
    learner_strategy_id: String,
    reference_strategy_id: String,
    metric_id: String,
    direction: String,
    evaluation_sample_count: usize,
    sample_budgets: Vec<usize>,
}

fn learning_efficiency_group_key(curve: &LearningEfficiencyCurve) -> LearningEfficiencyGroupKey {
    LearningEfficiencyGroupKey {
        environment_id: curve.environment_id.clone(),
        environment_version: curve.environment_version.clone(),
        task_id: curve.task_id.clone(),
        learner_strategy_id: curve.learner_strategy_id.clone(),
        reference_strategy_id: curve.reference_strategy_id.clone(),
        metric_id: curve.metric_id.clone(),
        direction: direction_name(curve.direction).to_owned(),
        evaluation_sample_count: curve.evaluation_sample_count,
        sample_budgets: curve
            .points
            .iter()
            .map(|point| point.training_samples)
            .collect(),
    }
}

fn mean_and_standard_error(values: &[f64]) -> Result<(f64, Option<f64>), BenchmarkError> {
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return Err(BenchmarkError::NumericalOverflow);
    }
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    if !mean.is_finite() {
        return Err(BenchmarkError::NumericalOverflow);
    }
    if values.len() < 2 {
        return Ok((mean, None));
    }
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (count - 1.0);
    let standard_error = (variance / count).sqrt();
    if !variance.is_finite() || !standard_error.is_finite() {
        return Err(BenchmarkError::NumericalOverflow);
    }
    Ok((mean, Some(standard_error)))
}

#[derive(Clone, Debug, PartialEq)]
pub struct LearningEfficiencySummary {
    pub environment_id: String,
    pub environment_version: String,
    pub task_id: String,
    pub learner_strategy_id: String,
    pub reference_strategy_id: String,
    pub metric_id: String,
    pub direction: ScoreDirection,
    pub evaluation_sample_count: usize,
    pub seed_count: usize,
    pub sample_budgets: Vec<usize>,
    pub mean_improvement_by_budget: Vec<f64>,
    pub standard_error_by_budget: Vec<Option<f64>>,
    pub mean_area_under_curve: f64,
    pub standard_error_area_under_curve: Option<f64>,
    pub target_improvement: f64,
    pub target_reach_rate: f64,
    /// Mean sample budget among runs that reached the target; None if no run did.
    pub mean_samples_to_target: Option<f64>,
}

/// Aggregated results for one directed source-to-target environment pair.
#[derive(Clone, Debug, PartialEq)]
pub struct TransferMatrixCell {
    pub source_environment_id: String,
    pub target_environment_id: String,
    pub case_count: usize,
    pub evaluation_sample_count: usize,
    pub mean_improvement: f64,
    pub positive_transfer_rate: f64,
    pub negative_transfer_rate: f64,
    pub mean_resource_cost: f64,
    pub standard_error: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TransferMatrix {
    pub metric_id: String,
    pub direction: ScoreDirection,
    /// Sorted union of all source and target environment IDs.
    pub environment_ids: Vec<String>,
    /// Sparse cells: a missing directed pair means no case was measured.
    pub cells: Vec<TransferMatrixCell>,
}

impl TransferMatrix {
    /// Builds a directed, sparse matrix from cases for one metric.
    pub fn from_benchmark(
        benchmark: &TransferBenchmark,
        metric_id: &str,
    ) -> Result<Self, BenchmarkError> {
        if metric_id.trim().is_empty() {
            return Err(BenchmarkError::InvalidMetric);
        }
        let selected: Vec<&TransferEvaluation> = benchmark
            .iter()
            .filter(|evaluation| evaluation.metric_id == metric_id)
            .collect();
        if selected.is_empty() {
            return Err(BenchmarkError::NoMatchingCases);
        }
        let direction = selected[0].direction;
        if selected
            .iter()
            .any(|evaluation| evaluation.direction != direction)
        {
            return Err(BenchmarkError::InconsistentMetricDirection);
        }

        let mut environment_ids = std::collections::BTreeSet::new();
        let mut pairs: BTreeMap<(String, String), Vec<&TransferEvaluation>> = BTreeMap::new();
        for evaluation in selected {
            evaluation.validate()?;
            environment_ids.insert(evaluation.source_environment_id.clone());
            environment_ids.insert(evaluation.target_environment_id.clone());
            pairs
                .entry((
                    evaluation.source_environment_id.clone(),
                    evaluation.target_environment_id.clone(),
                ))
                .or_default()
                .push(evaluation);
        }

        let mut cells = Vec::with_capacity(pairs.len());
        for ((source_environment_id, target_environment_id), evaluations) in pairs {
            let mut improvements = Vec::with_capacity(evaluations.len());
            let mut total_evaluation_samples = 0usize;
            let mut total_resource_cost = 0.0;
            for evaluation in &evaluations {
                let improvement = evaluation.improvement();
                if !improvement.is_finite() {
                    return Err(BenchmarkError::NumericalOverflow);
                }
                improvements.push(improvement);
                total_evaluation_samples = total_evaluation_samples
                    .checked_add(evaluation.sample_count)
                    .ok_or(BenchmarkError::NumericalOverflow)?;
                total_resource_cost += evaluation.resource_cost;
            }
            let count = improvements.len() as f64;
            let mean_improvement = improvements.iter().sum::<f64>() / count;
            let positive_count = improvements.iter().filter(|value| **value > 0.0).count();
            let negative_count = improvements.iter().filter(|value| **value < 0.0).count();
            let variance = if improvements.len() > 1 {
                improvements
                    .iter()
                    .map(|value| (value - mean_improvement).powi(2))
                    .sum::<f64>()
                    / (count - 1.0)
            } else {
                0.0
            };
            let standard_error = if improvements.len() > 1 {
                Some((variance / count).sqrt())
            } else {
                None
            };
            let cell = TransferMatrixCell {
                source_environment_id,
                target_environment_id,
                case_count: evaluations.len(),
                evaluation_sample_count: total_evaluation_samples,
                mean_improvement,
                positive_transfer_rate: positive_count as f64 / count,
                negative_transfer_rate: negative_count as f64 / count,
                mean_resource_cost: total_resource_cost / count,
                standard_error,
            };
            if !cell.mean_improvement.is_finite()
                || !cell.positive_transfer_rate.is_finite()
                || !cell.negative_transfer_rate.is_finite()
                || !cell.mean_resource_cost.is_finite()
                || cell.standard_error.is_some_and(|value| !value.is_finite())
            {
                return Err(BenchmarkError::NumericalOverflow);
            }
            cells.push(cell);
        }

        let matrix = Self {
            metric_id: metric_id.to_owned(),
            direction,
            environment_ids: environment_ids.into_iter().collect(),
            cells,
        };
        matrix.validate()?;
        Ok(matrix)
    }

    pub fn validate(&self) -> Result<(), BenchmarkError> {
        if self.metric_id.trim().is_empty() || self.environment_ids.len() < 2 {
            return Err(BenchmarkError::InvalidTransferMatrix);
        }
        if self.environment_ids.iter().any(|id| id.trim().is_empty())
            || self
                .environment_ids
                .windows(2)
                .any(|pair| pair[0] >= pair[1])
            || self.cells.is_empty()
        {
            return Err(BenchmarkError::InvalidTransferMatrix);
        }
        let known: std::collections::BTreeSet<&str> =
            self.environment_ids.iter().map(String::as_str).collect();
        let mut previous_pair: Option<(&str, &str)> = None;
        for cell in &self.cells {
            let pair = (
                cell.source_environment_id.as_str(),
                cell.target_environment_id.as_str(),
            );
            if cell.source_environment_id.trim().is_empty()
                || cell.target_environment_id.trim().is_empty()
                || cell.source_environment_id == cell.target_environment_id
                || !known.contains(pair.0)
                || !known.contains(pair.1)
                || previous_pair.is_some_and(|previous| previous >= pair)
                || cell.case_count == 0
                || cell.evaluation_sample_count == 0
                || !cell.mean_improvement.is_finite()
                || !unit_interval(cell.positive_transfer_rate)
                || !unit_interval(cell.negative_transfer_rate)
                || cell.positive_transfer_rate + cell.negative_transfer_rate > 1.0 + f64::EPSILON
                || !cell.mean_resource_cost.is_finite()
                || cell.mean_resource_cost < 0.0
                || cell
                    .standard_error
                    .is_some_and(|value| !value.is_finite() || value < 0.0)
            {
                return Err(BenchmarkError::InvalidTransferMatrix);
            }
            previous_pair = Some(pair);
        }
        Ok(())
    }

    pub fn cell(
        &self,
        source_environment_id: &str,
        target_environment_id: &str,
    ) -> Option<&TransferMatrixCell> {
        self.cells.iter().find(|cell| {
            cell.source_environment_id == source_environment_id
                && cell.target_environment_id == target_environment_id
        })
    }

    /// Finds directed pairs with a sufficiently high observed negative-case rate.
    ///
    /// A diagnosis is a benchmark warning, not proof that transfer caused the
    /// degradation. Small sample groups are excluded by the caller's minimum.
    pub fn diagnose_negative_transfer(
        &self,
        policy: NegativeTransferPolicy,
    ) -> Result<Vec<NegativeTransferDiagnosis>, BenchmarkError> {
        self.validate()?;
        policy.validate()?;
        Ok(self
            .cells
            .iter()
            .filter(|cell| {
                cell.case_count >= policy.minimum_cases
                    && cell.negative_transfer_rate >= policy.minimum_negative_rate
            })
            .map(|cell| NegativeTransferDiagnosis {
                source_environment_id: cell.source_environment_id.clone(),
                target_environment_id: cell.target_environment_id.clone(),
                case_count: cell.case_count,
                negative_transfer_rate: cell.negative_transfer_rate,
                mean_improvement: cell.mean_improvement,
                mean_improvement_is_negative: cell.mean_improvement < 0.0,
            })
            .collect())
    }

    pub fn to_artifact_value(&self) -> DataValue {
        DataValue::object([
            ("artifact_version".to_owned(), DataValue::Integer(1)),
            (
                "metric_id".to_owned(),
                DataValue::Text(self.metric_id.clone()),
            ),
            (
                "direction".to_owned(),
                DataValue::Text(direction_name(self.direction).to_owned()),
            ),
            (
                "environment_ids".to_owned(),
                DataValue::Sequence(
                    self.environment_ids
                        .iter()
                        .cloned()
                        .map(DataValue::Text)
                        .collect(),
                ),
            ),
            (
                "cells".to_owned(),
                DataValue::Sequence(
                    self.cells
                        .iter()
                        .map(|cell| {
                            DataValue::object([
                                (
                                    "source".to_owned(),
                                    DataValue::Text(cell.source_environment_id.clone()),
                                ),
                                (
                                    "target".to_owned(),
                                    DataValue::Text(cell.target_environment_id.clone()),
                                ),
                                (
                                    "case_count".to_owned(),
                                    DataValue::Text(cell.case_count.to_string()),
                                ),
                                (
                                    "evaluation_sample_count".to_owned(),
                                    DataValue::Text(cell.evaluation_sample_count.to_string()),
                                ),
                                (
                                    "mean_improvement".to_owned(),
                                    DataValue::Number(cell.mean_improvement),
                                ),
                                (
                                    "positive_transfer_rate".to_owned(),
                                    DataValue::Number(cell.positive_transfer_rate),
                                ),
                                (
                                    "negative_transfer_rate".to_owned(),
                                    DataValue::Number(cell.negative_transfer_rate),
                                ),
                                (
                                    "mean_resource_cost".to_owned(),
                                    DataValue::Number(cell.mean_resource_cost),
                                ),
                                (
                                    "standard_error".to_owned(),
                                    cell.standard_error
                                        .map(DataValue::Number)
                                        .unwrap_or(DataValue::Null),
                                ),
                            ])
                        })
                        .collect(),
                ),
            ),
        ])
    }

    pub fn from_artifact_value(value: &DataValue) -> Result<Self, BenchmarkError> {
        let fields = value
            .as_object()
            .ok_or(BenchmarkError::InvalidTransferMatrix)?;
        if fields.len() != 5 || fields.get("artifact_version") != Some(&DataValue::Integer(1)) {
            return Err(BenchmarkError::InvalidTransferMatrix);
        }
        let text = |object: &BTreeMap<String, DataValue>, name: &str| match object.get(name) {
            Some(DataValue::Text(value)) => Ok(value.clone()),
            _ => Err(BenchmarkError::InvalidTransferMatrix),
        };
        let number = |object: &BTreeMap<String, DataValue>, name: &str| {
            object
                .get(name)
                .and_then(DataValue::as_f64)
                .filter(|value| value.is_finite())
                .ok_or(BenchmarkError::InvalidTransferMatrix)
        };
        let direction = match text(fields, "direction")?.as_str() {
            "higher" => ScoreDirection::HigherIsBetter,
            "lower" => ScoreDirection::LowerIsBetter,
            _ => return Err(BenchmarkError::InvalidTransferMatrix),
        };
        let environment_ids = match fields.get("environment_ids") {
            Some(DataValue::Sequence(values)) => values
                .iter()
                .map(|value| match value {
                    DataValue::Text(value) => Ok(value.clone()),
                    _ => Err(BenchmarkError::InvalidTransferMatrix),
                })
                .collect::<Result<Vec<_>, _>>()?,
            _ => return Err(BenchmarkError::InvalidTransferMatrix),
        };
        let cells = match fields.get("cells") {
            Some(DataValue::Sequence(values)) => values
                .iter()
                .map(|value| {
                    let cell = value
                        .as_object()
                        .ok_or(BenchmarkError::InvalidTransferMatrix)?;
                    if cell.len() != 9 {
                        return Err(BenchmarkError::InvalidTransferMatrix);
                    }
                    let parse_usize = |name: &str| {
                        text(cell, name)?
                            .parse::<usize>()
                            .map_err(|_| BenchmarkError::InvalidTransferMatrix)
                    };
                    let standard_error = match cell.get("standard_error") {
                        Some(DataValue::Null) => None,
                        Some(DataValue::Number(value)) if value.is_finite() => Some(*value),
                        Some(DataValue::Integer(value)) => Some(*value as f64),
                        _ => return Err(BenchmarkError::InvalidTransferMatrix),
                    };
                    Ok(TransferMatrixCell {
                        source_environment_id: text(cell, "source")?,
                        target_environment_id: text(cell, "target")?,
                        case_count: parse_usize("case_count")?,
                        evaluation_sample_count: parse_usize("evaluation_sample_count")?,
                        mean_improvement: number(cell, "mean_improvement")?,
                        positive_transfer_rate: number(cell, "positive_transfer_rate")?,
                        negative_transfer_rate: number(cell, "negative_transfer_rate")?,
                        mean_resource_cost: number(cell, "mean_resource_cost")?,
                        standard_error,
                    })
                })
                .collect::<Result<Vec<_>, _>>()?,
            _ => return Err(BenchmarkError::InvalidTransferMatrix),
        };
        let matrix = Self {
            metric_id: text(fields, "metric_id")?,
            direction,
            environment_ids,
            cells,
        };
        matrix.validate()?;
        Ok(matrix)
    }
}

fn unit_interval(value: f64) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NegativeTransferPolicy {
    pub minimum_cases: usize,
    pub minimum_negative_rate: f64,
}

impl NegativeTransferPolicy {
    pub fn validate(&self) -> Result<(), BenchmarkError> {
        if self.minimum_cases == 0 || !unit_interval(self.minimum_negative_rate) {
            return Err(BenchmarkError::InvalidNegativeTransferPolicy);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NegativeTransferDiagnosis {
    pub source_environment_id: String,
    pub target_environment_id: String,
    pub case_count: usize,
    pub negative_transfer_rate: f64,
    pub mean_improvement: f64,
    pub mean_improvement_is_negative: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BenchmarkError {
    InvalidEvaluation,
    NotCrossEnvironment,
    DatasetLeakage,
    DuplicateCase,
    InvalidMetric,
    NoMatchingCases,
    InconsistentMetricDirection,
    NumericalOverflow,
    InvalidSerializedState,
    InvalidAdaptationCurve,
    InvalidTransferMatrix,
    InvalidNegativeTransferPolicy,
    InvalidLearningEfficiencyCurve,
    InvalidLearningEfficiencyTarget,
    DuplicateLearningCurve,
    DuplicateLearningSeed,
    InvalidLearningEfficiencyBenchmark,
}

impl std::fmt::Display for BenchmarkError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidEvaluation => write!(formatter, "transfer evaluation is invalid"),
            Self::NotCrossEnvironment => write!(
                formatter,
                "transfer evaluation must use distinct source and target environments"
            ),
            Self::DatasetLeakage => write!(
                formatter,
                "source training and target evaluation datasets must differ"
            ),
            Self::DuplicateCase => write!(formatter, "transfer benchmark case ID is duplicated"),
            Self::InvalidMetric => write!(formatter, "benchmark metric ID is invalid"),
            Self::NoMatchingCases => write!(formatter, "benchmark has no cases for this metric"),
            Self::InconsistentMetricDirection => {
                write!(formatter, "benchmark metric direction is inconsistent")
            }
            Self::NumericalOverflow => write!(formatter, "benchmark aggregate overflowed"),
            Self::InvalidSerializedState => {
                write!(formatter, "serialized transfer benchmark is invalid")
            }
            Self::InvalidAdaptationCurve => {
                write!(formatter, "few-shot transfer adaptation curve is invalid")
            }
            Self::InvalidTransferMatrix => {
                write!(
                    formatter,
                    "serialized or aggregated transfer matrix is invalid"
                )
            }
            Self::InvalidNegativeTransferPolicy => {
                write!(formatter, "negative-transfer diagnosis policy is invalid")
            }
            Self::InvalidLearningEfficiencyCurve => {
                write!(formatter, "learning-efficiency curve is invalid")
            }
            Self::InvalidLearningEfficiencyTarget => {
                write!(
                    formatter,
                    "learning-efficiency target must be finite and non-negative"
                )
            }
            Self::DuplicateLearningCurve => {
                write!(
                    formatter,
                    "learning-efficiency benchmark contains duplicate curve IDs"
                )
            }
            Self::DuplicateLearningSeed => {
                write!(
                    formatter,
                    "learning-efficiency curve contains duplicate random seeds"
                )
            }
            Self::InvalidLearningEfficiencyBenchmark => {
                write!(formatter, "learning-efficiency benchmark is invalid")
            }
        }
    }
}

impl std::error::Error for BenchmarkError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn evaluation(
        case_id: &str,
        source: &str,
        target: &str,
        baseline: f64,
        transferred: f64,
        direction: ScoreDirection,
    ) -> TransferEvaluation {
        TransferEvaluation {
            case_id: case_id.to_owned(),
            source_environment_id: source.to_owned(),
            target_environment_id: target.to_owned(),
            source_training_dataset_id: format!("{source}-train"),
            target_evaluation_dataset_id: format!("{target}-holdout"),
            model_artifact_ref: "model-sha-1".to_owned(),
            metric_id: "prediction-error".to_owned(),
            direction,
            baseline_score: baseline,
            transferred_score: transferred,
            sample_count: 20,
            resource_cost: 4.0,
        }
    }

    #[test]
    fn transfer_summary_reports_gain_win_rate_and_uncertainty() {
        let mut benchmark = TransferBenchmark::default();
        benchmark
            .record(evaluation(
                "case-1",
                "physics",
                "grid",
                0.5,
                0.3,
                ScoreDirection::LowerIsBetter,
            ))
            .expect("case 1");
        benchmark
            .record(evaluation(
                "case-2",
                "workflow",
                "grid",
                0.6,
                0.4,
                ScoreDirection::LowerIsBetter,
            ))
            .expect("case 2");
        benchmark
            .record(evaluation(
                "case-3",
                "physics",
                "robotics",
                0.4,
                0.5,
                ScoreDirection::LowerIsBetter,
            ))
            .expect("case 3");
        let summary = benchmark.summarize("prediction-error").expect("summary");
        assert_eq!(summary.case_count, 3);
        assert_eq!(summary.total_evaluation_samples, 60);
        assert!((summary.mean_improvement - 0.1).abs() < 1e-12);
        assert!((summary.positive_transfer_rate - 2.0 / 3.0).abs() < 1e-12);
        assert!(summary.standard_error.is_some());
    }

    #[test]
    fn rejects_same_environment_or_reused_dataset() {
        let mut benchmark = TransferBenchmark::default();
        assert_eq!(
            benchmark.record(evaluation(
                "same",
                "grid",
                "grid",
                0.2,
                0.1,
                ScoreDirection::LowerIsBetter
            )),
            Err(BenchmarkError::NotCrossEnvironment)
        );
        let mut leaked = evaluation(
            "leak",
            "physics",
            "robotics",
            0.2,
            0.1,
            ScoreDirection::LowerIsBetter,
        );
        leaked.target_evaluation_dataset_id = leaked.source_training_dataset_id.clone();
        assert_eq!(
            benchmark.record(leaked),
            Err(BenchmarkError::DatasetLeakage)
        );
    }

    #[test]
    fn few_shot_transfer_curve_validates_and_measures_area() {
        let curve = FewShotTransferCurve {
            source_environment_id: "physics".to_owned(),
            target_environment_id: "robotics".to_owned(),
            source_training_dataset_id: "physics-train".to_owned(),
            target_evaluation_dataset_id: "robotics-holdout".to_owned(),
            model_artifact_ref: "transferred-model-v1".to_owned(),
            metric_id: "rmse".to_owned(),
            direction: ScoreDirection::LowerIsBetter,
            evaluation_sample_count: 100,
            points: vec![
                TransferAdaptationPoint {
                    adaptation_samples: 1,
                    baseline_score: 1.0,
                    transferred_score: 0.8,
                    resource_cost: 1.0,
                },
                TransferAdaptationPoint {
                    adaptation_samples: 5,
                    baseline_score: 1.0,
                    transferred_score: 0.6,
                    resource_cost: 2.0,
                },
                TransferAdaptationPoint {
                    adaptation_samples: 10,
                    baseline_score: 1.0,
                    transferred_score: 0.5,
                    resource_cost: 3.0,
                },
            ],
        };
        let improvements = curve.improvements().expect("improvements");
        assert_eq!(improvements.len(), 3);
        assert!((improvements[0] - 0.2).abs() < 1e-12);
        assert!((improvements[1] - 0.4).abs() < 1e-12);
        assert!((improvements[2] - 0.5).abs() < 1e-12);
        assert!((curve.area_under_improvement_curve().expect("area") - 3.45).abs() < 1e-12);
        assert_eq!(
            FewShotTransferCurve::from_artifact_value(&curve.to_artifact_value()).expect("restore"),
            curve
        );
    }

    #[test]
    fn few_shot_transfer_curve_rejects_non_monotonic_shots() {
        let curve = FewShotTransferCurve {
            source_environment_id: "source".to_owned(),
            target_environment_id: "target".to_owned(),
            source_training_dataset_id: "train".to_owned(),
            target_evaluation_dataset_id: "holdout".to_owned(),
            model_artifact_ref: "model".to_owned(),
            metric_id: "rmse".to_owned(),
            direction: ScoreDirection::LowerIsBetter,
            evaluation_sample_count: 2,
            points: vec![
                TransferAdaptationPoint {
                    adaptation_samples: 4,
                    baseline_score: 1.0,
                    transferred_score: 0.8,
                    resource_cost: 1.0,
                },
                TransferAdaptationPoint {
                    adaptation_samples: 2,
                    baseline_score: 1.0,
                    transferred_score: 0.7,
                    resource_cost: 1.0,
                },
            ],
        };
        assert_eq!(
            curve.validate(),
            Err(BenchmarkError::InvalidAdaptationCurve)
        );
    }

    #[test]
    fn learning_efficiency_curve_compares_strategies_and_finds_sample_threshold() {
        let curve = LearningEfficiencyCurve {
            curve_id: "active-versus-random-seed-7".to_owned(),
            environment_id: "grid".to_owned(),
            environment_version: "v2".to_owned(),
            task_id: "reach-goal".to_owned(),
            learner_strategy_id: "active-learning".to_owned(),
            reference_strategy_id: "random-exploration".to_owned(),
            learner_artifact_ref: "model-active-v3".to_owned(),
            training_dataset_id: "grid-training-seed-7".to_owned(),
            evaluation_dataset_id: "grid-heldout-seed-7".to_owned(),
            metric_id: "goal-success-rate".to_owned(),
            direction: ScoreDirection::HigherIsBetter,
            seed: 7,
            evaluation_sample_count: 100,
            points: vec![
                LearningEfficiencyPoint {
                    training_samples: 0,
                    learner_score: 0.1,
                    reference_score: 0.1,
                    learner_resource_cost: 0.0,
                    reference_resource_cost: 0.0,
                },
                LearningEfficiencyPoint {
                    training_samples: 10,
                    learner_score: 0.4,
                    reference_score: 0.2,
                    learner_resource_cost: 2.0,
                    reference_resource_cost: 2.0,
                },
                LearningEfficiencyPoint {
                    training_samples: 20,
                    learner_score: 0.7,
                    reference_score: 0.3,
                    learner_resource_cost: 4.0,
                    reference_resource_cost: 4.0,
                },
            ],
        };
        let improvements = curve.improvements().expect("improvements");
        assert_eq!(improvements.len(), 3);
        assert!((improvements[0] - 0.0).abs() < 1e-12);
        assert!((improvements[1] - 0.2).abs() < 1e-12);
        assert!((improvements[2] - 0.4).abs() < 1e-12);
        assert!((curve.area_under_improvement_curve().expect("area") - 4.0).abs() < 1e-12);
        assert_eq!(
            curve
                .samples_to_target_improvement(0.25)
                .expect("threshold"),
            Some(20)
        );
        assert_eq!(
            curve.samples_to_target_improvement(0.5).expect("threshold"),
            None
        );
        assert_eq!(
            LearningEfficiencyCurve::from_artifact_value(&curve.to_artifact_value())
                .expect("restore"),
            curve
        );
    }

    fn learning_curve(
        curve_id: &str,
        seed: u64,
        learner_scores: [f64; 3],
    ) -> LearningEfficiencyCurve {
        LearningEfficiencyCurve {
            curve_id: curve_id.to_owned(),
            environment_id: "grid".to_owned(),
            environment_version: "v1".to_owned(),
            task_id: "reach-goal".to_owned(),
            learner_strategy_id: "active".to_owned(),
            reference_strategy_id: "random".to_owned(),
            learner_artifact_ref: format!("active-model-{seed}"),
            training_dataset_id: format!("train-{seed}"),
            evaluation_dataset_id: format!("holdout-{seed}"),
            metric_id: "success-rate".to_owned(),
            direction: ScoreDirection::HigherIsBetter,
            seed,
            evaluation_sample_count: 100,
            points: [0usize, 10, 20]
                .into_iter()
                .zip(learner_scores)
                .map(
                    |(training_samples, learner_score)| LearningEfficiencyPoint {
                        training_samples,
                        learner_score,
                        reference_score: 0.2,
                        learner_resource_cost: training_samples as f64,
                        reference_resource_cost: training_samples as f64,
                    },
                )
                .collect(),
        }
    }

    #[test]
    fn repeated_seed_benchmark_aggregates_only_comparable_curves() {
        let mut benchmark = LearningEfficiencyBenchmark::default();
        benchmark
            .record(learning_curve("seed-1", 1, [0.2, 0.4, 0.6]))
            .expect("seed 1");
        benchmark
            .record(learning_curve("seed-2", 2, [0.2, 0.5, 0.7]))
            .expect("seed 2");
        assert_eq!(
            benchmark.record(learning_curve("duplicate-seed", 1, [0.2, 0.5, 0.7])),
            Err(BenchmarkError::DuplicateLearningSeed)
        );
        let summaries = benchmark
            .summarize("success-rate", 0.45)
            .expect("summaries");
        assert_eq!(summaries.len(), 1);
        let summary = &summaries[0];
        assert_eq!(summary.seed_count, 2);
        assert_eq!(summary.sample_budgets, vec![0, 10, 20]);
        assert!((summary.mean_improvement_by_budget[0] - 0.0).abs() < 1e-12);
        assert!((summary.mean_improvement_by_budget[1] - 0.25).abs() < 1e-12);
        assert!((summary.mean_improvement_by_budget[2] - 0.45).abs() < 1e-12);
        assert!(summary.standard_error_by_budget[1].is_some());
        assert!((summary.target_reach_rate - 0.5).abs() < 1e-12);
        assert_eq!(summary.mean_samples_to_target, Some(20.0));
        let restored =
            LearningEfficiencyBenchmark::from_artifact_value(&benchmark.to_artifact_value())
                .expect("restore");
        assert_eq!(restored, benchmark);
    }

    #[test]
    fn repeated_seed_benchmark_keeps_different_budgets_in_separate_groups() {
        let mut benchmark = LearningEfficiencyBenchmark::default();
        let mut first = learning_curve("first", 1, [0.2, 0.5, 0.7]);
        let mut second = learning_curve("second", 2, [0.2, 0.5, 0.7]);
        second.points.pop();
        benchmark.record(first.clone()).expect("first");
        benchmark.record(second).expect("second");
        let summaries = benchmark.summarize("success-rate", 0.1).expect("summaries");
        assert_eq!(summaries.len(), 2);
        assert!(summaries.iter().all(|summary| summary.seed_count == 1));
        first.seed = 3;
        first.curve_id = "third".to_owned();
        first.environment_version = "v2".to_owned();
        benchmark.record(first).expect("different group");
    }

    #[test]
    fn learning_efficiency_curve_rejects_leakage_and_invalid_sample_budgets() {
        let mut curve = LearningEfficiencyCurve {
            curve_id: "curve".to_owned(),
            environment_id: "environment".to_owned(),
            environment_version: "v1".to_owned(),
            task_id: "task".to_owned(),
            learner_strategy_id: "learner".to_owned(),
            reference_strategy_id: "random".to_owned(),
            learner_artifact_ref: "model-v1".to_owned(),
            training_dataset_id: "same".to_owned(),
            evaluation_dataset_id: "same".to_owned(),
            metric_id: "rmse".to_owned(),
            direction: ScoreDirection::LowerIsBetter,
            seed: 0,
            evaluation_sample_count: 10,
            points: vec![
                LearningEfficiencyPoint {
                    training_samples: 5,
                    learner_score: 0.9,
                    reference_score: 1.0,
                    learner_resource_cost: 1.0,
                    reference_resource_cost: 1.0,
                },
                LearningEfficiencyPoint {
                    training_samples: 5,
                    learner_score: 0.8,
                    reference_score: 1.0,
                    learner_resource_cost: 2.0,
                    reference_resource_cost: 2.0,
                },
            ],
        };
        assert_eq!(
            curve.validate(),
            Err(BenchmarkError::InvalidLearningEfficiencyCurve)
        );
        curve.training_dataset_id = "train".to_owned();
        curve.evaluation_dataset_id = "holdout".to_owned();
        assert_eq!(
            curve.validate(),
            Err(BenchmarkError::InvalidLearningEfficiencyCurve)
        );
        curve.points[1].training_samples = 10;
        assert_eq!(curve.validate(), Ok(()));
    }

    #[test]
    fn transfer_matrix_groups_directed_pairs_and_flags_negative_transfer() {
        let mut benchmark = TransferBenchmark::default();
        for evaluation in [
            evaluation(
                "p-grid-1",
                "physics",
                "grid",
                1.0,
                0.7,
                ScoreDirection::LowerIsBetter,
            ),
            evaluation(
                "p-grid-2",
                "physics",
                "grid",
                1.0,
                1.2,
                ScoreDirection::LowerIsBetter,
            ),
            evaluation(
                "p-grid-3",
                "physics",
                "grid",
                1.0,
                1.4,
                ScoreDirection::LowerIsBetter,
            ),
            evaluation(
                "w-grid-1",
                "workflow",
                "grid",
                1.0,
                0.8,
                ScoreDirection::LowerIsBetter,
            ),
            evaluation(
                "grid-w-1",
                "grid",
                "workflow",
                1.0,
                0.7,
                ScoreDirection::LowerIsBetter,
            ),
        ] {
            benchmark.record(evaluation).expect("record");
        }
        let matrix =
            TransferMatrix::from_benchmark(&benchmark, "prediction-error").expect("matrix");
        assert_eq!(
            matrix.environment_ids,
            vec![
                "grid".to_owned(),
                "physics".to_owned(),
                "workflow".to_owned()
            ]
        );
        assert_eq!(matrix.cells.len(), 3);
        let physics_to_grid = matrix.cell("physics", "grid").expect("pair");
        assert_eq!(physics_to_grid.case_count, 3);
        assert_eq!(physics_to_grid.evaluation_sample_count, 60);
        assert!((physics_to_grid.negative_transfer_rate - (2.0 / 3.0)).abs() < 1e-12);
        assert!(physics_to_grid.mean_improvement < 0.0);
        assert!(matrix.cell("grid", "physics").is_none());

        let diagnoses = matrix
            .diagnose_negative_transfer(NegativeTransferPolicy {
                minimum_cases: 3,
                minimum_negative_rate: 0.6,
            })
            .expect("diagnoses");
        assert_eq!(diagnoses.len(), 1);
        assert_eq!(diagnoses[0].source_environment_id, "physics");
        assert_eq!(diagnoses[0].target_environment_id, "grid");
        assert!(diagnoses[0].mean_improvement_is_negative);
        assert_eq!(
            TransferMatrix::from_artifact_value(&matrix.to_artifact_value()).expect("restore"),
            matrix
        );
    }

    #[test]
    fn transfer_matrix_rejects_corruption_and_invalid_diagnosis_policy() {
        let mut benchmark = TransferBenchmark::default();
        benchmark
            .record(evaluation(
                "one",
                "source",
                "target",
                0.5,
                0.4,
                ScoreDirection::LowerIsBetter,
            ))
            .expect("record");
        let matrix =
            TransferMatrix::from_benchmark(&benchmark, "prediction-error").expect("matrix");
        assert_eq!(
            matrix.diagnose_negative_transfer(NegativeTransferPolicy {
                minimum_cases: 0,
                minimum_negative_rate: 0.5,
            }),
            Err(BenchmarkError::InvalidNegativeTransferPolicy)
        );
        let mut value = matrix.to_artifact_value();
        let object = match &mut value {
            DataValue::Object(fields) => fields,
            _ => unreachable!(),
        };
        object.insert("unexpected".to_owned(), DataValue::Null);
        assert_eq!(
            TransferMatrix::from_artifact_value(&value),
            Err(BenchmarkError::InvalidTransferMatrix)
        );
    }

    #[test]
    fn benchmark_artifact_round_trips() {
        let mut benchmark = TransferBenchmark::default();
        benchmark
            .record(evaluation(
                "case-1",
                "physics",
                "grid",
                0.5,
                0.3,
                ScoreDirection::LowerIsBetter,
            ))
            .expect("case");
        let restored = TransferBenchmark::from_artifact_value(&benchmark.to_artifact_value())
            .expect("restore");
        assert_eq!(restored, benchmark);
    }
}
}

// ---- module: benchmark_protocol ----
pub mod benchmark_protocol {
//! Executable, paired, multi-seed learning-efficiency benchmark protocols.
//!
//! The runner controls trial ordering, provenance checks, metric consistency,
//! resource accounting, aggregation, and persistence. Actual strategy training
//! and evaluation are delegated to a caller-supplied executor; dataset IDs are
//! declared provenance labels and do not prove physical disjointness.

use crate::benchmark::{
    BenchmarkError, LearningEfficiencyBenchmark, LearningEfficiencyCurve, LearningEfficiencyPoint,
    LearningEfficiencySummary, ScoreDirection,
};
use crate::model_artifact::{ModelArtifactError, ModelArtifactStore};
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BenchmarkSeedPlan {
    pub seed: u64,
    pub training_dataset_id: String,
    pub evaluation_dataset_id: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BenchmarkProtocol {
    pub protocol_id: String,
    pub environment_id: String,
    pub environment_version: String,
    pub task_id: String,
    pub learner_strategy_id: String,
    pub reference_strategy_id: String,
    pub metric_id: String,
    pub direction: ScoreDirection,
    pub evaluation_sample_count: usize,
    /// Strictly increasing sample budgets. A zero-shot budget is supported.
    pub training_budgets: Vec<usize>,
    /// Every seed has its own training and holdout dataset identity.
    pub seeds: Vec<BenchmarkSeedPlan>,
    pub target_improvement: f64,
    pub maximum_total_evaluations: usize,
    pub maximum_total_resource_cost: f64,
    pub benchmark_artifact_ref: String,
}

impl BenchmarkProtocol {
    pub fn validate(&self) -> Result<(), BenchmarkProtocolError> {
        if self.protocol_id.trim().is_empty()
            || self.environment_id.trim().is_empty()
            || self.environment_version.trim().is_empty()
            || self.task_id.trim().is_empty()
            || self.learner_strategy_id.trim().is_empty()
            || self.reference_strategy_id.trim().is_empty()
            || self.learner_strategy_id == self.reference_strategy_id
            || self.metric_id.trim().is_empty()
            || self.evaluation_sample_count == 0
            || self.training_budgets.len() < 2
            || self.seeds.len() < 2
            || !self.target_improvement.is_finite()
            || self.target_improvement < 0.0
            || self.maximum_total_evaluations == 0
            || !self.maximum_total_resource_cost.is_finite()
            || self.maximum_total_resource_cost < 0.0
            || self.benchmark_artifact_ref.trim().is_empty()
        {
            return Err(BenchmarkProtocolError::InvalidProtocol);
        }
        if self
            .training_budgets
            .windows(2)
            .any(|pair| pair[1] <= pair[0])
        {
            return Err(BenchmarkProtocolError::InvalidTrainingBudgets);
        }

        let trial_count = self
            .training_budgets
            .len()
            .checked_mul(self.seeds.len())
            .and_then(|value| value.checked_mul(2))
            .ok_or(BenchmarkProtocolError::EvaluationCountOverflow)?;
        if trial_count > self.maximum_total_evaluations {
            return Err(BenchmarkProtocolError::EvaluationBudgetExceeded {
                required: trial_count,
                maximum: self.maximum_total_evaluations,
            });
        }

        let mut seeds = BTreeSet::new();
        let mut training_datasets = BTreeSet::new();
        let mut evaluation_datasets = BTreeSet::new();
        for seed in &self.seeds {
            if seed.training_dataset_id.trim().is_empty()
                || seed.evaluation_dataset_id.trim().is_empty()
            {
                return Err(BenchmarkProtocolError::InvalidDatasetIdentity);
            }
            if !seeds.insert(seed.seed) {
                return Err(BenchmarkProtocolError::DuplicateSeed);
            }
            if seed.training_dataset_id == seed.evaluation_dataset_id {
                return Err(BenchmarkProtocolError::DatasetLeakage);
            }
            if !training_datasets.insert(seed.training_dataset_id.as_str()) {
                return Err(BenchmarkProtocolError::DuplicateTrainingDataset);
            }
            if !evaluation_datasets.insert(seed.evaluation_dataset_id.as_str()) {
                return Err(BenchmarkProtocolError::DuplicateEvaluationDataset);
            }
            if training_datasets.contains(seed.evaluation_dataset_id.as_str())
                || evaluation_datasets.contains(seed.training_dataset_id.as_str())
            {
                return Err(BenchmarkProtocolError::DatasetLeakage);
            }
        }
        Ok(())
    }

    pub fn expected_trial_count(&self) -> Result<usize, BenchmarkProtocolError> {
        self.training_budgets
            .len()
            .checked_mul(self.seeds.len())
            .and_then(|value| value.checked_mul(2))
            .ok_or(BenchmarkProtocolError::EvaluationCountOverflow)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchmarkStrategyRole {
    Learner,
    Reference,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BenchmarkTrialRequest<'a> {
    pub protocol_id: &'a str,
    pub environment_id: &'a str,
    pub environment_version: &'a str,
    pub task_id: &'a str,
    pub strategy_id: &'a str,
    pub role: BenchmarkStrategyRole,
    pub metric_id: &'a str,
    pub direction: ScoreDirection,
    pub seed: u64,
    pub training_samples: usize,
    pub training_dataset_id: &'a str,
    pub evaluation_dataset_id: &'a str,
    pub evaluation_sample_count: usize,
}

/// Evidence returned by one isolated strategy evaluation.
///
/// The executor must echo the requested identity and provenance. The runner
/// checks those declarations, but cannot prove that an executor actually used
/// the declared dataset or random seed.
#[derive(Clone, Debug, PartialEq)]
pub struct BenchmarkTrialResult {
    pub environment_id: String,
    pub task_id: String,
    pub strategy_id: String,
    pub metric_id: String,
    pub direction: ScoreDirection,
    pub seed: u64,
    pub training_samples: usize,
    pub training_dataset_id: String,
    pub evaluation_dataset_id: String,
    pub evaluation_sample_count: usize,
    pub score: f64,
    pub resource_cost: f64,
    /// Required for learner trials; ignored for reference trials.
    pub model_artifact_ref: Option<String>,
}

pub trait BenchmarkProtocolExecutor {
    fn evaluate(
        &mut self,
        request: BenchmarkTrialRequest<'_>,
    ) -> Result<BenchmarkTrialResult, String>;
}

#[derive(Clone, Debug, PartialEq)]
pub struct BenchmarkTrialRecord {
    pub role: BenchmarkStrategyRole,
    pub seed: u64,
    pub training_samples: usize,
    pub strategy_id: String,
    pub score: f64,
    pub resource_cost: f64,
    pub model_artifact_ref: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BenchmarkProtocolReport {
    pub protocol_id: String,
    pub artifact_ref: String,
    pub trial_count: usize,
    pub total_resource_cost: f64,
    pub benchmark: LearningEfficiencyBenchmark,
    pub summaries: Vec<LearningEfficiencySummary>,
    pub trials: Vec<BenchmarkTrialRecord>,
}

pub fn run_benchmark_protocol<E: BenchmarkProtocolExecutor>(
    protocol: &BenchmarkProtocol,
    executor: &mut E,
    artifact_store: &mut ModelArtifactStore,
) -> Result<BenchmarkProtocolReport, BenchmarkProtocolError> {
    protocol.validate()?;
    if artifact_store
        .get(&protocol.benchmark_artifact_ref)
        .is_some()
    {
        return Err(BenchmarkProtocolError::ArtifactReferenceAlreadyExists);
    }

    let mut benchmark = LearningEfficiencyBenchmark::default();
    let mut trials = Vec::with_capacity(protocol.expected_trial_count()?);
    let mut total_resource_cost = 0.0;

    for seed_plan in &protocol.seeds {
        let mut points = Vec::with_capacity(protocol.training_budgets.len());
        let mut learner_artifact_ref = None;
        for &training_samples in &protocol.training_budgets {
            let learner = evaluate_one(
                protocol,
                seed_plan,
                training_samples,
                BenchmarkStrategyRole::Learner,
                &protocol.learner_strategy_id,
                executor,
            )?;
            let reference = evaluate_one(
                protocol,
                seed_plan,
                training_samples,
                BenchmarkStrategyRole::Reference,
                &protocol.reference_strategy_id,
                executor,
            )?;
            total_resource_cost += learner.resource_cost + reference.resource_cost;
            if !total_resource_cost.is_finite() {
                return Err(BenchmarkProtocolError::NumericalOverflow);
            }
            if total_resource_cost > protocol.maximum_total_resource_cost {
                return Err(BenchmarkProtocolError::ResourceBudgetExceeded {
                    observed: total_resource_cost,
                    maximum: protocol.maximum_total_resource_cost,
                });
            }

            if training_samples
                == *protocol
                    .training_budgets
                    .last()
                    .ok_or(BenchmarkProtocolError::InvalidTrainingBudgets)?
            {
                learner_artifact_ref = learner.model_artifact_ref.clone();
            }
            points.push(LearningEfficiencyPoint {
                training_samples,
                learner_score: learner.score,
                reference_score: reference.score,
                learner_resource_cost: learner.resource_cost,
                reference_resource_cost: reference.resource_cost,
            });
            trials.push(BenchmarkTrialRecord {
                role: BenchmarkStrategyRole::Learner,
                seed: seed_plan.seed,
                training_samples,
                strategy_id: protocol.learner_strategy_id.clone(),
                score: learner.score,
                resource_cost: learner.resource_cost,
                model_artifact_ref: learner.model_artifact_ref,
            });
            trials.push(BenchmarkTrialRecord {
                role: BenchmarkStrategyRole::Reference,
                seed: seed_plan.seed,
                training_samples,
                strategy_id: protocol.reference_strategy_id.clone(),
                score: reference.score,
                resource_cost: reference.resource_cost,
                model_artifact_ref: reference.model_artifact_ref,
            });
        }

        let curve = LearningEfficiencyCurve {
            curve_id: format!("{}-seed-{}", protocol.protocol_id, seed_plan.seed),
            environment_id: protocol.environment_id.clone(),
            environment_version: protocol.environment_version.clone(),
            task_id: protocol.task_id.clone(),
            learner_strategy_id: protocol.learner_strategy_id.clone(),
            reference_strategy_id: protocol.reference_strategy_id.clone(),
            learner_artifact_ref: learner_artifact_ref
                .ok_or(BenchmarkProtocolError::MissingLearnerArtifact)?,
            training_dataset_id: seed_plan.training_dataset_id.clone(),
            evaluation_dataset_id: seed_plan.evaluation_dataset_id.clone(),
            metric_id: protocol.metric_id.clone(),
            direction: protocol.direction,
            seed: seed_plan.seed,
            evaluation_sample_count: protocol.evaluation_sample_count,
            points,
        };
        benchmark
            .record(curve)
            .map_err(BenchmarkProtocolError::Benchmark)?;
    }

    let summaries = benchmark
        .summarize(&protocol.metric_id, protocol.target_improvement)
        .map_err(BenchmarkProtocolError::Benchmark)?;
    artifact_store
        .put_learning_efficiency_benchmark(&protocol.benchmark_artifact_ref, &benchmark)
        .map_err(BenchmarkProtocolError::Artifact)?;

    Ok(BenchmarkProtocolReport {
        protocol_id: protocol.protocol_id.clone(),
        artifact_ref: protocol.benchmark_artifact_ref.clone(),
        trial_count: trials.len(),
        total_resource_cost,
        benchmark,
        summaries,
        trials,
    })
}

fn evaluate_one<E: BenchmarkProtocolExecutor>(
    protocol: &BenchmarkProtocol,
    seed_plan: &BenchmarkSeedPlan,
    training_samples: usize,
    role: BenchmarkStrategyRole,
    strategy_id: &str,
    executor: &mut E,
) -> Result<BenchmarkTrialResult, BenchmarkProtocolError> {
    let request = BenchmarkTrialRequest {
        protocol_id: &protocol.protocol_id,
        environment_id: &protocol.environment_id,
        environment_version: &protocol.environment_version,
        task_id: &protocol.task_id,
        strategy_id,
        role,
        metric_id: &protocol.metric_id,
        direction: protocol.direction,
        seed: seed_plan.seed,
        training_samples,
        training_dataset_id: &seed_plan.training_dataset_id,
        evaluation_dataset_id: &seed_plan.evaluation_dataset_id,
        evaluation_sample_count: protocol.evaluation_sample_count,
    };
    let result =
        executor
            .evaluate(request)
            .map_err(|message| BenchmarkProtocolError::EvaluationFailed {
                strategy_id: strategy_id.to_owned(),
                seed: seed_plan.seed,
                training_samples,
                message,
            })?;
    if result.environment_id != protocol.environment_id
        || result.task_id != protocol.task_id
        || result.strategy_id != strategy_id
        || result.metric_id != protocol.metric_id
        || result.direction != protocol.direction
        || result.seed != seed_plan.seed
        || result.training_samples != training_samples
        || result.training_dataset_id != seed_plan.training_dataset_id
        || result.evaluation_dataset_id != seed_plan.evaluation_dataset_id
        || result.evaluation_sample_count != protocol.evaluation_sample_count
        || !result.score.is_finite()
        || !result.resource_cost.is_finite()
        || result.resource_cost < 0.0
    {
        return Err(BenchmarkProtocolError::ProvenanceMismatch {
            strategy_id: strategy_id.to_owned(),
            seed: seed_plan.seed,
            training_samples,
        });
    }
    if role == BenchmarkStrategyRole::Learner
        && result
            .model_artifact_ref
            .as_deref()
            .map_or(true, |reference| reference.trim().is_empty())
    {
        return Err(BenchmarkProtocolError::MissingLearnerArtifact);
    }
    Ok(result)
}

#[derive(Debug)]
pub enum BenchmarkProtocolError {
    InvalidProtocol,
    InvalidTrainingBudgets,
    EvaluationCountOverflow,
    EvaluationBudgetExceeded {
        required: usize,
        maximum: usize,
    },
    ResourceBudgetExceeded {
        observed: f64,
        maximum: f64,
    },
    InvalidDatasetIdentity,
    DuplicateSeed,
    DuplicateTrainingDataset,
    DuplicateEvaluationDataset,
    DatasetLeakage,
    ArtifactReferenceAlreadyExists,
    MissingLearnerArtifact,
    EvaluationFailed {
        strategy_id: String,
        seed: u64,
        training_samples: usize,
        message: String,
    },
    ProvenanceMismatch {
        strategy_id: String,
        seed: u64,
        training_samples: usize,
    },
    NumericalOverflow,
    Benchmark(BenchmarkError),
    Artifact(ModelArtifactError),
}

impl From<BenchmarkError> for BenchmarkProtocolError {
    fn from(error: BenchmarkError) -> Self {
        Self::Benchmark(error)
    }
}

impl std::fmt::Display for BenchmarkProtocolError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidProtocol => write!(formatter, "benchmark protocol is invalid"),
            Self::InvalidTrainingBudgets => write!(formatter, "training budgets must contain at least two strictly increasing sample counts"),
            Self::EvaluationCountOverflow => write!(formatter, "benchmark evaluation count overflowed"),
            Self::EvaluationBudgetExceeded { required, maximum } => write!(formatter, "benchmark requires {required} evaluations, exceeding the configured limit {maximum}"),
            Self::ResourceBudgetExceeded { observed, maximum } => write!(formatter, "benchmark resource cost {observed} exceeds the configured limit {maximum}"),
            Self::InvalidDatasetIdentity => write!(formatter, "benchmark dataset identity must not be empty"),
            Self::DuplicateSeed => write!(formatter, "benchmark seed is duplicated"),
            Self::DuplicateTrainingDataset => write!(formatter, "training dataset identity is reused across seeds"),
            Self::DuplicateEvaluationDataset => write!(formatter, "evaluation dataset identity is reused across seeds"),
            Self::DatasetLeakage => write!(formatter, "training and evaluation dataset identities overlap"),
            Self::ArtifactReferenceAlreadyExists => write!(formatter, "benchmark artifact reference is already in use"),
            Self::MissingLearnerArtifact => write!(formatter, "learner trial did not return an artifact reference"),
            Self::EvaluationFailed { strategy_id, seed, training_samples, message } => write!(formatter, "benchmark evaluation failed for {strategy_id}, seed {seed}, budget {training_samples}: {message}"),
            Self::ProvenanceMismatch { strategy_id, seed, training_samples } => write!(formatter, "benchmark executor returned incompatible provenance for {strategy_id}, seed {seed}, budget {training_samples}"),
            Self::NumericalOverflow => write!(formatter, "benchmark resource aggregation overflowed"),
            Self::Benchmark(error) => write!(formatter, "learning-efficiency benchmark failed: {error}"),
            Self::Artifact(error) => write!(formatter, "benchmark artifact persistence failed: {error}"),
        }
    }
}

impl std::error::Error for BenchmarkProtocolError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_artifact::ModelArtifactStore;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_PATH: AtomicU64 = AtomicU64::new(0);

    fn path(label: &str) -> std::path::PathBuf {
        let id = NEXT_PATH.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "5413-benchmark-protocol-{}-{label}-{id}.bin",
            std::process::id()
        ))
    }

    fn protocol() -> BenchmarkProtocol {
        BenchmarkProtocol {
            protocol_id: "active-vs-random-grid".to_owned(),
            environment_id: "grid".to_owned(),
            environment_version: "v3".to_owned(),
            task_id: "reach-goal".to_owned(),
            learner_strategy_id: "active-learning".to_owned(),
            reference_strategy_id: "random-exploration".to_owned(),
            metric_id: "success-rate".to_owned(),
            direction: ScoreDirection::HigherIsBetter,
            evaluation_sample_count: 100,
            training_budgets: vec![0, 10, 20],
            seeds: vec![
                BenchmarkSeedPlan {
                    seed: 7,
                    training_dataset_id: "grid-train-7".to_owned(),
                    evaluation_dataset_id: "grid-holdout-7".to_owned(),
                },
                BenchmarkSeedPlan {
                    seed: 9,
                    training_dataset_id: "grid-train-9".to_owned(),
                    evaluation_dataset_id: "grid-holdout-9".to_owned(),
                },
            ],
            target_improvement: 0.15,
            maximum_total_evaluations: 12,
            maximum_total_resource_cost: 100.0,
            benchmark_artifact_ref: "benchmarks/grid/active-vs-random/v1".to_owned(),
        }
    }

    struct DeterministicExecutor {
        calls: usize,
        mismatch_evaluation: bool,
    }

    impl BenchmarkProtocolExecutor for DeterministicExecutor {
        fn evaluate(
            &mut self,
            request: BenchmarkTrialRequest<'_>,
        ) -> Result<BenchmarkTrialResult, String> {
            self.calls += 1;
            let is_learner = request.role == BenchmarkStrategyRole::Learner;
            let score = if is_learner {
                0.2 + request.training_samples as f64 / 100.0
            } else {
                0.1
            };
            Ok(BenchmarkTrialResult {
                environment_id: request.environment_id.to_owned(),
                task_id: request.task_id.to_owned(),
                strategy_id: request.strategy_id.to_owned(),
                metric_id: request.metric_id.to_owned(),
                direction: request.direction,
                seed: request.seed,
                training_samples: request.training_samples,
                training_dataset_id: request.training_dataset_id.to_owned(),
                evaluation_dataset_id: if self.mismatch_evaluation {
                    "wrong-holdout".to_owned()
                } else {
                    request.evaluation_dataset_id.to_owned()
                },
                evaluation_sample_count: request.evaluation_sample_count,
                score,
                resource_cost: 1.0,
                model_artifact_ref: is_learner.then(|| {
                    format!(
                        "models/{}-seed-{}-samples-{}",
                        request.strategy_id, request.seed, request.training_samples
                    )
                }),
            })
        }
    }

    #[test]
    fn executes_paired_multiseed_protocol_and_persists_aggregate_artifact() {
        let path = path("store");
        let mut store = ModelArtifactStore::open(&path).expect("artifact store");
        let protocol = protocol();
        let mut executor = DeterministicExecutor {
            calls: 0,
            mismatch_evaluation: false,
        };
        let report =
            run_benchmark_protocol(&protocol, &mut executor, &mut store).expect("protocol");
        assert_eq!(executor.calls, 12);
        assert_eq!(report.trial_count, 12);
        assert_eq!(report.benchmark.len(), 2);
        assert_eq!(report.summaries.len(), 1);
        assert_eq!(report.summaries[0].seed_count, 2);
        assert_eq!(report.summaries[0].sample_budgets, vec![0, 10, 20]);
        assert_eq!(report.total_resource_cost, 12.0);
        let restored = store
            .load_learning_efficiency_benchmark(&protocol.benchmark_artifact_ref)
            .expect("restore");
        assert_eq!(restored, report.benchmark);
        drop(store);
        std::fs::remove_file(path).expect("cleanup");
    }

    #[test]
    fn rejects_protocol_budget_and_dataset_reuse_before_invoking_executor() {
        let mut invalid = protocol();
        invalid.maximum_total_evaluations = 11;
        let path = path("budget");
        let mut store = ModelArtifactStore::open(&path).expect("store");
        let mut executor = DeterministicExecutor {
            calls: 0,
            mismatch_evaluation: false,
        };
        assert!(matches!(
            run_benchmark_protocol(&invalid, &mut executor, &mut store),
            Err(BenchmarkProtocolError::EvaluationBudgetExceeded { .. })
        ));
        assert_eq!(executor.calls, 0);

        let mut invalid = protocol();
        invalid.seeds[1].training_dataset_id = invalid.seeds[0].training_dataset_id.clone();
        assert!(matches!(
            run_benchmark_protocol(&invalid, &mut executor, &mut store),
            Err(BenchmarkProtocolError::DuplicateTrainingDataset)
        ));
        assert_eq!(executor.calls, 0);
        drop(store);
        std::fs::remove_file(path).expect("cleanup");
    }

    #[test]
    fn rejects_executor_provenance_mismatch_without_persisting_partial_benchmark() {
        let path = path("provenance");
        let mut store = ModelArtifactStore::open(&path).expect("store");
        let protocol = protocol();
        let mut executor = DeterministicExecutor {
            calls: 0,
            mismatch_evaluation: true,
        };
        assert!(matches!(
            run_benchmark_protocol(&protocol, &mut executor, &mut store),
            Err(BenchmarkProtocolError::ProvenanceMismatch { .. })
        ));
        assert_eq!(executor.calls, 1);
        assert!(store.get(&protocol.benchmark_artifact_ref).is_none());
        drop(store);
        std::fs::remove_file(path).expect("cleanup");
    }

    #[test]
    fn enforces_total_resource_cost_as_trials_complete() {
        let path = path("resource");
        let mut store = ModelArtifactStore::open(&path).expect("store");
        let mut protocol = protocol();
        protocol.maximum_total_resource_cost = 2.0;
        let mut executor = DeterministicExecutor {
            calls: 0,
            mismatch_evaluation: false,
        };
        assert!(matches!(
            run_benchmark_protocol(&protocol, &mut executor, &mut store),
            Err(BenchmarkProtocolError::ResourceBudgetExceeded { .. })
        ));
        assert!(store.get(&protocol.benchmark_artifact_ref).is_none());
        drop(store);
        std::fs::remove_file(path).expect("cleanup");
    }
}
}

// ---- module: calibration ----
pub mod calibration {
//! Split-conformal calibration for per-field predictive intervals.
//!
//! Calibration uses held-out absolute residuals and a finite-sample order
//! statistic. Marginal coverage relies on exchangeability between calibration
//! and future examples; dataset IDs are provenance labels, not proof of
//! independence. The intervals are per-field, not simultaneous across fields.

use crate::learning::TransitionSample;
use crate::value::DataValue;
use crate::world_model::{ModelIdentity, ModelPrediction, PredictiveModel};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq)]
pub struct FieldCalibration {
    pub calibration_samples: usize,
    pub absolute_error_quantile: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PredictionInterval {
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub target_coverage: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedPrediction {
    pub prediction: ModelPrediction,
    pub intervals: BTreeMap<String, PredictionInterval>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConformalCalibrator {
    pub model_identity: ModelIdentity,
    pub training_dataset_id: String,
    pub calibration_dataset_id: String,
    pub target_coverage: f64,
    pub fields: BTreeMap<String, FieldCalibration>,
}

impl ConformalCalibrator {
    /// Fits per-field absolute-residual quantiles using an independent calibration split.
    ///
    /// For each field, the quantile rank is ceil((n + 1) * coverage), as in
    /// split conformal prediction. Fields with too few residuals are rejected
    /// rather than assigned an infinite or misleading interval.
    pub fn fit(
        model: &dyn PredictiveModel,
        calibration_dataset_id: &str,
        samples: &[TransitionSample],
        target_coverage: f64,
    ) -> Result<Self, ConformalCalibrationError> {
        if calibration_dataset_id.trim().is_empty() {
            return Err(ConformalCalibrationError::InvalidDatasetId);
        }
        if !target_coverage.is_finite() || !(0.0..1.0).contains(&target_coverage) {
            return Err(ConformalCalibrationError::InvalidCoverage);
        }
        if samples.is_empty() {
            return Err(ConformalCalibrationError::NoCalibrationSamples);
        }
        let training_dataset_id = model
            .training_dataset_id()
            .filter(|id| !id.trim().is_empty())
            .ok_or(ConformalCalibrationError::ModelNotFitted)?
            .to_owned();
        if training_dataset_id == calibration_dataset_id {
            return Err(ConformalCalibrationError::DatasetLeakage);
        }

        let mut residuals: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for sample in samples {
            sample
                .before
                .validate_finite()
                .map_err(|_| ConformalCalibrationError::NonFiniteCalibrationData)?;
            sample
                .after
                .validate_finite()
                .map_err(|_| ConformalCalibrationError::NonFiniteCalibrationData)?;
            let prediction = model
                .predict(&sample.action_id, &sample.before)
                .map_err(|error| ConformalCalibrationError::PredictionFailed(error.to_string()))?;
            let observed = sample
                .after
                .as_object()
                .ok_or(ConformalCalibrationError::ExpectedObjectState)?;
            for (field, estimate) in &prediction.fields {
                let Some(actual) = observed.get(field).and_then(DataValue::as_f64) else {
                    continue;
                };
                let residual = (actual - estimate.mean).abs();
                if !residual.is_finite() {
                    return Err(ConformalCalibrationError::NumericalOverflow);
                }
                residuals.entry(field.clone()).or_default().push(residual);
            }
        }
        if residuals.is_empty() {
            return Err(ConformalCalibrationError::NoCalibratableFields);
        }

        let mut fields = BTreeMap::new();
        for (field, mut scores) in residuals {
            let required = minimum_sample_count(target_coverage)?;
            if scores.len() < required {
                return Err(ConformalCalibrationError::InsufficientFieldSamples {
                    field,
                    required,
                    actual: scores.len(),
                });
            }
            scores.sort_by(f64::total_cmp);
            let rank = ((scores.len() as f64 + 1.0) * target_coverage).ceil() as usize;
            if rank == 0 || rank > scores.len() {
                return Err(ConformalCalibrationError::InvalidQuantileRank);
            }
            let absolute_error_quantile = scores[rank - 1];
            if !absolute_error_quantile.is_finite() {
                return Err(ConformalCalibrationError::NumericalOverflow);
            }
            fields.insert(
                field,
                FieldCalibration {
                    calibration_samples: scores.len(),
                    absolute_error_quantile,
                },
            );
        }

        Ok(Self {
            model_identity: model.identity().clone(),
            training_dataset_id,
            calibration_dataset_id: calibration_dataset_id.to_owned(),
            target_coverage,
            fields,
        })
    }

    /// Predicts and attaches marginal per-field conformal intervals.
    pub fn predict(
        &self,
        model: &dyn PredictiveModel,
        action_id: &str,
        current_state: &DataValue,
    ) -> Result<CalibratedPrediction, ConformalCalibrationError> {
        self.validate()?;
        if model.identity() != &self.model_identity
            || model.training_dataset_id() != Some(self.training_dataset_id.as_str())
        {
            return Err(ConformalCalibrationError::ModelIdentityMismatch);
        }
        let prediction = model
            .predict(action_id, current_state)
            .map_err(|error| ConformalCalibrationError::PredictionFailed(error.to_string()))?;
        let mut intervals = BTreeMap::new();
        for (field, estimate) in &prediction.fields {
            let calibration = self
                .fields
                .get(field)
                .ok_or_else(|| ConformalCalibrationError::MissingFieldCalibration(field.clone()))?;
            let lower_bound = estimate.mean - calibration.absolute_error_quantile;
            let upper_bound = estimate.mean + calibration.absolute_error_quantile;
            if !lower_bound.is_finite() || !upper_bound.is_finite() {
                return Err(ConformalCalibrationError::NumericalOverflow);
            }
            intervals.insert(
                field.clone(),
                PredictionInterval {
                    lower_bound,
                    upper_bound,
                    target_coverage: self.target_coverage,
                },
            );
        }
        if intervals.is_empty() {
            return Err(ConformalCalibrationError::NoCalibratableFields);
        }
        Ok(CalibratedPrediction {
            prediction,
            intervals,
        })
    }

    pub fn validate(&self) -> Result<(), ConformalCalibrationError> {
        if self.model_identity.id.trim().is_empty()
            || self.model_identity.version == 0
            || self.training_dataset_id.trim().is_empty()
            || self.calibration_dataset_id.trim().is_empty()
            || self.training_dataset_id == self.calibration_dataset_id
            || !self.target_coverage.is_finite()
            || !(0.0..1.0).contains(&self.target_coverage)
            || self.fields.is_empty()
        {
            return Err(ConformalCalibrationError::InvalidArtifact);
        }
        let required = minimum_sample_count(self.target_coverage)
            .map_err(|_| ConformalCalibrationError::InvalidArtifact)?;
        for (field, calibration) in &self.fields {
            if field.trim().is_empty()
                || calibration.calibration_samples < required
                || !calibration.absolute_error_quantile.is_finite()
                || calibration.absolute_error_quantile < 0.0
            {
                return Err(ConformalCalibrationError::InvalidArtifact);
            }
        }
        Ok(())
    }

    pub fn to_artifact_value(&self) -> DataValue {
        let fields = DataValue::Object(
            self.fields
                .iter()
                .map(|(name, calibration)| {
                    (
                        name.clone(),
                        DataValue::object([
                            (
                                "calibration_samples".to_owned(),
                                DataValue::Text(calibration.calibration_samples.to_string()),
                            ),
                            (
                                "absolute_error_quantile".to_owned(),
                                DataValue::Number(calibration.absolute_error_quantile),
                            ),
                        ]),
                    )
                })
                .collect(),
        );
        DataValue::object([
            ("artifact_version".to_owned(), DataValue::Integer(1)),
            (
                "model_id".to_owned(),
                DataValue::Text(self.model_identity.id.clone()),
            ),
            (
                "model_version".to_owned(),
                DataValue::Text(self.model_identity.version.to_string()),
            ),
            (
                "training_dataset_id".to_owned(),
                DataValue::Text(self.training_dataset_id.clone()),
            ),
            (
                "calibration_dataset_id".to_owned(),
                DataValue::Text(self.calibration_dataset_id.clone()),
            ),
            (
                "target_coverage".to_owned(),
                DataValue::Number(self.target_coverage),
            ),
            ("fields".to_owned(), fields),
        ])
    }

    pub fn from_artifact_value(value: &DataValue) -> Result<Self, ConformalCalibrationError> {
        let object = value
            .as_object()
            .ok_or(ConformalCalibrationError::InvalidArtifact)?;
        if object.len() != 7 || object.get("artifact_version") != Some(&DataValue::Integer(1)) {
            return Err(ConformalCalibrationError::InvalidArtifact);
        }
        let text = |name: &str| match object.get(name) {
            Some(DataValue::Text(value)) => Ok(value.clone()),
            _ => Err(ConformalCalibrationError::InvalidArtifact),
        };
        let model_version = text("model_version")?
            .parse()
            .map_err(|_| ConformalCalibrationError::InvalidArtifact)?;
        let target_coverage = object
            .get("target_coverage")
            .and_then(DataValue::as_f64)
            .filter(|value| value.is_finite())
            .ok_or(ConformalCalibrationError::InvalidArtifact)?;
        let encoded_fields = object
            .get("fields")
            .and_then(DataValue::as_object)
            .ok_or(ConformalCalibrationError::InvalidArtifact)?;
        let mut fields = BTreeMap::new();
        for (name, value) in encoded_fields {
            let field = value
                .as_object()
                .ok_or(ConformalCalibrationError::InvalidArtifact)?;
            if field.len() != 2 {
                return Err(ConformalCalibrationError::InvalidArtifact);
            }
            let calibration_samples = match field.get("calibration_samples") {
                Some(DataValue::Text(value)) => value
                    .parse()
                    .map_err(|_| ConformalCalibrationError::InvalidArtifact)?,
                _ => return Err(ConformalCalibrationError::InvalidArtifact),
            };
            let absolute_error_quantile = field
                .get("absolute_error_quantile")
                .and_then(DataValue::as_f64)
                .filter(|value| value.is_finite())
                .ok_or(ConformalCalibrationError::InvalidArtifact)?;
            fields.insert(
                name.clone(),
                FieldCalibration {
                    calibration_samples,
                    absolute_error_quantile,
                },
            );
        }
        let calibrator = Self {
            model_identity: ModelIdentity {
                id: text("model_id")?,
                version: model_version,
            },
            training_dataset_id: text("training_dataset_id")?,
            calibration_dataset_id: text("calibration_dataset_id")?,
            target_coverage,
            fields,
        };
        calibrator.validate()?;
        Ok(calibrator)
    }
}

fn minimum_sample_count(target_coverage: f64) -> Result<usize, ConformalCalibrationError> {
    if !target_coverage.is_finite() || !(0.0..1.0).contains(&target_coverage) {
        return Err(ConformalCalibrationError::InvalidCoverage);
    }
    let required = (target_coverage / (1.0 - target_coverage)).ceil();
    if !required.is_finite() || required > usize::MAX as f64 {
        return Err(ConformalCalibrationError::InvalidCoverage);
    }
    Ok((required as usize).max(1))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConformalCalibrationError {
    InvalidDatasetId,
    InvalidCoverage,
    NoCalibrationSamples,
    ModelNotFitted,
    DatasetLeakage,
    NonFiniteCalibrationData,
    ExpectedObjectState,
    PredictionFailed(String),
    NoCalibratableFields,
    InsufficientFieldSamples {
        field: String,
        required: usize,
        actual: usize,
    },
    InvalidQuantileRank,
    ModelIdentityMismatch,
    MissingFieldCalibration(String),
    NumericalOverflow,
    InvalidArtifact,
}

impl std::fmt::Display for ConformalCalibrationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidDatasetId => write!(formatter, "calibration dataset ID must not be empty"),
            Self::InvalidCoverage => write!(
                formatter,
                "target coverage must be finite and strictly between zero and one"
            ),
            Self::NoCalibrationSamples => {
                write!(formatter, "at least one calibration transition is required")
            }
            Self::ModelNotFitted => write!(
                formatter,
                "predictive model has no training dataset provenance"
            ),
            Self::DatasetLeakage => write!(
                formatter,
                "calibration dataset ID must differ from model training dataset ID"
            ),
            Self::NonFiniteCalibrationData => write!(
                formatter,
                "calibration data contains non-finite numeric values"
            ),
            Self::ExpectedObjectState => {
                write!(formatter, "calibration target state must be an object")
            }
            Self::PredictionFailed(message) => write!(
                formatter,
                "model prediction failed during calibration: {message}"
            ),
            Self::NoCalibratableFields => write!(
                formatter,
                "calibration contains no numeric fields with observed targets"
            ),
            Self::InsufficientFieldSamples {
                field,
                required,
                actual,
            } => write!(
                formatter,
                "field {field} needs at least {required} calibration residuals, received {actual}"
            ),
            Self::InvalidQuantileRank => write!(
                formatter,
                "finite-sample conformal quantile rank is invalid"
            ),
            Self::ModelIdentityMismatch => write!(
                formatter,
                "calibrator does not match model identity and training dataset"
            ),
            Self::MissingFieldCalibration(field) => write!(
                formatter,
                "no calibration residuals are available for predicted field {field}"
            ),
            Self::NumericalOverflow => {
                write!(formatter, "calibration residual or interval overflowed")
            }
            Self::InvalidArtifact => {
                write!(formatter, "serialized conformal calibrator is invalid")
            }
        }
    }
}

impl std::error::Error for ConformalCalibrationError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world_model::ActionDeltaModel;

    fn sample(before: f64, after: f64) -> TransitionSample {
        TransitionSample {
            action_id: "advance".to_owned(),
            before: DataValue::object([("position".to_owned(), DataValue::Number(before))]),
            after: DataValue::object([("position".to_owned(), DataValue::Number(after))]),
        }
    }

    fn fitted_model() -> ActionDeltaModel {
        let mut model = ActionDeltaModel::new("calibrated-delta", 1).expect("model");
        model
            .fit("training-v1", &[sample(0.0, 1.0), sample(5.0, 6.0)])
            .expect("fit");
        model
    }

    #[test]
    fn split_conformal_quantile_produces_finite_sample_interval() {
        let model = fitted_model();
        let calibrator = ConformalCalibrator::fit(
            &model,
            "calibration-v1",
            &[
                sample(10.0, 11.0),
                sample(20.0, 22.0),
                sample(30.0, 33.0),
                sample(40.0, 44.0),
            ],
            0.75,
        )
        .expect("fit calibrator");
        let calibrated = calibrator
            .predict(
                &model,
                "advance",
                &DataValue::object([("position".to_owned(), DataValue::Number(100.0))]),
            )
            .expect("calibrated prediction");
        let interval = calibrated.intervals.get("position").expect("interval");
        assert_eq!(interval.target_coverage, 0.75);
        assert_eq!(interval.lower_bound, 98.0);
        assert_eq!(interval.upper_bound, 104.0);
    }

    #[test]
    fn rejects_leakage_and_insufficient_finite_sample_count() {
        let model = fitted_model();
        assert_eq!(
            ConformalCalibrator::fit(&model, "training-v1", &[sample(10.0, 11.0)], 0.75),
            Err(ConformalCalibrationError::DatasetLeakage)
        );
        let insufficient: Vec<TransitionSample> = (0..18)
            .map(|index| sample(index as f64, index as f64 + 1.0))
            .collect();
        assert_eq!(
            ConformalCalibrator::fit(&model, "calibration-v1", &insufficient, 0.95,),
            Err(ConformalCalibrationError::InsufficientFieldSamples {
                field: "position".to_owned(),
                required: 19,
                actual: 18,
            })
        );
    }

    #[test]
    fn calibrator_artifact_round_trips_and_is_bound_to_model_version() {
        let model = fitted_model();
        let calibrator = ConformalCalibrator::fit(
            &model,
            "calibration-v1",
            &[
                sample(10.0, 11.0),
                sample(20.0, 22.0),
                sample(30.0, 33.0),
                sample(40.0, 44.0),
            ],
            0.75,
        )
        .expect("fit calibrator");
        let restored = ConformalCalibrator::from_artifact_value(&calibrator.to_artifact_value())
            .expect("restore calibrator");
        assert_eq!(restored, calibrator);

        let mut other_model = ActionDeltaModel::new("other-model", 1).expect("other");
        other_model
            .fit("training-v1", &[sample(0.0, 1.0), sample(5.0, 6.0)])
            .expect("fit other");
        assert_eq!(
            restored.predict(
                &other_model,
                "advance",
                &DataValue::object([("position".to_owned(), DataValue::Number(10.0))]),
            ),
            Err(ConformalCalibrationError::ModelIdentityMismatch)
        );
    }
}
}

// ---- module: causal ----
pub mod causal {
//! Paired randomized-intervention effect estimation.
//!
//! This module computes a transparent paired difference-in-means estimator.
//! The caller must attest that assignment was randomized and that the pairs,
//! outcome measurement, and no-interference assumptions are valid. The engine
//! cannot verify those design assumptions from outcome values alone.

use crate::value::DataValue;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssignmentDesign {
    Randomized,
    Observational,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PairedOutcome {
    pub pair_id: String,
    pub control_outcome: f64,
    pub treatment_outcome: f64,
}

impl PairedOutcome {
    fn validate(&self) -> Result<(), CausalError> {
        if self.pair_id.trim().is_empty()
            || !self.control_outcome.is_finite()
            || !self.treatment_outcome.is_finite()
        {
            return Err(CausalError::InvalidPair);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PairedRandomizedStudy {
    pub experiment_id: String,
    pub dataset_id: String,
    pub treatment_label: String,
    pub control_label: String,
    pub outcome_label: String,
    pub assignment_design: AssignmentDesign,
    pub pairs: Vec<PairedOutcome>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RandomizationInferencePolicy {
    pub maximum_assignments: u64,
    /// Attests that each pair independently randomized which unit received treatment
    /// with probability one half.
    pub attest_independent_fair_pair_swaps: bool,
}

impl Default for RandomizationInferencePolicy {
    fn default() -> Self {
        Self {
            maximum_assignments: 1_048_576,
            attest_independent_fair_pair_swaps: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PairedRandomizationInference {
    pub experiment_id: String,
    pub dataset_id: String,
    pub pair_count: usize,
    pub observed_absolute_mean_effect: f64,
    pub assignment_count: u64,
    pub extreme_assignment_count: u64,
    pub exact_two_sided_p_value: f64,
}

impl PairedRandomizedStudy {
    pub fn validate(&self) -> Result<(), CausalError> {
        if self.assignment_design != AssignmentDesign::Randomized {
            return Err(CausalError::RandomizationRequired);
        }
        if self.experiment_id.trim().is_empty()
            || self.dataset_id.trim().is_empty()
            || self.treatment_label.trim().is_empty()
            || self.control_label.trim().is_empty()
            || self.outcome_label.trim().is_empty()
            || self.treatment_label == self.control_label
            || self.pairs.len() < 2
        {
            return Err(CausalError::InvalidStudy);
        }
        let mut pair_ids = BTreeSet::new();
        for pair in &self.pairs {
            pair.validate()?;
            if !pair_ids.insert(pair.pair_id.as_str()) {
                return Err(CausalError::DuplicatePair);
            }
        }
        Ok(())
    }

    /// Estimates the average paired treatment effect: treatment minus control.
    ///
    /// The interval uses a 1.96 normal critical value. It is an approximation,
    /// not an exact small-sample confidence interval or a randomization test.
    /// Exhaustively enumerates the paired sign-flip randomization distribution.
    ///
    /// This is exact under the sharp null only when treatment was independently
    /// assigned to either member of every pair with probability one half. That
    /// assignment mechanism must be explicitly attested in the policy. All 2^n
    /// assignments are enumerated, including the observed assignment. The hard
    /// cap is checked before enumeration begins.
    pub fn exact_randomization_inference(
        &self,
        policy: RandomizationInferencePolicy,
    ) -> Result<PairedRandomizationInference, CausalError> {
        self.validate()?;
        if !policy.attest_independent_fair_pair_swaps {
            return Err(CausalError::RandomizationMechanismNotAttested);
        }
        if policy.maximum_assignments == 0 {
            return Err(CausalError::InvalidInferencePolicy);
        }
        let shift =
            u32::try_from(self.pairs.len()).map_err(|_| CausalError::AssignmentCountOverflow)?;
        let assignment_count = 1_u64
            .checked_shl(shift)
            .ok_or(CausalError::AssignmentCountOverflow)?;
        if assignment_count > policy.maximum_assignments {
            return Err(CausalError::AssignmentBudgetExceeded {
                required: assignment_count,
                maximum: policy.maximum_assignments,
            });
        }

        let differences: Vec<f64> = self
            .pairs
            .iter()
            .map(|pair| pair.treatment_outcome - pair.control_outcome)
            .collect();
        let count = differences.len() as f64;
        let observed_mean = differences.iter().sum::<f64>() / count;
        if !observed_mean.is_finite() {
            return Err(CausalError::NumericalOverflow);
        }
        let observed_statistic = observed_mean.abs();
        let tolerance = 8.0 * f64::EPSILON * observed_statistic.max(1.0);
        let mut extreme_assignment_count = 0_u64;

        for assignment in 0..assignment_count {
            let mut signed_sum = 0.0;
            for (index, difference) in differences.iter().enumerate() {
                if (assignment >> index) & 1 == 0 {
                    signed_sum += difference;
                } else {
                    signed_sum -= difference;
                }
            }
            let statistic = (signed_sum / count).abs();
            if !statistic.is_finite() {
                return Err(CausalError::NumericalOverflow);
            }
            if statistic + tolerance >= observed_statistic {
                extreme_assignment_count = extreme_assignment_count
                    .checked_add(1)
                    .ok_or(CausalError::NumericalOverflow)?;
            }
        }

        Ok(PairedRandomizationInference {
            experiment_id: self.experiment_id.clone(),
            dataset_id: self.dataset_id.clone(),
            pair_count: self.pairs.len(),
            observed_absolute_mean_effect: observed_statistic,
            assignment_count,
            extreme_assignment_count,
            exact_two_sided_p_value: extreme_assignment_count as f64 / assignment_count as f64,
        })
    }

    pub fn estimate(&self) -> Result<CausalEffectEstimate, CausalError> {
        self.validate()?;
        let count = self.pairs.len() as f64;
        let differences: Vec<f64> = self
            .pairs
            .iter()
            .map(|pair| pair.treatment_outcome - pair.control_outcome)
            .collect();
        let mean_effect = differences.iter().sum::<f64>() / count;
        let treatment_mean = self
            .pairs
            .iter()
            .map(|pair| pair.treatment_outcome)
            .sum::<f64>()
            / count;
        let control_mean = self
            .pairs
            .iter()
            .map(|pair| pair.control_outcome)
            .sum::<f64>()
            / count;
        let sum_squared = differences
            .iter()
            .map(|difference| (difference - mean_effect).powi(2))
            .sum::<f64>();
        let sample_variance = sum_squared / (count - 1.0);
        let standard_error = (sample_variance / count).sqrt();
        let margin = 1.96 * standard_error;
        let lower = mean_effect - margin;
        let upper = mean_effect + margin;
        if !mean_effect.is_finite()
            || !treatment_mean.is_finite()
            || !control_mean.is_finite()
            || !standard_error.is_finite()
            || !lower.is_finite()
            || !upper.is_finite()
        {
            return Err(CausalError::NumericalOverflow);
        }
        Ok(CausalEffectEstimate {
            experiment_id: self.experiment_id.clone(),
            dataset_id: self.dataset_id.clone(),
            treatment_label: self.treatment_label.clone(),
            control_label: self.control_label.clone(),
            outcome_label: self.outcome_label.clone(),
            pair_count: self.pairs.len(),
            treatment_mean,
            control_mean,
            mean_effect,
            standard_error,
            normal_approximation_95_percent_interval: (lower, upper),
        })
    }

    pub fn to_artifact_value(&self) -> DataValue {
        DataValue::object([
            ("artifact_version".to_owned(), DataValue::Integer(1)),
            (
                "experiment_id".to_owned(),
                DataValue::Text(self.experiment_id.clone()),
            ),
            (
                "dataset_id".to_owned(),
                DataValue::Text(self.dataset_id.clone()),
            ),
            (
                "treatment_label".to_owned(),
                DataValue::Text(self.treatment_label.clone()),
            ),
            (
                "control_label".to_owned(),
                DataValue::Text(self.control_label.clone()),
            ),
            (
                "outcome_label".to_owned(),
                DataValue::Text(self.outcome_label.clone()),
            ),
            (
                "assignment_design".to_owned(),
                DataValue::Text(
                    match self.assignment_design {
                        AssignmentDesign::Randomized => "randomized",
                        AssignmentDesign::Observational => "observational",
                    }
                    .to_owned(),
                ),
            ),
            (
                "pairs".to_owned(),
                DataValue::Sequence(
                    self.pairs
                        .iter()
                        .map(|pair| {
                            DataValue::object([
                                ("pair_id".to_owned(), DataValue::Text(pair.pair_id.clone())),
                                (
                                    "control_outcome".to_owned(),
                                    DataValue::Number(pair.control_outcome),
                                ),
                                (
                                    "treatment_outcome".to_owned(),
                                    DataValue::Number(pair.treatment_outcome),
                                ),
                            ])
                        })
                        .collect(),
                ),
            ),
        ])
    }

    pub fn from_artifact_value(value: &DataValue) -> Result<Self, CausalError> {
        let fields = value
            .as_object()
            .ok_or(CausalError::InvalidSerializedStudy)?;
        if fields.len() != 8 || fields.get("artifact_version") != Some(&DataValue::Integer(1)) {
            return Err(CausalError::InvalidSerializedStudy);
        }
        let text = |name: &str| match fields.get(name) {
            Some(DataValue::Text(value)) => Ok(value.clone()),
            _ => Err(CausalError::InvalidSerializedStudy),
        };
        let assignment_design = match text("assignment_design")?.as_str() {
            "randomized" => AssignmentDesign::Randomized,
            "observational" => AssignmentDesign::Observational,
            _ => return Err(CausalError::InvalidSerializedStudy),
        };
        let pairs = match fields.get("pairs") {
            Some(DataValue::Sequence(values)) => values
                .iter()
                .map(|value| {
                    let fields = value
                        .as_object()
                        .ok_or(CausalError::InvalidSerializedStudy)?;
                    if fields.len() != 3 {
                        return Err(CausalError::InvalidSerializedStudy);
                    }
                    let pair_id = match fields.get("pair_id") {
                        Some(DataValue::Text(value)) => value.clone(),
                        _ => return Err(CausalError::InvalidSerializedStudy),
                    };
                    let control_outcome = fields
                        .get("control_outcome")
                        .and_then(DataValue::as_f64)
                        .filter(|value| value.is_finite())
                        .ok_or(CausalError::InvalidSerializedStudy)?;
                    let treatment_outcome = fields
                        .get("treatment_outcome")
                        .and_then(DataValue::as_f64)
                        .filter(|value| value.is_finite())
                        .ok_or(CausalError::InvalidSerializedStudy)?;
                    Ok(PairedOutcome {
                        pair_id,
                        control_outcome,
                        treatment_outcome,
                    })
                })
                .collect::<Result<Vec<_>, _>>()?,
            _ => return Err(CausalError::InvalidSerializedStudy),
        };
        let study = Self {
            experiment_id: text("experiment_id")?,
            dataset_id: text("dataset_id")?,
            treatment_label: text("treatment_label")?,
            control_label: text("control_label")?,
            outcome_label: text("outcome_label")?,
            assignment_design,
            pairs,
        };
        study
            .validate()
            .map_err(|_| CausalError::InvalidSerializedStudy)?;
        Ok(study)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CausalEffectEstimate {
    pub experiment_id: String,
    pub dataset_id: String,
    pub treatment_label: String,
    pub control_label: String,
    pub outcome_label: String,
    pub pair_count: usize,
    pub treatment_mean: f64,
    pub control_mean: f64,
    /// Positive values indicate a higher measured outcome under treatment.
    pub mean_effect: f64,
    pub standard_error: f64,
    pub normal_approximation_95_percent_interval: (f64, f64),
}

#[derive(Clone, Debug, PartialEq)]
pub struct RandomizedArmOutcome {
    pub unit_id: String,
    pub arm_id: String,
    pub outcome: f64,
}

impl RandomizedArmOutcome {
    fn validate(&self) -> Result<(), CausalError> {
        if self.unit_id.trim().is_empty()
            || self.arm_id.trim().is_empty()
            || !self.outcome.is_finite()
        {
            return Err(CausalError::InvalidArmOutcome);
        }
        Ok(())
    }
}

/// Independent-unit randomized multi-arm study.
///
/// The assignment seed, protocol, and planned allocation are caller-attested
/// provenance. Internal consistency can be checked, but the engine cannot prove
/// that allocation was actually randomized or that no interference occurred.
#[derive(Clone, Debug, PartialEq)]
pub struct RandomizedMultiArmStudy {
    pub experiment_id: String,
    pub dataset_id: String,
    pub control_arm_id: String,
    pub outcome_label: String,
    pub assignment_design: AssignmentDesign,
    pub assignment_seed: u64,
    pub randomization_protocol: String,
    /// Planned unit count for every arm, including the control.
    pub allocation_plan: BTreeMap<String, usize>,
    pub outcomes: Vec<RandomizedArmOutcome>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MultiArmEffectEstimate {
    pub treatment_arm_id: String,
    pub control_arm_id: String,
    pub treatment_count: usize,
    pub control_count: usize,
    pub treatment_mean: f64,
    pub control_mean: f64,
    /// Treatment mean minus control mean.
    pub mean_effect: f64,
    /// Independent-arm Welch-style standard error.
    pub standard_error: f64,
    /// Unadjusted normal-approximation interval.
    pub normal_approximation_95_percent_interval: (f64, f64),
    pub z_score: Option<f64>,
    pub two_sided_normal_approximation_p_value: f64,
    /// Holm-Bonferroni adjusted p-value across the treatment contrasts.
    pub holm_adjusted_p_value: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RandomizedMultiArmEstimate {
    pub experiment_id: String,
    pub dataset_id: String,
    pub control_arm_id: String,
    pub outcome_label: String,
    pub assignment_seed: u64,
    pub randomization_protocol: String,
    pub unit_count: usize,
    pub effects: Vec<MultiArmEffectEstimate>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultiArmRandomizationInferencePolicy {
    pub maximum_assignments: u64,
    /// Attests that all assignments respecting the fixed allocation were
    /// equally likely under the declared randomization protocol.
    pub attest_complete_random_assignment: bool,
}

impl Default for MultiArmRandomizationInferencePolicy {
    fn default() -> Self {
        Self {
            maximum_assignments: 1_000_000,
            attest_complete_random_assignment: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MultiArmRandomizationInference {
    pub experiment_id: String,
    pub dataset_id: String,
    pub control_arm_id: String,
    pub assignment_count: u64,
    pub extreme_assignment_count: u64,
    /// Exact omnibus p-value for the maximum absolute treatment-control mean contrast.
    pub exact_two_sided_p_value: f64,
    pub observed_maximum_absolute_effect: f64,
}

impl RandomizedMultiArmStudy {
    pub fn validate(&self) -> Result<(), CausalError> {
        if self.assignment_design != AssignmentDesign::Randomized {
            return Err(CausalError::RandomizationRequired);
        }
        if self.experiment_id.trim().is_empty()
            || self.dataset_id.trim().is_empty()
            || self.control_arm_id.trim().is_empty()
            || self.outcome_label.trim().is_empty()
            || self.randomization_protocol.trim().is_empty()
            || self.allocation_plan.len() < 2
            || self.outcomes.is_empty()
            || !self.allocation_plan.contains_key(&self.control_arm_id)
        {
            return Err(CausalError::InvalidMultiArmStudy);
        }

        let mut planned_total = 0usize;
        for (arm_id, count) in &self.allocation_plan {
            if arm_id.trim().is_empty() || *count < 2 {
                return Err(CausalError::InvalidMultiArmAllocation);
            }
            planned_total = planned_total
                .checked_add(*count)
                .ok_or(CausalError::NumericalOverflow)?;
        }
        if planned_total != self.outcomes.len() {
            return Err(CausalError::InvalidMultiArmAllocation);
        }

        let mut unit_ids = BTreeSet::new();
        let mut observed_counts = BTreeMap::<String, usize>::new();
        for observation in &self.outcomes {
            observation.validate()?;
            if !unit_ids.insert(observation.unit_id.as_str()) {
                return Err(CausalError::DuplicateUnit);
            }
            if !self.allocation_plan.contains_key(&observation.arm_id) {
                return Err(CausalError::UnknownArm);
            }
            let count = observed_counts
                .entry(observation.arm_id.clone())
                .or_default();
            *count = count.checked_add(1).ok_or(CausalError::NumericalOverflow)?;
        }
        for (arm_id, planned_count) in &self.allocation_plan {
            if observed_counts.get(arm_id).copied().unwrap_or(0) != *planned_count {
                return Err(CausalError::AllocationMismatch);
            }
        }
        Ok(())
    }

    /// Estimates each non-control arm against the declared control arm.
    ///
    /// Standard errors use independent-arm sample variances. Intervals and
    /// p-values use a standard-normal approximation. This is not exact
    /// randomization inference or a small-sample Student-t procedure.
    pub fn estimate(&self) -> Result<RandomizedMultiArmEstimate, CausalError> {
        self.validate()?;
        let mut by_arm = BTreeMap::<&str, Vec<f64>>::new();
        for observation in &self.outcomes {
            by_arm
                .entry(observation.arm_id.as_str())
                .or_default()
                .push(observation.outcome);
        }
        let control = by_arm
            .get(self.control_arm_id.as_str())
            .ok_or(CausalError::InvalidMultiArmStudy)?;
        let (control_mean, control_variance) = mean_and_sample_variance(control)?;
        let control_count = control.len();
        let mut effects = Vec::with_capacity(self.allocation_plan.len() - 1);

        for (arm_id, treatment_values) in &by_arm {
            if *arm_id == self.control_arm_id {
                continue;
            }
            let (treatment_mean, treatment_variance) = mean_and_sample_variance(treatment_values)?;
            let mean_effect = treatment_mean - control_mean;
            let standard_error = (treatment_variance / treatment_values.len() as f64
                + control_variance / control_count as f64)
                .sqrt();
            let margin = 1.96 * standard_error;
            let lower = mean_effect - margin;
            let upper = mean_effect + margin;
            if !mean_effect.is_finite()
                || !standard_error.is_finite()
                || !lower.is_finite()
                || !upper.is_finite()
            {
                return Err(CausalError::NumericalOverflow);
            }

            let (z_score, p_value) = if standard_error == 0.0 {
                if mean_effect == 0.0 {
                    (Some(0.0), 1.0)
                } else {
                    (None, 0.0)
                }
            } else {
                let z = mean_effect / standard_error;
                if !z.is_finite() {
                    return Err(CausalError::NumericalOverflow);
                }
                let p = (2.0 * (1.0 - standard_normal_cdf(z.abs()))).clamp(0.0, 1.0);
                (Some(z), p)
            };
            effects.push(MultiArmEffectEstimate {
                treatment_arm_id: (*arm_id).to_owned(),
                control_arm_id: self.control_arm_id.clone(),
                treatment_count: treatment_values.len(),
                control_count,
                treatment_mean,
                control_mean,
                mean_effect,
                standard_error,
                normal_approximation_95_percent_interval: (lower, upper),
                z_score,
                two_sided_normal_approximation_p_value: p_value,
                holm_adjusted_p_value: p_value,
            });
        }
        apply_holm_bonferroni(&mut effects);
        Ok(RandomizedMultiArmEstimate {
            experiment_id: self.experiment_id.clone(),
            dataset_id: self.dataset_id.clone(),
            control_arm_id: self.control_arm_id.clone(),
            outcome_label: self.outcome_label.clone(),
            assignment_seed: self.assignment_seed,
            randomization_protocol: self.randomization_protocol.clone(),
            unit_count: self.outcomes.len(),
            effects,
        })
    }

    /// Enumerates every unique fixed-allocation arm assignment for an exact
    /// omnibus randomization test under the sharp null.
    ///
    /// The statistic is the maximum absolute difference between any treatment
    /// arm mean and the declared control mean. This incorporates the family of
    /// treatment-vs-control contrasts into one randomization distribution. The
    /// caller must attest that all assignments respecting the allocation plan
    /// were equally likely. The cap is checked before more than the configured
    /// number of allocations is evaluated.
    pub fn exact_randomization_inference(
        &self,
        policy: MultiArmRandomizationInferencePolicy,
    ) -> Result<MultiArmRandomizationInference, CausalError> {
        self.validate()?;
        if !policy.attest_complete_random_assignment {
            return Err(CausalError::RandomizationMechanismNotAttested);
        }
        if policy.maximum_assignments == 0 {
            return Err(CausalError::InvalidInferencePolicy);
        }

        let arm_ids: Vec<String> = self.allocation_plan.keys().cloned().collect();
        let control_index = arm_ids
            .iter()
            .position(|arm_id| arm_id == &self.control_arm_id)
            .ok_or(CausalError::InvalidMultiArmStudy)?;
        let arm_counts: Vec<usize> = arm_ids
            .iter()
            .map(|arm_id| self.allocation_plan[arm_id])
            .collect();
        let arm_indices: BTreeMap<&str, usize> = arm_ids
            .iter()
            .enumerate()
            .map(|(index, arm_id)| (arm_id.as_str(), index))
            .collect();
        let outcome_values: Vec<f64> = self.outcomes.iter().map(|item| item.outcome).collect();
        let observed_assignment: Vec<usize> = self
            .outcomes
            .iter()
            .map(|item| {
                arm_indices
                    .get(item.arm_id.as_str())
                    .copied()
                    .ok_or(CausalError::UnknownArm)
            })
            .collect::<Result<_, _>>()?;
        let observed_maximum_absolute_effect = multi_arm_maximum_absolute_effect(
            &outcome_values,
            &observed_assignment,
            &arm_counts,
            control_index,
        )?;
        let tolerance = 8.0 * f64::EPSILON * observed_maximum_absolute_effect.max(1.0);

        // Lexicographically sorted multiset assignment is the first unique
        // allocation. The next-permutation routine visits each allocation once.
        let mut assignment = Vec::with_capacity(self.outcomes.len());
        for (arm_index, count) in arm_counts.iter().enumerate() {
            assignment.extend(std::iter::repeat(arm_index).take(*count));
        }
        let mut assignment_count = 0_u64;
        let mut extreme_assignment_count = 0_u64;
        loop {
            if assignment_count == policy.maximum_assignments {
                if next_multiset_permutation(&mut assignment) {
                    return Err(CausalError::AssignmentBudgetExceededAtLeast {
                        required_at_least: assignment_count.saturating_add(1),
                        maximum: policy.maximum_assignments,
                    });
                }
                break;
            }
            assignment_count = assignment_count
                .checked_add(1)
                .ok_or(CausalError::NumericalOverflow)?;
            let statistic = multi_arm_maximum_absolute_effect(
                &outcome_values,
                &assignment,
                &arm_counts,
                control_index,
            )?;
            if statistic + tolerance >= observed_maximum_absolute_effect {
                extreme_assignment_count = extreme_assignment_count
                    .checked_add(1)
                    .ok_or(CausalError::NumericalOverflow)?;
            }
            if !next_multiset_permutation(&mut assignment) {
                break;
            }
        }
        if assignment_count == 0 {
            return Err(CausalError::InvalidMultiArmAllocation);
        }
        Ok(MultiArmRandomizationInference {
            experiment_id: self.experiment_id.clone(),
            dataset_id: self.dataset_id.clone(),
            control_arm_id: self.control_arm_id.clone(),
            assignment_count,
            extreme_assignment_count,
            exact_two_sided_p_value: extreme_assignment_count as f64 / assignment_count as f64,
            observed_maximum_absolute_effect,
        })
    }

    pub fn to_artifact_value(&self) -> DataValue {
        DataValue::object([
            ("artifact_version".to_owned(), DataValue::Integer(1)),
            (
                "experiment_id".to_owned(),
                DataValue::Text(self.experiment_id.clone()),
            ),
            (
                "dataset_id".to_owned(),
                DataValue::Text(self.dataset_id.clone()),
            ),
            (
                "control_arm_id".to_owned(),
                DataValue::Text(self.control_arm_id.clone()),
            ),
            (
                "outcome_label".to_owned(),
                DataValue::Text(self.outcome_label.clone()),
            ),
            (
                "assignment_design".to_owned(),
                DataValue::Text(
                    match self.assignment_design {
                        AssignmentDesign::Randomized => "randomized",
                        AssignmentDesign::Observational => "observational",
                    }
                    .to_owned(),
                ),
            ),
            (
                "assignment_seed".to_owned(),
                DataValue::Text(self.assignment_seed.to_string()),
            ),
            (
                "randomization_protocol".to_owned(),
                DataValue::Text(self.randomization_protocol.clone()),
            ),
            (
                "allocation_plan".to_owned(),
                DataValue::Object(
                    self.allocation_plan
                        .iter()
                        .map(|(arm, count)| (arm.clone(), DataValue::Text(count.to_string())))
                        .collect(),
                ),
            ),
            (
                "outcomes".to_owned(),
                DataValue::Sequence(
                    self.outcomes
                        .iter()
                        .map(|item| {
                            DataValue::object([
                                ("unit_id".to_owned(), DataValue::Text(item.unit_id.clone())),
                                ("arm_id".to_owned(), DataValue::Text(item.arm_id.clone())),
                                ("outcome".to_owned(), DataValue::Number(item.outcome)),
                            ])
                        })
                        .collect(),
                ),
            ),
        ])
    }

    pub fn from_artifact_value(value: &DataValue) -> Result<Self, CausalError> {
        let fields = value
            .as_object()
            .ok_or(CausalError::InvalidSerializedStudy)?;
        if fields.len() != 10 || fields.get("artifact_version") != Some(&DataValue::Integer(1)) {
            return Err(CausalError::InvalidSerializedStudy);
        }
        let text = |name: &str| match fields.get(name) {
            Some(DataValue::Text(value)) => Ok(value.clone()),
            _ => Err(CausalError::InvalidSerializedStudy),
        };
        let assignment_design = match text("assignment_design")?.as_str() {
            "randomized" => AssignmentDesign::Randomized,
            "observational" => AssignmentDesign::Observational,
            _ => return Err(CausalError::InvalidSerializedStudy),
        };
        let assignment_seed = text("assignment_seed")?
            .parse()
            .map_err(|_| CausalError::InvalidSerializedStudy)?;
        let allocation_plan = match fields.get("allocation_plan") {
            Some(DataValue::Object(values)) => values
                .iter()
                .map(|(arm, value)| {
                    let count = match value {
                        DataValue::Text(value) => value
                            .parse()
                            .map_err(|_| CausalError::InvalidSerializedStudy)?,
                        _ => return Err(CausalError::InvalidSerializedStudy),
                    };
                    Ok((arm.clone(), count))
                })
                .collect::<Result<BTreeMap<_, _>, CausalError>>()?,
            _ => return Err(CausalError::InvalidSerializedStudy),
        };
        let outcomes = match fields.get("outcomes") {
            Some(DataValue::Sequence(values)) => values
                .iter()
                .map(|value| {
                    let item = value
                        .as_object()
                        .ok_or(CausalError::InvalidSerializedStudy)?;
                    if item.len() != 3 {
                        return Err(CausalError::InvalidSerializedStudy);
                    }
                    let item_text = |name: &str| match item.get(name) {
                        Some(DataValue::Text(value)) => Ok(value.clone()),
                        _ => Err(CausalError::InvalidSerializedStudy),
                    };
                    let outcome = item
                        .get("outcome")
                        .and_then(DataValue::as_f64)
                        .filter(|value| value.is_finite())
                        .ok_or(CausalError::InvalidSerializedStudy)?;
                    Ok(RandomizedArmOutcome {
                        unit_id: item_text("unit_id")?,
                        arm_id: item_text("arm_id")?,
                        outcome,
                    })
                })
                .collect::<Result<Vec<_>, CausalError>>()?,
            _ => return Err(CausalError::InvalidSerializedStudy),
        };
        let study = Self {
            experiment_id: text("experiment_id")?,
            dataset_id: text("dataset_id")?,
            control_arm_id: text("control_arm_id")?,
            outcome_label: text("outcome_label")?,
            assignment_design,
            assignment_seed,
            randomization_protocol: text("randomization_protocol")?,
            allocation_plan,
            outcomes,
        };
        study
            .validate()
            .map_err(|_| CausalError::InvalidSerializedStudy)?;
        Ok(study)
    }
}

fn multi_arm_maximum_absolute_effect(
    outcomes: &[f64],
    assignment: &[usize],
    arm_counts: &[usize],
    control_index: usize,
) -> Result<f64, CausalError> {
    if outcomes.len() != assignment.len()
        || arm_counts.is_empty()
        || control_index >= arm_counts.len()
    {
        return Err(CausalError::InvalidMultiArmStudy);
    }
    let mut sums = vec![0.0_f64; arm_counts.len()];
    for (outcome, arm_index) in outcomes.iter().zip(assignment.iter()) {
        if *arm_index >= sums.len() {
            return Err(CausalError::UnknownArm);
        }
        sums[*arm_index] += outcome;
    }
    let control_mean = sums[control_index] / arm_counts[control_index] as f64;
    if !control_mean.is_finite() {
        return Err(CausalError::NumericalOverflow);
    }
    let mut maximum = 0.0_f64;
    for arm_index in 0..arm_counts.len() {
        if arm_index == control_index {
            continue;
        }
        let treatment_mean = sums[arm_index] / arm_counts[arm_index] as f64;
        let effect = (treatment_mean - control_mean).abs();
        if !treatment_mean.is_finite() || !effect.is_finite() {
            return Err(CausalError::NumericalOverflow);
        }
        maximum = maximum.max(effect);
    }
    Ok(maximum)
}

/// Advances a sorted multiset permutation without generating duplicates.
fn next_multiset_permutation(values: &mut [usize]) -> bool {
    if values.len() < 2 {
        return false;
    }
    let mut pivot = values.len() - 2;
    loop {
        if values[pivot] < values[pivot + 1] {
            break;
        }
        if pivot == 0 {
            return false;
        }
        pivot -= 1;
    }
    let mut successor = values.len() - 1;
    while values[successor] <= values[pivot] {
        successor -= 1;
    }
    values.swap(pivot, successor);
    values[pivot + 1..].reverse();
    true
}

fn mean_and_sample_variance(values: &[f64]) -> Result<(f64, f64), CausalError> {
    if values.len() < 2 {
        return Err(CausalError::InvalidMultiArmAllocation);
    }
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let sum_squared = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>();
    let variance = sum_squared / (count - 1.0);
    if !mean.is_finite() || !variance.is_finite() {
        return Err(CausalError::NumericalOverflow);
    }
    Ok((mean, variance))
}

// Abramowitz-Stegun-style normal CDF approximation.
fn standard_normal_cdf(value: f64) -> f64 {
    let x = value.abs();
    let t = 1.0 / (1.0 + 0.231_641_9 * x);
    let density = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let tail = density
        * t
        * (0.319_381_530
            + t * (-0.356_563_782
                + t * (1.781_477_937 + t * (-1.821_255_978 + t * 1.330_274_429))));
    let positive_cdf = (1.0 - tail).clamp(0.0, 1.0);
    if value >= 0.0 {
        positive_cdf
    } else {
        1.0 - positive_cdf
    }
}

fn apply_holm_bonferroni(effects: &mut [MultiArmEffectEstimate]) {
    let mut order: Vec<usize> = (0..effects.len()).collect();
    order.sort_by(|left, right| {
        effects[*left]
            .two_sided_normal_approximation_p_value
            .total_cmp(&effects[*right].two_sided_normal_approximation_p_value)
            .then_with(|| {
                effects[*left]
                    .treatment_arm_id
                    .cmp(&effects[*right].treatment_arm_id)
            })
    });
    let comparisons = effects.len();
    let mut adjusted_so_far: f64 = 0.0;
    for (rank, index) in order.into_iter().enumerate() {
        let candidate = ((comparisons - rank) as f64
            * effects[index].two_sided_normal_approximation_p_value)
            .min(1.0);
        adjusted_so_far = adjusted_so_far.max(candidate);
        effects[index].holm_adjusted_p_value = adjusted_so_far;
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CausalError {
    RandomizationRequired,
    InvalidStudy,
    InvalidPair,
    DuplicatePair,
    NumericalOverflow,
    InvalidSerializedStudy,
    InvalidMultiArmStudy,
    InvalidMultiArmAllocation,
    InvalidArmOutcome,
    DuplicateUnit,
    UnknownArm,
    AllocationMismatch,
    RandomizationMechanismNotAttested,
    InvalidInferencePolicy,
    AssignmentCountOverflow,
    AssignmentBudgetExceeded {
        required: u64,
        maximum: u64,
    },
    AssignmentBudgetExceededAtLeast {
        required_at_least: u64,
        maximum: u64,
    },
}

impl std::fmt::Display for CausalError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RandomizationRequired => write!(
                formatter,
                "causal estimate requires caller-attested randomized assignment"
            ),
            Self::InvalidStudy => {
                write!(formatter, "paired randomized study is invalid or too small")
            }
            Self::InvalidPair => write!(
                formatter,
                "paired outcome must have a non-empty ID and finite outcomes"
            ),
            Self::DuplicatePair => write!(formatter, "paired outcome ID is duplicated"),
            Self::NumericalOverflow => write!(formatter, "causal estimate overflowed"),
            Self::InvalidSerializedStudy => write!(formatter, "serialized causal study is invalid"),
            Self::InvalidMultiArmStudy => {
                write!(formatter, "randomized multi-arm study is invalid")
            }
            Self::InvalidMultiArmAllocation => write!(
                formatter,
                "planned multi-arm allocation is invalid or underpowered"
            ),
            Self::InvalidArmOutcome => write!(
                formatter,
                "arm outcome requires non-empty unit and arm IDs and a finite value"
            ),
            Self::DuplicateUnit => write!(formatter, "experimental unit appears more than once"),
            Self::UnknownArm => write!(
                formatter,
                "outcome references an arm absent from the allocation plan"
            ),
            Self::AllocationMismatch => write!(
                formatter,
                "observed arm counts do not match the declared allocation plan"
            ),
            Self::RandomizationMechanismNotAttested => write!(
                formatter,
                "exact paired inference requires an explicit independent fair pair-swap attestation"
            ),
            Self::InvalidInferencePolicy => write!(
                formatter,
                "randomization inference assignment budget must be positive"
            ),
            Self::AssignmentCountOverflow => write!(
                formatter,
                "paired randomization assignment count exceeds the supported range"
            ),
            Self::AssignmentBudgetExceeded { required, maximum } => write!(
                formatter,
                "exact paired inference requires {required} assignments, exceeding the configured cap {maximum}"
            ),
            Self::AssignmentBudgetExceededAtLeast {
                required_at_least,
                maximum,
            } => write!(
                formatter,
                "exact multi-arm inference requires at least {required_at_least} assignments, exceeding the configured cap {maximum}"
            ),
        }
    }
}

impl std::error::Error for CausalError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn study() -> PairedRandomizedStudy {
        PairedRandomizedStudy {
            experiment_id: "friction-randomized-v1".to_owned(),
            dataset_id: "paired-outcomes-v1".to_owned(),
            treatment_label: "high-friction".to_owned(),
            control_label: "low-friction".to_owned(),
            outcome_label: "deceleration".to_owned(),
            assignment_design: AssignmentDesign::Randomized,
            pairs: vec![
                PairedOutcome {
                    pair_id: "block-1".to_owned(),
                    control_outcome: 1.0,
                    treatment_outcome: 2.0,
                },
                PairedOutcome {
                    pair_id: "block-2".to_owned(),
                    control_outcome: 1.5,
                    treatment_outcome: 2.5,
                },
                PairedOutcome {
                    pair_id: "block-3".to_owned(),
                    control_outcome: 2.0,
                    treatment_outcome: 3.0,
                },
            ],
        }
    }

    #[test]
    fn estimates_paired_effect_and_uncertainty() {
        let estimate = study().estimate().expect("estimate");
        assert_eq!(estimate.pair_count, 3);
        assert!((estimate.mean_effect - 1.0).abs() < 1e-12);
        assert_eq!(estimate.standard_error, 0.0);
        assert_eq!(
            estimate.normal_approximation_95_percent_interval,
            (1.0, 1.0)
        );
    }

    #[test]
    fn exact_paired_randomization_inference_enumerates_every_sign_assignment() {
        let study = PairedRandomizedStudy {
            experiment_id: "exact-paired-v1".to_owned(),
            dataset_id: "exact-paired-data-v1".to_owned(),
            treatment_label: "treatment".to_owned(),
            control_label: "control".to_owned(),
            outcome_label: "score".to_owned(),
            assignment_design: AssignmentDesign::Randomized,
            pairs: vec![
                PairedOutcome {
                    pair_id: "p1".to_owned(),
                    control_outcome: 0.0,
                    treatment_outcome: 1.0,
                },
                PairedOutcome {
                    pair_id: "p2".to_owned(),
                    control_outcome: 0.0,
                    treatment_outcome: 1.0,
                },
                PairedOutcome {
                    pair_id: "p3".to_owned(),
                    control_outcome: 0.0,
                    treatment_outcome: 1.0,
                },
            ],
        };
        let inference = study
            .exact_randomization_inference(RandomizationInferencePolicy {
                maximum_assignments: 8,
                attest_independent_fair_pair_swaps: true,
            })
            .expect("exact inference");
        assert_eq!(inference.assignment_count, 8);
        assert_eq!(inference.extreme_assignment_count, 2);
        assert_eq!(inference.exact_two_sided_p_value, 0.25);
        assert_eq!(inference.observed_absolute_mean_effect, 1.0);
    }

    #[test]
    fn exact_paired_inference_requires_attestation_and_enforces_work_cap() {
        let study = PairedRandomizedStudy {
            experiment_id: "exact-paired-v1".to_owned(),
            dataset_id: "exact-paired-data-v1".to_owned(),
            treatment_label: "treatment".to_owned(),
            control_label: "control".to_owned(),
            outcome_label: "score".to_owned(),
            assignment_design: AssignmentDesign::Randomized,
            pairs: vec![
                PairedOutcome {
                    pair_id: "p1".to_owned(),
                    control_outcome: 0.0,
                    treatment_outcome: 1.0,
                },
                PairedOutcome {
                    pair_id: "p2".to_owned(),
                    control_outcome: 0.0,
                    treatment_outcome: 1.0,
                },
                PairedOutcome {
                    pair_id: "p3".to_owned(),
                    control_outcome: 0.0,
                    treatment_outcome: 1.0,
                },
            ],
        };
        assert_eq!(
            study.exact_randomization_inference(RandomizationInferencePolicy::default()),
            Err(CausalError::RandomizationMechanismNotAttested)
        );
        assert_eq!(
            study.exact_randomization_inference(RandomizationInferencePolicy {
                maximum_assignments: 7,
                attest_independent_fair_pair_swaps: true,
            }),
            Err(CausalError::AssignmentBudgetExceeded {
                required: 8,
                maximum: 7
            })
        );
    }

    #[test]
    fn rejects_observational_or_malformed_pairs() {
        let mut observational = study();
        observational.assignment_design = AssignmentDesign::Observational;
        assert_eq!(
            observational.estimate(),
            Err(CausalError::RandomizationRequired)
        );

        let mut duplicate = study();
        duplicate.pairs[1].pair_id = duplicate.pairs[0].pair_id.clone();
        assert_eq!(duplicate.estimate(), Err(CausalError::DuplicatePair));

        let mut too_small = study();
        too_small.pairs.truncate(1);
        assert_eq!(too_small.estimate(), Err(CausalError::InvalidStudy));
    }

    fn multi_arm_study() -> RandomizedMultiArmStudy {
        let mut outcomes = Vec::new();
        for (arm_id, values) in [
            ("control", [1.0, 1.5, 2.0, 2.5]),
            ("treatment-a", [2.0, 2.5, 3.0, 3.5]),
            ("treatment-b", [0.0, 0.5, 1.0, 1.5]),
        ] {
            for (index, outcome) in values.into_iter().enumerate() {
                outcomes.push(RandomizedArmOutcome {
                    unit_id: format!("{arm_id}-unit-{index}"),
                    arm_id: arm_id.to_owned(),
                    outcome,
                });
            }
        }
        RandomizedMultiArmStudy {
            experiment_id: "three-arm-v1".to_owned(),
            dataset_id: "three-arm-outcomes-v1".to_owned(),
            control_arm_id: "control".to_owned(),
            outcome_label: "task-score".to_owned(),
            assignment_design: AssignmentDesign::Randomized,
            assignment_seed: 31415,
            randomization_protocol: "block-randomization-v2".to_owned(),
            allocation_plan: BTreeMap::from([
                ("control".to_owned(), 4),
                ("treatment-a".to_owned(), 4),
                ("treatment-b".to_owned(), 4),
            ]),
            outcomes,
        }
    }

    #[test]
    fn multi_arm_estimator_reports_control_contrasts_and_holm_adjustment() {
        let report = multi_arm_study().estimate().expect("estimate");
        assert_eq!(report.unit_count, 12);
        assert_eq!(report.effects.len(), 2);
        let treatment_a = report
            .effects
            .iter()
            .find(|item| item.treatment_arm_id == "treatment-a")
            .expect("treatment a");
        let treatment_b = report
            .effects
            .iter()
            .find(|item| item.treatment_arm_id == "treatment-b")
            .expect("treatment b");
        assert!((treatment_a.mean_effect - 1.0).abs() < 1e-12);
        assert!((treatment_b.mean_effect + 1.0).abs() < 1e-12);
        assert_eq!(treatment_a.control_count, 4);
        assert_eq!(treatment_a.treatment_count, 4);
        assert!(treatment_a.standard_error > 0.0);
        assert!(
            treatment_a.holm_adjusted_p_value >= treatment_a.two_sided_normal_approximation_p_value
        );
        assert!(
            treatment_b.holm_adjusted_p_value >= treatment_b.two_sided_normal_approximation_p_value
        );
        assert!(treatment_a.normal_approximation_95_percent_interval.0 < treatment_a.mean_effect);
        assert!(treatment_a.normal_approximation_95_percent_interval.1 > treatment_a.mean_effect);
    }

    #[test]
    fn exact_multi_arm_randomization_inference_enumerates_unique_fixed_allocations() {
        let study = RandomizedMultiArmStudy {
            experiment_id: "exact-multi-arm-v1".to_owned(),
            dataset_id: "exact-multi-arm-data-v1".to_owned(),
            control_arm_id: "control".to_owned(),
            outcome_label: "score".to_owned(),
            assignment_design: AssignmentDesign::Randomized,
            assignment_seed: 7,
            randomization_protocol: "complete-randomization-v1".to_owned(),
            allocation_plan: BTreeMap::from([
                ("control".to_owned(), 2),
                ("treatment-a".to_owned(), 2),
                ("treatment-b".to_owned(), 2),
            ]),
            outcomes: vec![
                RandomizedArmOutcome {
                    unit_id: "u1".to_owned(),
                    arm_id: "control".to_owned(),
                    outcome: 1.0,
                },
                RandomizedArmOutcome {
                    unit_id: "u2".to_owned(),
                    arm_id: "control".to_owned(),
                    outcome: 2.0,
                },
                RandomizedArmOutcome {
                    unit_id: "u3".to_owned(),
                    arm_id: "treatment-a".to_owned(),
                    outcome: 2.0,
                },
                RandomizedArmOutcome {
                    unit_id: "u4".to_owned(),
                    arm_id: "treatment-a".to_owned(),
                    outcome: 3.0,
                },
                RandomizedArmOutcome {
                    unit_id: "u5".to_owned(),
                    arm_id: "treatment-b".to_owned(),
                    outcome: 0.0,
                },
                RandomizedArmOutcome {
                    unit_id: "u6".to_owned(),
                    arm_id: "treatment-b".to_owned(),
                    outcome: 1.0,
                },
            ],
        };
        let inference = study
            .exact_randomization_inference(MultiArmRandomizationInferencePolicy {
                maximum_assignments: 90,
                attest_complete_random_assignment: true,
            })
            .expect("exact multi-arm inference");
        assert_eq!(inference.assignment_count, 90);
        assert!(inference.extreme_assignment_count >= 1);
        assert!(inference.extreme_assignment_count <= inference.assignment_count);
        assert_eq!(
            inference.exact_two_sided_p_value,
            inference.extreme_assignment_count as f64 / 90.0
        );
        assert!(inference.observed_maximum_absolute_effect.is_finite());
    }

    #[test]
    fn exact_multi_arm_inference_requires_attestation_and_enforces_assignment_cap() {
        let study = multi_arm_study();
        assert_eq!(
            study.exact_randomization_inference(MultiArmRandomizationInferencePolicy {
                maximum_assignments: 90,
                attest_complete_random_assignment: false,
            }),
            Err(CausalError::RandomizationMechanismNotAttested)
        );
        assert_eq!(
            study.exact_randomization_inference(MultiArmRandomizationInferencePolicy {
                maximum_assignments: 89,
                attest_complete_random_assignment: true,
            }),
            Err(CausalError::AssignmentBudgetExceededAtLeast {
                required_at_least: 90,
                maximum: 89,
            })
        );
    }

    #[test]
    fn multi_arm_study_requires_randomization_unique_units_and_matching_allocation() {
        let mut observational = multi_arm_study();
        observational.assignment_design = AssignmentDesign::Observational;
        assert_eq!(
            observational.estimate(),
            Err(CausalError::RandomizationRequired)
        );

        let mut duplicate_unit = multi_arm_study();
        duplicate_unit.outcomes[1].unit_id = duplicate_unit.outcomes[0].unit_id.clone();
        assert_eq!(duplicate_unit.estimate(), Err(CausalError::DuplicateUnit));

        let mut allocation_mismatch = multi_arm_study();
        allocation_mismatch.outcomes.pop();
        assert_eq!(
            allocation_mismatch.estimate(),
            Err(CausalError::InvalidMultiArmAllocation)
        );

        let mut unknown_arm = multi_arm_study();
        unknown_arm.outcomes[0].arm_id = "unplanned".to_owned();
        assert_eq!(unknown_arm.estimate(), Err(CausalError::UnknownArm));
    }

    #[test]
    fn multi_arm_study_artifact_round_trips_and_revalidates_allocation() {
        let original = multi_arm_study();
        let restored = RandomizedMultiArmStudy::from_artifact_value(&original.to_artifact_value())
            .expect("restore");
        assert_eq!(restored, original);

        let mut malformed = original.to_artifact_value();
        if let DataValue::Object(fields) = &mut malformed {
            fields.insert(
                "allocation_plan".to_owned(),
                DataValue::Object(BTreeMap::from([(
                    "control".to_owned(),
                    DataValue::Text("999".to_owned()),
                )])),
            );
        }
        assert_eq!(
            RandomizedMultiArmStudy::from_artifact_value(&malformed),
            Err(CausalError::InvalidSerializedStudy)
        );
    }

    #[test]
    fn causal_study_artifact_round_trips_and_checks_design() {
        let original = study();
        let restored = PairedRandomizedStudy::from_artifact_value(&original.to_artifact_value())
            .expect("restore");
        assert_eq!(restored, original);

        let mut observational = original;
        observational.assignment_design = AssignmentDesign::Observational;
        assert_eq!(
            PairedRandomizedStudy::from_artifact_value(&observational.to_artifact_value()),
            Err(CausalError::InvalidSerializedStudy)
        );
    }
}
}

// ---- module: checkpoint ----
pub mod checkpoint {
//! Append-only durable checkpoints and deterministic journal restoration.
//!
//! Checkpoints are stored in their own single-writer, checksummed append-only
//! file. This avoids relying on cross-platform replacement semantics for a
//! mutable latest-checkpoint file. A torn final frame is truncated on reopen;
//! complete-frame corruption fails closed.

use crate::experience::ExperienceRecord;
use crate::experience_journal::{
    crc32, decode_data_value, encode_data_value, MAX_FRAME_PAYLOAD_BYTES,
};
use crate::value::DataValue;
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

const CHECKPOINT_MAGIC: [u8; 8] = *b"5413CKPT";
const CHECKPOINT_FORMAT_VERSION: u16 = 1;
const CHECKPOINT_HEADER_SIZE: usize = 18;

#[derive(Clone, Debug, PartialEq)]
pub struct CheckpointSnapshot {
    pub environment_id: String,
    pub environment_version: String,
    pub state_schema_id: String,
    pub state_schema_version: u64,
    /// The last journal sequence incorporated into state. None means no
    /// experience record has yet been applied.
    pub last_applied_sequence: Option<u64>,
    pub state: DataValue,
    /// References to separately persisted, versioned model artifacts.
    pub model_artifact_refs: BTreeMap<String, String>,
}

impl CheckpointSnapshot {
    pub fn validate(&self) -> Result<(), CheckpointError> {
        if self.environment_id.trim().is_empty()
            || self.environment_version.trim().is_empty()
            || self.state_schema_id.trim().is_empty()
            || self.state_schema_version == 0
        {
            return Err(CheckpointError::InvalidSnapshot);
        }
        self.state
            .validate_finite()
            .map_err(|_| CheckpointError::InvalidSnapshot)?;
        if self
            .model_artifact_refs
            .iter()
            .any(|(model_id, artifact_ref)| {
                model_id.trim().is_empty() || artifact_ref.trim().is_empty()
            })
        {
            return Err(CheckpointError::InvalidSnapshot);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointAppendOutcome {
    Appended,
    AlreadyPresent,
}

pub struct CheckpointStore {
    file: File,
    snapshots: Vec<CheckpointSnapshot>,
    poisoned: bool,
}

impl CheckpointStore {
    /// Opens a checkpoint log and reconstructs its ordered snapshots.
    ///
    /// This store assumes exactly one active writer. It repairs only an
    /// incomplete final frame; complete-frame corruption is returned as error.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, CheckpointError> {
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)?;
        let snapshots = scan_and_recover(&mut file)?;
        file.seek(SeekFrom::End(0))?;
        Ok(Self {
            file,
            snapshots,
            poisoned: false,
        })
    }

    /// Persists a snapshot. Repeating the latest identical snapshot is
    /// idempotent; same-sequence conflicts and sequence regressions are rejected.
    pub fn append(
        &mut self,
        snapshot: CheckpointSnapshot,
    ) -> Result<CheckpointAppendOutcome, CheckpointError> {
        if self.poisoned {
            return Err(CheckpointError::Poisoned);
        }
        snapshot.validate()?;

        if let Some(latest) = self.snapshots.last() {
            match compare_sequence(snapshot.last_applied_sequence, latest.last_applied_sequence) {
                std::cmp::Ordering::Less => return Err(CheckpointError::SequenceRegression),
                std::cmp::Ordering::Equal => {
                    if snapshot == *latest {
                        return Ok(CheckpointAppendOutcome::AlreadyPresent);
                    }
                    return Err(CheckpointError::SequenceConflict);
                }
                std::cmp::Ordering::Greater => {}
            }
        }

        let frame = encode_frame(&snapshot)?;
        if let Err(error) = self
            .file
            .seek(SeekFrom::End(0))
            .and_then(|_| self.file.write_all(&frame))
            .and_then(|_| self.file.sync_all())
        {
            self.poisoned = true;
            return Err(CheckpointError::Io(error));
        }

        self.snapshots.push(snapshot);
        Ok(CheckpointAppendOutcome::Appended)
    }

    pub fn latest(&self) -> Option<&CheckpointSnapshot> {
        self.snapshots.last()
    }

    pub fn snapshots(&self) -> &[CheckpointSnapshot] {
        &self.snapshots
    }

    pub fn len(&self) -> usize {
        self.snapshots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.snapshots.is_empty()
    }
}

fn compare_sequence(left: Option<u64>, right: Option<u64>) -> std::cmp::Ordering {
    match (left, right) {
        (None, None) => std::cmp::Ordering::Equal,
        (None, Some(_)) => std::cmp::Ordering::Less,
        (Some(_), None) => std::cmp::Ordering::Greater,
        (Some(left), Some(right)) => left.cmp(&right),
    }
}

fn encode_frame(snapshot: &CheckpointSnapshot) -> Result<Vec<u8>, CheckpointError> {
    let payload = encode_data_value(&snapshot_to_value(snapshot)?)
        .map_err(|error| CheckpointError::Encoding(error.to_string()))?;
    if payload.len() > MAX_FRAME_PAYLOAD_BYTES {
        return Err(CheckpointError::FrameTooLarge {
            size: payload.len(),
            maximum: MAX_FRAME_PAYLOAD_BYTES,
        });
    }
    let payload_length =
        u32::try_from(payload.len()).map_err(|_| CheckpointError::FrameTooLarge {
            size: payload.len(),
            maximum: MAX_FRAME_PAYLOAD_BYTES,
        })?;
    let mut frame = Vec::with_capacity(CHECKPOINT_HEADER_SIZE + payload.len());
    frame.extend_from_slice(&CHECKPOINT_MAGIC);
    frame.extend_from_slice(&CHECKPOINT_FORMAT_VERSION.to_le_bytes());
    frame.extend_from_slice(&payload_length.to_le_bytes());
    frame.extend_from_slice(&crc32(&payload).to_le_bytes());
    frame.extend_from_slice(&payload);
    Ok(frame)
}

fn scan_and_recover(file: &mut File) -> Result<Vec<CheckpointSnapshot>, CheckpointError> {
    file.seek(SeekFrom::Start(0))?;
    let mut snapshots: Vec<CheckpointSnapshot> = Vec::new();
    let mut offset = 0_u64;

    loop {
        let mut header = [0_u8; CHECKPOINT_HEADER_SIZE];
        match file.read_exact(&mut header) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                truncate_incomplete_tail(file, offset)?;
                break;
            }
            Err(error) => return Err(CheckpointError::Io(error)),
        }

        if header[..8] != CHECKPOINT_MAGIC {
            return Err(CheckpointError::CorruptFrame {
                offset,
                reason: "invalid checkpoint frame marker".to_owned(),
            });
        }
        let version = u16::from_le_bytes([header[8], header[9]]);
        if version != CHECKPOINT_FORMAT_VERSION {
            return Err(CheckpointError::UnsupportedVersion(version));
        }
        let payload_length =
            u32::from_le_bytes([header[10], header[11], header[12], header[13]]) as usize;
        if payload_length > MAX_FRAME_PAYLOAD_BYTES {
            return Err(CheckpointError::FrameTooLarge {
                size: payload_length,
                maximum: MAX_FRAME_PAYLOAD_BYTES,
            });
        }
        let expected_checksum =
            u32::from_le_bytes([header[14], header[15], header[16], header[17]]);
        let mut payload = vec![0_u8; payload_length];
        match file.read_exact(&mut payload) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                truncate_incomplete_tail(file, offset)?;
                break;
            }
            Err(error) => return Err(CheckpointError::Io(error)),
        }
        if crc32(&payload) != expected_checksum {
            return Err(CheckpointError::CorruptFrame {
                offset,
                reason: "CRC-32 checksum mismatch".to_owned(),
            });
        }

        let value = decode_data_value(&payload).map_err(|error| CheckpointError::CorruptFrame {
            offset,
            reason: error.to_string(),
        })?;
        let snapshot = snapshot_from_value(value)
            .map_err(|reason| CheckpointError::CorruptFrame { offset, reason })?;
        if let Some(previous) = snapshots.last() {
            if compare_sequence(
                snapshot.last_applied_sequence,
                previous.last_applied_sequence,
            ) != std::cmp::Ordering::Greater
            {
                return Err(CheckpointError::CorruptFrame {
                    offset,
                    reason: "checkpoint sequence is not strictly increasing".to_owned(),
                });
            }
        }
        snapshots.push(snapshot);

        offset = offset
            .checked_add(CHECKPOINT_HEADER_SIZE as u64)
            .and_then(|value| value.checked_add(payload_length as u64))
            .ok_or_else(|| CheckpointError::CorruptFrame {
                offset,
                reason: "checkpoint offset overflow".to_owned(),
            })?;
    }

    Ok(snapshots)
}

fn truncate_incomplete_tail(file: &mut File, valid_length: u64) -> Result<(), CheckpointError> {
    file.set_len(valid_length)?;
    file.sync_all()?;
    Ok(())
}

fn snapshot_to_value(snapshot: &CheckpointSnapshot) -> Result<DataValue, CheckpointError> {
    snapshot.validate()?;
    let artifact_refs = DataValue::Object(
        snapshot
            .model_artifact_refs
            .iter()
            .map(|(model_id, artifact_ref)| {
                (model_id.clone(), DataValue::Text(artifact_ref.clone()))
            })
            .collect(),
    );
    Ok(DataValue::object([
        (
            "environment_id".to_owned(),
            DataValue::Text(snapshot.environment_id.clone()),
        ),
        (
            "environment_version".to_owned(),
            DataValue::Text(snapshot.environment_version.clone()),
        ),
        (
            "state_schema_id".to_owned(),
            DataValue::Text(snapshot.state_schema_id.clone()),
        ),
        (
            "state_schema_version".to_owned(),
            DataValue::Text(snapshot.state_schema_version.to_string()),
        ),
        (
            "last_applied_sequence".to_owned(),
            DataValue::Text(
                snapshot
                    .last_applied_sequence
                    .map(|sequence| sequence.to_string())
                    .unwrap_or_default(),
            ),
        ),
        ("state".to_owned(), snapshot.state.clone()),
        ("model_artifact_refs".to_owned(), artifact_refs),
    ]))
}

fn snapshot_from_value(value: DataValue) -> Result<CheckpointSnapshot, String> {
    let DataValue::Object(mut fields) = value else {
        return Err("checkpoint payload must be an object".to_owned());
    };
    if fields.len() != 7 {
        return Err("checkpoint payload contains missing or unknown fields".to_owned());
    }

    fn take_text(fields: &mut BTreeMap<String, DataValue>, key: &str) -> Result<String, String> {
        match fields.remove(key) {
            Some(DataValue::Text(value)) => Ok(value),
            _ => Err(format!("checkpoint field {key} must be text")),
        }
    }

    let environment_id = take_text(&mut fields, "environment_id")?;
    let environment_version = take_text(&mut fields, "environment_version")?;
    let state_schema_id = take_text(&mut fields, "state_schema_id")?;
    let state_schema_version = take_text(&mut fields, "state_schema_version")?
        .parse::<u64>()
        .map_err(|_| "checkpoint schema version is invalid".to_owned())?;
    let sequence_text = take_text(&mut fields, "last_applied_sequence")?;
    let last_applied_sequence = if sequence_text.is_empty() {
        None
    } else {
        Some(
            sequence_text
                .parse::<u64>()
                .map_err(|_| "checkpoint journal sequence is invalid".to_owned())?,
        )
    };
    let state = fields
        .remove("state")
        .ok_or_else(|| "checkpoint state is missing".to_owned())?;
    let artifact_values = match fields.remove("model_artifact_refs") {
        Some(DataValue::Object(values)) => values,
        _ => return Err("checkpoint artifact references must be an object".to_owned()),
    };
    let mut model_artifact_refs = BTreeMap::new();
    for (model_id, value) in artifact_values {
        let DataValue::Text(artifact_ref) = value else {
            return Err("model artifact reference must be text".to_owned());
        };
        model_artifact_refs.insert(model_id, artifact_ref);
    }

    let snapshot = CheckpointSnapshot {
        environment_id,
        environment_version,
        state_schema_id,
        state_schema_version,
        last_applied_sequence,
        state,
        model_artifact_refs,
    };
    snapshot
        .validate()
        .map_err(|error| format!("invalid checkpoint snapshot: {error}"))?;
    Ok(snapshot)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestoreTarget<'a> {
    pub environment_id: &'a str,
    pub environment_version: &'a str,
    pub state_schema_id: &'a str,
    pub state_schema_version: u64,
}

impl RestoreTarget<'_> {
    fn validate(&self) -> bool {
        !self.environment_id.trim().is_empty()
            && !self.environment_version.trim().is_empty()
            && !self.state_schema_id.trim().is_empty()
            && self.state_schema_version > 0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RestorationReport {
    pub state: DataValue,
    pub restored_from_sequence: Option<u64>,
    pub last_applied_sequence: Option<u64>,
    pub replayed_records: usize,
    pub model_artifact_refs: BTreeMap<String, String>,
}

/// Restores state from a checkpoint, then applies every later journal record.
/// The apply callback is domain-specific and must be deterministic for recovery.
/// This function verifies environment/schema identity, journal continuity, and
/// that the checkpoint high-water mark exists in the supplied journal.
pub fn restore_state<E, F>(
    target: RestoreTarget<'_>,
    initial_state: DataValue,
    checkpoint: Option<&CheckpointSnapshot>,
    journal_records: &[ExperienceRecord],
    mut apply: F,
) -> Result<RestorationReport, RestoreError<E>>
where
    F: FnMut(&mut DataValue, &ExperienceRecord) -> Result<(), E>,
{
    if !target.validate() {
        return Err(RestoreError::InvalidTarget);
    }
    initial_state
        .validate_finite()
        .map_err(|_| RestoreError::InvalidInitialState)?;

    let mut last_record_sequence = None;
    for (index, record) in journal_records.iter().enumerate() {
        let expected = u64::try_from(index).map_err(|_| RestoreError::SequenceOverflow)?;
        if record.sequence != expected {
            return Err(RestoreError::JournalSequenceGap {
                expected,
                actual: record.sequence,
            });
        }
        last_record_sequence = Some(record.sequence);
    }

    let (
        mut state,
        restored_from_sequence,
        mut last_applied_sequence,
        model_artifact_refs,
        replay_start,
    ) = match checkpoint {
        Some(snapshot) => {
            snapshot
                .validate()
                .map_err(|_| RestoreError::InvalidCheckpoint)?;
            if snapshot.environment_id != target.environment_id
                || snapshot.environment_version != target.environment_version
            {
                return Err(RestoreError::EnvironmentMismatch);
            }
            if snapshot.state_schema_id != target.state_schema_id
                || snapshot.state_schema_version != target.state_schema_version
            {
                return Err(RestoreError::SchemaMismatch);
            }
            let replay_start = match snapshot.last_applied_sequence {
                None => 0,
                Some(sequence) => {
                    if Some(sequence) > last_record_sequence {
                        return Err(RestoreError::CheckpointAheadOfJournal);
                    }
                    let index = journal_records
                        .iter()
                        .position(|record| record.sequence == sequence)
                        .ok_or(RestoreError::CheckpointSequenceMissing(sequence))?;
                    index.checked_add(1).ok_or(RestoreError::SequenceOverflow)?
                }
            };
            (
                snapshot.state.clone(),
                snapshot.last_applied_sequence,
                snapshot.last_applied_sequence,
                snapshot.model_artifact_refs.clone(),
                replay_start,
            )
        }
        None => (initial_state, None, None, BTreeMap::new(), 0),
    };

    let mut replayed_records = 0usize;
    for record in journal_records.iter().skip(replay_start) {
        apply(&mut state, record).map_err(RestoreError::Apply)?;
        state
            .validate_finite()
            .map_err(|_| RestoreError::AppliedInvalidState)?;
        replayed_records = replayed_records
            .checked_add(1)
            .ok_or(RestoreError::SequenceOverflow)?;
        last_applied_sequence = Some(record.sequence);
    }

    Ok(RestorationReport {
        state,
        restored_from_sequence,
        last_applied_sequence,
        replayed_records,
        model_artifact_refs,
    })
}

#[derive(Debug)]
pub enum RestoreError<E> {
    InvalidTarget,
    InvalidInitialState,
    AppliedInvalidState,
    InvalidCheckpoint,
    EnvironmentMismatch,
    SchemaMismatch,
    JournalSequenceGap { expected: u64, actual: u64 },
    CheckpointAheadOfJournal,
    CheckpointSequenceMissing(u64),
    SequenceOverflow,
    Apply(E),
}

impl<E: std::fmt::Display> std::fmt::Display for RestoreError<E> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidTarget => write!(formatter, "restore target is invalid"),
            Self::InvalidInitialState => {
                write!(formatter, "initial state contains a non-finite value")
            }
            Self::AppliedInvalidState => {
                write!(formatter, "replayed event produced a non-finite state")
            }
            Self::InvalidCheckpoint => write!(formatter, "checkpoint snapshot is invalid"),
            Self::EnvironmentMismatch => {
                write!(formatter, "checkpoint environment identity does not match")
            }
            Self::SchemaMismatch => write!(formatter, "checkpoint state schema does not match"),
            Self::JournalSequenceGap { expected, actual } => {
                write!(
                    formatter,
                    "journal sequence gap: expected {expected}, found {actual}"
                )
            }
            Self::CheckpointAheadOfJournal => {
                write!(
                    formatter,
                    "checkpoint sequence is ahead of the experience journal"
                )
            }
            Self::CheckpointSequenceMissing(sequence) => {
                write!(
                    formatter,
                    "checkpoint sequence {sequence} is absent from the experience journal"
                )
            }
            Self::SequenceOverflow => write!(formatter, "restore sequence counter is exhausted"),
            Self::Apply(error) => write!(formatter, "replaying experience event failed: {error}"),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for RestoreError<E> {}

#[derive(Debug)]
pub enum CheckpointError {
    Io(io::Error),
    Encoding(String),
    InvalidSnapshot,
    UnsupportedVersion(u16),
    FrameTooLarge { size: usize, maximum: usize },
    CorruptFrame { offset: u64, reason: String },
    SequenceRegression,
    SequenceConflict,
    Poisoned,
}

impl std::fmt::Display for CheckpointError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "checkpoint I/O error: {error}"),
            Self::Encoding(message) => write!(formatter, "checkpoint encoding failed: {message}"),
            Self::InvalidSnapshot => write!(formatter, "checkpoint snapshot is invalid"),
            Self::UnsupportedVersion(version) => {
                write!(formatter, "unsupported checkpoint version: {version}")
            }
            Self::FrameTooLarge { size, maximum } => {
                write!(
                    formatter,
                    "checkpoint frame size {size} exceeds limit {maximum}"
                )
            }
            Self::CorruptFrame { offset, reason } => {
                write!(
                    formatter,
                    "corrupt checkpoint frame at byte {offset}: {reason}"
                )
            }
            Self::SequenceRegression => {
                write!(formatter, "checkpoint sequence cannot move backwards")
            }
            Self::SequenceConflict => {
                write!(
                    formatter,
                    "checkpoint sequence was reused for different state"
                )
            }
            Self::Poisoned => {
                write!(
                    formatter,
                    "checkpoint store must be reopened after an I/O failure"
                )
            }
        }
    }
}

impl std::error::Error for CheckpointError {}

impl From<io::Error> for CheckpointError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experience::ExperienceEvent;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn test_path() -> std::path::PathBuf {
        let id = NEXT_FILE_ID.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("5413-checkpoints-{}-{id}.bin", std::process::id()))
    }

    fn snapshot(sequence: Option<u64>, count: i64) -> CheckpointSnapshot {
        CheckpointSnapshot {
            environment_id: "environment-a".to_owned(),
            environment_version: "v1".to_owned(),
            state_schema_id: "state".to_owned(),
            state_schema_version: 1,
            last_applied_sequence: sequence,
            state: DataValue::object([("count".to_owned(), DataValue::Integer(count))]),
            model_artifact_refs: BTreeMap::from([(
                "model-a".to_owned(),
                "artifact:sha256:abc".to_owned(),
            )]),
        }
    }

    fn record(sequence: u64) -> ExperienceRecord {
        ExperienceRecord {
            sequence,
            episode_id: "episode-a".to_owned(),
            event: ExperienceEvent::PredictionEvaluated {
                action_id: "increment".to_owned(),
                predicted: DataValue::Null,
                observed: DataValue::Null,
            },
        }
    }

    fn target() -> RestoreTarget<'static> {
        RestoreTarget {
            environment_id: "environment-a",
            environment_version: "v1",
            state_schema_id: "state",
            state_schema_version: 1,
        }
    }

    #[test]
    fn checkpoints_are_idempotent_and_survive_reopen() {
        let path = test_path();
        let first = snapshot(None, 0);
        let second = snapshot(Some(1), 2);
        {
            let mut store = CheckpointStore::open(&path).expect("open");
            assert_eq!(
                store.append(first.clone()).expect("append first"),
                CheckpointAppendOutcome::Appended
            );
            assert_eq!(
                store.append(first).expect("duplicate first"),
                CheckpointAppendOutcome::AlreadyPresent
            );
            store.append(second.clone()).expect("append second");
        }
        {
            let store = CheckpointStore::open(&path).expect("reopen");
            assert_eq!(store.len(), 2);
            assert_eq!(store.latest(), Some(&second));
            assert_eq!(
                store.latest().expect("latest").model_artifact_refs["model-a"],
                "artifact:sha256:abc"
            );
        }
        std::fs::remove_file(path).expect("remove checkpoint file");
    }

    #[test]
    fn rejects_sequence_regression_and_conflicting_reuse() {
        let path = test_path();
        let mut store = CheckpointStore::open(&path).expect("open");
        store.append(snapshot(Some(4), 4)).expect("append");
        assert!(matches!(
            store.append(snapshot(Some(3), 3)),
            Err(CheckpointError::SequenceRegression)
        ));
        assert!(matches!(
            store.append(snapshot(Some(4), 9)),
            Err(CheckpointError::SequenceConflict)
        ));
        drop(store);
        std::fs::remove_file(path).expect("remove checkpoint file");
    }

    #[test]
    fn restore_replays_only_records_after_checkpoint() {
        let records = vec![record(0), record(1), record(2)];
        let checkpoint = snapshot(Some(1), 2);
        let report = restore_state(
            target(),
            DataValue::object([("count".to_owned(), DataValue::Integer(0))]),
            Some(&checkpoint),
            &records,
            |state, _record| {
                let count = state
                    .get("count")
                    .and_then(DataValue::as_f64)
                    .unwrap_or(0.0);
                *state =
                    DataValue::object([("count".to_owned(), DataValue::Integer(count as i64 + 1))]);
                Ok::<(), &'static str>(())
            },
        )
        .expect("restore");
        assert_eq!(report.replayed_records, 1);
        assert_eq!(report.last_applied_sequence, Some(2));
        assert_eq!(report.state.get("count"), Some(&DataValue::Integer(3)));
    }

    #[test]
    fn restore_rejects_checkpoint_ahead_or_wrong_environment() {
        let records = vec![record(0)];
        let ahead = snapshot(Some(2), 3);
        assert!(matches!(
            restore_state(
                target(),
                DataValue::Null,
                Some(&ahead),
                &records,
                |_, _| Ok::<(), &'static str>(())
            ),
            Err(RestoreError::CheckpointAheadOfJournal)
        ));

        let mut wrong_environment = snapshot(Some(0), 1);
        wrong_environment.environment_id = "other".to_owned();
        assert!(matches!(
            restore_state(
                target(),
                DataValue::Null,
                Some(&wrong_environment),
                &records,
                |_, _| Ok::<(), &'static str>(())
            ),
            Err(RestoreError::EnvironmentMismatch)
        ));
    }

    #[test]
    fn truncated_final_checkpoint_frame_is_recovered() {
        let path = test_path();
        let first = snapshot(Some(0), 1);
        let second = snapshot(Some(1), 2);
        let first_length;
        {
            let mut store = CheckpointStore::open(&path).expect("open");
            store.append(first.clone()).expect("append first");
            first_length = store.file.metadata().expect("metadata").len();
            store.append(second).expect("append second");
        }
        {
            let file = OpenOptions::new()
                .write(true)
                .open(&path)
                .expect("open raw");
            file.set_len(first_length + 3)
                .expect("truncate final header");
            file.sync_all().expect("sync");
        }
        {
            let store = CheckpointStore::open(&path).expect("recover");
            assert_eq!(store.len(), 1);
            assert_eq!(store.latest(), Some(&first));
        }
        std::fs::remove_file(path).expect("remove checkpoint file");
    }

    #[test]
    fn complete_frame_corruption_fails_closed() {
        let path = test_path();
        {
            let mut store = CheckpointStore::open(&path).expect("open");
            store.append(snapshot(Some(0), 1)).expect("append");
        }
        {
            let mut file = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .expect("open raw");
            file.seek(SeekFrom::Start(CHECKPOINT_HEADER_SIZE as u64))
                .expect("seek");
            let mut byte = [0_u8; 1];
            file.read_exact(&mut byte).expect("read");
            file.seek(SeekFrom::Start(CHECKPOINT_HEADER_SIZE as u64))
                .expect("rewind");
            file.write_all(&[byte[0] ^ 0x01]).expect("corrupt");
            file.sync_all().expect("sync");
        }
        assert!(matches!(
            CheckpointStore::open(&path),
            Err(CheckpointError::CorruptFrame { .. })
        ));
        std::fs::remove_file(path).expect("remove checkpoint file");
    }
}
}

// ---- module: discovery ----
pub mod discovery {
use crate::representation::{RepresentationKind, RepresentationSpec};
use crate::schema::{FieldSpec, SchemaDefinition, SchemaDefinitionError, ValueKind};
use crate::value::DataValue;
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoverySummary {
    pub sample_count: usize,
    pub discovered_field_count: usize,
    pub optional_field_count: usize,
    pub generalized_field_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepresentationProposal {
    pub spec: RepresentationSpec,
    pub summary: DiscoverySummary,
}

pub fn propose_representation(
    id: impl Into<String>,
    version: u64,
    kind: RepresentationKind,
    description: impl Into<String>,
    training_set_id: impl Into<String>,
    evidence_refs: Vec<String>,
    samples: &[DataValue],
) -> Result<RepresentationProposal, DiscoveryError> {
    let id = id.into();
    let training_set_id = training_set_id.into();
    if id.trim().is_empty() {
        return Err(DiscoveryError::EmptyRepresentationId);
    }
    if version == 0 {
        return Err(DiscoveryError::ZeroVersion);
    }
    if training_set_id.trim().is_empty() {
        return Err(DiscoveryError::EmptyTrainingSetId);
    }
    if samples.is_empty() {
        return Err(DiscoveryError::NoSamples);
    }

    let mut observations: BTreeMap<String, (ValueKind, usize)> = BTreeMap::new();

    for (index, sample) in samples.iter().enumerate() {
        sample
            .validate_finite()
            .map_err(|_| DiscoveryError::InvalidNumericValue {
                sample_index: index,
            })?;
        let object = sample
            .as_object()
            .ok_or(DiscoveryError::ExpectedObjectSample {
                sample_index: index,
            })?;

        for (field_name, value) in object {
            let observed_kind = infer_kind(value);
            observations
                .entry(field_name.clone())
                .and_modify(|(kind, count)| {
                    *kind = merge_kinds(*kind, observed_kind);
                    *count += 1;
                })
                .or_insert((observed_kind, 1));
        }
    }

    let mut optional_field_count = 0;
    let mut generalized_field_count = 0;
    let fields = observations
        .into_iter()
        .map(|(name, (kind, observed_count))| {
            let required = observed_count == samples.len();
            if !required {
                optional_field_count += 1;
            }
            if kind == ValueKind::Any {
                generalized_field_count += 1;
            }
            FieldSpec {
                name,
                kind,
                required,
            }
        })
        .collect::<Vec<_>>();

    let schema = SchemaDefinition {
        id: format!("{id}-schema"),
        version,
        fields,
        allow_additional_fields: false,
    };
    schema
        .validate_definition()
        .map_err(DiscoveryError::InvalidSchema)?;

    let discovered_field_count = schema.fields.len();
    let spec = RepresentationSpec {
        id,
        version,
        kind,
        schema,
        description: description.into(),
        training_set_id,
        evidence_refs,
    };

    Ok(RepresentationProposal {
        spec,
        summary: DiscoverySummary {
            sample_count: samples.len(),
            discovered_field_count,
            optional_field_count,
            generalized_field_count,
        },
    })
}

fn infer_kind(value: &DataValue) -> ValueKind {
    match value {
        DataValue::Null => ValueKind::Null,
        DataValue::Bool(_) => ValueKind::Boolean,
        DataValue::Integer(_) => ValueKind::Integer,
        DataValue::Number(_) => ValueKind::Number,
        DataValue::Text(_) => ValueKind::Text,
        DataValue::Sequence(_) => ValueKind::Sequence,
        DataValue::Object(_) => ValueKind::Object,
        DataValue::BlobRef(_) => ValueKind::BlobRef,
    }
}

fn merge_kinds(left: ValueKind, right: ValueKind) -> ValueKind {
    if left == right {
        return left;
    }
    match (left, right) {
        (ValueKind::Integer, ValueKind::Number) | (ValueKind::Number, ValueKind::Integer) => {
            ValueKind::Number
        }
        _ => ValueKind::Any,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiscoveryError {
    EmptyRepresentationId,
    ZeroVersion,
    EmptyTrainingSetId,
    NoSamples,
    ExpectedObjectSample { sample_index: usize },
    InvalidNumericValue { sample_index: usize },
    InvalidSchema(SchemaDefinitionError),
}

impl std::fmt::Display for DiscoveryError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyRepresentationId => write!(formatter, "representation id must not be empty"),
            Self::ZeroVersion => write!(
                formatter,
                "representation version must be greater than zero"
            ),
            Self::EmptyTrainingSetId => write!(formatter, "training set id must not be empty"),
            Self::NoSamples => write!(formatter, "at least one sample is required"),
            Self::ExpectedObjectSample { sample_index } => {
                write!(formatter, "sample {sample_index} is not an object")
            }
            Self::InvalidNumericValue { sample_index } => {
                write!(
                    formatter,
                    "sample {sample_index} contains non-finite numeric data"
                )
            }
            Self::InvalidSchema(error) => {
                write!(formatter, "inferred schema is invalid: {error}")
            }
        }
    }
}

impl std::error::Error for DiscoveryError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infers_union_of_fields_and_marks_missing_fields_optional() {
        let samples = vec![
            DataValue::object([
                ("position".to_owned(), DataValue::Integer(2)),
                ("label".to_owned(), DataValue::Text("A".to_owned())),
            ]),
            DataValue::object([("position".to_owned(), DataValue::Number(3.5))]),
        ];

        let proposal = propose_representation(
            "observed-state",
            1,
            RepresentationKind::Relational,
            "Inferred from observations",
            "training-set-a",
            vec!["episode:1".to_owned(), "episode:2".to_owned()],
            &samples,
        )
        .expect("schema proposal should succeed");

        let position = proposal
            .spec
            .schema
            .fields
            .iter()
            .find(|field| field.name == "position")
            .expect("position field");
        let label = proposal
            .spec
            .schema
            .fields
            .iter()
            .find(|field| field.name == "label")
            .expect("label field");

        assert_eq!(position.kind, ValueKind::Number);
        assert!(position.required);
        assert_eq!(label.kind, ValueKind::Text);
        assert!(!label.required);
        assert_eq!(proposal.summary.optional_field_count, 1);
        assert_eq!(proposal.summary.sample_count, 2);
        assert!(proposal.spec.schema.validate(&samples[0]).is_ok());
        assert!(proposal.spec.schema.validate(&samples[1]).is_ok());
    }

    #[test]
    fn generalizes_incompatible_observed_types_to_any() {
        let samples = vec![
            DataValue::object([("state".to_owned(), DataValue::Integer(1))]),
            DataValue::object([("state".to_owned(), DataValue::Text("ready".to_owned()))]),
        ];
        let proposal = propose_representation(
            "mixed-state",
            1,
            RepresentationKind::Custom("discovered".to_owned()),
            "Mixed state samples",
            "training-set-b",
            Vec::new(),
            &samples,
        )
        .expect("proposal should generalize");

        assert_eq!(proposal.spec.schema.fields[0].kind, ValueKind::Any);
        assert_eq!(proposal.summary.generalized_field_count, 1);
    }

    #[test]
    fn rejects_non_object_samples_instead_of_silently_ignoring_them() {
        let samples = vec![DataValue::Text("not a state object".to_owned())];
        assert_eq!(
            propose_representation(
                "invalid",
                1,
                RepresentationKind::Relational,
                "invalid",
                "training-set-invalid",
                Vec::new(),
                &samples
            ),
            Err(DiscoveryError::ExpectedObjectSample { sample_index: 0 })
        );
    }
}
}

// ---- module: environment ----
pub mod environment {
use crate::action::{ActionDescriptor, AuthorizedAction};
use crate::schema::SchemaDefinition;
use crate::value::DataValue;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnvironmentDescriptor {
    pub id: String,
    pub version: String,
    pub observation_schemas: Vec<SchemaDefinition>,
    pub actions: Vec<ActionDescriptor>,
    pub supports_reset: bool,
}

impl EnvironmentDescriptor {
    pub fn validate(&self) -> Result<(), EnvironmentError> {
        if self.id.trim().is_empty() {
            return Err(EnvironmentError::InvalidDescriptor(
                "environment id must not be empty".to_owned(),
            ));
        }
        if self.version.trim().is_empty() {
            return Err(EnvironmentError::InvalidDescriptor(
                "environment version must not be empty".to_owned(),
            ));
        }

        let mut schema_ids = std::collections::BTreeSet::new();
        for schema in &self.observation_schemas {
            schema
                .validate_definition()
                .map_err(|error| EnvironmentError::InvalidDescriptor(error.to_string()))?;
            if !schema_ids.insert((schema.id.as_str(), schema.version)) {
                return Err(EnvironmentError::InvalidDescriptor(format!(
                    "duplicate observation schema {}@{}",
                    schema.id, schema.version
                )));
            }
        }

        let mut action_ids = std::collections::BTreeSet::new();
        for action in &self.actions {
            if action.id.trim().is_empty() {
                return Err(EnvironmentError::InvalidDescriptor(
                    "action id must not be empty".to_owned(),
                ));
            }
            if !action_ids.insert(action.id.as_str()) {
                return Err(EnvironmentError::InvalidDescriptor(format!(
                    "duplicate action id: {}",
                    action.id
                )));
            }
            action
                .arguments
                .validate_definition()
                .map_err(|error| EnvironmentError::InvalidDescriptor(error.to_string()))?;
        }
        Ok(())
    }

    pub fn validate_authorized_action(
        &self,
        action: &AuthorizedAction,
    ) -> Result<(), EnvironmentError> {
        if action.environment_id() != self.id || action.environment_version() != self.version {
            return Err(EnvironmentError::InvalidAction(
                "authorized action targets a different environment version".to_owned(),
            ));
        }

        let descriptor = self
            .actions
            .iter()
            .find(|descriptor| descriptor.id == action.action_id())
            .ok_or_else(|| {
                EnvironmentError::InvalidAction(
                    "authorized action is no longer declared".to_owned(),
                )
            })?;

        if descriptor.risk != action.risk() {
            return Err(EnvironmentError::InvalidAction(
                "authorized action risk no longer matches the environment descriptor".to_owned(),
            ));
        }

        descriptor
            .arguments
            .validate(action.arguments())
            .map_err(|error| EnvironmentError::InvalidAction(error.to_string()))
    }

    pub fn validate_observation(
        &self,
        observation: &ObservationFrame,
    ) -> Result<(), EnvironmentError> {
        if observation.environment_id != self.id {
            return Err(EnvironmentError::InvalidObservation(
                "observation belongs to a different environment".to_owned(),
            ));
        }

        let schema = self
            .observation_schemas
            .iter()
            .find(|schema| {
                schema.id == observation.schema_id && schema.version == observation.schema_version
            })
            .ok_or_else(|| {
                EnvironmentError::InvalidObservation(format!(
                    "unknown observation schema {}@{}",
                    observation.schema_id, observation.schema_version
                ))
            })?;

        schema
            .validate(&observation.payload)
            .map_err(|error| EnvironmentError::InvalidObservation(error.to_string()))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ObservationFrame {
    pub environment_id: String,
    pub session_id: String,
    pub episode_id: String,
    pub sequence: u64,
    pub observed_at_millis: u64,
    pub schema_id: String,
    pub schema_version: u64,
    pub payload: DataValue,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ActionOutcome {
    pub action_id: String,
    pub completed: bool,
    pub observations: Vec<ObservationFrame>,
    pub feedback: DataValue,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LifecycleOutcome {
    pub episode_id: String,
}

pub trait EnvironmentAdapter {
    fn descriptor(&self) -> &EnvironmentDescriptor;

    fn observe(&mut self) -> Result<ObservationFrame, EnvironmentError>;

    fn execute(&mut self, action: AuthorizedAction) -> Result<ActionOutcome, EnvironmentError>;

    fn reset(&mut self) -> Result<LifecycleOutcome, EnvironmentError> {
        Err(EnvironmentError::UnsupportedOperation("reset"))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EnvironmentError {
    UnsupportedOperation(&'static str),
    InvalidDescriptor(String),
    InvalidObservation(String),
    InvalidAction(String),
    Internal(String),
}

impl std::fmt::Display for EnvironmentError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedOperation(operation) => {
                write!(formatter, "environment does not support {operation}")
            }
            Self::InvalidDescriptor(message)
            | Self::InvalidObservation(message)
            | Self::InvalidAction(message)
            | Self::Internal(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for EnvironmentError {}
}

// ---- module: experience ----
pub mod experience {
use crate::environment::{ActionOutcome, ObservationFrame};
use crate::value::DataValue;

#[derive(Clone, Debug, PartialEq)]
pub enum ExperienceEvent {
    Observation(ObservationFrame),
    ActionProposed {
        action_id: String,
        arguments: DataValue,
    },
    ActionCompleted(ActionOutcome),
    PredictionEvaluated {
        action_id: String,
        predicted: DataValue,
        observed: DataValue,
    },
    EnvironmentResetStarted {
        previous_episode_id: String,
    },
    EnvironmentResetCompleted {
        previous_episode_id: String,
        new_episode_id: String,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExperienceRecord {
    pub sequence: u64,
    pub episode_id: String,
    pub event: ExperienceEvent,
}

#[derive(Clone, Debug, Default)]
pub struct ExperienceLedger {
    next_sequence: u64,
    records: Vec<ExperienceRecord>,
}

impl ExperienceLedger {
    pub fn append(
        &mut self,
        episode_id: impl Into<String>,
        event: ExperienceEvent,
    ) -> Result<u64, LedgerError> {
        let sequence = self.next_sequence;
        self.append_record(ExperienceRecord {
            sequence,
            episode_id: episode_id.into(),
            event,
        })?;
        Ok(sequence)
    }

    pub fn records(&self) -> &[ExperienceRecord] {
        &self.records
    }

    pub fn records_for_episode<'a>(
        &'a self,
        episode_id: &'a str,
    ) -> impl Iterator<Item = &'a ExperienceRecord> + 'a {
        self.records
            .iter()
            .filter(move |record| record.episode_id == episode_id)
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub(crate) fn next_sequence(&self) -> u64 {
        self.next_sequence
    }

    pub(crate) fn append_record(&mut self, record: ExperienceRecord) -> Result<(), LedgerError> {
        let next_sequence = self
            .next_sequence
            .checked_add(1)
            .ok_or(LedgerError::SequenceExhausted)?;

        if record.sequence != self.next_sequence {
            return Err(LedgerError::UnexpectedSequence {
                expected: self.next_sequence,
                actual: record.sequence,
            });
        }

        self.records.push(record);
        self.next_sequence = next_sequence;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LedgerError {
    SequenceExhausted,
    UnexpectedSequence { expected: u64, actual: u64 },
}

impl std::fmt::Display for LedgerError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SequenceExhausted => write!(formatter, "experience sequence is exhausted"),
            Self::UnexpectedSequence { expected, actual } => write!(
                formatter,
                "experience sequence mismatch: expected {expected}, received {actual}"
            ),
        }
    }
}

impl std::error::Error for LedgerError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::DataValue;

    #[test]
    fn appends_records_with_monotonic_sequences() {
        let mut ledger = ExperienceLedger::default();
        let first = ledger
            .append(
                "episode-a",
                ExperienceEvent::PredictionEvaluated {
                    action_id: "wait".to_owned(),
                    predicted: DataValue::Integer(1),
                    observed: DataValue::Integer(1),
                },
            )
            .expect("first append should succeed");
        let second = ledger
            .append(
                "episode-a",
                ExperienceEvent::PredictionEvaluated {
                    action_id: "wait".to_owned(),
                    predicted: DataValue::Integer(2),
                    observed: DataValue::Integer(3),
                },
            )
            .expect("second append should succeed");

        assert_eq!((first, second), (0, 1));
        assert_eq!(ledger.len(), 2);
    }

    #[test]
    fn episode_replay_preserves_global_sequence_order() {
        let mut ledger = ExperienceLedger::default();
        for episode_id in ["episode-a", "episode-b", "episode-a"] {
            ledger
                .append(
                    episode_id,
                    ExperienceEvent::PredictionEvaluated {
                        action_id: "observe".to_owned(),
                        predicted: DataValue::Null,
                        observed: DataValue::Null,
                    },
                )
                .expect("append should succeed");
        }

        let sequences: Vec<_> = ledger
            .records_for_episode("episode-a")
            .map(|record| record.sequence)
            .collect();
        assert_eq!(sequences, vec![0, 2]);
    }
}
}

// ---- module: experience_journal ----
pub mod experience_journal {
//! Dependency-free, versioned append-only persistence for experience records.
//!
//! Each frame contains a magic marker, format version, payload length, CRC-32,
//! and a deterministic binary encoding of one record. CRC-32 detects accidental
//! corruption; it is not an authenticity or tamper-resistance mechanism.
//!
//! A journal is intended for a single writer. Every successful append calls
//! File::sync_all before updating the in-memory view. Filesystem and hardware
//! durability guarantees still depend on the host platform and storage stack.

use crate::environment::{ActionOutcome, ObservationFrame};
use crate::experience::{ExperienceEvent, ExperienceLedger, ExperienceRecord, LedgerError};
use crate::value::DataValue;
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

const FRAME_MAGIC: [u8; 4] = *b"5413";
const LEGACY_FORMAT_VERSION: u16 = 1;
const PREVIOUS_FORMAT_VERSION: u16 = 2;
const FORMAT_VERSION: u16 = 3;
const HEADER_SIZE: usize = 14;
pub(crate) const MAX_FRAME_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;
const MAX_VALUE_NESTING: usize = 128;
const MAX_COLLECTION_ITEMS: usize = 100_000;

trait JournalStorage: Read + Write + Seek + Send + Sync {
    fn sync_all(&mut self) -> io::Result<()>;
    fn set_len(&mut self, length: u64) -> io::Result<()>;
}

impl JournalStorage for File {
    fn sync_all(&mut self) -> io::Result<()> {
        File::sync_all(self)
    }

    fn set_len(&mut self, length: u64) -> io::Result<()> {
        File::set_len(self, length)
    }
}

#[derive(Clone, Debug, PartialEq)]
struct IdempotencyEntry {
    sequence: u64,
    episode_id: String,
    event: ExperienceEvent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdempotentAppendOutcome {
    Appended { sequence: u64 },
    AlreadyPresent { sequence: u64 },
}

pub struct ExperienceJournal {
    file: Box<dyn JournalStorage>,
    ledger: ExperienceLedger,
    idempotency_index: BTreeMap<String, IdempotencyEntry>,
    poisoned: bool,
}

impl ExperienceJournal {
    /// Opens or creates a journal, rebuilding the in-memory ledger from its frames.
    ///
    /// An incomplete final header or payload is treated as a torn tail and
    /// truncated. A complete frame with invalid magic, checksum, encoding, or
    /// sequence is reported as corruption and is never silently discarded.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, JournalError> {
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)?;
        Self::from_storage(Box::new(file))
    }

    fn from_storage(mut file: Box<dyn JournalStorage>) -> Result<Self, JournalError> {
        let (ledger, idempotency_index) = scan_and_recover(file.as_mut())?;
        file.seek(SeekFrom::End(0))?;

        Ok(Self {
            file,
            ledger,
            idempotency_index,
            poisoned: false,
        })
    }

    /// Appends and synchronizes one record before making it visible in memory.
    ///
    /// If writing or synchronization fails, this instance is poisoned and must
    /// be reopened. The outcome may be ambiguous after a synchronization error:
    /// reopening determines whether the frame reached the journal.
    pub fn append(
        &mut self,
        episode_id: impl Into<String>,
        event: ExperienceEvent,
    ) -> Result<u64, JournalError> {
        self.append_record(None, episode_id.into(), event)
    }

    /// Appends an event once for a caller-supplied stable key.
    ///
    /// Retrying the same key with the exact same episode and event returns
    /// AlreadyPresent without another write. Reusing a key for different
    /// content fails with IdempotencyConflict. Keys survive journal reopen.
    pub fn append_idempotent(
        &mut self,
        idempotency_key: impl Into<String>,
        episode_id: impl Into<String>,
        event: ExperienceEvent,
    ) -> Result<IdempotentAppendOutcome, JournalError> {
        if self.poisoned {
            return Err(JournalError::Poisoned);
        }
        let idempotency_key = idempotency_key.into();
        let episode_id = episode_id.into();
        if idempotency_key.trim().is_empty() {
            return Err(JournalError::InvalidIdempotencyKey);
        }
        if let Some(existing) = self.idempotency_index.get(&idempotency_key) {
            if existing.episode_id == episode_id && existing.event == event {
                return Ok(IdempotentAppendOutcome::AlreadyPresent {
                    sequence: existing.sequence,
                });
            }
            return Err(JournalError::IdempotencyConflict);
        }

        let sequence = self.append_record(Some(idempotency_key), episode_id, event)?;
        Ok(IdempotentAppendOutcome::Appended { sequence })
    }

    fn append_record(
        &mut self,
        idempotency_key: Option<String>,
        episode_id: String,
        event: ExperienceEvent,
    ) -> Result<u64, JournalError> {
        if self.poisoned {
            return Err(JournalError::Poisoned);
        }

        let sequence = self.ledger.next_sequence();
        sequence
            .checked_add(1)
            .ok_or(JournalError::Ledger(LedgerError::SequenceExhausted))?;

        let record = ExperienceRecord {
            sequence,
            episode_id: episode_id.clone(),
            event: event.clone(),
        };
        let frame = encode_frame(&record, idempotency_key.as_deref())?;

        if let Err(error) = self
            .file
            .seek(SeekFrom::End(0))
            .and_then(|_| self.file.write_all(&frame))
            .and_then(|_| self.file.sync_all())
        {
            self.poisoned = true;
            return Err(JournalError::Io(error));
        }

        if let Err(error) = self.ledger.append_record(record) {
            self.poisoned = true;
            return Err(JournalError::Ledger(error));
        }
        if let Some(key) = idempotency_key {
            self.idempotency_index.insert(
                key,
                IdempotencyEntry {
                    sequence,
                    episode_id,
                    event,
                },
            );
        }

        Ok(sequence)
    }

    /// Checks whether an idempotency key has already been committed.
    /// This is not a reservation; callers must still append with append_idempotent.
    pub fn has_idempotency_key(&self, key: &str) -> bool {
        self.idempotency_index.contains_key(key)
    }

    pub fn records(&self) -> &[ExperienceRecord] {
        self.ledger.records()
    }

    /// Returns events for one episode in their original global append order.
    pub fn replay_episode<'a>(
        &'a self,
        episode_id: &'a str,
    ) -> impl Iterator<Item = &'a ExperienceRecord> + 'a {
        self.ledger.records_for_episode(episode_id)
    }

    pub fn len(&self) -> usize {
        self.ledger.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ledger.is_empty()
    }

    pub fn ledger(&self) -> &ExperienceLedger {
        &self.ledger
    }
}

fn scan_and_recover(
    file: &mut dyn JournalStorage,
) -> Result<(ExperienceLedger, BTreeMap<String, IdempotencyEntry>), JournalError> {
    file.seek(SeekFrom::Start(0))?;
    let mut ledger = ExperienceLedger::default();
    let mut idempotency_index = BTreeMap::new();
    let mut offset = 0_u64;

    loop {
        let mut header = [0_u8; HEADER_SIZE];
        match file.read_exact(&mut header) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                truncate_incomplete_tail(file, offset)?;
                break;
            }
            Err(error) => return Err(JournalError::Io(error)),
        }

        if header[..4] != FRAME_MAGIC {
            return Err(JournalError::CorruptFrame {
                offset,
                reason: "invalid frame marker".to_owned(),
            });
        }

        let version = u16::from_le_bytes([header[4], header[5]]);
        if version != LEGACY_FORMAT_VERSION
            && version != PREVIOUS_FORMAT_VERSION
            && version != FORMAT_VERSION
        {
            return Err(JournalError::UnsupportedVersion(version));
        }

        let payload_length =
            u32::from_le_bytes([header[6], header[7], header[8], header[9]]) as usize;
        if payload_length > MAX_FRAME_PAYLOAD_BYTES {
            return Err(JournalError::FrameTooLarge {
                size: payload_length,
                maximum: MAX_FRAME_PAYLOAD_BYTES,
            });
        }

        let expected_checksum =
            u32::from_le_bytes([header[10], header[11], header[12], header[13]]);
        let mut payload = vec![0_u8; payload_length];
        match file.read_exact(&mut payload) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                truncate_incomplete_tail(file, offset)?;
                break;
            }
            Err(error) => return Err(JournalError::Io(error)),
        }

        if crc32(&payload) != expected_checksum {
            return Err(JournalError::CorruptFrame {
                offset,
                reason: "CRC-32 checksum mismatch".to_owned(),
            });
        }

        let (record, idempotency_key) = decode_record(&payload, version)
            .map_err(|reason| JournalError::CorruptFrame { offset, reason })?;
        ledger
            .append_record(record.clone())
            .map_err(JournalError::Ledger)?;
        if let Some(key) = idempotency_key {
            if key.trim().is_empty() {
                return Err(JournalError::CorruptFrame {
                    offset,
                    reason: "idempotency key must not be empty".to_owned(),
                });
            }
            let entry = IdempotencyEntry {
                sequence: record.sequence,
                episode_id: record.episode_id.clone(),
                event: record.event.clone(),
            };
            if idempotency_index.insert(key, entry).is_some() {
                return Err(JournalError::CorruptFrame {
                    offset,
                    reason: "duplicate idempotency key".to_owned(),
                });
            }
        }

        offset = offset
            .checked_add(HEADER_SIZE as u64)
            .and_then(|value| value.checked_add(payload_length as u64))
            .ok_or_else(|| JournalError::CorruptFrame {
                offset,
                reason: "journal offset overflow".to_owned(),
            })?;
    }

    Ok((ledger, idempotency_index))
}

fn truncate_incomplete_tail(
    file: &mut dyn JournalStorage,
    valid_length: u64,
) -> Result<(), JournalError> {
    file.set_len(valid_length)?;
    file.sync_all()?;
    Ok(())
}

fn encode_frame(
    record: &ExperienceRecord,
    idempotency_key: Option<&str>,
) -> Result<Vec<u8>, JournalError> {
    let mut encoder = Encoder::default();
    encoder.put_u64(record.sequence);
    encoder.put_string(&record.episode_id)?;
    encoder.put_optional_string(idempotency_key)?;
    encoder.put_event(&record.event, 0)?;

    let payload = encoder.bytes;
    if payload.len() > MAX_FRAME_PAYLOAD_BYTES {
        return Err(JournalError::FrameTooLarge {
            size: payload.len(),
            maximum: MAX_FRAME_PAYLOAD_BYTES,
        });
    }

    let payload_length = u32::try_from(payload.len()).map_err(|_| JournalError::FrameTooLarge {
        size: payload.len(),
        maximum: MAX_FRAME_PAYLOAD_BYTES,
    })?;
    let mut frame = Vec::with_capacity(HEADER_SIZE + payload.len());
    frame.extend_from_slice(&FRAME_MAGIC);
    frame.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    frame.extend_from_slice(&payload_length.to_le_bytes());
    frame.extend_from_slice(&crc32(&payload).to_le_bytes());
    frame.extend_from_slice(&payload);
    Ok(frame)
}

fn decode_record(
    payload: &[u8],
    version: u16,
) -> Result<(ExperienceRecord, Option<String>), String> {
    let mut decoder = Decoder::new(payload);
    let sequence = decoder.read_u64()?;
    let episode_id = decoder.read_string()?;
    let idempotency_key = if version >= PREVIOUS_FORMAT_VERSION {
        decoder.read_optional_string()?
    } else {
        None
    };
    let event = decoder.read_event(0)?;
    if decoder.remaining() != 0 {
        return Err("record contains trailing payload bytes".to_owned());
    }

    Ok((
        ExperienceRecord {
            sequence,
            episode_id,
            event,
        },
        idempotency_key,
    ))
}

#[derive(Default)]
struct Encoder {
    bytes: Vec<u8>,
    encoded_collection_items: usize,
}

impl Encoder {
    fn put_u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    fn put_bool(&mut self, value: bool) {
        self.put_u8(u8::from(value));
    }

    fn put_u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn put_u64(&mut self, value: u64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn put_i64(&mut self, value: i64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn put_f64(&mut self, value: f64) -> Result<(), JournalError> {
        if !value.is_finite() {
            return Err(JournalError::InvalidNumber);
        }
        self.put_u64(value.to_bits());
        Ok(())
    }

    fn put_length(&mut self, length: usize) -> Result<(), JournalError> {
        let length = u32::try_from(length).map_err(|_| JournalError::FrameTooLarge {
            size: length,
            maximum: MAX_FRAME_PAYLOAD_BYTES,
        })?;
        self.put_u32(length);
        Ok(())
    }

    fn put_count(&mut self, count: usize) -> Result<(), JournalError> {
        let total = self.encoded_collection_items.checked_add(count).ok_or(
            JournalError::CollectionTooLarge {
                size: usize::MAX,
                maximum: MAX_COLLECTION_ITEMS,
            },
        )?;
        if count > MAX_COLLECTION_ITEMS || total > MAX_COLLECTION_ITEMS {
            return Err(JournalError::CollectionTooLarge {
                size: total.max(count),
                maximum: MAX_COLLECTION_ITEMS,
            });
        }
        self.encoded_collection_items = total;
        self.put_length(count)
    }

    fn put_optional_string(&mut self, value: Option<&str>) -> Result<(), JournalError> {
        match value {
            Some(value) => {
                self.put_u8(1);
                self.put_string(value)?;
            }
            None => self.put_u8(0),
        }
        Ok(())
    }

    fn put_string(&mut self, value: &str) -> Result<(), JournalError> {
        let projected_size = self
            .bytes
            .len()
            .checked_add(4)
            .and_then(|size| size.checked_add(value.len()))
            .ok_or(JournalError::FrameTooLarge {
                size: usize::MAX,
                maximum: MAX_FRAME_PAYLOAD_BYTES,
            })?;
        if projected_size > MAX_FRAME_PAYLOAD_BYTES {
            return Err(JournalError::FrameTooLarge {
                size: projected_size,
                maximum: MAX_FRAME_PAYLOAD_BYTES,
            });
        }
        self.put_length(value.len())?;
        self.bytes.extend_from_slice(value.as_bytes());
        Ok(())
    }

    fn put_observation(
        &mut self,
        value: &ObservationFrame,
        depth: usize,
    ) -> Result<(), JournalError> {
        self.put_string(&value.environment_id)?;
        self.put_string(&value.session_id)?;
        self.put_string(&value.episode_id)?;
        self.put_u64(value.sequence);
        self.put_u64(value.observed_at_millis);
        self.put_string(&value.schema_id)?;
        self.put_u64(value.schema_version);
        self.put_value(&value.payload, depth + 1)
    }

    fn put_event(&mut self, value: &ExperienceEvent, depth: usize) -> Result<(), JournalError> {
        match value {
            ExperienceEvent::Observation(observation) => {
                self.put_u8(0);
                self.put_observation(observation, depth)?;
            }
            ExperienceEvent::ActionProposed {
                action_id,
                arguments,
            } => {
                self.put_u8(1);
                self.put_string(action_id)?;
                self.put_value(arguments, depth + 1)?;
            }
            ExperienceEvent::ActionCompleted(outcome) => {
                self.put_u8(2);
                self.put_string(&outcome.action_id)?;
                self.put_bool(outcome.completed);
                self.put_count(outcome.observations.len())?;
                for observation in &outcome.observations {
                    self.put_observation(observation, depth)?;
                }
                self.put_value(&outcome.feedback, depth + 1)?;
            }
            ExperienceEvent::PredictionEvaluated {
                action_id,
                predicted,
                observed,
            } => {
                self.put_u8(3);
                self.put_string(action_id)?;
                self.put_value(predicted, depth + 1)?;
                self.put_value(observed, depth + 1)?;
            }
            ExperienceEvent::EnvironmentResetStarted {
                previous_episode_id,
            } => {
                self.put_u8(4);
                self.put_string(previous_episode_id)?;
            }
            ExperienceEvent::EnvironmentResetCompleted {
                previous_episode_id,
                new_episode_id,
            } => {
                self.put_u8(5);
                self.put_string(previous_episode_id)?;
                self.put_string(new_episode_id)?;
            }
        }
        Ok(())
    }

    fn put_value(&mut self, value: &DataValue, depth: usize) -> Result<(), JournalError> {
        if depth > MAX_VALUE_NESTING {
            return Err(JournalError::NestingLimitExceeded);
        }

        match value {
            DataValue::Null => self.put_u8(0),
            DataValue::Bool(value) => {
                self.put_u8(1);
                self.put_bool(*value);
            }
            DataValue::Integer(value) => {
                self.put_u8(2);
                self.put_i64(*value);
            }
            DataValue::Number(value) => {
                self.put_u8(3);
                self.put_f64(*value)?;
            }
            DataValue::Text(value) => {
                self.put_u8(4);
                self.put_string(value)?;
            }
            DataValue::Sequence(values) => {
                self.put_u8(5);
                self.put_count(values.len())?;
                for value in values {
                    self.put_value(value, depth + 1)?;
                }
            }
            DataValue::Object(values) => {
                self.put_u8(6);
                self.put_count(values.len())?;
                for (key, value) in values {
                    self.put_string(key)?;
                    self.put_value(value, depth + 1)?;
                }
            }
            DataValue::BlobRef(value) => {
                self.put_u8(7);
                self.put_string(value)?;
            }
        }
        Ok(())
    }
}

struct Decoder<'a> {
    bytes: &'a [u8],
    offset: usize,
    decoded_collection_items: usize,
}

impl<'a> Decoder<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            offset: 0,
            decoded_collection_items: 0,
        }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.offset)
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8], String> {
        let end = self
            .offset
            .checked_add(length)
            .ok_or_else(|| "payload offset overflow".to_owned())?;
        if end > self.bytes.len() {
            return Err("unexpected end of record payload".to_owned());
        }
        let value = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(value)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn read_bool(&mut self) -> Result<bool, String> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("invalid boolean tag".to_owned()),
        }
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let bytes = self.take(8)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        let bytes = self.take(8)?;
        Ok(i64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    fn read_count(&mut self, minimum_item_bytes: usize) -> Result<usize, String> {
        let count = self.read_u32()? as usize;
        if count > MAX_COLLECTION_ITEMS {
            return Err("collection length exceeds configured item limit".to_owned());
        }
        let maximum_count = self.remaining() / minimum_item_bytes;
        if count > maximum_count {
            return Err("collection length exceeds remaining payload".to_owned());
        }
        let total = self
            .decoded_collection_items
            .checked_add(count)
            .ok_or_else(|| "decoded collection item count overflow".to_owned())?;
        if total > MAX_COLLECTION_ITEMS {
            return Err("record exceeds configured total collection item limit".to_owned());
        }
        self.decoded_collection_items = total;
        Ok(count)
    }

    fn read_optional_string(&mut self) -> Result<Option<String>, String> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_string()?)),
            _ => Err("invalid optional string tag".to_owned()),
        }
    }

    fn read_string(&mut self) -> Result<String, String> {
        let length = self.read_u32()? as usize;
        let bytes = self.take(length)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| "string is not valid UTF-8".to_owned())
    }

    fn read_observation(&mut self, depth: usize) -> Result<ObservationFrame, String> {
        Ok(ObservationFrame {
            environment_id: self.read_string()?,
            session_id: self.read_string()?,
            episode_id: self.read_string()?,
            sequence: self.read_u64()?,
            observed_at_millis: self.read_u64()?,
            schema_id: self.read_string()?,
            schema_version: self.read_u64()?,
            payload: self.read_value(depth + 1)?,
        })
    }

    fn read_event(&mut self, depth: usize) -> Result<ExperienceEvent, String> {
        match self.read_u8()? {
            0 => Ok(ExperienceEvent::Observation(self.read_observation(depth)?)),
            1 => Ok(ExperienceEvent::ActionProposed {
                action_id: self.read_string()?,
                arguments: self.read_value(depth + 1)?,
            }),
            2 => {
                let action_id = self.read_string()?;
                let completed = self.read_bool()?;
                let count = self.read_count(41)?;
                let mut observations = Vec::with_capacity(count);
                for _ in 0..count {
                    observations.push(self.read_observation(depth)?);
                }
                let feedback = self.read_value(depth + 1)?;
                Ok(ExperienceEvent::ActionCompleted(ActionOutcome {
                    action_id,
                    completed,
                    observations,
                    feedback,
                }))
            }
            3 => Ok(ExperienceEvent::PredictionEvaluated {
                action_id: self.read_string()?,
                predicted: self.read_value(depth + 1)?,
                observed: self.read_value(depth + 1)?,
            }),
            4 => Ok(ExperienceEvent::EnvironmentResetStarted {
                previous_episode_id: self.read_string()?,
            }),
            5 => Ok(ExperienceEvent::EnvironmentResetCompleted {
                previous_episode_id: self.read_string()?,
                new_episode_id: self.read_string()?,
            }),
            _ => Err("unknown experience event tag".to_owned()),
        }
    }

    fn read_value(&mut self, depth: usize) -> Result<DataValue, String> {
        if depth > MAX_VALUE_NESTING {
            return Err("value nesting limit exceeded".to_owned());
        }

        match self.read_u8()? {
            0 => Ok(DataValue::Null),
            1 => Ok(DataValue::Bool(self.read_bool()?)),
            2 => Ok(DataValue::Integer(self.read_i64()?)),
            3 => {
                let value = f64::from_bits(self.read_u64()?);
                if !value.is_finite() {
                    return Err("non-finite number in record".to_owned());
                }
                Ok(DataValue::Number(value))
            }
            4 => Ok(DataValue::Text(self.read_string()?)),
            5 => {
                let count = self.read_count(1)?;
                let mut values = Vec::with_capacity(count);
                for _ in 0..count {
                    values.push(self.read_value(depth + 1)?);
                }
                Ok(DataValue::Sequence(values))
            }
            6 => {
                let count = self.read_count(5)?;
                let mut values = BTreeMap::new();
                for _ in 0..count {
                    let key = self.read_string()?;
                    let value = self.read_value(depth + 1)?;
                    if values.insert(key, value).is_some() {
                        return Err("object contains a duplicate key".to_owned());
                    }
                }
                Ok(DataValue::Object(values))
            }
            7 => Ok(DataValue::BlobRef(self.read_string()?)),
            _ => Err("unknown data value tag".to_owned()),
        }
    }
}

pub(crate) fn encode_data_value(value: &DataValue) -> Result<Vec<u8>, JournalError> {
    let mut encoder = Encoder::default();
    encoder.put_value(value, 0)?;
    if encoder.bytes.len() > MAX_FRAME_PAYLOAD_BYTES {
        return Err(JournalError::FrameTooLarge {
            size: encoder.bytes.len(),
            maximum: MAX_FRAME_PAYLOAD_BYTES,
        });
    }
    Ok(encoder.bytes)
}

pub(crate) fn decode_data_value(bytes: &[u8]) -> Result<DataValue, JournalError> {
    if bytes.len() > MAX_FRAME_PAYLOAD_BYTES {
        return Err(JournalError::FrameTooLarge {
            size: bytes.len(),
            maximum: MAX_FRAME_PAYLOAD_BYTES,
        });
    }
    let mut decoder = Decoder::new(bytes);
    let value = decoder
        .read_value(0)
        .map_err(|reason| JournalError::CorruptFrame { offset: 0, reason })?;
    if decoder.remaining() != 0 {
        return Err(JournalError::CorruptFrame {
            offset: 0,
            reason: "checkpoint payload contains trailing bytes".to_owned(),
        });
    }
    Ok(value)
}

pub(crate) fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0_u32;
    for byte in bytes {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            let mask = 0_u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

#[derive(Debug)]
pub enum JournalError {
    Io(io::Error),
    Ledger(LedgerError),
    UnsupportedVersion(u16),
    FrameTooLarge { size: usize, maximum: usize },
    CorruptFrame { offset: u64, reason: String },
    InvalidNumber,
    InvalidIdempotencyKey,
    IdempotencyConflict,
    CollectionTooLarge { size: usize, maximum: usize },
    NestingLimitExceeded,
    Poisoned,
}

impl std::fmt::Display for JournalError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "journal I/O error: {error}"),
            Self::Ledger(error) => write!(formatter, "journal ledger error: {error}"),
            Self::UnsupportedVersion(version) => {
                write!(formatter, "unsupported journal format version: {version}")
            }
            Self::FrameTooLarge { size, maximum } => {
                write!(
                    formatter,
                    "journal frame size {size} exceeds limit {maximum}"
                )
            }
            Self::CorruptFrame { offset, reason } => {
                write!(
                    formatter,
                    "corrupt journal frame at byte {offset}: {reason}"
                )
            }
            Self::InvalidNumber => write!(formatter, "journal cannot encode a non-finite number"),
            Self::InvalidIdempotencyKey => write!(formatter, "idempotency key must not be empty"),
            Self::IdempotencyConflict => write!(
                formatter,
                "idempotency key was already used for a different episode or event"
            ),
            Self::CollectionTooLarge { size, maximum } => write!(
                formatter,
                "journal collection size {size} exceeds limit {maximum}"
            ),
            Self::NestingLimitExceeded => {
                write!(formatter, "journal value nesting limit exceeded")
            }
            Self::Poisoned => write!(
                formatter,
                "journal is unusable after a write failure; reopen it to recover"
            ),
        }
    }
}

impl std::error::Error for JournalError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Ledger(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for JournalError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_FILE_ID: AtomicU64 = AtomicU64::new(0);

    #[derive(Clone, Default)]
    struct FaultInjectingStorage {
        shared: std::sync::Arc<std::sync::Mutex<FaultInjectingState>>,
        cursor: u64,
    }

    #[derive(Default)]
    struct FaultInjectingState {
        bytes: Vec<u8>,
        write_failure_after: Option<usize>,
        fail_next_sync: bool,
    }

    impl FaultInjectingStorage {
        fn fail_write_after(&self, bytes: usize) {
            self.shared
                .lock()
                .expect("storage lock")
                .write_failure_after = Some(bytes);
        }

        fn fail_next_sync(&self) {
            self.shared.lock().expect("storage lock").fail_next_sync = true;
        }

        fn snapshot_bytes(&self) -> Vec<u8> {
            self.shared.lock().expect("storage lock").bytes.clone()
        }
    }

    impl Read for FaultInjectingStorage {
        fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
            let state = self
                .shared
                .lock()
                .map_err(|_| io::Error::other("fault storage lock poisoned"))?;
            let start = usize::try_from(self.cursor)
                .map_err(|_| io::Error::other("cursor does not fit usize"))?;
            if start >= state.bytes.len() {
                return Ok(0);
            }
            let count = output.len().min(state.bytes.len() - start);
            output[..count].copy_from_slice(&state.bytes[start..start + count]);
            self.cursor += count as u64;
            Ok(count)
        }
    }

    impl Write for FaultInjectingStorage {
        fn write(&mut self, input: &[u8]) -> io::Result<usize> {
            let mut state = self
                .shared
                .lock()
                .map_err(|_| io::Error::other("fault storage lock poisoned"))?;
            let allowed = match state.write_failure_after {
                Some(0) => {
                    state.write_failure_after = None;
                    return Err(io::Error::other("injected partial-write failure"));
                }
                Some(remaining) => remaining.min(input.len()),
                None => input.len(),
            };
            let start = usize::try_from(self.cursor)
                .map_err(|_| io::Error::other("cursor does not fit usize"))?;
            let end = start
                .checked_add(allowed)
                .ok_or_else(|| io::Error::other("write offset overflow"))?;
            if start > state.bytes.len() {
                state.bytes.resize(start, 0);
            }
            if end > state.bytes.len() {
                state.bytes.resize(end, 0);
            }
            state.bytes[start..end].copy_from_slice(&input[..allowed]);
            self.cursor = end as u64;
            if let Some(remaining) = state.write_failure_after {
                state.write_failure_after = Some(remaining - allowed);
            }
            Ok(allowed)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Seek for FaultInjectingStorage {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            let length = self
                .shared
                .lock()
                .map_err(|_| io::Error::other("fault storage lock poisoned"))?
                .bytes
                .len() as i128;
            let base = match position {
                SeekFrom::Start(value) => {
                    self.cursor = value;
                    return Ok(value);
                }
                SeekFrom::End(_) => length,
                SeekFrom::Current(_) => self.cursor as i128,
            };
            let delta = match position {
                SeekFrom::End(value) | SeekFrom::Current(value) => value as i128,
                SeekFrom::Start(_) => unreachable!(),
            };
            let next = base + delta;
            if !(0..=u64::MAX as i128).contains(&next) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid seek position",
                ));
            }
            self.cursor = next as u64;
            Ok(self.cursor)
        }
    }

    impl JournalStorage for FaultInjectingStorage {
        fn sync_all(&mut self) -> io::Result<()> {
            let mut state = self
                .shared
                .lock()
                .map_err(|_| io::Error::other("fault storage lock poisoned"))?;
            if state.fail_next_sync {
                state.fail_next_sync = false;
                return Err(io::Error::other("injected sync failure"));
            }
            Ok(())
        }

        fn set_len(&mut self, length: u64) -> io::Result<()> {
            let mut state = self
                .shared
                .lock()
                .map_err(|_| io::Error::other("fault storage lock poisoned"))?;
            let length = usize::try_from(length)
                .map_err(|_| io::Error::other("file length does not fit usize"))?;
            state.bytes.truncate(length);
            if state.bytes.len() < length {
                state.bytes.resize(length, 0);
            }
            Ok(())
        }
    }

    fn prediction_event(value: i64) -> ExperienceEvent {
        ExperienceEvent::PredictionEvaluated {
            action_id: "record".to_owned(),
            predicted: DataValue::Integer(value),
            observed: DataValue::Integer(value),
        }
    }

    fn test_path() -> std::path::PathBuf {
        let id = NEXT_FILE_ID.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "5413-experience-journal-{}-{id}.bin",
            std::process::id()
        ))
    }

    fn sample_observation(episode_id: &str) -> ObservationFrame {
        ObservationFrame {
            environment_id: "test-world".to_owned(),
            session_id: "session-1".to_owned(),
            episode_id: episode_id.to_owned(),
            sequence: 9,
            observed_at_millis: 1234,
            schema_id: "state".to_owned(),
            schema_version: 2,
            payload: DataValue::object([
                (
                    "nested".to_owned(),
                    DataValue::Sequence(vec![
                        DataValue::Integer(-7),
                        DataValue::Number(0.25),
                        DataValue::BlobRef("blob-1".to_owned()),
                    ]),
                ),
                ("ready".to_owned(), DataValue::Bool(true)),
            ]),
        }
    }

    #[test]
    fn all_event_variants_round_trip_after_reopen() {
        let path = test_path();
        let expected = vec![
            ExperienceRecord {
                sequence: 0,
                episode_id: "episode-a".to_owned(),
                event: ExperienceEvent::Observation(sample_observation("episode-a")),
            },
            ExperienceRecord {
                sequence: 1,
                episode_id: "episode-b".to_owned(),
                event: ExperienceEvent::ActionProposed {
                    action_id: "move".to_owned(),
                    arguments: DataValue::object([(
                        "delta".to_owned(),
                        DataValue::Sequence(vec![DataValue::Number(1.5), DataValue::Integer(2)]),
                    )]),
                },
            },
            ExperienceRecord {
                sequence: 2,
                episode_id: "episode-a".to_owned(),
                event: ExperienceEvent::ActionCompleted(ActionOutcome {
                    action_id: "move".to_owned(),
                    completed: true,
                    observations: vec![sample_observation("episode-a")],
                    feedback: DataValue::Text("ok".to_owned()),
                }),
            },
            ExperienceRecord {
                sequence: 3,
                episode_id: "episode-a".to_owned(),
                event: ExperienceEvent::PredictionEvaluated {
                    action_id: "move".to_owned(),
                    predicted: DataValue::Number(2.0),
                    observed: DataValue::Number(2.25),
                },
            },
            ExperienceRecord {
                sequence: 4,
                episode_id: "episode-a".to_owned(),
                event: ExperienceEvent::EnvironmentResetStarted {
                    previous_episode_id: "episode-a".to_owned(),
                },
            },
            ExperienceRecord {
                sequence: 5,
                episode_id: "episode-c".to_owned(),
                event: ExperienceEvent::EnvironmentResetCompleted {
                    previous_episode_id: "episode-a".to_owned(),
                    new_episode_id: "episode-c".to_owned(),
                },
            },
        ];

        {
            let mut journal = ExperienceJournal::open(&path).expect("journal should open");
            for record in &expected {
                let sequence = journal
                    .append(record.episode_id.clone(), record.event.clone())
                    .expect("append should succeed");
                assert_eq!(sequence, record.sequence);
            }
        }

        {
            let journal = ExperienceJournal::open(&path).expect("journal should reopen");
            assert_eq!(journal.records(), expected.as_slice());
            let episode_sequences: Vec<_> = journal
                .replay_episode("episode-a")
                .map(|record| record.sequence)
                .collect();
            assert_eq!(episode_sequences, vec![0, 2, 3, 4]);
        }

        fs::remove_file(path).expect("test journal should be removed");
    }

    #[test]
    fn incomplete_final_frame_is_truncated_and_next_append_reuses_sequence() {
        let path = test_path();
        {
            let mut journal = ExperienceJournal::open(&path).expect("journal should open");
            journal
                .append(
                    "episode-a",
                    ExperienceEvent::PredictionEvaluated {
                        action_id: "a".to_owned(),
                        predicted: DataValue::Integer(1),
                        observed: DataValue::Integer(1),
                    },
                )
                .expect("first append should succeed");
            journal
                .append(
                    "episode-a",
                    ExperienceEvent::PredictionEvaluated {
                        action_id: "b".to_owned(),
                        predicted: DataValue::Integer(2),
                        observed: DataValue::Integer(2),
                    },
                )
                .expect("second append should succeed");
        }

        let original_length = fs::metadata(&path).expect("metadata should exist").len();
        let file = OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("journal should open for truncation");
        file.set_len(original_length - 3)
            .expect("tail should be truncated");
        drop(file);

        {
            let mut journal = ExperienceJournal::open(&path).expect("torn tail should recover");
            assert_eq!(journal.len(), 1);
            let sequence = journal
                .append(
                    "episode-a",
                    ExperienceEvent::PredictionEvaluated {
                        action_id: "recovered".to_owned(),
                        predicted: DataValue::Integer(3),
                        observed: DataValue::Integer(3),
                    },
                )
                .expect("append after recovery should succeed");
            assert_eq!(sequence, 1);
        }

        let journal = ExperienceJournal::open(&path).expect("recovered journal should reopen");
        assert_eq!(journal.records().len(), 2);
        assert_eq!(journal.records()[1].sequence, 1);
        drop(journal);
        fs::remove_file(path).expect("test journal should be removed");
    }

    #[test]
    fn complete_frame_checksum_corruption_is_not_silently_recovered() {
        let path = test_path();
        {
            let mut journal = ExperienceJournal::open(&path).expect("journal should open");
            journal
                .append(
                    "episode-a",
                    ExperienceEvent::PredictionEvaluated {
                        action_id: "a".to_owned(),
                        predicted: DataValue::Integer(1),
                        observed: DataValue::Integer(1),
                    },
                )
                .expect("append should succeed");
        }

        let mut bytes = fs::read(&path).expect("journal should be readable");
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        fs::write(&path, bytes).expect("corruption should be written");

        let result = ExperienceJournal::open(&path);
        assert!(matches!(result, Err(JournalError::CorruptFrame { .. })));
        fs::remove_file(path).expect("test journal should be removed");
    }

    #[test]
    fn unsupported_format_versions_fail_closed() {
        let path = test_path();
        {
            let mut journal = ExperienceJournal::open(&path).expect("journal should open");
            journal
                .append(
                    "episode-a",
                    ExperienceEvent::PredictionEvaluated {
                        action_id: "a".to_owned(),
                        predicted: DataValue::Integer(1),
                        observed: DataValue::Integer(1),
                    },
                )
                .expect("append should succeed");
        }

        let mut bytes = fs::read(&path).expect("journal should be readable");
        bytes[4] = 4;
        fs::write(&path, bytes).expect("version should be changed");

        assert!(matches!(
            ExperienceJournal::open(&path),
            Err(JournalError::UnsupportedVersion(4))
        ));
        fs::remove_file(path).expect("test journal should be removed");
    }

    #[test]
    fn legacy_v2_idempotency_frames_remain_readable_and_extend_with_v3_reset_events() {
        let path = test_path();
        let mut encoder = Encoder::default();
        encoder.put_u64(0);
        encoder
            .put_string("v2-episode")
            .expect("episode should encode");
        encoder
            .put_optional_string(Some("v2-stable-key"))
            .expect("idempotency key should encode");
        encoder
            .put_event(&prediction_event(12), 0)
            .expect("event should encode");
        let payload = encoder.bytes;
        let mut frame = Vec::new();
        frame.extend_from_slice(&FRAME_MAGIC);
        frame.extend_from_slice(&PREVIOUS_FORMAT_VERSION.to_le_bytes());
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(&crc32(&payload).to_le_bytes());
        frame.extend_from_slice(&payload);
        fs::write(&path, frame).expect("v2 frame should be written");

        {
            let mut journal = ExperienceJournal::open(&path).expect("v2 journal should open");
            assert_eq!(
                journal
                    .append_idempotent("v2-stable-key", "v2-episode", prediction_event(12))
                    .expect("v2 idempotency index should be restored"),
                IdempotentAppendOutcome::AlreadyPresent { sequence: 0 }
            );
            assert_eq!(
                journal
                    .append_idempotent(
                        "reset-start",
                        "v2-episode",
                        ExperienceEvent::EnvironmentResetStarted {
                            previous_episode_id: "v2-episode".to_owned(),
                        },
                    )
                    .expect("v3 reset event should append"),
                IdempotentAppendOutcome::Appended { sequence: 1 }
            );
        }

        let restored = ExperienceJournal::open(&path).expect("mixed v2/v3 journal should reopen");
        assert_eq!(restored.len(), 2);
        assert!(matches!(
            restored.records()[1].event,
            ExperienceEvent::EnvironmentResetStarted { .. }
        ));
        drop(restored);
        fs::remove_file(path).expect("test journal should be removed");
    }

    #[test]
    fn crc32_matches_the_standard_check_value() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
    }

    #[test]
    fn rejects_non_finite_values_before_writing() {
        let path = test_path();
        let mut journal = ExperienceJournal::open(&path).expect("journal should open");
        let result = journal.append(
            "episode-a",
            ExperienceEvent::PredictionEvaluated {
                action_id: "a".to_owned(),
                predicted: DataValue::Number(f64::NAN),
                observed: DataValue::Null,
            },
        );
        assert!(matches!(result, Err(JournalError::InvalidNumber)));
        assert!(journal.is_empty());
        drop(journal);
        fs::remove_file(path).expect("test journal should be removed");
    }

    #[test]
    fn stress_round_trips_many_records_across_repeated_reopens() {
        let path = test_path();
        let mut expected = Vec::with_capacity(10_000);
        let mut journal = ExperienceJournal::open(&path).expect("journal should open");

        for index in 0..10_000_u64 {
            let episode_id = format!("episode-{}", index % 23);
            let event = ExperienceEvent::PredictionEvaluated {
                action_id: format!("operator-{}", index % 11),
                predicted: DataValue::object([
                    ("index".to_owned(), DataValue::Integer(index as i64)),
                    (
                        "features".to_owned(),
                        DataValue::Sequence(
                            (0..8)
                                .map(|feature| {
                                    DataValue::Number(index as f64 + feature as f64 / 10.0)
                                })
                                .collect(),
                        ),
                    ),
                ]),
                observed: DataValue::object([
                    ("accepted".to_owned(), DataValue::Bool(index % 3 == 0)),
                    (
                        "samples".to_owned(),
                        DataValue::Sequence(
                            (0..8)
                                .map(|sample| DataValue::Integer((index + sample) as i64))
                                .collect(),
                        ),
                    ),
                ]),
            };

            let sequence = journal
                .append(episode_id.clone(), event.clone())
                .expect("stress append should succeed");
            assert_eq!(sequence, index);
            expected.push(ExperienceRecord {
                sequence,
                episode_id,
                event,
            });

            if (index + 1) % 997 == 0 {
                drop(journal);
                journal =
                    ExperienceJournal::open(&path).expect("journal should survive repeated reopen");
                assert_eq!(journal.records(), expected.as_slice());
            }
        }

        drop(journal);
        let journal = ExperienceJournal::open(&path).expect("final reopen should succeed");
        assert_eq!(journal.records(), expected.as_slice());
        assert_eq!(journal.len(), 10_000);

        for episode_number in 0..23 {
            let episode_id = format!("episode-{episode_number}");
            let expected_episode: Vec<_> = expected
                .iter()
                .filter(|record| record.episode_id == episode_id)
                .collect();
            let replayed: Vec<_> = journal.replay_episode(&episode_id).collect();
            assert_eq!(replayed, expected_episode);
        }

        drop(journal);
        fs::remove_file(path).expect("stress journal should be removed");
    }

    #[test]
    fn stress_recovers_every_incomplete_final_frame_prefix() {
        let path = test_path();
        {
            let mut journal = ExperienceJournal::open(&path).expect("journal should open");
            journal
                .append(
                    "episode-base",
                    ExperienceEvent::PredictionEvaluated {
                        action_id: "base".to_owned(),
                        predicted: DataValue::Integer(1),
                        observed: DataValue::Integer(1),
                    },
                )
                .expect("base append should succeed");
        }
        let base_bytes = fs::read(&path).expect("base journal should be readable");

        {
            let mut journal = ExperienceJournal::open(&path).expect("base journal should reopen");
            journal
                .append(
                    "episode-tail",
                    ExperienceEvent::PredictionEvaluated {
                        action_id: "tail".to_owned(),
                        predicted: DataValue::Integer(2),
                        observed: DataValue::Integer(2),
                    },
                )
                .expect("tail append should succeed");
        }
        let complete_bytes = fs::read(&path).expect("complete journal should be readable");
        assert!(complete_bytes.len() > base_bytes.len());

        for cut in base_bytes.len()..complete_bytes.len() {
            let truncated_path = test_path();
            fs::write(&truncated_path, &complete_bytes[..cut])
                .expect("truncated prefix should be written");

            let recovered =
                ExperienceJournal::open(&truncated_path).expect("incomplete tail should recover");
            assert_eq!(recovered.len(), 1, "unexpected record count at byte {cut}");
            assert_eq!(recovered.records()[0].episode_id, "episode-base");
            drop(recovered);

            let recovered_bytes =
                fs::read(&truncated_path).expect("recovered journal should be readable");
            assert_eq!(
                recovered_bytes.len() as u64,
                base_bytes.len() as u64,
                "wrong truncation boundary at byte {cut}"
            );
            fs::remove_file(truncated_path).expect("truncated journal should be removed");
        }

        fs::remove_file(path).expect("source journal should be removed");
    }

    #[test]
    fn decoder_rejects_a_single_collection_over_the_configured_limit() {
        let mut encoder = Encoder::default();
        encoder.put_u64(0);
        encoder.put_string("").expect("empty string should encode");
        encoder.put_u8(1);
        encoder
            .put_string("")
            .expect("empty action id should encode");
        encoder.put_u8(5);
        encoder.put_u32((MAX_COLLECTION_ITEMS as u32) + 1);

        let error = decode_record(&encoder.bytes, LEGACY_FORMAT_VERSION)
            .expect_err("oversized count must be rejected");
        assert!(error.contains("configured item limit"));
    }

    #[test]
    fn decoder_rejects_many_nested_collections_over_the_aggregate_limit() {
        let mut encoder = Encoder::default();
        encoder.put_u64(0);
        encoder.put_string("").expect("empty string should encode");
        encoder.put_u8(1);
        encoder
            .put_string("")
            .expect("empty action id should encode");
        encoder.put_u8(5);
        encoder.put_u32(50_000);

        for _ in 0..50_000 {
            encoder.put_u8(5);
            encoder.put_u32(2);
            encoder.put_u8(0);
            encoder.put_u8(0);
        }

        let error = decode_record(&encoder.bytes, LEGACY_FORMAT_VERSION)
            .expect_err("aggregate nested item count must be rejected");
        assert!(error.contains("total collection item limit"));
    }

    #[test]
    fn rejects_oversized_string_before_copying_into_the_frame_buffer() {
        let path = test_path();
        let mut journal = ExperienceJournal::open(&path).expect("journal should open");
        let oversized_episode_id = "x".repeat(MAX_FRAME_PAYLOAD_BYTES);

        let result = journal.append(
            oversized_episode_id,
            ExperienceEvent::PredictionEvaluated {
                action_id: "a".to_owned(),
                predicted: DataValue::Null,
                observed: DataValue::Null,
            },
        );

        assert!(matches!(result, Err(JournalError::FrameTooLarge { .. })));
        assert!(journal.is_empty());
        drop(journal);
        assert_eq!(
            fs::metadata(&path)
                .expect("journal file should exist")
                .len(),
            0
        );
        fs::remove_file(path).expect("test journal should be removed");
    }

    #[test]
    fn idempotent_append_survives_reopen_and_rejects_key_reuse_with_new_content() {
        let path = test_path();
        let event = prediction_event(42);
        let sequence = {
            let mut journal = ExperienceJournal::open(&path).expect("journal should open");
            assert_eq!(
                journal
                    .append_idempotent("request-42", "episode-a", event.clone())
                    .expect("first keyed append should succeed"),
                IdempotentAppendOutcome::Appended { sequence: 0 }
            );
            let length_after_first_append = fs::metadata(&path).expect("metadata").len();
            assert_eq!(
                journal
                    .append_idempotent("request-42", "episode-a", event.clone())
                    .expect("identical retry should be idempotent"),
                IdempotentAppendOutcome::AlreadyPresent { sequence: 0 }
            );
            assert_eq!(
                fs::metadata(&path).expect("metadata").len(),
                length_after_first_append,
                "retry must not write a second frame"
            );
            assert!(matches!(
                journal.append_idempotent("request-42", "episode-a", prediction_event(43)),
                Err(JournalError::IdempotencyConflict)
            ));
            0
        };

        let mut journal = ExperienceJournal::open(&path).expect("journal should reopen");
        assert_eq!(
            journal
                .append_idempotent("request-42", "episode-a", event)
                .expect("retry after reopen should be idempotent"),
            IdempotentAppendOutcome::AlreadyPresent { sequence }
        );
        assert_eq!(journal.len(), 1);
        assert!(matches!(
            journal.append_idempotent("  ", "episode-a", prediction_event(1)),
            Err(JournalError::InvalidIdempotencyKey)
        ));
        drop(journal);
        fs::remove_file(path).expect("test journal should be removed");
    }

    #[test]
    fn legacy_v1_frames_can_be_replayed_and_extended_with_v2_frames() {
        let path = test_path();
        let mut encoder = Encoder::default();
        encoder.put_u64(0);
        encoder
            .put_string("legacy-episode")
            .expect("episode should encode");
        encoder
            .put_event(&prediction_event(7), 0)
            .expect("event should encode");
        let payload = encoder.bytes;
        let mut frame = Vec::new();
        frame.extend_from_slice(&FRAME_MAGIC);
        frame.extend_from_slice(&LEGACY_FORMAT_VERSION.to_le_bytes());
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(&crc32(&payload).to_le_bytes());
        frame.extend_from_slice(&payload);
        fs::write(&path, frame).expect("legacy frame should be written");

        {
            let mut journal = ExperienceJournal::open(&path).expect("v1 journal should open");
            assert_eq!(journal.len(), 1);
            assert_eq!(
                journal
                    .append_idempotent("v2-key", "new-episode", prediction_event(8))
                    .expect("v2 keyed append should succeed"),
                IdempotentAppendOutcome::Appended { sequence: 1 }
            );
        }
        let journal = ExperienceJournal::open(&path).expect("mixed-version journal should open");
        assert_eq!(journal.len(), 2);
        assert_eq!(journal.records()[0].episode_id, "legacy-episode");
        assert_eq!(journal.records()[1].episode_id, "new-episode");
        drop(journal);
        fs::remove_file(path).expect("test journal should be removed");
    }

    #[test]
    fn partial_write_failure_poison_requires_reopen_and_retry_recovers_once() {
        let storage = FaultInjectingStorage::default();
        let mut journal = ExperienceJournal::from_storage(Box::new(storage.clone()))
            .expect("in-memory journal should open");
        assert_eq!(
            journal
                .append_idempotent("baseline-key", "episode-a", prediction_event(1))
                .expect("baseline keyed append should succeed"),
            IdempotentAppendOutcome::Appended { sequence: 0 }
        );

        storage.fail_write_after(HEADER_SIZE + 5);
        assert!(matches!(
            journal.append_idempotent("retry-key", "episode-a", prediction_event(2)),
            Err(JournalError::Io(_))
        ));
        assert!(matches!(
            journal.append("episode-a", prediction_event(3)),
            Err(JournalError::Poisoned)
        ));
        assert!(matches!(
            journal.append_idempotent("baseline-key", "episode-a", prediction_event(1)),
            Err(JournalError::Poisoned)
        ));
        drop(journal);

        let mut recovered = ExperienceJournal::from_storage(Box::new(storage.clone()))
            .expect("partial final frame should be truncated on reopen");
        assert_eq!(recovered.len(), 1);
        assert_eq!(
            recovered
                .append_idempotent("baseline-key", "episode-a", prediction_event(1))
                .expect("committed baseline key should survive reopen"),
            IdempotentAppendOutcome::AlreadyPresent { sequence: 0 }
        );
        assert_eq!(
            recovered
                .append_idempotent("retry-key", "episode-a", prediction_event(2))
                .expect("retry after recovering torn tail should append"),
            IdempotentAppendOutcome::Appended { sequence: 1 }
        );
        assert_eq!(
            recovered
                .append_idempotent("retry-key", "episode-a", prediction_event(2))
                .expect("repeat after recovery should be idempotent"),
            IdempotentAppendOutcome::AlreadyPresent { sequence: 1 }
        );
        assert_eq!(recovered.len(), 2);
    }

    #[test]
    fn sync_failure_is_ambiguous_but_idempotent_retry_does_not_duplicate() {
        let storage = FaultInjectingStorage::default();
        let mut journal = ExperienceJournal::from_storage(Box::new(storage.clone()))
            .expect("in-memory journal should open");
        storage.fail_next_sync();

        assert!(matches!(
            journal.append_idempotent("sync-key", "episode-a", prediction_event(9)),
            Err(JournalError::Io(_))
        ));
        drop(journal);

        let mut recovered = ExperienceJournal::from_storage(Box::new(storage.clone()))
            .expect("complete frame should be replayed after sync error");
        assert_eq!(recovered.len(), 1);
        assert_eq!(
            recovered
                .append_idempotent("sync-key", "episode-a", prediction_event(9))
                .expect("retry after ambiguous sync should be idempotent"),
            IdempotentAppendOutcome::AlreadyPresent { sequence: 0 }
        );
        assert_eq!(recovered.len(), 1);
        assert!(!storage.snapshot_bytes().is_empty());
    }

    #[test]
    fn encoder_rejects_aggregate_collection_limit_before_writing_record() {
        let mut encoder = Encoder::default();
        encoder
            .put_count(60_000)
            .expect("first collection should fit the budget");
        let result = encoder.put_count(40_001);
        assert!(matches!(
            result,
            Err(JournalError::CollectionTooLarge {
                maximum: MAX_COLLECTION_ITEMS,
                ..
            })
        ));
    }
}
}

// ---- module: experiment_selection ----
pub mod experiment_selection {
//! Expected-information-gain ranking for binary-outcome experiments.
//!
//! The selector is Bayesian and explicit: callers supply P(observation | H)
//! and P(observation | not-H). It ranks informative experiments while applying
//! hard resource/risk/irreversibility constraints. It does not execute actions.

use crate::action::{ActionAuthorizer, ActionProposal, ActionRisk};
use crate::environment::EnvironmentDescriptor;
use crate::reasoning::HypothesisRecord;
use crate::value::DataValue;
use crate::world_model::{EnsembleWorldModel, WorldModelError};
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq)]
pub struct ExperimentCandidate {
    pub id: String,
    pub specification: DataValue,
    /// Probability of observing the positive outcome when the hypothesis is true.
    pub observation_probability_if_true: f64,
    /// Probability of observing the positive outcome when the hypothesis is false.
    pub observation_probability_if_false: f64,
    pub resource_cost: f64,
    /// Normalized caller-supplied risk estimate in [0, 1].
    pub risk: f64,
    pub irreversible: bool,
}

impl ExperimentCandidate {
    pub fn validate(&self) -> Result<(), ExperimentSelectionError> {
        if self.id.trim().is_empty()
            || !self.observation_probability_if_true.is_finite()
            || !(0.0..=1.0).contains(&self.observation_probability_if_true)
            || !self.observation_probability_if_false.is_finite()
            || !(0.0..=1.0).contains(&self.observation_probability_if_false)
            || !self.resource_cost.is_finite()
            || self.resource_cost < 0.0
            || !self.risk.is_finite()
            || !(0.0..=1.0).contains(&self.risk)
        {
            return Err(ExperimentSelectionError::InvalidCandidate);
        }
        self.specification
            .validate_finite()
            .map_err(|_| ExperimentSelectionError::InvalidCandidate)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExperimentSelectionPolicy {
    pub maximum_resource_cost: f64,
    pub maximum_risk: f64,
    pub resource_cost_weight: f64,
    pub risk_weight: f64,
    pub allow_irreversible: bool,
}

impl Default for ExperimentSelectionPolicy {
    fn default() -> Self {
        Self {
            maximum_resource_cost: 100.0,
            maximum_risk: 0.25,
            resource_cost_weight: 0.01,
            risk_weight: 1.0,
            allow_irreversible: false,
        }
    }
}

impl ExperimentSelectionPolicy {
    pub fn validate(&self) -> Result<(), ExperimentSelectionError> {
        if !self.maximum_resource_cost.is_finite()
            || self.maximum_resource_cost < 0.0
            || !self.maximum_risk.is_finite()
            || !(0.0..=1.0).contains(&self.maximum_risk)
            || !self.resource_cost_weight.is_finite()
            || self.resource_cost_weight < 0.0
            || !self.risk_weight.is_finite()
            || self.risk_weight < 0.0
        {
            return Err(ExperimentSelectionError::InvalidPolicy);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RankedExperiment {
    pub experiment_id: String,
    pub hypothesis_id: String,
    /// Entropy reduction in nats under the supplied binary likelihood model.
    pub expected_information_gain: f64,
    pub risk_adjusted_utility: f64,
    pub resource_cost: f64,
    pub risk: f64,
    pub irreversible: bool,
}

impl RankedExperiment {
    pub fn is_worthwhile(&self) -> bool {
        self.risk_adjusted_utility > 0.0
    }
}

/// Ranks experiments by expected information gain less declared risk and cost.
///
/// This is exact for the supplied binary observation model, not necessarily for
/// the real environment. Model misspecification and dependent observations can
/// make the information-gain estimate optimistic.
pub fn rank_experiments(
    hypothesis: &HypothesisRecord,
    candidates: &[ExperimentCandidate],
    policy: ExperimentSelectionPolicy,
) -> Result<Vec<RankedExperiment>, ExperimentSelectionError> {
    policy.validate()?;
    let prior = hypothesis.posterior_probability;
    if hypothesis.spec.id.trim().is_empty() || !prior.is_finite() || !(0.0..=1.0).contains(&prior) {
        return Err(ExperimentSelectionError::InvalidHypothesis);
    }

    let mut seen_ids = BTreeSet::new();
    let mut ranked = Vec::new();
    for candidate in candidates {
        candidate.validate()?;
        if !seen_ids.insert(candidate.id.as_str()) {
            return Err(ExperimentSelectionError::DuplicateCandidate);
        }
        if candidate.resource_cost > policy.maximum_resource_cost
            || candidate.risk > policy.maximum_risk
            || (candidate.irreversible && !policy.allow_irreversible)
        {
            continue;
        }

        let information_gain = binary_expected_information_gain(
            prior,
            candidate.observation_probability_if_true,
            candidate.observation_probability_if_false,
        );
        let utility = information_gain
            - policy.resource_cost_weight * candidate.resource_cost
            - policy.risk_weight * candidate.risk;
        if !information_gain.is_finite() || !utility.is_finite() {
            return Err(ExperimentSelectionError::NumericalOverflow);
        }
        ranked.push(RankedExperiment {
            experiment_id: candidate.id.clone(),
            hypothesis_id: hypothesis.spec.id.clone(),
            expected_information_gain: information_gain,
            risk_adjusted_utility: utility,
            resource_cost: candidate.resource_cost,
            risk: candidate.risk,
            irreversible: candidate.irreversible,
        });
    }
    ranked.sort_by(|left, right| {
        right
            .risk_adjusted_utility
            .total_cmp(&left.risk_adjusted_utility)
            .then_with(|| left.experiment_id.cmp(&right.experiment_id))
    });
    Ok(ranked)
}

fn binary_expected_information_gain(
    prior: f64,
    probability_if_true: f64,
    probability_if_false: f64,
) -> f64 {
    let prior_entropy = binary_entropy(prior);
    let probability_positive = prior * probability_if_true + (1.0 - prior) * probability_if_false;
    let posterior_positive = if probability_positive == 0.0 {
        prior
    } else {
        prior * probability_if_true / probability_positive
    };
    let probability_negative = 1.0 - probability_positive;
    let posterior_negative = if probability_negative == 0.0 {
        prior
    } else {
        prior * (1.0 - probability_if_true) / probability_negative
    };
    let expected_posterior_entropy = probability_positive * binary_entropy(posterior_positive)
        + probability_negative * binary_entropy(posterior_negative);
    (prior_entropy - expected_posterior_entropy).max(0.0)
}

fn binary_entropy(probability: f64) -> f64 {
    if probability <= 0.0 || probability >= 1.0 {
        0.0
    } else {
        -probability * probability.ln() - (1.0 - probability) * (1.0 - probability).ln()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelExplorationCandidate {
    pub id: String,
    pub action: ActionProposal,
    pub resource_cost: f64,
}

impl ModelExplorationCandidate {
    pub fn validate(&self) -> Result<(), ExperimentSelectionError> {
        if self.id.trim().is_empty()
            || self.action.action_id.trim().is_empty()
            || !self.resource_cost.is_finite()
            || self.resource_cost < 0.0
        {
            return Err(ExperimentSelectionError::InvalidCandidate);
        }
        self.action
            .arguments
            .validate_finite()
            .map_err(|_| ExperimentSelectionError::InvalidCandidate)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelExplorationPolicy {
    pub maximum_resource_cost: f64,
    pub maximum_action_risk: ActionRisk,
    pub task_utility_weight: f64,
    pub disagreement_weight: f64,
    pub resource_cost_weight: f64,
    pub risk_weight: f64,
}

impl Default for ModelExplorationPolicy {
    fn default() -> Self {
        Self {
            maximum_resource_cost: 100.0,
            maximum_action_risk: ActionRisk::Reversible,
            task_utility_weight: 1.0,
            disagreement_weight: 1.0,
            resource_cost_weight: 0.01,
            risk_weight: 1.0,
        }
    }
}

impl ModelExplorationPolicy {
    pub fn validate(&self) -> Result<(), ExperimentSelectionError> {
        if !self.maximum_resource_cost.is_finite()
            || self.maximum_resource_cost < 0.0
            || [
                self.task_utility_weight,
                self.disagreement_weight,
                self.resource_cost_weight,
                self.risk_weight,
            ]
            .iter()
            .any(|weight| !weight.is_finite() || *weight < 0.0)
            || (self.task_utility_weight == 0.0 && self.disagreement_weight == 0.0)
        {
            return Err(ExperimentSelectionError::InvalidPolicy);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RankedExplorationAction {
    pub candidate_id: String,
    pub action: ActionProposal,
    pub predicted_state: DataValue,
    pub predicted_task_utility: f64,
    /// Root-sum-square of ensemble epistemic standard deviations. This is a
    /// scale-dependent disagreement proxy, not a calibrated information gain.
    pub model_disagreement: f64,
    pub resource_cost: f64,
    pub risk: ActionRisk,
    pub score: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelExplorationRanking {
    pub ranked_actions: Vec<RankedExplorationAction>,
    pub rejected_candidates: usize,
}

/// Ranks one-step action proposals by task utility plus ensemble disagreement.
///
/// Only ensembles with at least two models are accepted. The method validates
/// every candidate through the environment descriptor and authorizer, applies
/// hard cost/risk limits, and then ranks predicted utility plus an epistemic
/// disagreement proxy, less declared resource and risk penalties.
pub fn rank_model_disagreement_actions<F>(
    environment: &EnvironmentDescriptor,
    authorizer: ActionAuthorizer,
    model: &EnsembleWorldModel,
    current_state: &DataValue,
    candidates: &[ModelExplorationCandidate],
    policy: ModelExplorationPolicy,
    utility: F,
) -> Result<ModelExplorationRanking, ExperimentSelectionError>
where
    F: Fn(&DataValue) -> f64,
{
    policy.validate()?;
    environment
        .validate()
        .map_err(|_| ExperimentSelectionError::InvalidEnvironment)?;
    current_state
        .validate_finite()
        .map_err(|_| ExperimentSelectionError::InvalidState)?;
    let current_fields = current_state
        .as_object()
        .ok_or(ExperimentSelectionError::InvalidState)?;
    if model.len() < 2 {
        return Err(ExperimentSelectionError::InsufficientEnsembleDiversity);
    }
    if candidates.is_empty() {
        return Err(ExperimentSelectionError::NoEligibleActions);
    }

    let mut seen_ids = BTreeSet::new();
    let mut ranked_actions = Vec::new();
    let mut rejected_candidates = 0usize;
    for candidate in candidates {
        candidate.validate()?;
        if !seen_ids.insert(candidate.id.as_str()) {
            return Err(ExperimentSelectionError::DuplicateCandidate);
        }
        if candidate.resource_cost > policy.maximum_resource_cost {
            rejected_candidates = rejected_candidates
                .checked_add(1)
                .ok_or(ExperimentSelectionError::CounterOverflow)?;
            continue;
        }
        let Some(descriptor) = environment
            .actions
            .iter()
            .find(|action| action.id == candidate.action.action_id)
        else {
            rejected_candidates = rejected_candidates
                .checked_add(1)
                .ok_or(ExperimentSelectionError::CounterOverflow)?;
            continue;
        };
        if descriptor.risk > policy.maximum_action_risk
            || authorizer
                .authorize(environment, candidate.action.clone())
                .is_err()
        {
            rejected_candidates = rejected_candidates
                .checked_add(1)
                .ok_or(ExperimentSelectionError::CounterOverflow)?;
            continue;
        }

        let prediction = model
            .predict(&candidate.action.action_id, current_state)
            .map_err(ExperimentSelectionError::WorldModel)?;
        if prediction.fields.is_empty() {
            rejected_candidates = rejected_candidates
                .checked_add(1)
                .ok_or(ExperimentSelectionError::CounterOverflow)?;
            continue;
        }

        let mut predicted_fields = current_fields.clone();
        let mut disagreement_squared = 0.0;
        for (field, estimate) in prediction.fields {
            if !estimate.mean.is_finite()
                || !estimate.epistemic_std_dev.is_finite()
                || estimate.epistemic_std_dev < 0.0
            {
                return Err(ExperimentSelectionError::NumericalOverflow);
            }
            predicted_fields.insert(field, DataValue::Number(estimate.mean));
            disagreement_squared += estimate.epistemic_std_dev.powi(2);
            if !disagreement_squared.is_finite() {
                return Err(ExperimentSelectionError::NumericalOverflow);
            }
        }
        let predicted_state = DataValue::Object(predicted_fields);
        let predicted_task_utility = utility(&predicted_state);
        let model_disagreement = disagreement_squared.sqrt();
        if !predicted_task_utility.is_finite() || !model_disagreement.is_finite() {
            return Err(ExperimentSelectionError::NumericalOverflow);
        }
        let risk = descriptor.risk;
        let normalized_risk = match risk {
            ActionRisk::ReadOnly => 0.0,
            ActionRisk::Reversible => 0.5,
            ActionRisk::Irreversible => 1.0,
        };
        let score = policy.task_utility_weight * predicted_task_utility
            + policy.disagreement_weight * model_disagreement
            - policy.resource_cost_weight * candidate.resource_cost
            - policy.risk_weight * normalized_risk;
        if !score.is_finite() {
            return Err(ExperimentSelectionError::NumericalOverflow);
        }
        ranked_actions.push(RankedExplorationAction {
            candidate_id: candidate.id.clone(),
            action: candidate.action.clone(),
            predicted_state,
            predicted_task_utility,
            model_disagreement,
            resource_cost: candidate.resource_cost,
            risk,
            score,
        });
    }

    ranked_actions.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.candidate_id.cmp(&right.candidate_id))
    });
    if ranked_actions.is_empty() {
        return Err(ExperimentSelectionError::NoEligibleActions);
    }
    Ok(ModelExplorationRanking {
        ranked_actions,
        rejected_candidates,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExperimentSelectionError {
    InvalidCandidate,
    InvalidPolicy,
    InvalidHypothesis,
    DuplicateCandidate,
    InvalidEnvironment,
    InvalidState,
    InsufficientEnsembleDiversity,
    NoEligibleActions,
    CounterOverflow,
    WorldModel(WorldModelError),
    NumericalOverflow,
}

impl std::fmt::Display for ExperimentSelectionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidCandidate => write!(formatter, "experiment candidate is invalid"),
            Self::InvalidPolicy => write!(formatter, "experiment selection policy is invalid"),
            Self::InvalidHypothesis => write!(formatter, "hypothesis posterior is invalid"),
            Self::DuplicateCandidate => write!(formatter, "experiment candidate ID is duplicated"),
            Self::InvalidEnvironment => write!(formatter, "environment descriptor is invalid"),
            Self::InvalidState => {
                write!(formatter, "model-exploration state must be a finite object")
            }
            Self::InsufficientEnsembleDiversity => write!(
                formatter,
                "model-disagreement exploration requires at least two predictive models"
            ),
            Self::NoEligibleActions => write!(
                formatter,
                "no model-exploration action passed prediction and safety constraints"
            ),
            Self::CounterOverflow => write!(formatter, "rejected-candidate counter overflowed"),
            Self::WorldModel(error) => {
                write!(formatter, "model-disagreement prediction failed: {error}")
            }
            Self::NumericalOverflow => write!(
                formatter,
                "experiment information-gain calculation overflowed"
            ),
        }
    }
}

impl std::error::Error for ExperimentSelectionError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reasoning::{HypothesisSpec, HypothesisStatus};
    use crate::world_model::PredictiveModel;

    fn hypothesis(probability: f64) -> HypothesisRecord {
        HypothesisRecord {
            spec: HypothesisSpec {
                id: "hypothesis-1".to_owned(),
                claim: DataValue::Text("x increases y".to_owned()),
                description: "test hypothesis".to_owned(),
                prior_probability: 0.5,
                source_dataset_id: None,
            },
            evidence: Vec::new(),
            status: HypothesisStatus::Candidate,
            posterior_probability: probability,
        }
    }

    fn candidate(id: &str, if_true: f64, if_false: f64) -> ExperimentCandidate {
        ExperimentCandidate {
            id: id.to_owned(),
            specification: DataValue::object([(
                "action".to_owned(),
                DataValue::Text("vary-x".to_owned()),
            )]),
            observation_probability_if_true: if_true,
            observation_probability_if_false: if_false,
            resource_cost: 1.0,
            risk: 0.01,
            irreversible: false,
        }
    }

    fn exploration_environment() -> EnvironmentDescriptor {
        use crate::action::{ActionDescriptor, ActionRisk};
        use crate::schema::SchemaDefinition;

        let empty_arguments = || SchemaDefinition {
            id: "empty-arguments".to_owned(),
            version: 1,
            fields: Vec::new(),
            allow_additional_fields: false,
        };
        EnvironmentDescriptor {
            id: "exploration-counter".to_owned(),
            version: "v1".to_owned(),
            observation_schemas: Vec::new(),
            actions: vec![
                ActionDescriptor {
                    id: "advance".to_owned(),
                    arguments: empty_arguments(),
                    risk: ActionRisk::Reversible,
                },
                ActionDescriptor {
                    id: "wait".to_owned(),
                    arguments: empty_arguments(),
                    risk: ActionRisk::ReadOnly,
                },
            ],
            supports_reset: false,
        }
    }

    fn exploration_model() -> EnsembleWorldModel {
        use crate::learning::TransitionSample;
        use crate::world_model::{ActionDeltaModel, PredictiveModel};

        let mut first = ActionDeltaModel::new("explore-model-a", 1).expect("first model");
        first
            .fit(
                "explore-train-a",
                &[
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(0.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(1.0))]),
                    },
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(10.0),
                        )]),
                        after: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(11.0),
                        )]),
                    },
                    TransitionSample {
                        action_id: "wait".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(0.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(0.0))]),
                    },
                    TransitionSample {
                        action_id: "wait".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(10.0),
                        )]),
                        after: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(10.0),
                        )]),
                    },
                ],
            )
            .expect("fit first model");

        let mut second = ActionDeltaModel::new("explore-model-b", 1).expect("second model");
        second
            .fit(
                "explore-train-b",
                &[
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(0.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(3.0))]),
                    },
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(10.0),
                        )]),
                        after: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(13.0),
                        )]),
                    },
                    TransitionSample {
                        action_id: "wait".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(0.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(0.0))]),
                    },
                    TransitionSample {
                        action_id: "wait".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(10.0),
                        )]),
                        after: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(10.0),
                        )]),
                    },
                ],
            )
            .expect("fit second model");
        EnsembleWorldModel::new(vec![
            Box::new(first) as Box<dyn PredictiveModel>,
            Box::new(second) as Box<dyn PredictiveModel>,
        ])
        .expect("ensemble")
    }

    #[test]
    fn model_disagreement_ranking_prefers_uncertain_actions_under_safety_limits() {
        let environment = exploration_environment();
        let model = exploration_model();
        let state = DataValue::object([("position".to_owned(), DataValue::Number(0.0))]);
        let candidates = vec![
            ModelExplorationCandidate {
                id: "wait".to_owned(),
                action: ActionProposal {
                    action_id: "wait".to_owned(),
                    arguments: DataValue::object(std::iter::empty()),
                },
                resource_cost: 0.0,
            },
            ModelExplorationCandidate {
                id: "advance".to_owned(),
                action: ActionProposal {
                    action_id: "advance".to_owned(),
                    arguments: DataValue::object(std::iter::empty()),
                },
                resource_cost: 0.0,
            },
        ];
        let ranking = rank_model_disagreement_actions(
            &environment,
            ActionAuthorizer::new(crate::action::ActionAuthorizationPolicy::new(
                ActionRisk::Reversible,
            )),
            &model,
            &state,
            &candidates,
            ModelExplorationPolicy {
                maximum_resource_cost: 1.0,
                maximum_action_risk: ActionRisk::Reversible,
                task_utility_weight: 0.0,
                disagreement_weight: 1.0,
                resource_cost_weight: 0.0,
                risk_weight: 0.0,
            },
            |_| 0.0,
        )
        .expect("rank exploration actions");
        assert_eq!(ranking.ranked_actions[0].candidate_id, "advance");
        assert!(ranking.ranked_actions[0].model_disagreement > 0.0);
        assert_eq!(ranking.ranked_actions[1].candidate_id, "wait");
    }

    #[test]
    fn model_disagreement_ranking_rejects_single_model_and_overrisk_actions() {
        let environment = exploration_environment();
        let state = DataValue::object([("position".to_owned(), DataValue::Number(0.0))]);
        let candidate = ModelExplorationCandidate {
            id: "advance".to_owned(),
            action: ActionProposal {
                action_id: "advance".to_owned(),
                arguments: DataValue::object(std::iter::empty()),
            },
            resource_cost: 0.0,
        };
        let mut only = crate::world_model::ActionDeltaModel::new("only-model", 1).expect("model");
        only.fit(
            "only-training",
            &[
                crate::learning::TransitionSample {
                    action_id: "advance".to_owned(),
                    before: state.clone(),
                    after: DataValue::object([("position".to_owned(), DataValue::Number(1.0))]),
                },
                crate::learning::TransitionSample {
                    action_id: "advance".to_owned(),
                    before: state.clone(),
                    after: DataValue::object([("position".to_owned(), DataValue::Number(2.0))]),
                },
            ],
        )
        .expect("fit");
        let one_model = EnsembleWorldModel::new(vec![
            Box::new(only) as Box<dyn crate::world_model::PredictiveModel>
        ])
        .expect("single model ensemble");
        assert_eq!(
            rank_model_disagreement_actions(
                &environment,
                ActionAuthorizer::new(crate::action::ActionAuthorizationPolicy::new(
                    ActionRisk::Reversible
                )),
                &one_model,
                &state,
                std::slice::from_ref(&candidate),
                ModelExplorationPolicy::default(),
                |_| 0.0,
            ),
            Err(ExperimentSelectionError::InsufficientEnsembleDiversity)
        );

        let mut irreversible_environment = environment;
        irreversible_environment
            .actions
            .push(crate::action::ActionDescriptor {
                id: "delete".to_owned(),
                arguments: crate::schema::SchemaDefinition {
                    id: "empty-delete".to_owned(),
                    version: 1,
                    fields: Vec::new(),
                    allow_additional_fields: false,
                },
                risk: ActionRisk::Irreversible,
            });
        let delete = ModelExplorationCandidate {
            id: "delete".to_owned(),
            action: ActionProposal {
                action_id: "delete".to_owned(),
                arguments: DataValue::object(std::iter::empty()),
            },
            resource_cost: 0.0,
        };
        assert_eq!(
            rank_model_disagreement_actions(
                &irreversible_environment,
                ActionAuthorizer::new(crate::action::ActionAuthorizationPolicy::new(
                    ActionRisk::Irreversible
                )),
                &exploration_model(),
                &state,
                &[delete],
                ModelExplorationPolicy {
                    maximum_action_risk: ActionRisk::Reversible,
                    ..ModelExplorationPolicy::default()
                },
                |_| 0.0,
            ),
            Err(ExperimentSelectionError::NoEligibleActions)
        );
    }

    #[test]
    fn prefers_experiments_with_high_expected_information_gain() {
        let ranked = rank_experiments(
            &hypothesis(0.5),
            &[
                candidate("uninformative", 0.5, 0.5),
                candidate("discriminating", 0.95, 0.05),
            ],
            ExperimentSelectionPolicy {
                maximum_resource_cost: 10.0,
                maximum_risk: 0.5,
                resource_cost_weight: 0.0,
                risk_weight: 0.0,
                allow_irreversible: false,
            },
        )
        .expect("rank");
        assert_eq!(ranked[0].experiment_id, "discriminating");
        assert!(ranked[0].expected_information_gain > ranked[1].expected_information_gain);
        assert!(ranked[0].is_worthwhile());
    }

    #[test]
    fn constraints_exclude_unsafe_or_over_budget_experiments() {
        let mut unsafe_action = candidate("unsafe", 1.0, 0.0);
        unsafe_action.irreversible = true;
        let mut expensive = candidate("expensive", 1.0, 0.0);
        expensive.resource_cost = 1000.0;
        let ranked = rank_experiments(
            &hypothesis(0.5),
            &[unsafe_action, expensive, candidate("safe", 0.8, 0.2)],
            ExperimentSelectionPolicy::default(),
        )
        .expect("rank");
        assert_eq!(ranked.len(), 1);
        assert_eq!(ranked[0].experiment_id, "safe");
    }

    #[test]
    fn rejects_duplicate_ids_and_invalid_likelihoods() {
        assert_eq!(
            rank_experiments(
                &hypothesis(0.5),
                &[
                    candidate("duplicate", 0.9, 0.1),
                    candidate("duplicate", 0.8, 0.2)
                ],
                ExperimentSelectionPolicy::default(),
            ),
            Err(ExperimentSelectionError::DuplicateCandidate)
        );
        let mut invalid = candidate("bad", 0.9, 0.1);
        invalid.observation_probability_if_true = 2.0;
        assert_eq!(
            rank_experiments(
                &hypothesis(0.5),
                &[invalid],
                ExperimentSelectionPolicy::default()
            ),
            Err(ExperimentSelectionError::InvalidCandidate)
        );
    }
}
}

// ---- module: experimentation ----
pub mod experimentation {
use crate::action::{ActionAuthorizationPolicy, ActionAuthorizer, ActionProposal, ActionRisk};
use crate::environment::EnvironmentDescriptor;
use crate::value::DataValue;
use crate::world_model::{EnsembleWorldModel, WorldModelError};

#[derive(Clone, Debug, PartialEq)]
pub struct ExperimentCandidate {
    pub proposal: ActionProposal,
    /// Caller-supplied task utility estimate, independent of information gain.
    pub expected_utility: f64,
    /// Estimated resource cost in caller-defined, consistent units.
    pub estimated_cost: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExperimentPolicy {
    pub maximum_risk: ActionRisk,
    pub information_gain_weight: f64,
    pub utility_weight: f64,
    pub cost_weight: f64,
    pub risk_weight: f64,
}

impl Default for ExperimentPolicy {
    fn default() -> Self {
        Self {
            maximum_risk: ActionRisk::Reversible,
            information_gain_weight: 1.0,
            utility_weight: 1.0,
            cost_weight: 0.1,
            risk_weight: 1.0,
        }
    }
}

impl ExperimentPolicy {
    pub fn validate(&self) -> Result<(), ExperimentError> {
        let weights = [
            self.information_gain_weight,
            self.utility_weight,
            self.cost_weight,
            self.risk_weight,
        ];
        if weights
            .iter()
            .any(|weight| !weight.is_finite() || *weight < 0.0)
        {
            return Err(ExperimentError::InvalidPolicy);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExperimentScore {
    pub proposal: ActionProposal,
    /// Disagreement-based information proxy, not a Bayesian expected information gain.
    pub information_gain_proxy: f64,
    pub epistemic_uncertainty: f64,
    pub aleatoric_uncertainty: f64,
    pub expected_utility: f64,
    pub estimated_cost: f64,
    pub risk: ActionRisk,
    pub score: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExperimentRanking {
    pub ranked: Vec<ExperimentScore>,
    pub rejected_candidates: usize,
}

/// Ranks candidate interventions by ensemble disagreement, estimated task utility,
/// resource cost, and declared action risk. Invalid or unauthorized proposals are
/// counted and omitted; ranking never grants execution permission.
pub fn rank_experiments(
    environment: &EnvironmentDescriptor,
    current_state: &DataValue,
    candidates: &[ExperimentCandidate],
    model: &EnsembleWorldModel,
    policy: ExperimentPolicy,
) -> Result<ExperimentRanking, ExperimentError> {
    policy.validate()?;
    environment
        .validate()
        .map_err(|error| ExperimentError::InvalidEnvironment(error.to_string()))?;
    current_state
        .validate_finite()
        .map_err(|_| ExperimentError::InvalidState)?;

    let authorizer = ActionAuthorizer::new(ActionAuthorizationPolicy::new(policy.maximum_risk));
    let mut ranked = Vec::new();
    let mut rejected_candidates = 0usize;

    for candidate in candidates {
        if !candidate.expected_utility.is_finite()
            || !candidate.estimated_cost.is_finite()
            || candidate.estimated_cost < 0.0
        {
            rejected_candidates = rejected_candidates
                .checked_add(1)
                .ok_or(ExperimentError::CounterOverflow)?;
            continue;
        }

        let authorized = match authorizer.authorize(environment, candidate.proposal.clone()) {
            Ok(authorized) => authorized,
            Err(_) => {
                rejected_candidates = rejected_candidates
                    .checked_add(1)
                    .ok_or(ExperimentError::CounterOverflow)?;
                continue;
            }
        };

        let prediction = model
            .predict(&candidate.proposal.action_id, current_state)
            .map_err(ExperimentError::WorldModel)?;
        if prediction.fields.is_empty() {
            rejected_candidates = rejected_candidates
                .checked_add(1)
                .ok_or(ExperimentError::CounterOverflow)?;
            continue;
        }

        let mut epistemic_variance = 0.0;
        let mut aleatoric_variance = 0.0;
        for estimate in prediction.fields.values() {
            epistemic_variance += estimate.epistemic_std_dev.powi(2);
            aleatoric_variance += estimate.aleatoric_std_dev.powi(2);
        }
        let field_count = prediction.fields.len() as f64;
        let epistemic_uncertainty = (epistemic_variance / field_count).sqrt();
        let aleatoric_uncertainty = (aleatoric_variance / field_count).sqrt();
        // A bounded, dimensionless proxy that grows with epistemic disagreement
        // relative to observed outcome noise. It is an action-ranking heuristic.
        let information_gain_proxy =
            0.5 * (epistemic_variance / (aleatoric_variance + 1e-9) + 1.0).ln();

        let risk = authorized.risk();
        let risk_cost = match risk {
            ActionRisk::ReadOnly => 0.0,
            ActionRisk::Reversible => 1.0,
            ActionRisk::Irreversible => 2.0,
        };
        let score = policy.information_gain_weight * information_gain_proxy
            + policy.utility_weight * candidate.expected_utility
            - policy.cost_weight * candidate.estimated_cost
            - policy.risk_weight * risk_cost;
        if !score.is_finite()
            || !information_gain_proxy.is_finite()
            || !epistemic_uncertainty.is_finite()
            || !aleatoric_uncertainty.is_finite()
        {
            return Err(ExperimentError::NonFiniteScore);
        }

        ranked.push(ExperimentScore {
            proposal: candidate.proposal.clone(),
            information_gain_proxy,
            epistemic_uncertainty,
            aleatoric_uncertainty,
            expected_utility: candidate.expected_utility,
            estimated_cost: candidate.estimated_cost,
            risk,
            score,
        });
    }

    ranked.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.proposal.action_id.cmp(&right.proposal.action_id))
    });
    Ok(ExperimentRanking {
        ranked,
        rejected_candidates,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExperimentError {
    InvalidPolicy,
    InvalidEnvironment(String),
    InvalidState,
    NonFiniteScore,
    CounterOverflow,
    WorldModel(WorldModelError),
}

impl std::fmt::Display for ExperimentError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidPolicy => write!(
                formatter,
                "experiment policy weights must be finite and non-negative"
            ),
            Self::InvalidEnvironment(message) => {
                write!(formatter, "invalid environment: {message}")
            }
            Self::InvalidState => write!(formatter, "experiment state must contain finite values"),
            Self::NonFiniteScore => write!(formatter, "experiment score is non-finite"),
            Self::CounterOverflow => write!(formatter, "experiment rejection counter is exhausted"),
            Self::WorldModel(error) => write!(formatter, "world-model prediction failed: {error}"),
        }
    }
}

impl std::error::Error for ExperimentError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::{ActionDescriptor, ActionRisk};
    use crate::learning::TransitionSample;
    use crate::schema::SchemaDefinition;
    use crate::world_model::{ActionDeltaModel, EnsembleWorldModel, PredictiveModel};

    fn descriptor() -> EnvironmentDescriptor {
        EnvironmentDescriptor {
            id: "experiment-world".to_owned(),
            version: "1".to_owned(),
            observation_schemas: Vec::new(),
            actions: vec![
                ActionDescriptor {
                    id: "probe".to_owned(),
                    arguments: SchemaDefinition {
                        id: "probe-args".to_owned(),
                        version: 1,
                        fields: Vec::new(),
                        allow_additional_fields: false,
                    },
                    risk: ActionRisk::ReadOnly,
                },
                ActionDescriptor {
                    id: "mutate".to_owned(),
                    arguments: SchemaDefinition {
                        id: "mutate-args".to_owned(),
                        version: 1,
                        fields: Vec::new(),
                        allow_additional_fields: false,
                    },
                    risk: ActionRisk::Reversible,
                },
                ActionDescriptor {
                    id: "erase".to_owned(),
                    arguments: SchemaDefinition {
                        id: "erase-args".to_owned(),
                        version: 1,
                        fields: Vec::new(),
                        allow_additional_fields: false,
                    },
                    risk: ActionRisk::Irreversible,
                },
            ],
            supports_reset: false,
        }
    }

    #[test]
    fn ranks_authorized_candidates_and_rejects_irreversible_actions() {
        let mut first = ActionDeltaModel::new("model-a", 1).expect("model");
        first
            .fit(
                "train-a",
                &[
                    TransitionSample {
                        action_id: "probe".to_owned(),
                        before: DataValue::object([("value".to_owned(), DataValue::Number(0.0))]),
                        after: DataValue::object([("value".to_owned(), DataValue::Number(1.0))]),
                    },
                    TransitionSample {
                        action_id: "probe".to_owned(),
                        before: DataValue::object([("value".to_owned(), DataValue::Number(1.0))]),
                        after: DataValue::object([("value".to_owned(), DataValue::Number(2.0))]),
                    },
                ],
            )
            .expect("fit");
        let mut second = ActionDeltaModel::new("model-b", 1).expect("model");
        second
            .fit(
                "train-b",
                &[
                    TransitionSample {
                        action_id: "probe".to_owned(),
                        before: DataValue::object([("value".to_owned(), DataValue::Number(0.0))]),
                        after: DataValue::object([("value".to_owned(), DataValue::Number(3.0))]),
                    },
                    TransitionSample {
                        action_id: "probe".to_owned(),
                        before: DataValue::object([("value".to_owned(), DataValue::Number(1.0))]),
                        after: DataValue::object([("value".to_owned(), DataValue::Number(4.0))]),
                    },
                ],
            )
            .expect("fit");
        let ensemble =
            EnsembleWorldModel::new(vec![Box::new(first), Box::new(second)]).expect("ensemble");

        let ranking = rank_experiments(
            &descriptor(),
            &DataValue::object([("value".to_owned(), DataValue::Number(5.0))]),
            &[
                ExperimentCandidate {
                    proposal: ActionProposal {
                        action_id: "probe".to_owned(),
                        arguments: DataValue::object(std::iter::empty()),
                    },
                    expected_utility: 0.0,
                    estimated_cost: 1.0,
                },
                ExperimentCandidate {
                    proposal: ActionProposal {
                        action_id: "erase".to_owned(),
                        arguments: DataValue::object(std::iter::empty()),
                    },
                    expected_utility: 100.0,
                    estimated_cost: 0.0,
                },
            ],
            &ensemble,
            ExperimentPolicy::default(),
        )
        .expect("ranking");

        assert_eq!(ranking.ranked.len(), 1);
        assert_eq!(ranking.ranked[0].proposal.action_id, "probe");
        assert_eq!(ranking.rejected_candidates, 1);
        assert!(ranking.ranked[0].information_gain_proxy > 0.0);
    }

    #[test]
    fn rejects_invalid_policy_weights() {
        assert_eq!(
            ExperimentPolicy {
                information_gain_weight: f64::NAN,
                ..ExperimentPolicy::default()
            }
            .validate(),
            Err(ExperimentError::InvalidPolicy)
        );
    }
}
}

// ---- module: learning ----
pub mod learning {
use crate::experience::{ExperienceEvent, ExperienceRecord};
use crate::value::DataValue;
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq)]
pub struct TransitionSample {
    pub action_id: String,
    pub before: DataValue,
    pub after: DataValue,
}

#[derive(Clone, Debug)]
struct PendingTransition {
    action_id: String,
    before: DataValue,
    completed: bool,
    observed_after: Option<DataValue>,
}

/// Reconstructs completed state transitions from one episode's ordered journal
/// records. For a completed action, the last subsequent valid observation before
/// the next proposal is used as its observed next state. Incomplete or mismatched
/// action outcomes are excluded.
pub fn extract_transition_samples(
    records: &[ExperienceRecord],
    episode_id: &str,
) -> Vec<TransitionSample> {
    if episode_id.trim().is_empty() {
        return Vec::new();
    }

    let mut current_state: Option<DataValue> = None;
    let mut pending: Option<PendingTransition> = None;
    let mut samples = Vec::new();

    for record in records
        .iter()
        .filter(|record| record.episode_id == episode_id)
    {
        match &record.event {
            ExperienceEvent::Observation(observation) => {
                if observation.payload.validate_finite().is_err() {
                    current_state = None;
                    if let Some(active) = pending.as_mut() {
                        active.observed_after = None;
                    }
                    continue;
                }
                if let Some(active) = pending.as_mut() {
                    if active.completed {
                        active.observed_after = Some(observation.payload.clone());
                    }
                }
                current_state = Some(observation.payload.clone());
            }
            ExperienceEvent::ActionProposed { action_id, .. } => {
                if let Some(previous) = pending.take() {
                    append_completed_transition(previous, &mut samples);
                }
                pending = current_state.clone().map(|before| PendingTransition {
                    action_id: action_id.clone(),
                    before,
                    completed: false,
                    observed_after: None,
                });
            }
            ExperienceEvent::ActionCompleted(outcome) => {
                if let Some(active) = pending.as_mut() {
                    active.completed = outcome.completed && outcome.action_id == active.action_id;
                    active.observed_after = None;
                }
            }
            ExperienceEvent::PredictionEvaluated { .. } => {}
            ExperienceEvent::EnvironmentResetStarted { .. }
            | ExperienceEvent::EnvironmentResetCompleted { .. } => {
                if let Some(previous) = pending.take() {
                    append_completed_transition(previous, &mut samples);
                }
                current_state = None;
            }
        }
    }

    if let Some(last) = pending {
        append_completed_transition(last, &mut samples);
    }
    samples
}

fn append_completed_transition(pending: PendingTransition, samples: &mut Vec<TransitionSample>) {
    if !pending.completed {
        return;
    }
    let Some(after) = pending.observed_after else {
        return;
    };
    samples.push(TransitionSample {
        action_id: pending.action_id,
        before: pending.before,
        after,
    });
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldPrediction {
    pub predicted_value: f64,
    pub mean_delta: f64,
    pub delta_standard_deviation: f64,
    pub sample_count: u64,
}

#[derive(Clone, Debug, Default)]
struct DeltaStatistics {
    count: u64,
    mean: f64,
    sum_squared_deviations: f64,
}

impl DeltaStatistics {
    fn updated(&self, value: f64, field: &str) -> Result<Self, LearningError> {
        if !value.is_finite() {
            return Err(LearningError::NonFiniteDelta(field.to_owned()));
        }

        let count = self
            .count
            .checked_add(1)
            .ok_or(LearningError::SampleCountExhausted)?;
        let delta = value - self.mean;
        let mean = self.mean + delta / count as f64;
        let delta_after_update = value - mean;
        let sum_squared_deviations = self.sum_squared_deviations + delta * delta_after_update;

        if !mean.is_finite() || !sum_squared_deviations.is_finite() {
            return Err(LearningError::NonFiniteDelta(field.to_owned()));
        }

        Ok(Self {
            count,
            mean,
            sum_squared_deviations,
        })
    }

    fn standard_deviation(&self) -> f64 {
        if self.count < 2 {
            0.0
        } else {
            (self.sum_squared_deviations / (self.count - 1) as f64)
                .max(0.0)
                .sqrt()
        }
    }
}

/// A deliberately small baseline model: estimates per-action mean deltas
/// for numeric fields shared by consecutive object-shaped observations.
///
/// This is a generic starting point, not a general-purpose world model.
#[derive(Clone, Debug, Default)]
pub struct NumericDeltaModel {
    statistics: BTreeMap<(String, String), DeltaStatistics>,
    transitions_seen: u64,
}

impl NumericDeltaModel {
    pub fn observe_transition(
        &mut self,
        sample: &TransitionSample,
    ) -> Result<usize, LearningError> {
        sample
            .before
            .validate_finite()
            .map_err(|_| LearningError::NonFiniteObservation)?;
        sample
            .after
            .validate_finite()
            .map_err(|_| LearningError::NonFiniteObservation)?;

        let before = sample
            .before
            .as_object()
            .ok_or(LearningError::ExpectedObjectState)?;
        let after = sample
            .after
            .as_object()
            .ok_or(LearningError::ExpectedObjectState)?;

        let mut updates = Vec::new();
        for (field, before_value) in before {
            let Some(after_value) = after.get(field) else {
                continue;
            };
            let (Some(before_number), Some(after_number)) =
                (before_value.as_f64(), after_value.as_f64())
            else {
                continue;
            };

            let delta = after_number - before_number;
            let key = (sample.action_id.clone(), field.clone());
            let current = self.statistics.get(&key).cloned().unwrap_or_default();
            updates.push((key, current.updated(delta, field)?));
        }

        let next_transition_count = self
            .transitions_seen
            .checked_add(1)
            .ok_or(LearningError::SampleCountExhausted)?;

        for (key, statistics) in &updates {
            self.statistics.insert(key.clone(), statistics.clone());
        }
        self.transitions_seen = next_transition_count;

        Ok(updates.len())
    }

    pub fn predict_next(
        &self,
        action_id: &str,
        current_state: &DataValue,
    ) -> Result<BTreeMap<String, FieldPrediction>, LearningError> {
        current_state
            .validate_finite()
            .map_err(|_| LearningError::NonFiniteObservation)?;
        let current = current_state
            .as_object()
            .ok_or(LearningError::ExpectedObjectState)?;

        let mut predictions = BTreeMap::new();
        for (field, value) in current {
            let Some(current_number) = value.as_f64() else {
                continue;
            };
            let Some(statistics) = self.statistics.get(&(action_id.to_owned(), field.clone()))
            else {
                continue;
            };

            let predicted_value = current_number + statistics.mean;
            let deviation = statistics.standard_deviation();
            if !predicted_value.is_finite() || !deviation.is_finite() {
                return Err(LearningError::NonFinitePrediction(field.clone()));
            }

            predictions.insert(
                field.clone(),
                FieldPrediction {
                    predicted_value,
                    mean_delta: statistics.mean,
                    delta_standard_deviation: deviation,
                    sample_count: statistics.count,
                },
            );
        }
        Ok(predictions)
    }

    pub fn transitions_seen(&self) -> u64 {
        self.transitions_seen
    }

    /// Exports sufficient statistics in a deterministic, versionable data form.
    pub fn to_artifact_value(&self) -> DataValue {
        let statistics = self
            .statistics
            .iter()
            .map(|((action_id, field), stats)| {
                DataValue::object([
                    ("action_id".to_owned(), DataValue::Text(action_id.clone())),
                    ("field".to_owned(), DataValue::Text(field.clone())),
                    ("count".to_owned(), DataValue::Text(stats.count.to_string())),
                    ("mean".to_owned(), DataValue::Number(stats.mean)),
                    (
                        "sum_squared_deviations".to_owned(),
                        DataValue::Number(stats.sum_squared_deviations),
                    ),
                ])
            })
            .collect();
        DataValue::object([
            (
                "transitions_seen".to_owned(),
                DataValue::Text(self.transitions_seen.to_string()),
            ),
            ("statistics".to_owned(), DataValue::Sequence(statistics)),
        ])
    }

    /// Restores sufficient statistics after strict shape, range, and finiteness checks.
    pub fn from_artifact_value(value: &DataValue) -> Result<Self, LearningError> {
        let fields = value
            .as_object()
            .ok_or(LearningError::InvalidSerializedState)?;
        if fields.len() != 2 {
            return Err(LearningError::InvalidSerializedState);
        }
        let transitions_seen = match fields.get("transitions_seen") {
            Some(DataValue::Text(value)) => value
                .parse::<u64>()
                .map_err(|_| LearningError::InvalidSerializedState)?,
            _ => return Err(LearningError::InvalidSerializedState),
        };
        let values = match fields.get("statistics") {
            Some(DataValue::Sequence(values)) => values,
            _ => return Err(LearningError::InvalidSerializedState),
        };

        let mut statistics = BTreeMap::new();
        for entry in values {
            let entry = entry
                .as_object()
                .ok_or(LearningError::InvalidSerializedState)?;
            if entry.len() != 5 {
                return Err(LearningError::InvalidSerializedState);
            }
            let action_id = match entry.get("action_id") {
                Some(DataValue::Text(value)) if !value.trim().is_empty() => value.clone(),
                _ => return Err(LearningError::InvalidSerializedState),
            };
            let field = match entry.get("field") {
                Some(DataValue::Text(value)) if !value.trim().is_empty() => value.clone(),
                _ => return Err(LearningError::InvalidSerializedState),
            };
            let count = match entry.get("count") {
                Some(DataValue::Text(value)) => value
                    .parse::<u64>()
                    .map_err(|_| LearningError::InvalidSerializedState)?,
                _ => return Err(LearningError::InvalidSerializedState),
            };
            let mean = entry
                .get("mean")
                .and_then(DataValue::as_f64)
                .ok_or(LearningError::InvalidSerializedState)?;
            let sum_squared_deviations = entry
                .get("sum_squared_deviations")
                .and_then(DataValue::as_f64)
                .ok_or(LearningError::InvalidSerializedState)?;
            if count == 0
                || count > transitions_seen
                || !mean.is_finite()
                || !sum_squared_deviations.is_finite()
                || sum_squared_deviations < 0.0
            {
                return Err(LearningError::InvalidSerializedState);
            }
            if statistics
                .insert(
                    (action_id, field),
                    DeltaStatistics {
                        count,
                        mean,
                        sum_squared_deviations,
                    },
                )
                .is_some()
            {
                return Err(LearningError::InvalidSerializedState);
            }
        }

        Ok(Self {
            statistics,
            transitions_seen,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LearningError {
    ExpectedObjectState,
    NonFiniteObservation,
    NonFiniteDelta(String),
    NonFinitePrediction(String),
    SampleCountExhausted,
    InvalidSerializedState,
}

impl std::fmt::Display for LearningError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ExpectedObjectState => write!(formatter, "transition state must be an object"),
            Self::NonFiniteObservation => {
                write!(formatter, "observation contains a non-finite number")
            }
            Self::NonFiniteDelta(field) => {
                write!(formatter, "non-finite transition delta for field {field}")
            }
            Self::NonFinitePrediction(field) => {
                write!(formatter, "non-finite prediction for field {field}")
            }
            Self::SampleCountExhausted => write!(formatter, "learning sample count is exhausted"),
            Self::InvalidSerializedState => {
                write!(formatter, "serialized learner state is invalid")
            }
        }
    }
}

impl std::error::Error for LearningError {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn state(position: f64, label: &str) -> DataValue {
        DataValue::Object(BTreeMap::from([
            ("position".to_owned(), DataValue::Number(position)),
            ("label".to_owned(), DataValue::Text(label.to_owned())),
        ]))
    }

    #[test]
    fn learns_action_conditioned_numeric_deltas() {
        let mut model = NumericDeltaModel::default();
        model
            .observe_transition(&TransitionSample {
                action_id: "advance".to_owned(),
                before: state(1.0, "a"),
                after: state(3.0, "b"),
            })
            .expect("first sample");
        model
            .observe_transition(&TransitionSample {
                action_id: "advance".to_owned(),
                before: state(3.0, "b"),
                after: state(5.0, "c"),
            })
            .expect("second sample");

        let prediction = model
            .predict_next("advance", &state(5.0, "d"))
            .expect("prediction");
        let position = prediction.get("position").expect("position prediction");

        assert_eq!(position.predicted_value, 7.0);
        assert_eq!(position.sample_count, 2);
        assert_eq!(position.delta_standard_deviation, 0.0);
    }

    #[test]
    fn keeps_action_models_separate() {
        let mut model = NumericDeltaModel::default();
        model
            .observe_transition(&TransitionSample {
                action_id: "increase".to_owned(),
                before: state(0.0, "a"),
                after: state(2.0, "b"),
            })
            .expect("sample");

        let prediction = model
            .predict_next("decrease", &state(2.0, "c"))
            .expect("prediction");
        assert!(!prediction.contains_key("position"));
    }
}

#[cfg(test)]
mod transition_extraction_tests {
    use super::*;
    use crate::environment::{ActionOutcome, ObservationFrame};
    use crate::value::DataValue;

    fn observation(sequence: u64, position: f64) -> ExperienceEvent {
        ExperienceEvent::Observation(ObservationFrame {
            environment_id: "counter".to_owned(),
            session_id: "session".to_owned(),
            episode_id: "episode-a".to_owned(),
            sequence,
            observed_at_millis: sequence,
            schema_id: "state".to_owned(),
            schema_version: 1,
            payload: DataValue::object([("position".to_owned(), DataValue::Number(position))]),
        })
    }

    fn proposal(action_id: &str) -> ExperienceEvent {
        ExperienceEvent::ActionProposed {
            action_id: action_id.to_owned(),
            arguments: DataValue::Null,
        }
    }

    fn outcome(action_id: &str, completed: bool) -> ExperienceEvent {
        ExperienceEvent::ActionCompleted(ActionOutcome {
            action_id: action_id.to_owned(),
            completed,
            observations: Vec::new(),
            feedback: DataValue::Null,
        })
    }

    fn record(sequence: u64, event: ExperienceEvent, episode_id: &str) -> ExperienceRecord {
        ExperienceRecord {
            sequence,
            episode_id: episode_id.to_owned(),
            event,
        }
    }

    #[test]
    fn extracts_only_completed_episode_scoped_transitions() {
        let records = vec![
            record(0, observation(0, 0.0), "episode-a"),
            record(1, proposal("advance"), "episode-a"),
            record(2, outcome("advance", true), "episode-a"),
            record(3, observation(1, 1.0), "episode-a"),
            record(4, proposal("advance"), "episode-a"),
            record(5, outcome("advance", false), "episode-a"),
            record(6, observation(2, 1.0), "episode-a"),
            record(7, observation(0, 50.0), "episode-b"),
        ];

        let samples = extract_transition_samples(&records, "episode-a");
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].action_id, "advance");
        assert_eq!(
            samples[0]
                .before
                .get("position")
                .and_then(DataValue::as_f64),
            Some(0.0)
        );
        assert_eq!(
            samples[0].after.get("position").and_then(DataValue::as_f64),
            Some(1.0)
        );
        assert!(extract_transition_samples(&records, "").is_empty());
    }

    #[test]
    fn uses_latest_observation_after_completed_action() {
        let records = vec![
            record(0, observation(0, 0.0), "episode-a"),
            record(1, proposal("advance"), "episode-a"),
            record(2, outcome("advance", true), "episode-a"),
            record(3, observation(1, 0.5), "episode-a"),
            record(4, observation(2, 1.0), "episode-a"),
        ];
        let samples = extract_transition_samples(&records, "episode-a");
        assert_eq!(samples.len(), 1);
        assert_eq!(
            samples[0].after.get("position").and_then(DataValue::as_f64),
            Some(1.0)
        );
    }

    #[test]
    fn ignores_mismatched_action_outcomes() {
        let records = vec![
            record(0, observation(0, 0.0), "episode-a"),
            record(1, proposal("advance"), "episode-a"),
            record(2, outcome("different-action", true), "episode-a"),
            record(3, observation(1, 1.0), "episode-a"),
        ];
        assert!(extract_transition_samples(&records, "episode-a").is_empty());
    }
}
}

// ---- module: mapping ----
pub mod mapping {
use crate::representation::RepresentationSpec;
use crate::value::DataValue;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepresentationRef {
    pub id: String,
    pub version: u64,
}

impl RepresentationRef {
    pub fn from_spec(spec: &RepresentationSpec) -> Self {
        Self {
            id: spec.id.clone(),
            version: spec.version,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum MappingTransform {
    Copy,
    NumericAffine { scale: f64, offset: f64 },
    Constant(DataValue),
}

#[derive(Clone, Debug, PartialEq)]
pub struct FieldMapping {
    /// None is only valid for a constant mapping.
    pub source_field: Option<String>,
    pub target_field: String,
    pub transform: MappingTransform,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RepresentationMapping {
    pub id: String,
    pub version: u64,
    pub source: RepresentationRef,
    pub target: RepresentationRef,
    pub fields: Vec<FieldMapping>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MappingReport {
    pub mapped_source_fields: usize,
    pub input_source_fields: usize,
    pub dropped_source_fields: usize,
    pub source_coverage: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MappingResult {
    pub value: DataValue,
    pub report: MappingReport,
}

impl RepresentationMapping {
    pub fn apply(
        &self,
        source_spec: &RepresentationSpec,
        target_spec: &RepresentationSpec,
        source_value: &DataValue,
    ) -> Result<MappingResult, MappingError> {
        if self.id.trim().is_empty() || self.version == 0 {
            return Err(MappingError::InvalidMappingIdentity);
        }
        if self.source != RepresentationRef::from_spec(source_spec) {
            return Err(MappingError::SourceRepresentationMismatch);
        }
        if self.target != RepresentationRef::from_spec(target_spec) {
            return Err(MappingError::TargetRepresentationMismatch);
        }

        source_spec
            .schema
            .validate(source_value)
            .map_err(MappingError::InvalidSource)?;
        let source_object = source_value
            .as_object()
            .ok_or(MappingError::ExpectedSourceObject)?;

        let target_fields: BTreeSet<&str> = target_spec
            .schema
            .fields
            .iter()
            .map(|field| field.name.as_str())
            .collect();
        let mut target_values = BTreeMap::new();
        let mut mapped_sources = BTreeSet::new();

        for field_mapping in &self.fields {
            if !target_fields.contains(field_mapping.target_field.as_str()) {
                return Err(MappingError::UnknownTargetField(
                    field_mapping.target_field.clone(),
                ));
            }
            if target_values.contains_key(&field_mapping.target_field) {
                return Err(MappingError::DuplicateTargetField(
                    field_mapping.target_field.clone(),
                ));
            }

            let mapped_value = match (&field_mapping.source_field, &field_mapping.transform) {
                (Some(source_field), MappingTransform::Copy) => {
                    let value = source_object
                        .get(source_field)
                        .ok_or_else(|| MappingError::MissingSourceField(source_field.clone()))?;
                    mapped_sources.insert(source_field.clone());
                    value.clone()
                }
                (Some(source_field), MappingTransform::NumericAffine { scale, offset }) => {
                    if !scale.is_finite() || !offset.is_finite() {
                        return Err(MappingError::InvalidTransform);
                    }
                    let value = source_object
                        .get(source_field)
                        .ok_or_else(|| MappingError::MissingSourceField(source_field.clone()))?;
                    let number = value
                        .as_f64()
                        .ok_or_else(|| MappingError::ExpectedNumericSource(source_field.clone()))?;
                    let transformed = number * scale + offset;
                    if !transformed.is_finite() {
                        return Err(MappingError::NonFiniteResult(
                            field_mapping.target_field.clone(),
                        ));
                    }
                    mapped_sources.insert(source_field.clone());
                    DataValue::Number(transformed)
                }
                (None, MappingTransform::Constant(value)) => {
                    value
                        .validate_finite()
                        .map_err(|_| MappingError::InvalidConstant)?;
                    value.clone()
                }
                _ => return Err(MappingError::InvalidSourceTransformCombination),
            };

            target_values.insert(field_mapping.target_field.clone(), mapped_value);
        }

        let mapped_source_fields = mapped_sources.len();
        let input_source_fields = source_object.len();
        let source_coverage = if input_source_fields == 0 {
            1.0
        } else {
            mapped_source_fields as f64 / input_source_fields as f64
        };
        let report = MappingReport {
            mapped_source_fields,
            input_source_fields,
            dropped_source_fields: input_source_fields.saturating_sub(mapped_source_fields),
            source_coverage,
        };

        let value = DataValue::Object(target_values);
        target_spec
            .schema
            .validate(&value)
            .map_err(MappingError::InvalidTarget)?;

        Ok(MappingResult { value, report })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MappingError {
    InvalidMappingIdentity,
    SourceRepresentationMismatch,
    TargetRepresentationMismatch,
    ExpectedSourceObject,
    InvalidSource(crate::schema::SchemaValidationError),
    InvalidTarget(crate::schema::SchemaValidationError),
    UnknownTargetField(String),
    DuplicateTargetField(String),
    MissingSourceField(String),
    ExpectedNumericSource(String),
    InvalidTransform,
    InvalidConstant,
    InvalidSourceTransformCombination,
    NonFiniteResult(String),
}

impl std::fmt::Display for MappingError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidMappingIdentity => write!(formatter, "mapping identity is invalid"),
            Self::SourceRepresentationMismatch => {
                write!(formatter, "source representation mismatch")
            }
            Self::TargetRepresentationMismatch => {
                write!(formatter, "target representation mismatch")
            }
            Self::ExpectedSourceObject => write!(formatter, "source value must be an object"),
            Self::InvalidSource(error) => write!(formatter, "source value is invalid: {error}"),
            Self::InvalidTarget(error) => write!(formatter, "mapped target is invalid: {error}"),
            Self::UnknownTargetField(field) => write!(formatter, "unknown target field: {field}"),
            Self::DuplicateTargetField(field) => {
                write!(formatter, "target field mapped more than once: {field}")
            }
            Self::MissingSourceField(field) => write!(formatter, "missing source field: {field}"),
            Self::ExpectedNumericSource(field) => {
                write!(formatter, "source field is not numeric: {field}")
            }
            Self::InvalidTransform => write!(
                formatter,
                "mapping transform contains non-finite parameters"
            ),
            Self::InvalidConstant => write!(formatter, "mapping constant contains invalid data"),
            Self::InvalidSourceTransformCombination => write!(
                formatter,
                "mapping source and transform combination is invalid"
            ),
            Self::NonFiniteResult(field) => {
                write!(formatter, "mapping produced a non-finite value for {field}")
            }
        }
    }
}

impl std::error::Error for MappingError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::representation::RepresentationKind;
    use crate::schema::{FieldSpec, SchemaDefinition, ValueKind};

    fn spec(id: &str, fields: Vec<(&str, ValueKind)>) -> RepresentationSpec {
        RepresentationSpec {
            id: id.to_owned(),
            version: 1,
            kind: RepresentationKind::Relational,
            schema: SchemaDefinition {
                id: format!("{id}-schema"),
                version: 1,
                fields: fields
                    .into_iter()
                    .map(|(name, kind)| FieldSpec {
                        name: name.to_owned(),
                        kind,
                        required: true,
                    })
                    .collect(),
                allow_additional_fields: false,
            },
            description: id.to_owned(),
            training_set_id: "mapping-training-set".to_owned(),
            evidence_refs: Vec::new(),
        }
    }

    #[test]
    fn maps_between_distinct_representation_schemas() {
        let source = spec(
            "source-state",
            vec![("x", ValueKind::Number), ("unused", ValueKind::Text)],
        );
        let target = spec(
            "target-state",
            vec![("position", ValueKind::Number), ("kind", ValueKind::Text)],
        );
        let mapping = RepresentationMapping {
            id: "source-to-target".to_owned(),
            version: 1,
            source: RepresentationRef::from_spec(&source),
            target: RepresentationRef::from_spec(&target),
            fields: vec![
                FieldMapping {
                    source_field: Some("x".to_owned()),
                    target_field: "position".to_owned(),
                    transform: MappingTransform::NumericAffine {
                        scale: 2.0,
                        offset: 1.0,
                    },
                },
                FieldMapping {
                    source_field: None,
                    target_field: "kind".to_owned(),
                    transform: MappingTransform::Constant(DataValue::Text("point".to_owned())),
                },
            ],
        };
        let source_value = DataValue::object([
            ("x".to_owned(), DataValue::Number(3.0)),
            ("unused".to_owned(), DataValue::Text("evidence".to_owned())),
        ]);

        let result = mapping
            .apply(&source, &target, &source_value)
            .expect("mapping should be valid");

        assert_eq!(result.value.get("position"), Some(&DataValue::Number(7.0)));
        assert_eq!(
            result.value.get("kind"),
            Some(&DataValue::Text("point".to_owned()))
        );
        assert_eq!(result.report.dropped_source_fields, 1);
        assert_eq!(result.report.source_coverage, 0.5);
    }

    #[test]
    fn rejects_invalid_target_schema_after_mapping() {
        let source = spec("source", vec![("x", ValueKind::Number)]);
        let target = spec("target", vec![("required", ValueKind::Text)]);
        let mapping = RepresentationMapping {
            id: "bad-mapping".to_owned(),
            version: 1,
            source: RepresentationRef::from_spec(&source),
            target: RepresentationRef::from_spec(&target),
            fields: Vec::new(),
        };
        let source_value = DataValue::object([("x".to_owned(), DataValue::Number(1.0))]);

        assert!(matches!(
            mapping.apply(&source, &target, &source_value),
            Err(MappingError::InvalidTarget(_))
        ));
    }
}
}

// ---- module: meta_learning ----
pub mod meta_learning {
//! Typed, declarative learning-strategy graphs and guarded promotion.
//!
//! This module describes operator composition; it does not execute arbitrary
//! code. A runtime may only execute operators implemented in its trusted,
//! explicitly registered operator catalogue.

use crate::benchmark::ScoreDirection;
use crate::schema::ValueKind;
use crate::value::DataValue;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortSpec {
    pub name: String,
    pub kind: ValueKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperatorSpec {
    pub id: String,
    pub inputs: Vec<PortSpec>,
    pub outputs: Vec<PortSpec>,
    pub cost_units: u64,
    pub deterministic: bool,
}

impl OperatorSpec {
    pub fn validate(&self) -> Result<(), StrategyError> {
        if self.id.trim().is_empty() || self.outputs.is_empty() {
            return Err(StrategyError::InvalidOperator);
        }
        let mut inputs = BTreeSet::new();
        let mut outputs = BTreeSet::new();
        if self
            .inputs
            .iter()
            .any(|port| port.name.trim().is_empty() || !inputs.insert(&port.name))
            || self
                .outputs
                .iter()
                .any(|port| port.name.trim().is_empty() || !outputs.insert(&port.name))
        {
            return Err(StrategyError::InvalidOperator);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OperatorCatalogue {
    operators: BTreeMap<String, OperatorSpec>,
}

impl OperatorCatalogue {
    pub fn register(&mut self, operator: OperatorSpec) -> Result<(), StrategyError> {
        operator.validate()?;
        let id = operator.id.clone();
        if self.operators.contains_key(&id) {
            return Err(StrategyError::DuplicateOperator);
        }
        self.operators.insert(id, operator);
        Ok(())
    }

    pub fn get(&self, id: &str) -> Option<&OperatorSpec> {
        self.operators.get(id)
    }

    pub fn iter(&self) -> impl Iterator<Item = &OperatorSpec> {
        self.operators.values()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputBinding {
    External(String),
    NodeOutput { node_id: String, port: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StrategyNode {
    pub id: String,
    pub operator_id: String,
    pub inputs: BTreeMap<String, InputBinding>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StrategyGraph {
    pub external_inputs: BTreeMap<String, ValueKind>,
    pub nodes: Vec<StrategyNode>,
    pub outputs: BTreeMap<String, InputBinding>,
}

impl StrategyGraph {
    /// Validates exact port bindings, type compatibility, acyclicity, and output reachability.
    pub fn validate(&self, catalogue: &OperatorCatalogue) -> Result<(), StrategyError> {
        if self.nodes.is_empty() || self.outputs.is_empty() {
            return Err(StrategyError::EmptyGraph);
        }
        if self
            .external_inputs
            .keys()
            .any(|name| name.trim().is_empty())
            || self.outputs.keys().any(|name| name.trim().is_empty())
        {
            return Err(StrategyError::InvalidGraph);
        }

        let mut nodes = BTreeMap::new();
        for node in &self.nodes {
            if node.id.trim().is_empty() || nodes.insert(node.id.as_str(), node).is_some() {
                return Err(StrategyError::DuplicateNode);
            }
        }

        let mut indegree: BTreeMap<&str, usize> = nodes.keys().map(|id| (*id, 0usize)).collect();
        let mut outgoing: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        let mut reverse: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();

        for node in &self.nodes {
            let operator = catalogue
                .get(&node.operator_id)
                .ok_or(StrategyError::UnknownOperator)?;
            let expected: BTreeMap<&str, ValueKind> = operator
                .inputs
                .iter()
                .map(|port| (port.name.as_str(), port.kind))
                .collect();
            if node.inputs.len() != expected.len()
                || node
                    .inputs
                    .keys()
                    .any(|name| !expected.contains_key(name.as_str()))
            {
                return Err(StrategyError::InputPortMismatch);
            }

            for (port_name, binding) in &node.inputs {
                let expected_kind = expected
                    .get(port_name.as_str())
                    .ok_or(StrategyError::InputPortMismatch)?;
                match binding {
                    InputBinding::External(name) => {
                        let actual = self
                            .external_inputs
                            .get(name)
                            .ok_or(StrategyError::UnknownExternalInput)?;
                        if actual != expected_kind {
                            return Err(StrategyError::PortTypeMismatch);
                        }
                    }
                    InputBinding::NodeOutput { node_id, port } => {
                        let source = nodes
                            .get(node_id.as_str())
                            .ok_or(StrategyError::UnknownNode)?;
                        let source_operator = catalogue
                            .get(&source.operator_id)
                            .ok_or(StrategyError::UnknownOperator)?;
                        let actual = source_operator
                            .outputs
                            .iter()
                            .find(|candidate| candidate.name == *port)
                            .ok_or(StrategyError::UnknownOutputPort)?;
                        if actual.kind != *expected_kind {
                            return Err(StrategyError::PortTypeMismatch);
                        }
                        if node_id == &node.id {
                            return Err(StrategyError::CycleDetected);
                        }
                        *indegree
                            .get_mut(node.id.as_str())
                            .ok_or(StrategyError::InvalidGraph)? += 1;
                        outgoing
                            .entry(node_id.as_str())
                            .or_default()
                            .push(node.id.as_str());
                        reverse
                            .entry(node.id.as_str())
                            .or_default()
                            .insert(node_id.as_str());
                    }
                }
            }
        }

        for binding in self.outputs.values() {
            match binding {
                InputBinding::External(name) => {
                    if !self.external_inputs.contains_key(name) {
                        return Err(StrategyError::UnknownExternalInput);
                    }
                }
                InputBinding::NodeOutput { node_id, port } => {
                    let source = nodes
                        .get(node_id.as_str())
                        .ok_or(StrategyError::UnknownNode)?;
                    let operator = catalogue
                        .get(&source.operator_id)
                        .ok_or(StrategyError::UnknownOperator)?;
                    if !operator
                        .outputs
                        .iter()
                        .any(|candidate| candidate.name == *port)
                    {
                        return Err(StrategyError::UnknownOutputPort);
                    }
                }
            }
        }

        let mut queue: VecDeque<&str> = indegree
            .iter()
            .filter_map(|(id, degree)| (*degree == 0).then_some(*id))
            .collect();
        let mut visited = 0usize;
        while let Some(node_id) = queue.pop_front() {
            visited += 1;
            if let Some(destinations) = outgoing.get(node_id) {
                for destination in destinations {
                    let degree = indegree
                        .get_mut(destination)
                        .ok_or(StrategyError::InvalidGraph)?;
                    *degree -= 1;
                    if *degree == 0 {
                        queue.push_back(destination);
                    }
                }
            }
        }
        if visited != nodes.len() {
            return Err(StrategyError::CycleDetected);
        }

        let mut reachable = BTreeSet::new();
        let mut pending: Vec<&str> = self
            .outputs
            .values()
            .filter_map(|binding| match binding {
                InputBinding::NodeOutput { node_id, .. } => Some(node_id.as_str()),
                InputBinding::External(_) => None,
            })
            .collect();
        while let Some(node_id) = pending.pop() {
            if reachable.insert(node_id) {
                if let Some(sources) = reverse.get(node_id) {
                    pending.extend(sources.iter().copied());
                }
            }
        }
        if reachable.len() != nodes.len() {
            return Err(StrategyError::UnreachableNode);
        }
        Ok(())
    }

    /// Stable aggregate cost of the trusted operators referenced by this graph.
    pub fn estimated_cost(&self, catalogue: &OperatorCatalogue) -> Result<u64, StrategyError> {
        self.nodes.iter().try_fold(0_u64, |total, node| {
            let cost = catalogue
                .get(&node.operator_id)
                .ok_or(StrategyError::UnknownOperator)?
                .cost_units;
            total.checked_add(cost).ok_or(StrategyError::CostOverflow)
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StrategySpec {
    pub id: String,
    pub version: u64,
    pub training_dataset_id: String,
    pub graph: StrategyGraph,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrategyPolicy {
    pub minimum_evaluation_samples: usize,
    pub minimum_improvement: f64,
    pub resource_cost_weight: f64,
}

impl Default for StrategyPolicy {
    fn default() -> Self {
        Self {
            minimum_evaluation_samples: 10,
            minimum_improvement: 0.01,
            resource_cost_weight: 0.0,
        }
    }
}

impl StrategyPolicy {
    pub fn validate(&self) -> Result<(), StrategyError> {
        if self.minimum_evaluation_samples == 0
            || !self.minimum_improvement.is_finite()
            || self.minimum_improvement < 0.0
            || !self.resource_cost_weight.is_finite()
            || self.resource_cost_weight < 0.0
        {
            return Err(StrategyError::InvalidPolicy);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StrategyEvaluation {
    pub evaluation_dataset_id: String,
    pub metric_id: String,
    pub direction: ScoreDirection,
    pub sample_count: usize,
    /// The value of the declared held-out metric.
    pub primary_score: f64,
    /// Measured or consistently estimated resource units consumed.
    pub resource_cost: f64,
}

impl StrategyEvaluation {
    fn validate(&self) -> Result<(), StrategyError> {
        if self.evaluation_dataset_id.trim().is_empty()
            || self.metric_id.trim().is_empty()
            || self.sample_count == 0
            || !self.primary_score.is_finite()
            || !self.resource_cost.is_finite()
            || self.resource_cost < 0.0
        {
            return Err(StrategyError::InvalidEvaluation);
        }
        Ok(())
    }

    pub fn utility(&self, policy: StrategyPolicy) -> f64 {
        let directional_score = match self.direction {
            ScoreDirection::HigherIsBetter => self.primary_score,
            ScoreDirection::LowerIsBetter => -self.primary_score,
        };
        directional_score - policy.resource_cost_weight * self.resource_cost
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrategyStatus {
    Candidate,
    Active,
    Rejected,
    Retired,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StrategyRecord {
    pub spec: StrategySpec,
    pub status: StrategyStatus,
    pub evaluation: Option<StrategyEvaluation>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct StrategyRegistry {
    records: BTreeMap<(String, u64), StrategyRecord>,
}

impl StrategyRegistry {
    pub fn register_candidate(
        &mut self,
        spec: StrategySpec,
        catalogue: &OperatorCatalogue,
    ) -> Result<(), StrategyError> {
        if spec.id.trim().is_empty()
            || spec.version == 0
            || spec.training_dataset_id.trim().is_empty()
        {
            return Err(StrategyError::InvalidSpec);
        }
        spec.graph.validate(catalogue)?;
        let key = (spec.id.clone(), spec.version);
        if self.records.contains_key(&key) {
            return Err(StrategyError::DuplicateStrategy);
        }
        self.records.insert(
            key,
            StrategyRecord {
                spec,
                status: StrategyStatus::Candidate,
                evaluation: None,
            },
        );
        Ok(())
    }

    pub fn evaluate_candidate(
        &mut self,
        id: &str,
        version: u64,
        evaluation: StrategyEvaluation,
        policy: StrategyPolicy,
    ) -> Result<(), StrategyError> {
        policy.validate()?;
        evaluation.validate()?;
        let record = self
            .records
            .get_mut(&(id.to_owned(), version))
            .ok_or(StrategyError::StrategyNotFound)?;
        if record.status != StrategyStatus::Candidate {
            return Err(StrategyError::InvalidLifecycle);
        }
        if evaluation.evaluation_dataset_id == record.spec.training_dataset_id {
            return Err(StrategyError::EvaluationReusesTrainingData);
        }
        if evaluation.sample_count < policy.minimum_evaluation_samples {
            record.status = StrategyStatus::Rejected;
            record.evaluation = Some(evaluation);
            return Err(StrategyError::InsufficientEvaluationSamples);
        }
        record.evaluation = Some(evaluation);
        Ok(())
    }

    /// Promotes only after a same-dataset comparison with the current strategy.
    /// An incumbent is retired atomically when a candidate passes the margin.
    pub fn promote(
        &mut self,
        id: &str,
        version: u64,
        policy: StrategyPolicy,
    ) -> Result<(), StrategyError> {
        policy.validate()?;
        let candidate_key = (id.to_owned(), version);
        let candidate = self
            .records
            .get(&candidate_key)
            .ok_or(StrategyError::StrategyNotFound)?;
        if candidate.status != StrategyStatus::Candidate {
            return Err(StrategyError::InvalidLifecycle);
        }
        let evaluation = candidate
            .evaluation
            .as_ref()
            .ok_or(StrategyError::NotEvaluated)?;
        let candidate_utility = evaluation.utility(policy);
        let incumbent_key = self
            .records
            .values()
            .find(|record| record.spec.id == id && record.status == StrategyStatus::Active)
            .map(|record| (record.spec.id.clone(), record.spec.version));

        if let Some(key) = incumbent_key.as_ref() {
            let incumbent = self
                .records
                .get(key)
                .ok_or(StrategyError::StrategyNotFound)?;
            let incumbent_evaluation = incumbent
                .evaluation
                .as_ref()
                .ok_or(StrategyError::NotEvaluated)?;
            if incumbent_evaluation.evaluation_dataset_id != evaluation.evaluation_dataset_id
                || incumbent_evaluation.metric_id != evaluation.metric_id
                || incumbent_evaluation.direction != evaluation.direction
            {
                return Err(StrategyError::IncomparableEvaluations);
            }
            if candidate_utility < incumbent_evaluation.utility(policy) + policy.minimum_improvement
            {
                self.records
                    .get_mut(&candidate_key)
                    .ok_or(StrategyError::StrategyNotFound)?
                    .status = StrategyStatus::Rejected;
                return Err(StrategyError::InsufficientImprovement);
            }
        }

        if let Some(key) = incumbent_key {
            self.records
                .get_mut(&key)
                .ok_or(StrategyError::StrategyNotFound)?
                .status = StrategyStatus::Retired;
        }
        self.records
            .get_mut(&candidate_key)
            .ok_or(StrategyError::StrategyNotFound)?
            .status = StrategyStatus::Active;
        Ok(())
    }

    pub fn active(&self, id: &str) -> Option<&StrategyRecord> {
        self.records
            .values()
            .find(|record| record.spec.id == id && record.status == StrategyStatus::Active)
    }

    pub fn get(&self, id: &str, version: u64) -> Option<&StrategyRecord> {
        self.records.get(&(id.to_owned(), version))
    }

    pub fn iter(&self) -> impl Iterator<Item = &StrategyRecord> {
        self.records.values()
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Exports registry metadata and evaluation provenance.
    ///
    /// The operator catalogue is a separately versioned dependency and must be
    /// supplied again to validate/execute the graph after restoring this artifact.
    pub fn to_artifact_value(&self) -> DataValue {
        DataValue::object([
            ("artifact_version".to_owned(), DataValue::Integer(1)),
            (
                "strategies".to_owned(),
                DataValue::Sequence(self.records.values().map(strategy_to_value).collect()),
            ),
        ])
    }

    pub fn from_artifact_value(
        value: &DataValue,
        catalogue: &OperatorCatalogue,
    ) -> Result<Self, StrategyError> {
        let fields = value
            .as_object()
            .ok_or(StrategyError::InvalidSerializedState)?;
        if fields.len() != 2 || fields.get("artifact_version") != Some(&DataValue::Integer(1)) {
            return Err(StrategyError::InvalidSerializedState);
        }
        let values = match fields.get("strategies") {
            Some(DataValue::Sequence(values)) => values,
            _ => return Err(StrategyError::InvalidSerializedState),
        };
        let mut records = BTreeMap::new();
        let mut active_ids = BTreeSet::new();
        for value in values {
            let record = strategy_from_value(value, catalogue)?;
            if record.status == StrategyStatus::Active && !active_ids.insert(record.spec.id.clone())
            {
                return Err(StrategyError::InvalidSerializedState);
            }
            let key = (record.spec.id.clone(), record.spec.version);
            if records.insert(key, record).is_some() {
                return Err(StrategyError::InvalidSerializedState);
            }
        }
        Ok(Self { records })
    }
}

fn strategy_to_value(record: &StrategyRecord) -> DataValue {
    let inputs = DataValue::Object(
        record
            .spec
            .graph
            .external_inputs
            .iter()
            .map(|(name, kind)| {
                (
                    name.clone(),
                    DataValue::Text(value_kind_name(*kind).to_owned()),
                )
            })
            .collect(),
    );
    let nodes = DataValue::Sequence(
        record
            .spec
            .graph
            .nodes
            .iter()
            .map(|node| {
                DataValue::object([
                    ("id".to_owned(), DataValue::Text(node.id.clone())),
                    (
                        "operator_id".to_owned(),
                        DataValue::Text(node.operator_id.clone()),
                    ),
                    ("inputs".to_owned(), bindings_to_value(&node.inputs)),
                ])
            })
            .collect(),
    );
    let outputs = bindings_to_value(&record.spec.graph.outputs);
    let evaluation = record
        .evaluation
        .as_ref()
        .map(|item| {
            DataValue::object([
                (
                    "evaluation_dataset_id".to_owned(),
                    DataValue::Text(item.evaluation_dataset_id.clone()),
                ),
                (
                    "metric_id".to_owned(),
                    DataValue::Text(item.metric_id.clone()),
                ),
                (
                    "direction".to_owned(),
                    DataValue::Text(
                        match item.direction {
                            ScoreDirection::HigherIsBetter => "higher",
                            ScoreDirection::LowerIsBetter => "lower",
                        }
                        .to_owned(),
                    ),
                ),
                (
                    "sample_count".to_owned(),
                    DataValue::Text(item.sample_count.to_string()),
                ),
                (
                    "primary_score".to_owned(),
                    DataValue::Number(item.primary_score),
                ),
                (
                    "resource_cost".to_owned(),
                    DataValue::Number(item.resource_cost),
                ),
            ])
        })
        .unwrap_or(DataValue::Null);
    DataValue::object([
        ("id".to_owned(), DataValue::Text(record.spec.id.clone())),
        (
            "version".to_owned(),
            DataValue::Text(record.spec.version.to_string()),
        ),
        (
            "training_dataset_id".to_owned(),
            DataValue::Text(record.spec.training_dataset_id.clone()),
        ),
        ("external_inputs".to_owned(), inputs),
        ("nodes".to_owned(), nodes),
        ("outputs".to_owned(), outputs),
        (
            "status".to_owned(),
            DataValue::Text(status_name(record.status).to_owned()),
        ),
        ("evaluation".to_owned(), evaluation),
    ])
}

fn bindings_to_value(bindings: &BTreeMap<String, InputBinding>) -> DataValue {
    DataValue::Object(
        bindings
            .iter()
            .map(|(name, binding)| {
                let value = match binding {
                    InputBinding::External(source) => DataValue::object([
                        ("kind".to_owned(), DataValue::Text("external".to_owned())),
                        ("name".to_owned(), DataValue::Text(source.clone())),
                    ]),
                    InputBinding::NodeOutput { node_id, port } => DataValue::object([
                        ("kind".to_owned(), DataValue::Text("node".to_owned())),
                        ("node_id".to_owned(), DataValue::Text(node_id.clone())),
                        ("port".to_owned(), DataValue::Text(port.clone())),
                    ]),
                };
                (name.clone(), value)
            })
            .collect(),
    )
}

fn value_to_bindings(value: &DataValue) -> Result<BTreeMap<String, InputBinding>, StrategyError> {
    let values = value
        .as_object()
        .ok_or(StrategyError::InvalidSerializedState)?;
    let mut result = BTreeMap::new();
    for (name, value) in values {
        let fields = value
            .as_object()
            .ok_or(StrategyError::InvalidSerializedState)?;
        let binding = match fields.get("kind") {
            Some(DataValue::Text(kind)) if kind == "external" && fields.len() == 2 => {
                match fields.get("name") {
                    Some(DataValue::Text(name)) => InputBinding::External(name.clone()),
                    _ => return Err(StrategyError::InvalidSerializedState),
                }
            }
            Some(DataValue::Text(kind)) if kind == "node" && fields.len() == 3 => {
                let node_id = match fields.get("node_id") {
                    Some(DataValue::Text(value)) => value.clone(),
                    _ => return Err(StrategyError::InvalidSerializedState),
                };
                let port = match fields.get("port") {
                    Some(DataValue::Text(value)) => value.clone(),
                    _ => return Err(StrategyError::InvalidSerializedState),
                };
                InputBinding::NodeOutput { node_id, port }
            }
            _ => return Err(StrategyError::InvalidSerializedState),
        };
        result.insert(name.clone(), binding);
    }
    Ok(result)
}

fn value_kind_name(kind: ValueKind) -> &'static str {
    use ValueKind::*;
    match kind {
        Any => "any",
        Null => "null",
        Boolean => "boolean",
        Integer => "integer",
        Number => "number",
        Text => "text",
        Sequence => "sequence",
        Object => "object",
        BlobRef => "blob_ref",
    }
}

fn parse_value_kind(value: &str) -> Result<ValueKind, StrategyError> {
    use ValueKind::*;
    match value {
        "any" => Ok(Any),
        "null" => Ok(Null),
        "boolean" => Ok(Boolean),
        "integer" => Ok(Integer),
        "number" => Ok(Number),
        "text" => Ok(Text),
        "sequence" => Ok(Sequence),
        "object" => Ok(Object),
        "blob_ref" => Ok(BlobRef),
        _ => Err(StrategyError::InvalidSerializedState),
    }
}

fn text_field(fields: &BTreeMap<String, DataValue>, name: &str) -> Result<String, StrategyError> {
    match fields.get(name) {
        Some(DataValue::Text(value)) => Ok(value.clone()),
        _ => Err(StrategyError::InvalidSerializedState),
    }
}

fn number_field(fields: &BTreeMap<String, DataValue>, name: &str) -> Result<f64, StrategyError> {
    fields
        .get(name)
        .and_then(DataValue::as_f64)
        .filter(|value| value.is_finite())
        .ok_or(StrategyError::InvalidSerializedState)
}

fn strategy_from_value(
    value: &DataValue,
    catalogue: &OperatorCatalogue,
) -> Result<StrategyRecord, StrategyError> {
    let fields = value
        .as_object()
        .ok_or(StrategyError::InvalidSerializedState)?;
    if fields.len() != 8 {
        return Err(StrategyError::InvalidSerializedState);
    }
    let id = text_field(fields, "id")?;
    let version = text_field(fields, "version")?
        .parse()
        .map_err(|_| StrategyError::InvalidSerializedState)?;
    let training_dataset_id = text_field(fields, "training_dataset_id")?;
    let external_inputs = match fields.get("external_inputs") {
        Some(DataValue::Object(values)) => values
            .iter()
            .map(|(name, value)| {
                let DataValue::Text(kind) = value else {
                    return Err(StrategyError::InvalidSerializedState);
                };
                Ok((name.clone(), parse_value_kind(kind)?))
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?,
        _ => return Err(StrategyError::InvalidSerializedState),
    };
    let nodes = match fields.get("nodes") {
        Some(DataValue::Sequence(nodes)) => nodes
            .iter()
            .map(|value| {
                let node = value
                    .as_object()
                    .ok_or(StrategyError::InvalidSerializedState)?;
                if node.len() != 3 {
                    return Err(StrategyError::InvalidSerializedState);
                }
                Ok(StrategyNode {
                    id: text_field(node, "id")?,
                    operator_id: text_field(node, "operator_id")?,
                    inputs: value_to_bindings(
                        node.get("inputs")
                            .ok_or(StrategyError::InvalidSerializedState)?,
                    )?,
                })
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => return Err(StrategyError::InvalidSerializedState),
    };
    let outputs = value_to_bindings(
        fields
            .get("outputs")
            .ok_or(StrategyError::InvalidSerializedState)?,
    )?;
    let status = match text_field(fields, "status")?.as_str() {
        "candidate" => StrategyStatus::Candidate,
        "active" => StrategyStatus::Active,
        "rejected" => StrategyStatus::Rejected,
        "retired" => StrategyStatus::Retired,
        _ => return Err(StrategyError::InvalidSerializedState),
    };
    let evaluation = match fields.get("evaluation") {
        Some(DataValue::Null) => None,
        Some(DataValue::Object(values)) if values.len() == 6 => Some(StrategyEvaluation {
            evaluation_dataset_id: text_field(values, "evaluation_dataset_id")?,
            metric_id: text_field(values, "metric_id")?,
            direction: match text_field(values, "direction")?.as_str() {
                "higher" => ScoreDirection::HigherIsBetter,
                "lower" => ScoreDirection::LowerIsBetter,
                _ => return Err(StrategyError::InvalidSerializedState),
            },
            sample_count: text_field(values, "sample_count")?
                .parse()
                .map_err(|_| StrategyError::InvalidSerializedState)?,
            primary_score: number_field(values, "primary_score")?,
            resource_cost: number_field(values, "resource_cost")?,
        }),
        _ => return Err(StrategyError::InvalidSerializedState),
    };
    if id.trim().is_empty() || version == 0 || training_dataset_id.trim().is_empty() {
        return Err(StrategyError::InvalidSerializedState);
    }
    if let Some(item) = &evaluation {
        item.validate()?;
        if item.evaluation_dataset_id == training_dataset_id {
            return Err(StrategyError::InvalidSerializedState);
        }
    }
    if matches!(
        status,
        StrategyStatus::Active | StrategyStatus::Retired | StrategyStatus::Rejected
    ) && evaluation.is_none()
    {
        return Err(StrategyError::InvalidSerializedState);
    }
    let spec = StrategySpec {
        id,
        version,
        training_dataset_id,
        graph: StrategyGraph {
            external_inputs,
            nodes,
            outputs,
        },
    };
    spec.graph.validate(catalogue)?;
    Ok(StrategyRecord {
        spec,
        status,
        evaluation,
    })
}

fn status_name(status: StrategyStatus) -> &'static str {
    match status {
        StrategyStatus::Candidate => "candidate",
        StrategyStatus::Active => "active",
        StrategyStatus::Rejected => "rejected",
        StrategyStatus::Retired => "retired",
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StrategySynthesisPolicy {
    pub input_name: String,
    pub output_name: String,
    pub input_kind: ValueKind,
    pub output_kind: ValueKind,
    pub maximum_depth: usize,
    pub maximum_cost_units: u64,
    pub maximum_candidates: usize,
    pub maximum_expansions: usize,
    pub allow_nondeterministic: bool,
}

impl StrategySynthesisPolicy {
    pub fn validate(&self) -> Result<(), StrategySynthesisError> {
        if self.input_name.trim().is_empty()
            || self.output_name.trim().is_empty()
            || self.maximum_depth == 0
            || self.maximum_candidates == 0
            || self.maximum_expansions == 0
        {
            return Err(StrategySynthesisError::InvalidPolicy);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SynthesizedStrategy {
    pub id: String,
    pub graph: StrategyGraph,
    pub cost_units: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StrategySynthesisResult {
    pub candidates: Vec<SynthesizedStrategy>,
    pub expanded_states: usize,
    pub truncated: bool,
}

#[derive(Clone)]
struct StrategySynthesisState {
    chain: Vec<OperatorSpec>,
    used_operator_ids: BTreeSet<String>,
    output_kind: ValueKind,
    cost_units: u64,
}

/// Enumerates type-compatible unary operator chains from one declared input
/// to one declared output. Operators are selected from the trusted catalogue;
/// no source code is generated or compiled.
///
/// Search is breadth-first and deterministic. It is bounded by depth, total
/// declared cost, expanded states, and returned candidate count. Each generated
/// graph is passed through the normal strategy graph validator.
pub fn synthesize_unary_strategy_chains(
    catalogue: &OperatorCatalogue,
    policy: StrategySynthesisPolicy,
) -> Result<StrategySynthesisResult, StrategySynthesisError> {
    policy.validate()?;
    let mut queue = VecDeque::from([StrategySynthesisState {
        chain: Vec::new(),
        used_operator_ids: BTreeSet::new(),
        output_kind: policy.input_kind,
        cost_units: 0,
    }]);
    let mut candidates = Vec::new();
    let mut expanded_states = 0usize;
    let mut truncated = false;

    while let Some(state) = queue.pop_front() {
        if expanded_states >= policy.maximum_expansions {
            truncated = true;
            break;
        }
        expanded_states += 1;
        if state.chain.len() >= policy.maximum_depth {
            continue;
        }

        for operator in catalogue.iter() {
            if operator.inputs.len() != 1
                || operator.outputs.len() != 1
                || operator.inputs[0].kind != state.output_kind
                || state.used_operator_ids.contains(&operator.id)
                || (!policy.allow_nondeterministic && !operator.deterministic)
            {
                continue;
            }

            let cost_units = state
                .cost_units
                .checked_add(operator.cost_units)
                .ok_or(StrategySynthesisError::CostOverflow)?;
            if cost_units > policy.maximum_cost_units {
                continue;
            }

            let mut next = state.clone();
            next.chain.push(operator.clone());
            next.used_operator_ids.insert(operator.id.clone());
            next.output_kind = operator.outputs[0].kind;
            next.cost_units = cost_units;

            if next.output_kind == policy.output_kind {
                let graph = graph_from_unary_chain(&next.chain, &policy)?;
                graph
                    .validate(catalogue)
                    .map_err(StrategySynthesisError::Graph)?;
                let id = format!(
                    "synthesized-{}",
                    next.chain
                        .iter()
                        .map(|item| item.id.as_str())
                        .collect::<Vec<_>>()
                        .join("-")
                );
                candidates.push(SynthesizedStrategy {
                    id,
                    graph,
                    cost_units,
                });
                if candidates.len() >= policy.maximum_candidates {
                    return Ok(StrategySynthesisResult {
                        candidates,
                        expanded_states,
                        truncated: true,
                    });
                }
            }

            if next.chain.len() < policy.maximum_depth {
                queue.push_back(next);
            }
        }
    }

    Ok(StrategySynthesisResult {
        candidates,
        expanded_states,
        truncated,
    })
}

fn graph_from_unary_chain(
    chain: &[OperatorSpec],
    policy: &StrategySynthesisPolicy,
) -> Result<StrategyGraph, StrategySynthesisError> {
    if chain.is_empty() {
        return Err(StrategySynthesisError::EmptyChain);
    }

    let mut nodes = Vec::with_capacity(chain.len());
    for (index, operator) in chain.iter().enumerate() {
        let input_binding = if index == 0 {
            InputBinding::External(policy.input_name.clone())
        } else {
            InputBinding::NodeOutput {
                node_id: format!("step-{}", index - 1),
                port: chain[index - 1].outputs[0].name.clone(),
            }
        };
        nodes.push(StrategyNode {
            id: format!("step-{index}"),
            operator_id: operator.id.clone(),
            inputs: BTreeMap::from([(operator.inputs[0].name.clone(), input_binding)]),
        });
    }

    let last_index = chain.len() - 1;
    let last_operator = chain.last().ok_or(StrategySynthesisError::EmptyChain)?;
    Ok(StrategyGraph {
        external_inputs: BTreeMap::from([(policy.input_name.clone(), policy.input_kind)]),
        nodes,
        outputs: BTreeMap::from([(
            policy.output_name.clone(),
            InputBinding::NodeOutput {
                node_id: format!("step-{last_index}"),
                port: last_operator.outputs[0].name.clone(),
            },
        )]),
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StrategyDagSynthesisPolicy {
    pub external_inputs: BTreeMap<String, ValueKind>,
    pub outputs: BTreeMap<String, ValueKind>,
    pub maximum_nodes: usize,
    pub maximum_cost_units: u64,
    pub maximum_candidates: usize,
    pub maximum_expansions: usize,
    pub allow_nondeterministic: bool,
}

impl StrategyDagSynthesisPolicy {
    pub fn validate(&self) -> Result<(), StrategySynthesisError> {
        if self.external_inputs.is_empty()
            || self.outputs.is_empty()
            || self
                .external_inputs
                .keys()
                .any(|name| name.trim().is_empty())
            || self.outputs.keys().any(|name| name.trim().is_empty())
            || self.maximum_nodes == 0
            || self.maximum_candidates == 0
            || self.maximum_expansions == 0
        {
            return Err(StrategySynthesisError::InvalidPolicy);
        }
        Ok(())
    }
}

#[derive(Clone)]
struct AvailableStrategyValue {
    kind: ValueKind,
    binding: InputBinding,
}

#[derive(Clone)]
struct StrategyDagState {
    nodes: Vec<StrategyNode>,
    used_operator_ids: BTreeSet<String>,
    available: BTreeMap<String, AvailableStrategyValue>,
    cost_units: u64,
}

/// Synthesizes bounded typed DAGs using registered operators with one or more
/// inputs and outputs. New nodes may consume external values or outputs of any
/// earlier node, so independent branches can be composed and merged.
pub fn synthesize_strategy_dags(
    catalogue: &OperatorCatalogue,
    policy: StrategyDagSynthesisPolicy,
) -> Result<StrategySynthesisResult, StrategySynthesisError> {
    policy.validate()?;
    let available = policy
        .external_inputs
        .iter()
        .map(|(name, kind)| {
            (
                format!("external/{name}"),
                AvailableStrategyValue {
                    kind: *kind,
                    binding: InputBinding::External(name.clone()),
                },
            )
        })
        .collect();
    let mut queue = VecDeque::from([StrategyDagState {
        nodes: Vec::new(),
        used_operator_ids: BTreeSet::new(),
        available,
        cost_units: 0,
    }]);
    let mut candidates = Vec::new();
    let mut expanded_states = 0usize;
    let mut truncated = false;

    while let Some(state) = queue.pop_front() {
        if state.nodes.len() >= policy.maximum_nodes {
            continue;
        }
        for operator in catalogue.iter() {
            if state.used_operator_ids.contains(&operator.id)
                || (!policy.allow_nondeterministic && !operator.deterministic)
            {
                continue;
            }
            let next_cost = state
                .cost_units
                .checked_add(operator.cost_units)
                .ok_or(StrategySynthesisError::CostOverflow)?;
            if next_cost > policy.maximum_cost_units {
                continue;
            }
            let remaining = policy.maximum_expansions.saturating_sub(expanded_states);
            if remaining == 0 {
                truncated = true;
                break;
            }
            let (assignments, assignment_search_truncated) =
                enumerate_strategy_inputs(&operator.inputs, &state.available, remaining);
            truncated |= assignment_search_truncated;
            for inputs in assignments {
                if expanded_states >= policy.maximum_expansions {
                    truncated = true;
                    break;
                }
                expanded_states += 1;
                let node_id = format!("node-{}", state.nodes.len());
                let mut next = state.clone();
                next.nodes.push(StrategyNode {
                    id: node_id.clone(),
                    operator_id: operator.id.clone(),
                    inputs,
                });
                next.used_operator_ids.insert(operator.id.clone());
                next.cost_units = next_cost;
                for output in &operator.outputs {
                    next.available.insert(
                        format!("{node_id}/{}", output.name),
                        AvailableStrategyValue {
                            kind: output.kind,
                            binding: InputBinding::NodeOutput {
                                node_id: node_id.clone(),
                                port: output.name.clone(),
                            },
                        },
                    );
                }
                if let Some(outputs) = resolve_strategy_outputs(&policy.outputs, &next.available) {
                    let graph = StrategyGraph {
                        external_inputs: policy.external_inputs.clone(),
                        nodes: next.nodes.clone(),
                        outputs,
                    };
                    match graph.validate(catalogue) {
                        Ok(()) => {
                            let id = format!("synthesized-dag-{}", candidates.len() + 1);
                            candidates.push(SynthesizedStrategy {
                                id,
                                graph,
                                cost_units: next.cost_units,
                            });
                            if candidates.len() >= policy.maximum_candidates {
                                return Ok(StrategySynthesisResult {
                                    candidates,
                                    expanded_states,
                                    truncated: true,
                                });
                            }
                        }
                        Err(StrategyError::UnreachableNode) => {}
                        Err(error) => return Err(StrategySynthesisError::Graph(error)),
                    }
                } else if next.nodes.len() < policy.maximum_nodes {
                    queue.push_back(next);
                }
            }
            if expanded_states >= policy.maximum_expansions {
                truncated = true;
                break;
            }
        }
        if expanded_states >= policy.maximum_expansions {
            break;
        }
    }
    Ok(StrategySynthesisResult {
        candidates,
        expanded_states,
        truncated: truncated || !queue.is_empty(),
    })
}

fn enumerate_strategy_inputs(
    ports: &[PortSpec],
    available: &BTreeMap<String, AvailableStrategyValue>,
    maximum_assignments: usize,
) -> (Vec<BTreeMap<String, InputBinding>>, bool) {
    fn visit(
        ports: &[PortSpec],
        available: &BTreeMap<String, AvailableStrategyValue>,
        index: usize,
        current: &mut BTreeMap<String, InputBinding>,
        results: &mut Vec<BTreeMap<String, InputBinding>>,
        maximum: usize,
        truncated: &mut bool,
    ) {
        if results.len() >= maximum {
            *truncated = true;
            return;
        }
        if index == ports.len() {
            results.push(current.clone());
            return;
        }
        let port = &ports[index];
        for value in available.values().filter(|value| value.kind == port.kind) {
            current.insert(port.name.clone(), value.binding.clone());
            visit(
                ports,
                available,
                index + 1,
                current,
                results,
                maximum,
                truncated,
            );
            current.remove(&port.name);
            if *truncated {
                return;
            }
        }
    }

    let mut results = Vec::new();
    let mut truncated = false;
    visit(
        ports,
        available,
        0,
        &mut BTreeMap::new(),
        &mut results,
        maximum_assignments,
        &mut truncated,
    );
    (results, truncated)
}

fn resolve_strategy_outputs(
    requested: &BTreeMap<String, ValueKind>,
    available: &BTreeMap<String, AvailableStrategyValue>,
) -> Option<BTreeMap<String, InputBinding>> {
    let mut outputs = BTreeMap::new();
    for (name, expected_kind) in requested {
        let source = available
            .values()
            .find(|value| value.kind == *expected_kind)?;
        outputs.insert(name.clone(), source.binding.clone());
    }
    Some(outputs)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StrategySynthesisError {
    InvalidPolicy,
    CostOverflow,
    EmptyChain,
    Graph(StrategyError),
}

impl std::fmt::Display for StrategySynthesisError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidPolicy => write!(formatter, "strategy synthesis policy is invalid"),
            Self::CostOverflow => write!(formatter, "strategy synthesis cost overflowed"),
            Self::EmptyChain => write!(
                formatter,
                "cannot synthesize a graph from an empty operator chain"
            ),
            Self::Graph(error) => {
                write!(formatter, "synthesized strategy graph is invalid: {error}")
            }
        }
    }
}

impl std::error::Error for StrategySynthesisError {}

/// Trusted implementation boundary for declarative strategy operators.
///
/// The engine never compiles or evaluates generated source. A runtime supplies
/// this executor, which dispatches only to explicitly trusted operator code.
pub trait StrategyOperatorExecutor {
    fn execute(
        &self,
        operator: &OperatorSpec,
        inputs: &BTreeMap<String, DataValue>,
    ) -> Result<BTreeMap<String, DataValue>, String>;
}

#[derive(Clone, Debug, PartialEq)]
pub struct StrategyExecutionReport {
    pub outputs: BTreeMap<String, DataValue>,
    pub executed_nodes: Vec<String>,
    pub declared_cost_units: u64,
}

/// Executes a validated strategy DAG through a caller-supplied trusted executor.
///
/// The interpreter enforces exact external input sets, runtime port types,
/// exact output sets, finite values, deterministic topological order, and a
/// total declared operator-cost budget. The executor remains responsible for
/// its own internal resource and side-effect restrictions.
pub fn execute_strategy_graph<E: StrategyOperatorExecutor>(
    graph: &StrategyGraph,
    catalogue: &OperatorCatalogue,
    external_values: &BTreeMap<String, DataValue>,
    executor: &E,
    maximum_cost_units: u64,
) -> Result<StrategyExecutionReport, StrategyExecutionError> {
    graph
        .validate(catalogue)
        .map_err(StrategyExecutionError::Graph)?;
    let declared_cost_units = graph
        .estimated_cost(catalogue)
        .map_err(StrategyExecutionError::Graph)?;
    if declared_cost_units > maximum_cost_units {
        return Err(StrategyExecutionError::CostBudgetExceeded {
            estimated: declared_cost_units,
            maximum: maximum_cost_units,
        });
    }

    if external_values.len() != graph.external_inputs.len()
        || graph
            .external_inputs
            .keys()
            .any(|name| !external_values.contains_key(name))
    {
        return Err(StrategyExecutionError::ExternalInputSetMismatch);
    }
    for (name, kind) in &graph.external_inputs {
        let value = external_values
            .get(name)
            .ok_or(StrategyExecutionError::ExternalInputSetMismatch)?;
        if !runtime_value_matches(value, *kind) {
            return Err(StrategyExecutionError::ExternalInputTypeMismatch(
                name.clone(),
            ));
        }
        value
            .validate_finite()
            .map_err(|_| StrategyExecutionError::NonFiniteExternalInput(name.clone()))?;
    }

    let nodes: BTreeMap<&str, &StrategyNode> = graph
        .nodes
        .iter()
        .map(|node| (node.id.as_str(), node))
        .collect();
    let mut indegree: BTreeMap<String, usize> = graph
        .nodes
        .iter()
        .map(|node| (node.id.clone(), 0))
        .collect();
    let mut outgoing: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for node in &graph.nodes {
        for binding in node.inputs.values() {
            if let InputBinding::NodeOutput { node_id, .. } = binding {
                let degree = indegree
                    .get_mut(&node.id)
                    .ok_or(StrategyExecutionError::InvalidGraphState)?;
                *degree = degree
                    .checked_add(1)
                    .ok_or(StrategyExecutionError::InvalidGraphState)?;
                outgoing
                    .entry(node_id.clone())
                    .or_default()
                    .push(node.id.clone());
            }
        }
    }

    // BTreeSet makes the order deterministic when multiple nodes are ready.
    let mut ready: BTreeSet<String> = indegree
        .iter()
        .filter_map(|(node_id, degree)| (*degree == 0).then_some(node_id.clone()))
        .collect();
    let mut resolved: BTreeMap<String, BTreeMap<String, DataValue>> = BTreeMap::new();
    let mut executed_nodes = Vec::with_capacity(graph.nodes.len());

    while let Some(node_id) = ready.pop_first() {
        let node = nodes
            .get(node_id.as_str())
            .ok_or(StrategyExecutionError::InvalidGraphState)?;
        let operator = catalogue
            .get(&node.operator_id)
            .ok_or(StrategyExecutionError::InvalidGraphState)?;
        let mut inputs = BTreeMap::new();

        for input_port in &operator.inputs {
            let binding = node
                .inputs
                .get(&input_port.name)
                .ok_or(StrategyExecutionError::InvalidGraphState)?;
            let value = match binding {
                InputBinding::External(name) => external_values.get(name),
                InputBinding::NodeOutput { node_id, port } => {
                    resolved.get(node_id).and_then(|outputs| outputs.get(port))
                }
            }
            .ok_or_else(|| StrategyExecutionError::UpstreamValueMissing {
                node_id: node_id.clone(),
                port: input_port.name.clone(),
            })?;

            if !runtime_value_matches(value, input_port.kind) {
                return Err(StrategyExecutionError::RuntimeInputTypeMismatch {
                    node_id: node_id.clone(),
                    port: input_port.name.clone(),
                });
            }
            value
                .validate_finite()
                .map_err(|_| StrategyExecutionError::NonFiniteInput {
                    node_id: node_id.clone(),
                    port: input_port.name.clone(),
                })?;
            inputs.insert(input_port.name.clone(), value.clone());
        }

        let outputs = executor.execute(operator, &inputs).map_err(|message| {
            StrategyExecutionError::OperatorFailed {
                operator_id: operator.id.clone(),
                message,
            }
        })?;
        if outputs.len() != operator.outputs.len() {
            return Err(StrategyExecutionError::OutputPortSetMismatch(
                operator.id.clone(),
            ));
        }
        for output_port in &operator.outputs {
            let value = outputs.get(&output_port.name).ok_or_else(|| {
                StrategyExecutionError::OutputPortSetMismatch(operator.id.clone())
            })?;
            value
                .validate_finite()
                .map_err(|_| StrategyExecutionError::NonFiniteOutput {
                    operator_id: operator.id.clone(),
                    port: output_port.name.clone(),
                })?;
            if !runtime_value_matches(value, output_port.kind) {
                return Err(StrategyExecutionError::RuntimeOutputTypeMismatch {
                    operator_id: operator.id.clone(),
                    port: output_port.name.clone(),
                });
            }
        }

        executed_nodes.push(node_id.clone());
        resolved.insert(node_id.clone(), outputs);

        if let Some(destinations) = outgoing.get(&node_id) {
            for destination in destinations {
                let degree = indegree
                    .get_mut(destination)
                    .ok_or(StrategyExecutionError::InvalidGraphState)?;
                *degree = degree
                    .checked_sub(1)
                    .ok_or(StrategyExecutionError::InvalidGraphState)?;
                if *degree == 0 {
                    ready.insert(destination.clone());
                }
            }
        }
    }

    if executed_nodes.len() != graph.nodes.len() {
        return Err(StrategyExecutionError::Graph(StrategyError::CycleDetected));
    }

    let mut outputs = BTreeMap::new();
    for (output_name, binding) in &graph.outputs {
        let value = match binding {
            InputBinding::External(name) => external_values.get(name),
            InputBinding::NodeOutput { node_id, port } => {
                resolved.get(node_id).and_then(|values| values.get(port))
            }
        }
        .ok_or_else(|| StrategyExecutionError::StrategyOutputMissing(output_name.clone()))?;
        value
            .validate_finite()
            .map_err(|_| StrategyExecutionError::NonFiniteStrategyOutput(output_name.clone()))?;
        outputs.insert(output_name.clone(), value.clone());
    }

    Ok(StrategyExecutionReport {
        outputs,
        executed_nodes,
        declared_cost_units,
    })
}

fn runtime_value_matches(value: &DataValue, kind: ValueKind) -> bool {
    match kind {
        ValueKind::Any => true,
        ValueKind::Null => matches!(value, DataValue::Null),
        ValueKind::Boolean => matches!(value, DataValue::Bool(_)),
        ValueKind::Integer => matches!(value, DataValue::Integer(_)),
        ValueKind::Number => matches!(value, DataValue::Integer(_) | DataValue::Number(_)),
        ValueKind::Text => matches!(value, DataValue::Text(_)),
        ValueKind::Sequence => matches!(value, DataValue::Sequence(_)),
        ValueKind::Object => matches!(value, DataValue::Object(_)),
        ValueKind::BlobRef => matches!(value, DataValue::BlobRef(_)),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StrategyExecutionError {
    Graph(StrategyError),
    CostBudgetExceeded {
        estimated: u64,
        maximum: u64,
    },
    ExternalInputSetMismatch,
    ExternalInputTypeMismatch(String),
    NonFiniteExternalInput(String),
    UpstreamValueMissing {
        node_id: String,
        port: String,
    },
    RuntimeInputTypeMismatch {
        node_id: String,
        port: String,
    },
    NonFiniteInput {
        node_id: String,
        port: String,
    },
    OperatorFailed {
        operator_id: String,
        message: String,
    },
    OutputPortSetMismatch(String),
    NonFiniteOutput {
        operator_id: String,
        port: String,
    },
    RuntimeOutputTypeMismatch {
        operator_id: String,
        port: String,
    },
    StrategyOutputMissing(String),
    NonFiniteStrategyOutput(String),
    InvalidGraphState,
}

impl std::fmt::Display for StrategyExecutionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Graph(error) => write!(formatter, "strategy graph validation failed: {error}"),
            Self::CostBudgetExceeded { estimated, maximum } => {
                write!(
                    formatter,
                    "strategy cost {estimated} exceeds budget {maximum}"
                )
            }
            Self::ExternalInputSetMismatch => {
                write!(
                    formatter,
                    "external input set does not match the strategy declaration"
                )
            }
            Self::ExternalInputTypeMismatch(name) => {
                write!(
                    formatter,
                    "external input {name} has an incompatible value type"
                )
            }
            Self::NonFiniteExternalInput(name) => {
                write!(
                    formatter,
                    "external input {name} contains a non-finite number"
                )
            }
            Self::UpstreamValueMissing { node_id, port } => {
                write!(formatter, "upstream value missing for {node_id}.{port}")
            }
            Self::RuntimeInputTypeMismatch { node_id, port } => {
                write!(formatter, "runtime input type mismatch at {node_id}.{port}")
            }
            Self::NonFiniteInput { node_id, port } => {
                write!(
                    formatter,
                    "runtime input {node_id}.{port} contains a non-finite number"
                )
            }
            Self::OperatorFailed {
                operator_id,
                message,
            } => write!(
                formatter,
                "trusted operator {operator_id} failed: {message}"
            ),
            Self::OutputPortSetMismatch(operator_id) => {
                write!(
                    formatter,
                    "operator {operator_id} returned missing or unexpected outputs"
                )
            }
            Self::NonFiniteOutput { operator_id, port } => write!(
                formatter,
                "operator {operator_id}.{port} returned a non-finite number"
            ),
            Self::RuntimeOutputTypeMismatch { operator_id, port } => write!(
                formatter,
                "operator {operator_id}.{port} returned an incompatible type"
            ),
            Self::StrategyOutputMissing(name) => {
                write!(formatter, "strategy output {name} could not be resolved")
            }
            Self::NonFiniteStrategyOutput(name) => {
                write!(
                    formatter,
                    "strategy output {name} contains a non-finite number"
                )
            }
            Self::InvalidGraphState => {
                write!(
                    formatter,
                    "validated strategy graph entered an invalid execution state"
                )
            }
        }
    }
}

impl std::error::Error for StrategyExecutionError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StrategyError {
    InvalidOperator,
    DuplicateOperator,
    EmptyGraph,
    InvalidGraph,
    DuplicateNode,
    UnknownOperator,
    InputPortMismatch,
    UnknownExternalInput,
    PortTypeMismatch,
    UnknownNode,
    UnknownOutputPort,
    CycleDetected,
    UnreachableNode,
    CostOverflow,
    InvalidPolicy,
    InvalidEvaluation,
    InvalidSpec,
    DuplicateStrategy,
    StrategyNotFound,
    InvalidLifecycle,
    EvaluationReusesTrainingData,
    InsufficientEvaluationSamples,
    NotEvaluated,
    IncomparableEvaluations,
    InsufficientImprovement,
    InvalidSerializedState,
}

impl std::fmt::Display for StrategyError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidOperator => write!(formatter, "operator specification is invalid"),
            Self::DuplicateOperator => write!(formatter, "operator ID is already registered"),
            Self::EmptyGraph => write!(formatter, "strategy graph must contain nodes and outputs"),
            Self::InvalidGraph => write!(formatter, "strategy graph is invalid"),
            Self::DuplicateNode => write!(formatter, "strategy node ID is duplicated"),
            Self::UnknownOperator => write!(formatter, "strategy references an unknown operator"),
            Self::InputPortMismatch => write!(
                formatter,
                "operator input bindings do not match its declared ports"
            ),
            Self::UnknownExternalInput => {
                write!(formatter, "strategy references an unknown external input")
            }
            Self::PortTypeMismatch => {
                write!(formatter, "strategy graph connects incompatible port types")
            }
            Self::UnknownNode => write!(formatter, "strategy references an unknown node"),
            Self::UnknownOutputPort => {
                write!(formatter, "strategy references an unknown output port")
            }
            Self::CycleDetected => write!(formatter, "strategy graph contains a cycle"),
            Self::UnreachableNode => write!(
                formatter,
                "strategy contains nodes that do not contribute to outputs"
            ),
            Self::CostOverflow => write!(formatter, "strategy aggregate cost overflowed"),
            Self::InvalidPolicy => write!(formatter, "strategy evaluation policy is invalid"),
            Self::InvalidEvaluation => write!(formatter, "strategy evaluation metrics are invalid"),
            Self::InvalidSpec => write!(formatter, "strategy specification is invalid"),
            Self::DuplicateStrategy => write!(formatter, "strategy version already exists"),
            Self::StrategyNotFound => write!(formatter, "strategy was not found"),
            Self::InvalidLifecycle => write!(formatter, "strategy lifecycle transition is invalid"),
            Self::EvaluationReusesTrainingData => write!(
                formatter,
                "evaluation dataset must differ from strategy training data"
            ),
            Self::InsufficientEvaluationSamples => {
                write!(formatter, "strategy evaluation has too few samples")
            }
            Self::NotEvaluated => write!(formatter, "strategy candidate has not been evaluated"),
            Self::IncomparableEvaluations => write!(
                formatter,
                "candidate and incumbent must share the same evaluation dataset"
            ),
            Self::InsufficientImprovement => write!(
                formatter,
                "candidate did not exceed the configured improvement margin"
            ),
            Self::InvalidSerializedState => {
                write!(formatter, "serialized strategy registry is invalid")
            }
        }
    }
}

impl std::error::Error for StrategyError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn catalogue() -> OperatorCatalogue {
        let mut catalogue = OperatorCatalogue::default();
        catalogue
            .register(OperatorSpec {
                id: "normalize".to_owned(),
                inputs: vec![PortSpec {
                    name: "raw".to_owned(),
                    kind: ValueKind::Number,
                }],
                outputs: vec![PortSpec {
                    name: "normalized".to_owned(),
                    kind: ValueKind::Number,
                }],
                cost_units: 2,
                deterministic: true,
            })
            .expect("register normalize");
        catalogue
            .register(OperatorSpec {
                id: "predict".to_owned(),
                inputs: vec![PortSpec {
                    name: "features".to_owned(),
                    kind: ValueKind::Number,
                }],
                outputs: vec![PortSpec {
                    name: "score".to_owned(),
                    kind: ValueKind::Number,
                }],
                cost_units: 5,
                deterministic: true,
            })
            .expect("register predict");
        catalogue
    }

    fn graph() -> StrategyGraph {
        StrategyGraph {
            external_inputs: BTreeMap::from([("observation".to_owned(), ValueKind::Number)]),
            nodes: vec![
                StrategyNode {
                    id: "transform".to_owned(),
                    operator_id: "normalize".to_owned(),
                    inputs: BTreeMap::from([(
                        "raw".to_owned(),
                        InputBinding::External("observation".to_owned()),
                    )]),
                },
                StrategyNode {
                    id: "model".to_owned(),
                    operator_id: "predict".to_owned(),
                    inputs: BTreeMap::from([(
                        "features".to_owned(),
                        InputBinding::NodeOutput {
                            node_id: "transform".to_owned(),
                            port: "normalized".to_owned(),
                        },
                    )]),
                },
            ],
            outputs: BTreeMap::from([(
                "prediction".to_owned(),
                InputBinding::NodeOutput {
                    node_id: "model".to_owned(),
                    port: "score".to_owned(),
                },
            )]),
        }
    }

    fn spec(version: u64) -> StrategySpec {
        StrategySpec {
            id: "default-learning-pipeline".to_owned(),
            version,
            training_dataset_id: format!("training-{version}"),
            graph: graph(),
        }
    }

    fn policy() -> StrategyPolicy {
        StrategyPolicy {
            minimum_evaluation_samples: 10,
            minimum_improvement: 0.02,
            resource_cost_weight: 0.1,
        }
    }

    #[test]
    fn validates_typed_graph_cost_and_reachability() {
        let catalogue = catalogue();
        let strategy = graph();
        strategy.validate(&catalogue).expect("valid graph");
        assert_eq!(strategy.estimated_cost(&catalogue), Ok(7));
    }

    #[test]
    fn rejects_type_mismatch_cycle_and_disconnected_operator() {
        let catalogue = catalogue();
        let mut wrong_type = graph();
        wrong_type
            .external_inputs
            .insert("observation".to_owned(), ValueKind::Text);
        assert_eq!(
            wrong_type.validate(&catalogue),
            Err(StrategyError::PortTypeMismatch)
        );

        let mut cycle = graph();
        cycle.nodes[0].inputs.insert(
            "raw".to_owned(),
            InputBinding::NodeOutput {
                node_id: "model".to_owned(),
                port: "score".to_owned(),
            },
        );
        assert_eq!(
            cycle.validate(&catalogue),
            Err(StrategyError::CycleDetected)
        );

        let mut disconnected = graph();
        disconnected.nodes.push(StrategyNode {
            id: "unused".to_owned(),
            operator_id: "normalize".to_owned(),
            inputs: BTreeMap::from([(
                "raw".to_owned(),
                InputBinding::External("observation".to_owned()),
            )]),
        });
        assert_eq!(
            disconnected.validate(&catalogue),
            Err(StrategyError::UnreachableNode)
        );
    }

    struct DoubleTrustedOperator;

    impl StrategyOperatorExecutor for DoubleTrustedOperator {
        fn execute(
            &self,
            operator: &OperatorSpec,
            inputs: &BTreeMap<String, DataValue>,
        ) -> Result<BTreeMap<String, DataValue>, String> {
            let input = operator
                .inputs
                .first()
                .ok_or_else(|| "operator has no input".to_owned())?;
            let output = operator
                .outputs
                .first()
                .ok_or_else(|| "operator has no output".to_owned())?;
            let number = inputs
                .get(&input.name)
                .and_then(DataValue::as_f64)
                .ok_or_else(|| "expected numeric value".to_owned())?;
            Ok(BTreeMap::from([(
                output.name.clone(),
                DataValue::Number(number * 2.0),
            )]))
        }
    }

    struct WrongTypeTrustedOperator;

    impl StrategyOperatorExecutor for WrongTypeTrustedOperator {
        fn execute(
            &self,
            operator: &OperatorSpec,
            _inputs: &BTreeMap<String, DataValue>,
        ) -> Result<BTreeMap<String, DataValue>, String> {
            let output = operator
                .outputs
                .first()
                .ok_or_else(|| "no output".to_owned())?;
            Ok(BTreeMap::from([(
                output.name.clone(),
                DataValue::Text("wrong type".to_owned()),
            )]))
        }
    }

    #[test]
    fn executes_trusted_operators_in_deterministic_order_with_type_and_cost_checks() {
        let catalogue = catalogue();
        let graph = graph();
        let external_values = BTreeMap::from([("observation".to_owned(), DataValue::Number(3.0))]);
        let report = execute_strategy_graph(
            &graph,
            &catalogue,
            &external_values,
            &DoubleTrustedOperator,
            7,
        )
        .expect("execute strategy");
        assert_eq!(
            report.outputs.get("prediction"),
            Some(&DataValue::Number(12.0))
        );
        assert_eq!(report.executed_nodes, vec!["transform", "model"]);
        assert_eq!(report.declared_cost_units, 7);

        assert_eq!(
            execute_strategy_graph(
                &graph,
                &catalogue,
                &external_values,
                &DoubleTrustedOperator,
                6,
            ),
            Err(StrategyExecutionError::CostBudgetExceeded {
                estimated: 7,
                maximum: 6,
            })
        );
        assert_eq!(
            execute_strategy_graph(
                &graph,
                &catalogue,
                &BTreeMap::new(),
                &DoubleTrustedOperator,
                7,
            ),
            Err(StrategyExecutionError::ExternalInputSetMismatch)
        );
        assert!(matches!(
            execute_strategy_graph(
                &graph,
                &catalogue,
                &external_values,
                &WrongTypeTrustedOperator,
                7,
            ),
            Err(StrategyExecutionError::RuntimeOutputTypeMismatch { .. })
        ));
    }

    #[test]
    fn synthesizes_multi_input_dags_that_merge_independent_branches() {
        let mut catalogue = OperatorCatalogue::default();
        catalogue
            .register(OperatorSpec {
                id: "encode-label".to_owned(),
                inputs: vec![PortSpec {
                    name: "raw".to_owned(),
                    kind: ValueKind::Number,
                }],
                outputs: vec![PortSpec {
                    name: "label".to_owned(),
                    kind: ValueKind::Text,
                }],
                cost_units: 2,
                deterministic: true,
            })
            .expect("register label encoder");
        catalogue
            .register(OperatorSpec {
                id: "classify-state".to_owned(),
                inputs: vec![PortSpec {
                    name: "raw".to_owned(),
                    kind: ValueKind::Number,
                }],
                outputs: vec![PortSpec {
                    name: "flag".to_owned(),
                    kind: ValueKind::Boolean,
                }],
                cost_units: 3,
                deterministic: true,
            })
            .expect("register classifier");
        catalogue
            .register(OperatorSpec {
                id: "combine-features".to_owned(),
                inputs: vec![
                    PortSpec {
                        name: "label".to_owned(),
                        kind: ValueKind::Text,
                    },
                    PortSpec {
                        name: "flag".to_owned(),
                        kind: ValueKind::Boolean,
                    },
                ],
                outputs: vec![PortSpec {
                    name: "features".to_owned(),
                    kind: ValueKind::Object,
                }],
                cost_units: 4,
                deterministic: true,
            })
            .expect("register combiner");
        let result = synthesize_strategy_dags(
            &catalogue,
            StrategyDagSynthesisPolicy {
                external_inputs: BTreeMap::from([
                    ("position".to_owned(), ValueKind::Number),
                    ("velocity".to_owned(), ValueKind::Number),
                ]),
                outputs: BTreeMap::from([("representation".to_owned(), ValueKind::Object)]),
                maximum_nodes: 3,
                maximum_cost_units: 9,
                maximum_candidates: 10,
                maximum_expansions: 100,
                allow_nondeterministic: false,
            },
        )
        .expect("DAG synthesis");
        assert!(!result.candidates.is_empty());
        assert!(result.candidates.iter().any(|candidate| {
            candidate.graph.nodes.len() == 3
                && candidate
                    .graph
                    .nodes
                    .iter()
                    .any(|node| node.operator_id == "combine-features" && node.inputs.len() == 2)
        }));
        for candidate in &result.candidates {
            candidate
                .graph
                .validate(&catalogue)
                .expect("synthesized graph validates");
            assert!(candidate.cost_units <= 9);
            assert!(candidate.graph.nodes.len() <= 3);
        }
    }

    #[test]
    fn multi_input_synthesis_respects_expansion_and_determinism_limits() {
        let mut catalogue = OperatorCatalogue::default();
        catalogue
            .register(OperatorSpec {
                id: "nondeterministic-combine".to_owned(),
                inputs: vec![
                    PortSpec {
                        name: "left".to_owned(),
                        kind: ValueKind::Number,
                    },
                    PortSpec {
                        name: "right".to_owned(),
                        kind: ValueKind::Number,
                    },
                ],
                outputs: vec![PortSpec {
                    name: "out".to_owned(),
                    kind: ValueKind::Number,
                }],
                cost_units: 1,
                deterministic: false,
            })
            .expect("register");
        let result = synthesize_strategy_dags(
            &catalogue,
            StrategyDagSynthesisPolicy {
                external_inputs: BTreeMap::from([
                    ("left".to_owned(), ValueKind::Number),
                    ("right".to_owned(), ValueKind::Number),
                ]),
                outputs: BTreeMap::from([("score".to_owned(), ValueKind::Number)]),
                maximum_nodes: 1,
                maximum_cost_units: 1,
                maximum_candidates: 2,
                maximum_expansions: 1,
                allow_nondeterministic: false,
            },
        )
        .expect("synthesis");
        assert!(result.candidates.is_empty());
        assert_eq!(result.expanded_states, 0);
        assert!(!result.truncated);
    }

    #[test]
    fn synthesizes_bounded_type_compatible_unary_chains() {
        let mut catalogue = catalogue();
        catalogue
            .register(OperatorSpec {
                id: "textualize".to_owned(),
                inputs: vec![PortSpec {
                    name: "number".to_owned(),
                    kind: ValueKind::Number,
                }],
                outputs: vec![PortSpec {
                    name: "text".to_owned(),
                    kind: ValueKind::Text,
                }],
                cost_units: 1,
                deterministic: true,
            })
            .expect("register textualize");

        let result = synthesize_unary_strategy_chains(
            &catalogue,
            StrategySynthesisPolicy {
                input_name: "observation".to_owned(),
                output_name: "prediction".to_owned(),
                input_kind: ValueKind::Number,
                output_kind: ValueKind::Number,
                maximum_depth: 2,
                maximum_cost_units: 7,
                maximum_candidates: 10,
                maximum_expansions: 100,
                allow_nondeterministic: false,
            },
        )
        .expect("synthesize");
        assert_eq!(result.candidates.len(), 4);
        assert!(!result.truncated);
        for candidate in &result.candidates {
            candidate
                .graph
                .validate(&catalogue)
                .expect("generated graph validates");
            assert!(candidate.cost_units <= 7);
        }
    }

    #[test]
    fn synthesis_respects_candidate_count_and_cost_budgets() {
        let catalogue = catalogue();
        let limited = synthesize_unary_strategy_chains(
            &catalogue,
            StrategySynthesisPolicy {
                input_name: "input".to_owned(),
                output_name: "output".to_owned(),
                input_kind: ValueKind::Number,
                output_kind: ValueKind::Number,
                maximum_depth: 3,
                maximum_cost_units: 6,
                maximum_candidates: 1,
                maximum_expansions: 100,
                allow_nondeterministic: false,
            },
        )
        .expect("bounded synthesis");
        assert_eq!(limited.candidates.len(), 1);
        assert!(limited.truncated);

        let no_candidate = synthesize_unary_strategy_chains(
            &catalogue,
            StrategySynthesisPolicy {
                input_name: "input".to_owned(),
                output_name: "output".to_owned(),
                input_kind: ValueKind::Text,
                output_kind: ValueKind::Number,
                maximum_depth: 3,
                maximum_cost_units: 100,
                maximum_candidates: 10,
                maximum_expansions: 100,
                allow_nondeterministic: false,
            },
        )
        .expect("empty compatible search");
        assert!(no_candidate.candidates.is_empty());
    }

    #[test]
    fn promotion_requires_comparable_held_out_improvement_and_round_trips() {
        let catalogue = catalogue();
        let mut registry = StrategyRegistry::default();
        registry
            .register_candidate(spec(1), &catalogue)
            .expect("candidate v1");
        registry
            .evaluate_candidate(
                "default-learning-pipeline",
                1,
                StrategyEvaluation {
                    evaluation_dataset_id: "holdout-v1".to_owned(),
                    metric_id: "score".to_owned(),
                    direction: ScoreDirection::HigherIsBetter,
                    sample_count: 20,
                    primary_score: 0.8,
                    resource_cost: 2.0,
                },
                policy(),
            )
            .expect("evaluate v1");
        registry
            .promote("default-learning-pipeline", 1, policy())
            .expect("promote v1");

        registry
            .register_candidate(spec(2), &catalogue)
            .expect("candidate v2");
        registry
            .evaluate_candidate(
                "default-learning-pipeline",
                2,
                StrategyEvaluation {
                    evaluation_dataset_id: "holdout-v1".to_owned(),
                    metric_id: "score".to_owned(),
                    direction: ScoreDirection::HigherIsBetter,
                    sample_count: 20,
                    primary_score: 0.9,
                    resource_cost: 2.0,
                },
                policy(),
            )
            .expect("evaluate v2");
        registry
            .promote("default-learning-pipeline", 2, policy())
            .expect("promote v2");
        assert_eq!(
            registry
                .active("default-learning-pipeline")
                .map(|r| r.spec.version),
            Some(2)
        );
        assert_eq!(
            registry
                .get("default-learning-pipeline", 1)
                .map(|r| r.status),
            Some(StrategyStatus::Retired)
        );

        let artifact = registry.to_artifact_value();
        let restored =
            StrategyRegistry::from_artifact_value(&artifact, &catalogue).expect("restore");
        assert_eq!(restored, registry);
    }

    #[test]
    fn candidate_cannot_promote_on_different_or_tiny_validation_set() {
        let catalogue = catalogue();
        let mut registry = StrategyRegistry::default();
        registry
            .register_candidate(spec(1), &catalogue)
            .expect("v1");
        registry
            .evaluate_candidate(
                "default-learning-pipeline",
                1,
                StrategyEvaluation {
                    evaluation_dataset_id: "holdout".to_owned(),
                    metric_id: "score".to_owned(),
                    direction: ScoreDirection::HigherIsBetter,
                    sample_count: 20,
                    primary_score: 0.7,
                    resource_cost: 1.0,
                },
                policy(),
            )
            .expect("eval");
        registry
            .promote("default-learning-pipeline", 1, policy())
            .expect("promote");

        registry
            .register_candidate(spec(2), &catalogue)
            .expect("v2");
        registry
            .evaluate_candidate(
                "default-learning-pipeline",
                2,
                StrategyEvaluation {
                    evaluation_dataset_id: "another-holdout".to_owned(),
                    metric_id: "score".to_owned(),
                    direction: ScoreDirection::HigherIsBetter,
                    sample_count: 20,
                    primary_score: 0.99,
                    resource_cost: 0.0,
                },
                policy(),
            )
            .expect("eval v2");
        assert_eq!(
            registry.promote("default-learning-pipeline", 2, policy()),
            Err(StrategyError::IncomparableEvaluations)
        );
        assert_eq!(
            registry
                .active("default-learning-pipeline")
                .map(|r| r.spec.version),
            Some(1)
        );
    }
}
}

// ---- module: model_artifact ----
pub mod model_artifact {
//! Immutable, append-only persistence for learned predictive-model artifacts.
//!
//! References are caller-supplied stable identifiers, not hashes. CRC-32 detects
//! accidental corruption; it does not provide authenticity or tamper resistance.

use crate::benchmark::{
    BenchmarkError, LearningEfficiencyBenchmark, LearningEfficiencyCurve, TransferBenchmark,
    TransferMatrix,
};
use crate::calibration::{ConformalCalibrationError, ConformalCalibrator};
use crate::causal::{CausalError, PairedRandomizedStudy, RandomizedMultiArmStudy};
use crate::experience_journal::{
    crc32, decode_data_value, encode_data_value, MAX_FRAME_PAYLOAD_BYTES,
};
use crate::meta_learning::{OperatorCatalogue, StrategyError, StrategyRegistry};
use crate::model_registry::{ModelCandidateSpec, ModelRegistry, ModelRegistryError};
use crate::reasoning::{HypothesisPolicy, HypothesisRegistry, ReasoningError};
use crate::representation::{RegistryError, RepresentationRegistry};
use crate::value::DataValue;
use crate::world_model::{
    restore_predictive_model, EnsembleWorldModel, PredictiveModel, WorldModelError,
};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

const MAGIC: [u8; 8] = *b"5413MART";
const FORMAT_VERSION: u16 = 1;
const HEADER_SIZE: usize = 18;

trait ArtifactStorage: Read + Write + Seek + Send + Sync {
    fn sync_all(&mut self) -> io::Result<()>;
    fn set_len(&mut self, length: u64) -> io::Result<()>;
}

impl ArtifactStorage for File {
    fn sync_all(&mut self) -> io::Result<()> {
        File::sync_all(self)
    }

    fn set_len(&mut self, length: u64) -> io::Result<()> {
        File::set_len(self, length)
    }
}

pub struct ModelArtifactStore {
    file: Box<dyn ArtifactStorage>,
    artifacts: BTreeMap<String, DataValue>,
    poisoned: bool,
}

impl ModelArtifactStore {
    /// Opens or creates the single-writer artifact log and rebuilds its index.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ModelArtifactError> {
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)?;
        Self::from_storage(Box::new(file))
    }

    fn from_storage(mut file: Box<dyn ArtifactStorage>) -> Result<Self, ModelArtifactError> {
        let artifacts = scan_and_recover(file.as_mut())?;
        file.seek(SeekFrom::End(0))?;
        Ok(Self {
            file,
            artifacts,
            poisoned: false,
        })
    }

    /// Persists an immutable artifact under a stable, caller-supplied reference.
    /// Identical retries are idempotent; conflicting reuse is rejected.
    pub fn put(
        &mut self,
        artifact_ref: impl Into<String>,
        artifact: DataValue,
    ) -> Result<ArtifactPutOutcome, ModelArtifactError> {
        if self.poisoned {
            return Err(ModelArtifactError::Poisoned);
        }
        let artifact_ref = artifact_ref.into();
        if artifact_ref.trim().is_empty() {
            return Err(ModelArtifactError::InvalidReference);
        }
        artifact
            .validate_finite()
            .map_err(|_| ModelArtifactError::InvalidArtifact)?;

        if let Some(existing) = self.artifacts.get(&artifact_ref) {
            return if existing == &artifact {
                Ok(ArtifactPutOutcome::AlreadyPresent)
            } else {
                Err(ModelArtifactError::ReferenceConflict)
            };
        }

        let payload = encode_data_value(&DataValue::object([
            (
                "reference".to_owned(),
                DataValue::Text(artifact_ref.clone()),
            ),
            ("artifact".to_owned(), artifact.clone()),
        ]))
        .map_err(|error| ModelArtifactError::Encoding(error.to_string()))?;
        let payload_length =
            u32::try_from(payload.len()).map_err(|_| ModelArtifactError::FrameTooLarge {
                size: payload.len(),
                maximum: MAX_FRAME_PAYLOAD_BYTES,
            })?;
        let mut frame = Vec::with_capacity(HEADER_SIZE + payload.len());
        frame.extend_from_slice(&MAGIC);
        frame.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        frame.extend_from_slice(&payload_length.to_le_bytes());
        frame.extend_from_slice(&crc32(&payload).to_le_bytes());
        frame.extend_from_slice(&payload);

        if let Err(error) = self
            .file
            .seek(SeekFrom::End(0))
            .and_then(|_| self.file.write_all(&frame))
            .and_then(|_| self.file.sync_all())
        {
            self.poisoned = true;
            return Err(ModelArtifactError::Io(error));
        }
        self.artifacts.insert(artifact_ref, artifact);
        Ok(ArtifactPutOutcome::Stored)
    }

    /// Serializes and persists a fitted built-in model, including its parameters.
    pub fn put_model(
        &mut self,
        artifact_ref: impl Into<String>,
        model: &dyn PredictiveModel,
    ) -> Result<ArtifactPutOutcome, ModelArtifactError> {
        let artifact = model
            .to_artifact_value()
            .map_err(ModelArtifactError::Model)?;
        self.put(artifact_ref, artifact)
    }

    /// Persists a complete immutable snapshot of a representation registry.
    pub fn put_representation_registry(
        &mut self,
        artifact_ref: impl Into<String>,
        registry: &RepresentationRegistry,
    ) -> Result<ArtifactPutOutcome, ModelArtifactError> {
        self.put(artifact_ref, registry.to_artifact_value())
    }

    /// Restores a representation registry snapshot from its immutable artifact.
    pub fn load_representation_registry(
        &self,
        artifact_ref: &str,
    ) -> Result<RepresentationRegistry, ModelArtifactError> {
        let artifact = self
            .artifacts
            .get(artifact_ref)
            .ok_or(ModelArtifactError::NotFound)?;
        RepresentationRegistry::from_artifact_value(artifact).map_err(ModelArtifactError::Registry)
    }

    /// Persists an auditable hypothesis registry snapshot.
    pub fn put_hypothesis_registry(
        &mut self,
        artifact_ref: impl Into<String>,
        registry: &HypothesisRegistry,
    ) -> Result<ArtifactPutOutcome, ModelArtifactError> {
        self.put(artifact_ref, registry.to_artifact_value())
    }

    pub fn load_hypothesis_registry(
        &self,
        artifact_ref: &str,
        policy: HypothesisPolicy,
    ) -> Result<HypothesisRegistry, ModelArtifactError> {
        let artifact = self
            .artifacts
            .get(artifact_ref)
            .ok_or(ModelArtifactError::NotFound)?;
        HypothesisRegistry::from_artifact_value(artifact, policy)
            .map_err(ModelArtifactError::Reasoning)
    }

    /// Persists a typed, declarative strategy-registry snapshot.
    pub fn put_strategy_registry(
        &mut self,
        artifact_ref: impl Into<String>,
        registry: &StrategyRegistry,
    ) -> Result<ArtifactPutOutcome, ModelArtifactError> {
        self.put(artifact_ref, registry.to_artifact_value())
    }

    /// Restores strategy metadata and validates every graph against a trusted catalogue.
    pub fn load_strategy_registry(
        &self,
        artifact_ref: &str,
        catalogue: &OperatorCatalogue,
    ) -> Result<StrategyRegistry, ModelArtifactError> {
        let artifact = self
            .artifacts
            .get(artifact_ref)
            .ok_or(ModelArtifactError::NotFound)?;
        StrategyRegistry::from_artifact_value(artifact, catalogue)
            .map_err(ModelArtifactError::Strategy)
    }

    /// Persists an attested paired randomized study as an immutable artifact.
    pub fn put_causal_study(
        &mut self,
        artifact_ref: impl Into<String>,
        study: &PairedRandomizedStudy,
    ) -> Result<ArtifactPutOutcome, ModelArtifactError> {
        study.validate().map_err(ModelArtifactError::Causal)?;
        self.put(artifact_ref, study.to_artifact_value())
    }

    pub fn load_causal_study(
        &self,
        artifact_ref: &str,
    ) -> Result<PairedRandomizedStudy, ModelArtifactError> {
        let artifact = self
            .artifacts
            .get(artifact_ref)
            .ok_or(ModelArtifactError::NotFound)?;
        PairedRandomizedStudy::from_artifact_value(artifact).map_err(ModelArtifactError::Causal)
    }

    /// Persists a randomized multi-arm causal study as an immutable artifact.
    pub fn put_multi_arm_causal_study(
        &mut self,
        artifact_ref: impl Into<String>,
        study: &RandomizedMultiArmStudy,
    ) -> Result<ArtifactPutOutcome, ModelArtifactError> {
        study.validate().map_err(ModelArtifactError::Causal)?;
        self.put(artifact_ref, study.to_artifact_value())
    }

    pub fn load_multi_arm_causal_study(
        &self,
        artifact_ref: &str,
    ) -> Result<RandomizedMultiArmStudy, ModelArtifactError> {
        let artifact = self
            .artifacts
            .get(artifact_ref)
            .ok_or(ModelArtifactError::NotFound)?;
        RandomizedMultiArmStudy::from_artifact_value(artifact).map_err(ModelArtifactError::Causal)
    }

    /// Persists a cross-environment transfer benchmark as an immutable artifact.
    pub fn put_transfer_benchmark(
        &mut self,
        artifact_ref: impl Into<String>,
        benchmark: &TransferBenchmark,
    ) -> Result<ArtifactPutOutcome, ModelArtifactError> {
        self.put(artifact_ref, benchmark.to_artifact_value())
    }

    pub fn load_transfer_benchmark(
        &self,
        artifact_ref: &str,
    ) -> Result<TransferBenchmark, ModelArtifactError> {
        let artifact = self
            .artifacts
            .get(artifact_ref)
            .ok_or(ModelArtifactError::NotFound)?;
        TransferBenchmark::from_artifact_value(artifact).map_err(ModelArtifactError::Benchmark)
    }

    /// Persists a derived source-to-target transfer matrix.
    pub fn put_transfer_matrix(
        &mut self,
        artifact_ref: impl Into<String>,
        matrix: &TransferMatrix,
    ) -> Result<ArtifactPutOutcome, ModelArtifactError> {
        matrix.validate().map_err(ModelArtifactError::Benchmark)?;
        self.put(artifact_ref, matrix.to_artifact_value())
    }

    pub fn load_transfer_matrix(
        &self,
        artifact_ref: &str,
    ) -> Result<TransferMatrix, ModelArtifactError> {
        let artifact = self
            .artifacts
            .get(artifact_ref)
            .ok_or(ModelArtifactError::NotFound)?;
        TransferMatrix::from_artifact_value(artifact).map_err(ModelArtifactError::Benchmark)
    }

    /// Persists a sample-efficiency comparison curve.
    pub fn put_learning_efficiency_curve(
        &mut self,
        artifact_ref: impl Into<String>,
        curve: &LearningEfficiencyCurve,
    ) -> Result<ArtifactPutOutcome, ModelArtifactError> {
        curve.validate().map_err(ModelArtifactError::Benchmark)?;
        self.put(artifact_ref, curve.to_artifact_value())
    }

    pub fn load_learning_efficiency_curve(
        &self,
        artifact_ref: &str,
    ) -> Result<LearningEfficiencyCurve, ModelArtifactError> {
        let artifact = self
            .artifacts
            .get(artifact_ref)
            .ok_or(ModelArtifactError::NotFound)?;
        LearningEfficiencyCurve::from_artifact_value(artifact)
            .map_err(ModelArtifactError::Benchmark)
    }

    /// Persists a repeated-seed sample-efficiency benchmark.
    pub fn put_learning_efficiency_benchmark(
        &mut self,
        artifact_ref: impl Into<String>,
        benchmark: &LearningEfficiencyBenchmark,
    ) -> Result<ArtifactPutOutcome, ModelArtifactError> {
        self.put(artifact_ref, benchmark.to_artifact_value())
    }

    pub fn load_learning_efficiency_benchmark(
        &self,
        artifact_ref: &str,
    ) -> Result<LearningEfficiencyBenchmark, ModelArtifactError> {
        let artifact = self
            .artifacts
            .get(artifact_ref)
            .ok_or(ModelArtifactError::NotFound)?;
        LearningEfficiencyBenchmark::from_artifact_value(artifact)
            .map_err(ModelArtifactError::Benchmark)
    }

    /// Registers only a candidate whose artifact loads and matches its declared identity.
    pub fn register_model_candidate(
        &self,
        registry: &mut ModelRegistry,
        spec: ModelCandidateSpec,
    ) -> Result<(), ModelArtifactError> {
        let model = self.load_model(&spec.model_artifact_ref)?;
        if model.identity().id != spec.id || model.identity().version != spec.version {
            return Err(ModelArtifactError::ModelIdentityMismatch);
        }
        registry
            .register_candidate(spec)
            .map_err(ModelArtifactError::ModelRegistry)
    }

    pub fn put_model_registry(
        &mut self,
        artifact_ref: impl Into<String>,
        registry: &ModelRegistry,
    ) -> Result<ArtifactPutOutcome, ModelArtifactError> {
        for record in registry.iter() {
            let model = self.load_model(&record.spec.model_artifact_ref)?;
            if model.identity().id != record.spec.id
                || model.identity().version != record.spec.version
                || model.training_dataset_id() != Some(record.spec.training_dataset_id.as_str())
            {
                return Err(ModelArtifactError::ModelIdentityMismatch);
            }
        }
        self.put(artifact_ref, registry.to_artifact_value())
    }

    pub fn load_model_registry(
        &self,
        artifact_ref: &str,
    ) -> Result<ModelRegistry, ModelArtifactError> {
        let artifact = self
            .artifacts
            .get(artifact_ref)
            .ok_or(ModelArtifactError::NotFound)?;
        let registry = ModelRegistry::from_artifact_value(artifact)
            .map_err(ModelArtifactError::ModelRegistry)?;
        for record in registry.iter() {
            let model = self.load_model(&record.spec.model_artifact_ref)?;
            if model.identity().id != record.spec.id
                || model.identity().version != record.spec.version
                || model.training_dataset_id() != Some(record.spec.training_dataset_id.as_str())
            {
                return Err(ModelArtifactError::ModelIdentityMismatch);
            }
        }
        Ok(registry)
    }

    /// Reconstructs the active predictive-model ensemble for one environment contract.
    ///
    /// Only registry records explicitly marked Active and targeting the requested
    /// environment ID/version are loaded. Each artifact is checked against its
    /// registry identity, version, and training-dataset provenance.
    pub fn load_active_ensemble(
        &self,
        registry: &ModelRegistry,
        environment_id: &str,
        environment_version: &str,
    ) -> Result<EnsembleWorldModel, ModelArtifactError> {
        if environment_id.trim().is_empty() || environment_version.trim().is_empty() {
            return Err(ModelArtifactError::InvalidReference);
        }
        let mut models: Vec<Box<dyn PredictiveModel>> = Vec::new();
        for record in registry.iter().filter(|record| {
            record.status == crate::model_registry::ModelStatus::Active
                && record.spec.environment_id == environment_id
                && record.spec.environment_version == environment_version
        }) {
            let model = self.load_model(&record.spec.model_artifact_ref)?;
            if model.identity().id != record.spec.id
                || model.identity().version != record.spec.version
                || model.training_dataset_id() != Some(record.spec.training_dataset_id.as_str())
            {
                return Err(ModelArtifactError::ModelIdentityMismatch);
            }
            models.push(model);
        }
        EnsembleWorldModel::new(models).map_err(ModelArtifactError::Model)
    }

    /// Loads a persisted registry snapshot and reconstructs its active ensemble.
    pub fn load_active_ensemble_from_registry(
        &self,
        registry_artifact_ref: &str,
        environment_id: &str,
        environment_version: &str,
    ) -> Result<EnsembleWorldModel, ModelArtifactError> {
        let registry = self.load_model_registry(registry_artifact_ref)?;
        self.load_active_ensemble(&registry, environment_id, environment_version)
    }

    /// Persists a conformal calibrator only when it matches the referenced model artifact.
    pub fn put_conformal_calibrator(
        &mut self,
        calibrator_ref: impl Into<String>,
        model_artifact_ref: &str,
        calibrator: &ConformalCalibrator,
    ) -> Result<ArtifactPutOutcome, ModelArtifactError> {
        calibrator
            .validate()
            .map_err(ModelArtifactError::Calibration)?;
        let model = self.load_model(model_artifact_ref)?;
        if model.identity() != &calibrator.model_identity
            || model.training_dataset_id() != Some(calibrator.training_dataset_id.as_str())
        {
            return Err(ModelArtifactError::CalibrationModelMismatch);
        }
        self.put(calibrator_ref, calibrator.to_artifact_value())
    }

    /// Restores a conformal calibrator and verifies its model/version provenance.
    pub fn load_conformal_calibrator(
        &self,
        calibrator_ref: &str,
        model_artifact_ref: &str,
    ) -> Result<ConformalCalibrator, ModelArtifactError> {
        let value = self
            .artifacts
            .get(calibrator_ref)
            .ok_or(ModelArtifactError::NotFound)?;
        let calibrator = ConformalCalibrator::from_artifact_value(value)
            .map_err(ModelArtifactError::Calibration)?;
        let model = self.load_model(model_artifact_ref)?;
        if model.identity() != &calibrator.model_identity
            || model.training_dataset_id() != Some(calibrator.training_dataset_id.as_str())
        {
            return Err(ModelArtifactError::CalibrationModelMismatch);
        }
        Ok(calibrator)
    }

    pub fn get(&self, artifact_ref: &str) -> Option<&DataValue> {
        self.artifacts.get(artifact_ref)
    }

    /// Reconstructs a supported built-in model from its persisted artifact.
    pub fn load_model(
        &self,
        artifact_ref: &str,
    ) -> Result<Box<dyn PredictiveModel>, ModelArtifactError> {
        let artifact = self
            .artifacts
            .get(artifact_ref)
            .ok_or(ModelArtifactError::NotFound)?;
        restore_predictive_model(artifact).map_err(ModelArtifactError::Model)
    }

    pub fn references(&self) -> impl Iterator<Item = &str> {
        self.artifacts.keys().map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.artifacts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.artifacts.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArtifactPutOutcome {
    Stored,
    AlreadyPresent,
}

fn scan_and_recover(
    file: &mut dyn ArtifactStorage,
) -> Result<BTreeMap<String, DataValue>, ModelArtifactError> {
    file.seek(SeekFrom::Start(0))?;
    let mut artifacts = BTreeMap::new();
    let mut offset = 0_u64;

    loop {
        let mut header = [0_u8; HEADER_SIZE];
        match file.read_exact(&mut header) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                truncate_incomplete_tail(file, offset)?;
                break;
            }
            Err(error) => return Err(ModelArtifactError::Io(error)),
        }

        if header[..8] != MAGIC {
            return Err(ModelArtifactError::CorruptFrame {
                offset,
                reason: "invalid model-artifact frame marker".to_owned(),
            });
        }
        let version = u16::from_le_bytes([header[8], header[9]]);
        if version != FORMAT_VERSION {
            return Err(ModelArtifactError::UnsupportedVersion(version));
        }
        let payload_length =
            u32::from_le_bytes([header[10], header[11], header[12], header[13]]) as usize;
        if payload_length > MAX_FRAME_PAYLOAD_BYTES {
            return Err(ModelArtifactError::FrameTooLarge {
                size: payload_length,
                maximum: MAX_FRAME_PAYLOAD_BYTES,
            });
        }
        let expected_checksum =
            u32::from_le_bytes([header[14], header[15], header[16], header[17]]);
        let mut payload = vec![0_u8; payload_length];
        match file.read_exact(&mut payload) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                truncate_incomplete_tail(file, offset)?;
                break;
            }
            Err(error) => return Err(ModelArtifactError::Io(error)),
        }
        if crc32(&payload) != expected_checksum {
            return Err(ModelArtifactError::CorruptFrame {
                offset,
                reason: "CRC-32 checksum mismatch".to_owned(),
            });
        }

        let value =
            decode_data_value(&payload).map_err(|error| ModelArtifactError::CorruptFrame {
                offset,
                reason: error.to_string(),
            })?;
        let mut fields = match value {
            DataValue::Object(fields) if fields.len() == 2 => fields,
            _ => {
                return Err(ModelArtifactError::CorruptFrame {
                    offset,
                    reason: "artifact envelope must contain exactly two fields".to_owned(),
                })
            }
        };
        let artifact_ref = match fields.remove("reference") {
            Some(DataValue::Text(reference)) if !reference.trim().is_empty() => reference,
            _ => {
                return Err(ModelArtifactError::CorruptFrame {
                    offset,
                    reason: "artifact reference is missing or invalid".to_owned(),
                })
            }
        };
        let artifact =
            fields
                .remove("artifact")
                .ok_or_else(|| ModelArtifactError::CorruptFrame {
                    offset,
                    reason: "artifact payload is missing".to_owned(),
                })?;
        artifact
            .validate_finite()
            .map_err(|_| ModelArtifactError::CorruptFrame {
                offset,
                reason: "artifact contains non-finite data".to_owned(),
            })?;
        if artifacts.insert(artifact_ref, artifact).is_some() {
            return Err(ModelArtifactError::CorruptFrame {
                offset,
                reason: "duplicate immutable artifact reference".to_owned(),
            });
        }

        offset = offset
            .checked_add(HEADER_SIZE as u64)
            .and_then(|value| value.checked_add(payload_length as u64))
            .ok_or_else(|| ModelArtifactError::CorruptFrame {
                offset,
                reason: "artifact log offset overflow".to_owned(),
            })?;
    }

    Ok(artifacts)
}

fn truncate_incomplete_tail(
    file: &mut dyn ArtifactStorage,
    valid_length: u64,
) -> Result<(), ModelArtifactError> {
    file.set_len(valid_length)?;
    file.sync_all()?;
    Ok(())
}

#[derive(Debug)]
pub enum ModelArtifactError {
    Io(io::Error),
    Encoding(String),
    Model(WorldModelError),
    Calibration(ConformalCalibrationError),
    CalibrationModelMismatch,
    Registry(RegistryError),
    Reasoning(ReasoningError),
    Strategy(StrategyError),
    Causal(CausalError),
    Benchmark(BenchmarkError),
    ModelRegistry(ModelRegistryError),
    ModelIdentityMismatch,
    InvalidReference,
    InvalidArtifact,
    NotFound,
    ReferenceConflict,
    UnsupportedVersion(u16),
    FrameTooLarge { size: usize, maximum: usize },
    CorruptFrame { offset: u64, reason: String },
    Poisoned,
}

impl std::fmt::Display for ModelArtifactError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "model-artifact I/O error: {error}"),
            Self::Encoding(message) => {
                write!(formatter, "model-artifact encoding failed: {message}")
            }
            Self::Model(error) => write!(formatter, "model-artifact conversion failed: {error}"),
            Self::Calibration(error) => write!(
                formatter,
                "conformal calibration artifact is invalid: {error}"
            ),
            Self::CalibrationModelMismatch => write!(
                formatter,
                "conformal calibrator does not match the referenced model artifact"
            ),
            Self::Registry(error) => write!(
                formatter,
                "representation-registry artifact is invalid: {error}"
            ),
            Self::Reasoning(error) => write!(
                formatter,
                "hypothesis registry artifact is invalid: {error}"
            ),
            Self::Strategy(error) => {
                write!(formatter, "strategy registry artifact is invalid: {error}")
            }
            Self::Causal(error) => write!(formatter, "causal study artifact is invalid: {error}"),
            Self::Benchmark(error) => {
                write!(formatter, "transfer benchmark artifact is invalid: {error}")
            }
            Self::ModelRegistry(error) => {
                write!(formatter, "model registry artifact is invalid: {error}")
            }
            Self::ModelIdentityMismatch => write!(
                formatter,
                "model artifact identity does not match its registry specification"
            ),
            Self::InvalidReference => write!(formatter, "artifact reference must not be empty"),
            Self::InvalidArtifact => write!(formatter, "artifact data is invalid"),
            Self::NotFound => write!(formatter, "model artifact was not found"),
            Self::ReferenceConflict => write!(
                formatter,
                "immutable artifact reference already has different content"
            ),
            Self::UnsupportedVersion(version) => {
                write!(formatter, "unsupported artifact-store version: {version}")
            }
            Self::FrameTooLarge { size, maximum } => write!(
                formatter,
                "artifact frame size {size} exceeds limit {maximum}"
            ),
            Self::CorruptFrame { offset, reason } => write!(
                formatter,
                "corrupt model-artifact frame at byte {offset}: {reason}"
            ),
            Self::Poisoned => write!(
                formatter,
                "model-artifact store must be reopened after an I/O failure"
            ),
        }
    }
}

impl std::error::Error for ModelArtifactError {}

impl From<io::Error> for ModelArtifactError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learning::TransitionSample;
    use crate::world_model::{ActionDeltaModel, ContextualLinearModel, PredictiveModel};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::Arc;

    static NEXT_FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn test_path() -> std::path::PathBuf {
        let id = NEXT_FILE_ID.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "5413-model-artifacts-{}-{id}.bin",
            std::process::id()
        ))
    }

    fn sample(action: &str, before: f64, after: f64) -> TransitionSample {
        TransitionSample {
            action_id: action.to_owned(),
            before: DataValue::object([("position".to_owned(), DataValue::Number(before))]),
            after: DataValue::object([("position".to_owned(), DataValue::Number(after))]),
        }
    }

    struct FaultInjectingStorage {
        file: File,
        fail_partial_write: Arc<AtomicBool>,
        fail_sync: Arc<AtomicBool>,
        fail_next_write: bool,
    }

    impl Read for FaultInjectingStorage {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            self.file.read(buffer)
        }
    }

    impl Write for FaultInjectingStorage {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            if self.fail_next_write {
                self.fail_next_write = false;
                return Err(io::Error::other("injected write failure"));
            }
            if self.fail_partial_write.swap(false, Ordering::SeqCst) {
                let partial_length = buffer.len().min(5);
                self.fail_next_write = true;
                return self.file.write(&buffer[..partial_length]);
            }
            self.file.write(buffer)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.file.flush()
        }
    }

    impl Seek for FaultInjectingStorage {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            self.file.seek(position)
        }
    }

    impl ArtifactStorage for FaultInjectingStorage {
        fn sync_all(&mut self) -> io::Result<()> {
            if self.fail_sync.swap(false, Ordering::SeqCst) {
                return Err(io::Error::other("injected synchronization failure"));
            }
            self.file.sync_all()
        }

        fn set_len(&mut self, length: u64) -> io::Result<()> {
            self.file.set_len(length)
        }
    }

    fn fault_injecting_storage(
        path: &std::path::Path,
    ) -> (FaultInjectingStorage, Arc<AtomicBool>, Arc<AtomicBool>) {
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)
            .expect("open fault-injection file");
        let fail_partial_write = Arc::new(AtomicBool::new(false));
        let fail_sync = Arc::new(AtomicBool::new(false));
        (
            FaultInjectingStorage {
                file,
                fail_partial_write: Arc::clone(&fail_partial_write),
                fail_sync: Arc::clone(&fail_sync),
                fail_next_write: false,
            },
            fail_partial_write,
            fail_sync,
        )
    }

    #[test]
    fn persists_conformal_calibration_bound_to_model_artifact() {
        use crate::calibration::ConformalCalibrator;

        let path = test_path();
        let mut model = ActionDeltaModel::new("calibrated-delta", 3).expect("model");
        model
            .fit(
                "training-v1",
                &[sample("advance", 0.0, 1.0), sample("advance", 5.0, 6.0)],
            )
            .expect("fit model");
        let calibration_samples = vec![
            sample("advance", 10.0, 11.0),
            sample("advance", 20.0, 22.0),
            sample("advance", 30.0, 33.0),
            sample("advance", 40.0, 44.0),
        ];
        let calibrator =
            ConformalCalibrator::fit(&model, "calibration-v1", &calibration_samples, 0.75)
                .expect("fit conformal calibrator");
        {
            let mut store = ModelArtifactStore::open(&path).expect("open artifact store");
            store
                .put_model("model-calibrated-v3", &model)
                .expect("persist model");
            store
                .put_conformal_calibrator(
                    "calibrator-for-model-v3",
                    "model-calibrated-v3",
                    &calibrator,
                )
                .expect("persist calibrator");
        }
        {
            let mut store = ModelArtifactStore::open(&path).expect("reopen artifact store");
            let restored = store
                .load_conformal_calibrator("calibrator-for-model-v3", "model-calibrated-v3")
                .expect("restore calibrator");
            assert_eq!(restored, calibrator);

            let mut other = ActionDeltaModel::new("calibrated-delta", 4).expect("other model");
            other
                .fit(
                    "training-v1",
                    &[sample("advance", 0.0, 1.0), sample("advance", 5.0, 6.0)],
                )
                .expect("fit other version");
            store
                .load_conformal_calibrator("calibrator-for-model-v3", "model-calibrated-v3")
                .expect("stored model reference remains valid");
            // A caller cannot substitute an unrelated model artifact reference.
            assert!(matches!(
                store.put_conformal_calibrator(
                    "calibrator-for-other-model",
                    "model-calibrated-v3",
                    &ConformalCalibrator::fit(
                        &other,
                        "calibration-v1",
                        &calibration_samples,
                        0.75,
                    )
                    .expect("fit other calibrator"),
                ),
                Err(ModelArtifactError::CalibrationModelMismatch)
            ));
        }
        std::fs::remove_file(path).expect("remove artifact store");
    }

    #[test]
    fn persists_and_restores_statistical_model_predictions() {
        let path = test_path();
        let mut model = ActionDeltaModel::new("delta", 2).expect("model");
        model
            .fit(
                "training-a",
                &[sample("advance", 0.0, 2.0), sample("advance", 4.0, 6.0)],
            )
            .expect("fit");
        let state = DataValue::object([("position".to_owned(), DataValue::Number(10.0))]);
        let expected = model.predict("advance", &state).expect("prediction");
        {
            let mut store = ModelArtifactStore::open(&path).expect("open");
            assert_eq!(
                store.put_model("model-artifact-1", &model).expect("put"),
                ArtifactPutOutcome::Stored
            );
            assert_eq!(
                store
                    .put_model("model-artifact-1", &model)
                    .expect("duplicate"),
                ArtifactPutOutcome::AlreadyPresent
            );
        }
        {
            let store = ModelArtifactStore::open(&path).expect("reopen");
            let restored = store.load_model("model-artifact-1").expect("restore");
            assert_eq!(restored.identity().id, "delta");
            assert_eq!(restored.identity().version, 2);
            assert_eq!(
                restored.predict("advance", &state).expect("predict"),
                expected
            );
        }
        std::fs::remove_file(path).expect("remove artifact file");
    }

    #[test]
    fn persists_and_restores_contextual_model_coefficients() {
        let path = test_path();
        let samples = vec![
            TransitionSample {
                action_id: "move".to_owned(),
                before: DataValue::object([
                    ("position".to_owned(), DataValue::Number(0.0)),
                    ("velocity".to_owned(), DataValue::Number(1.0)),
                ]),
                after: DataValue::object([
                    ("position".to_owned(), DataValue::Number(1.0)),
                    ("velocity".to_owned(), DataValue::Number(1.0)),
                ]),
            },
            TransitionSample {
                action_id: "move".to_owned(),
                before: DataValue::object([
                    ("position".to_owned(), DataValue::Number(2.0)),
                    ("velocity".to_owned(), DataValue::Number(3.0)),
                ]),
                after: DataValue::object([
                    ("position".to_owned(), DataValue::Number(5.0)),
                    ("velocity".to_owned(), DataValue::Number(3.0)),
                ]),
            },
            TransitionSample {
                action_id: "move".to_owned(),
                before: DataValue::object([
                    ("position".to_owned(), DataValue::Number(8.0)),
                    ("velocity".to_owned(), DataValue::Number(2.0)),
                ]),
                after: DataValue::object([
                    ("position".to_owned(), DataValue::Number(10.0)),
                    ("velocity".to_owned(), DataValue::Number(2.0)),
                ]),
            },
            TransitionSample {
                action_id: "move".to_owned(),
                before: DataValue::object([
                    ("position".to_owned(), DataValue::Number(10.0)),
                    ("velocity".to_owned(), DataValue::Number(4.0)),
                ]),
                after: DataValue::object([
                    ("position".to_owned(), DataValue::Number(14.0)),
                    ("velocity".to_owned(), DataValue::Number(4.0)),
                ]),
            },
        ];
        let mut model = ContextualLinearModel::new("context", 1, 1e-6).expect("model");
        model.fit("training", &samples).expect("fit");
        let state = DataValue::object([
            ("position".to_owned(), DataValue::Number(20.0)),
            ("velocity".to_owned(), DataValue::Number(5.0)),
        ]);
        let expected = model.predict("move", &state).expect("prediction");
        {
            let mut store = ModelArtifactStore::open(&path).expect("open");
            store.put_model("context-artifact", &model).expect("put");
        }
        {
            let store = ModelArtifactStore::open(&path).expect("reopen");
            let restored = store.load_model("context-artifact").expect("restore");
            assert_eq!(restored.predict("move", &state).expect("predict"), expected);
        }
        std::fs::remove_file(path).expect("remove artifact file");
    }

    #[test]
    fn persists_and_restores_representation_registry_snapshot() {
        use crate::representation::{
            EvaluationPolicy, RepresentationKind, RepresentationRegistry, RepresentationSpec,
            RepresentationStatus,
        };
        use crate::schema::{FieldSpec, SchemaDefinition, ValueKind};

        let path = test_path();
        let mut registry = RepresentationRegistry::default();
        registry
            .register_candidate(RepresentationSpec {
                id: "state-vocabulary".to_owned(),
                version: 1,
                kind: RepresentationKind::Relational,
                schema: SchemaDefinition {
                    id: "state-schema".to_owned(),
                    version: 1,
                    fields: vec![FieldSpec {
                        name: "position".to_owned(),
                        kind: ValueKind::Number,
                        required: true,
                    }],
                    allow_additional_fields: false,
                },
                description: "learned state representation".to_owned(),
                training_set_id: "train-v1".to_owned(),
                evidence_refs: vec!["episode:1".to_owned()],
            })
            .expect("register");
        registry
            .evaluate_candidate(
                "state-vocabulary",
                1,
                "validation-v1",
                &[DataValue::object([(
                    "position".to_owned(),
                    DataValue::Number(2.0),
                )])],
                EvaluationPolicy {
                    minimum_validation_samples: 1,
                    minimum_valid_fraction: 1.0,
                },
            )
            .expect("evaluate");
        registry.promote("state-vocabulary", 1).expect("promote");

        {
            let mut store = ModelArtifactStore::open(&path).expect("open");
            store
                .put_representation_registry("registry-snapshot-v1", &registry)
                .expect("persist registry");
        }
        {
            let store = ModelArtifactStore::open(&path).expect("reopen");
            let restored = store
                .load_representation_registry("registry-snapshot-v1")
                .expect("restore registry");
            let active = restored.active("state-vocabulary").expect("active");
            assert_eq!(active.spec.version, 1);
            assert_eq!(active.status, RepresentationStatus::Active);
            assert_eq!(active.spec.evidence_refs, vec!["episode:1"]);
            assert_eq!(
                active
                    .evaluation
                    .as_ref()
                    .map(|item| item.evaluation_set_id.as_str()),
                Some("validation-v1")
            );
        }
        std::fs::remove_file(path).expect("remove artifact file");
    }

    #[test]
    fn persists_and_restores_hypothesis_evidence() {
        use crate::reasoning::{
            EvidenceRecord, HypothesisPolicy, HypothesisRegistry, HypothesisSpec, HypothesisStatus,
        };

        let path = test_path();
        let policy = HypothesisPolicy {
            minimum_evidence_count: 1,
            support_probability: 0.9,
            refutation_probability: 0.1,
        };
        let mut registry = HypothesisRegistry::default();
        registry
            .insert(
                HypothesisSpec {
                    id: "relation-a".to_owned(),
                    claim: DataValue::object([(
                        "relation".to_owned(),
                        DataValue::Text("x->y".to_owned()),
                    )]),
                    description: "candidate relation".to_owned(),
                    prior_probability: 0.5,
                    source_dataset_id: Some("discovery".to_owned()),
                },
                policy,
            )
            .expect("insert");
        registry
            .add_evidence(
                "relation-a",
                EvidenceRecord {
                    evidence_ref: "trial-1".to_owned(),
                    dataset_id: "validation-1".to_owned(),
                    log_likelihood_ratio: 2.5,
                    rationale: "predeclared trial evidence".to_owned(),
                },
                policy,
            )
            .expect("evidence");
        assert_eq!(
            registry.get("relation-a").map(|record| record.status),
            Some(HypothesisStatus::Supported)
        );

        {
            let mut store = ModelArtifactStore::open(&path).expect("open");
            store
                .put_hypothesis_registry("hypotheses-v1", &registry)
                .expect("persist");
        }
        {
            let store = ModelArtifactStore::open(&path).expect("reopen");
            let restored = store
                .load_hypothesis_registry("hypotheses-v1", policy)
                .expect("restore");
            assert_eq!(restored, registry);
        }
        std::fs::remove_file(path).expect("remove artifact file");
    }

    #[test]
    fn persists_and_restores_typed_strategy_registry() {
        use crate::meta_learning::{
            InputBinding, OperatorCatalogue, OperatorSpec, PortSpec, StrategyEvaluation,
            StrategyGraph, StrategyNode, StrategyPolicy, StrategyRegistry, StrategySpec,
            StrategyStatus,
        };
        use crate::schema::ValueKind;
        use std::collections::BTreeMap;

        let path = test_path();
        let mut catalogue = OperatorCatalogue::default();
        catalogue
            .register(OperatorSpec {
                id: "numeric-normalizer".to_owned(),
                inputs: vec![PortSpec {
                    name: "raw".to_owned(),
                    kind: ValueKind::Number,
                }],
                outputs: vec![PortSpec {
                    name: "normalized".to_owned(),
                    kind: ValueKind::Number,
                }],
                cost_units: 3,
                deterministic: true,
            })
            .expect("register operator");

        let graph = StrategyGraph {
            external_inputs: BTreeMap::from([("observation".to_owned(), ValueKind::Number)]),
            nodes: vec![StrategyNode {
                id: "normalize".to_owned(),
                operator_id: "numeric-normalizer".to_owned(),
                inputs: BTreeMap::from([(
                    "raw".to_owned(),
                    InputBinding::External("observation".to_owned()),
                )]),
            }],
            outputs: BTreeMap::from([(
                "features".to_owned(),
                InputBinding::NodeOutput {
                    node_id: "normalize".to_owned(),
                    port: "normalized".to_owned(),
                },
            )]),
        };
        let policy = StrategyPolicy {
            minimum_evaluation_samples: 5,
            minimum_improvement: 0.01,
            resource_cost_weight: 0.1,
        };
        let mut registry = StrategyRegistry::default();
        registry
            .register_candidate(
                StrategySpec {
                    id: "pipeline".to_owned(),
                    version: 1,
                    training_dataset_id: "training-v1".to_owned(),
                    graph,
                },
                &catalogue,
            )
            .expect("register candidate");
        registry
            .evaluate_candidate(
                "pipeline",
                1,
                StrategyEvaluation {
                    evaluation_dataset_id: "holdout-v1".to_owned(),
                    metric_id: "accuracy".to_owned(),
                    direction: crate::benchmark::ScoreDirection::HigherIsBetter,
                    sample_count: 20,
                    primary_score: 0.85,
                    resource_cost: 2.0,
                },
                policy,
            )
            .expect("evaluate");
        registry.promote("pipeline", 1, policy).expect("promote");
        assert_eq!(
            registry.active("pipeline").map(|record| record.status),
            Some(StrategyStatus::Active)
        );

        {
            let mut store = ModelArtifactStore::open(&path).expect("open");
            store
                .put_strategy_registry("strategies-v1", &registry)
                .expect("persist");
        }
        {
            let store = ModelArtifactStore::open(&path).expect("reopen");
            let restored = store
                .load_strategy_registry("strategies-v1", &catalogue)
                .expect("restore");
            assert_eq!(restored, registry);
        }
        std::fs::remove_file(path).expect("remove artifact file");
    }

    #[test]
    fn persists_and_restores_paired_randomized_causal_study() {
        use crate::causal::{AssignmentDesign, PairedOutcome, PairedRandomizedStudy};
        let path = test_path();
        let study = PairedRandomizedStudy {
            experiment_id: "intervention-v1".to_owned(),
            dataset_id: "paired-set-v1".to_owned(),
            treatment_label: "treatment".to_owned(),
            control_label: "control".to_owned(),
            outcome_label: "outcome".to_owned(),
            assignment_design: AssignmentDesign::Randomized,
            pairs: vec![
                PairedOutcome {
                    pair_id: "block-a".to_owned(),
                    control_outcome: 1.0,
                    treatment_outcome: 2.0,
                },
                PairedOutcome {
                    pair_id: "block-b".to_owned(),
                    control_outcome: 1.5,
                    treatment_outcome: 2.8,
                },
            ],
        };
        {
            let mut store = ModelArtifactStore::open(&path).expect("open");
            store
                .put_causal_study("causal-study-v1", &study)
                .expect("persist");
        }
        {
            let store = ModelArtifactStore::open(&path).expect("reopen");
            let restored = store.load_causal_study("causal-study-v1").expect("restore");
            assert_eq!(restored, study);
            let estimate = restored.estimate().expect("estimate");
            assert_eq!(estimate.pair_count, 2);
            assert!(estimate.mean_effect > 0.0);
        }
        std::fs::remove_file(path).expect("remove artifact file");
    }

    #[test]
    fn persists_and_restores_randomized_multi_arm_causal_study() {
        use crate::causal::{AssignmentDesign, RandomizedArmOutcome, RandomizedMultiArmStudy};
        let path = test_path();
        let study = RandomizedMultiArmStudy {
            experiment_id: "three-arm-v1".to_owned(),
            dataset_id: "three-arm-data-v1".to_owned(),
            control_arm_id: "control".to_owned(),
            outcome_label: "score".to_owned(),
            assignment_design: AssignmentDesign::Randomized,
            assignment_seed: 1729,
            randomization_protocol: "blocked-randomization-v1".to_owned(),
            allocation_plan: BTreeMap::from([
                ("control".to_owned(), 2),
                ("treatment-a".to_owned(), 2),
                ("treatment-b".to_owned(), 2),
            ]),
            outcomes: vec![
                RandomizedArmOutcome {
                    unit_id: "c-1".to_owned(),
                    arm_id: "control".to_owned(),
                    outcome: 1.0,
                },
                RandomizedArmOutcome {
                    unit_id: "c-2".to_owned(),
                    arm_id: "control".to_owned(),
                    outcome: 2.0,
                },
                RandomizedArmOutcome {
                    unit_id: "a-1".to_owned(),
                    arm_id: "treatment-a".to_owned(),
                    outcome: 2.0,
                },
                RandomizedArmOutcome {
                    unit_id: "a-2".to_owned(),
                    arm_id: "treatment-a".to_owned(),
                    outcome: 3.0,
                },
                RandomizedArmOutcome {
                    unit_id: "b-1".to_owned(),
                    arm_id: "treatment-b".to_owned(),
                    outcome: 0.0,
                },
                RandomizedArmOutcome {
                    unit_id: "b-2".to_owned(),
                    arm_id: "treatment-b".to_owned(),
                    outcome: 1.0,
                },
            ],
        };

        {
            let mut store = ModelArtifactStore::open(&path).expect("open store");
            store
                .put_multi_arm_causal_study("multi-arm-study-v1", &study)
                .expect("persist multi-arm study");
        }
        {
            let store = ModelArtifactStore::open(&path).expect("reopen store");
            let restored = store
                .load_multi_arm_causal_study("multi-arm-study-v1")
                .expect("restore multi-arm study");
            assert_eq!(restored, study);
            let estimate = restored.estimate().expect("estimate");
            assert_eq!(estimate.unit_count, 6);
            assert_eq!(estimate.effects.len(), 2);
        }
        std::fs::remove_file(path).expect("remove artifact file");
    }

    #[test]
    fn persists_and_restores_transfer_benchmark() {
        use crate::benchmark::{ScoreDirection, TransferBenchmark, TransferEvaluation};
        let path = test_path();
        let mut benchmark = TransferBenchmark::default();
        benchmark
            .record(TransferEvaluation {
                case_id: "transfer-1".to_owned(),
                source_environment_id: "physics".to_owned(),
                target_environment_id: "grid".to_owned(),
                source_training_dataset_id: "physics-train".to_owned(),
                target_evaluation_dataset_id: "grid-holdout".to_owned(),
                model_artifact_ref: "model-v1".to_owned(),
                metric_id: "prediction-rmse".to_owned(),
                direction: ScoreDirection::LowerIsBetter,
                baseline_score: 0.5,
                transferred_score: 0.3,
                sample_count: 100,
                resource_cost: 12.0,
            })
            .expect("record transfer");
        {
            let mut store = ModelArtifactStore::open(&path).expect("open");
            store
                .put_transfer_benchmark("transfer-benchmark-v1", &benchmark)
                .expect("persist");
        }
        {
            let store = ModelArtifactStore::open(&path).expect("reopen");
            let restored = store
                .load_transfer_benchmark("transfer-benchmark-v1")
                .expect("restore");
            assert_eq!(restored, benchmark);
            assert!(
                (restored
                    .summarize("prediction-rmse")
                    .expect("summary")
                    .mean_improvement
                    - 0.2)
                    .abs()
                    < 1e-12
            );
        }
        std::fs::remove_file(path).expect("remove artifact file");
    }

    #[test]
    fn model_registry_requires_matching_persisted_model_artifacts() {
        use crate::model_registry::{
            ModelCandidateSpec, ModelEvaluation, ModelPromotionPolicy, ModelRegistry, ModelStatus,
        };
        let path = test_path();
        let mut model = ActionDeltaModel::new("registered-model", 1).expect("model");
        model
            .fit(
                "training-v1",
                &[sample("advance", 0.0, 1.0), sample("advance", 2.0, 3.0)],
            )
            .expect("fit");
        let mut store = ModelArtifactStore::open(&path).expect("open");
        store
            .put_model("registered-model-v1", &model)
            .expect("put model");
        let mut registry = ModelRegistry::default();
        store
            .register_model_candidate(
                &mut registry,
                ModelCandidateSpec {
                    id: "registered-model".to_owned(),
                    version: 1,
                    model_artifact_ref: "registered-model-v1".to_owned(),
                    environment_id: "counter".to_owned(),
                    environment_version: "v1".to_owned(),
                    training_dataset_id: "training-v1".to_owned(),
                },
            )
            .expect("register candidate");
        let policy = ModelPromotionPolicy {
            minimum_evaluation_samples: 2,
            minimum_improvement: 0.0,
            resource_cost_weight: 0.0,
            require_calibrated_uncertainty: false,
        };
        registry
            .evaluate_candidate(
                "registered-model",
                1,
                ModelEvaluation {
                    evaluation_dataset_id: "holdout-v1".to_owned(),
                    metric_id: "rmse".to_owned(),
                    direction: crate::benchmark::ScoreDirection::LowerIsBetter,
                    sample_count: 5,
                    score: 0.0,
                    resource_cost: 1.0,
                    uncertainty_calibrated: true,
                },
                policy,
            )
            .expect("evaluate");
        registry
            .promote("registered-model", 1, policy)
            .expect("promote");
        store
            .put_model_registry("model-registry-v1", &registry)
            .expect("persist registry");
        let restored = store
            .load_model_registry("model-registry-v1")
            .expect("restore registry");
        assert_eq!(restored, registry);
        assert_eq!(
            restored
                .active("registered-model")
                .map(|record| record.status),
            Some(ModelStatus::Active)
        );
        let restored_ensemble = store
            .load_active_ensemble_from_registry("model-registry-v1", "counter", "v1")
            .expect("restore active ensemble");
        assert_eq!(restored_ensemble.len(), 1);
        let prediction = restored_ensemble
            .predict(
                "advance",
                &DataValue::object([("position".to_owned(), DataValue::Number(10.0))]),
            )
            .expect("predict with restored active model");
        assert_eq!(
            prediction
                .fields
                .get("position")
                .map(|estimate| estimate.mean),
            Some(11.0)
        );
        assert!(matches!(
            store.load_active_ensemble(&restored, "different-environment", "v1"),
            Err(ModelArtifactError::Model(WorldModelError::EmptyEnsemble))
        ));
        std::fs::remove_file(path).expect("remove artifact file");
    }

    #[test]
    fn partial_artifact_write_poisons_store_and_recovery_truncates_only_torn_tail() {
        let path = test_path();
        let (storage, fail_partial_write, _) = fault_injecting_storage(&path);
        let mut store = ModelArtifactStore::from_storage(Box::new(storage)).expect("open store");
        store
            .put("incumbent-artifact", DataValue::Integer(1))
            .expect("persist incumbent");

        fail_partial_write.store(true, Ordering::SeqCst);
        assert!(matches!(
            store.put("partially-written-artifact", DataValue::Integer(2)),
            Err(ModelArtifactError::Io(_))
        ));
        assert!(matches!(
            store.put("must-not-be-written", DataValue::Integer(3)),
            Err(ModelArtifactError::Poisoned)
        ));
        drop(store);

        let mut recovered = ModelArtifactStore::open(&path).expect("recover torn artifact tail");
        assert_eq!(
            recovered.get("incumbent-artifact"),
            Some(&DataValue::Integer(1))
        );
        assert_eq!(recovered.get("partially-written-artifact"), None);
        recovered
            .put("after-recovery", DataValue::Integer(4))
            .expect("append after reopening");
        drop(recovered);
        std::fs::remove_file(path).expect("remove artifact file");
    }

    #[test]
    fn artifact_sync_failure_is_ambiguous_until_reopen_and_retry() {
        let path = test_path();
        let (storage, _, fail_sync) = fault_injecting_storage(&path);
        let mut store = ModelArtifactStore::from_storage(Box::new(storage)).expect("open store");
        store
            .put("committed-before-failure", DataValue::Integer(1))
            .expect("persist first artifact");

        fail_sync.store(true, Ordering::SeqCst);
        assert!(matches!(
            store.put("sync-ambiguous-artifact", DataValue::Integer(2)),
            Err(ModelArtifactError::Io(_))
        ));
        assert!(matches!(
            store.put("blocked-after-sync-failure", DataValue::Integer(3)),
            Err(ModelArtifactError::Poisoned)
        ));
        drop(store);

        let mut recovered = ModelArtifactStore::open(&path).expect("reopen after sync failure");
        // The injected sync error does not tell the caller whether the complete
        // frame reached storage. Recovery is authoritative for the retry decision.
        assert_eq!(
            recovered.get("sync-ambiguous-artifact"),
            Some(&DataValue::Integer(2))
        );
        assert_eq!(
            recovered
                .put("sync-ambiguous-artifact", DataValue::Integer(2))
                .expect("idempotent retry after recovery"),
            ArtifactPutOutcome::AlreadyPresent
        );
        assert!(matches!(
            recovered.put("sync-ambiguous-artifact", DataValue::Integer(9)),
            Err(ModelArtifactError::ReferenceConflict)
        ));
        drop(recovered);
        std::fs::remove_file(path).expect("remove artifact file");
    }

    #[test]
    fn rejects_conflicting_reference_and_recovers_torn_tail() {
        let path = test_path();
        let artifact =
            DataValue::object([("opaque".to_owned(), DataValue::Text("value".to_owned()))]);
        let first_length;
        {
            let mut store = ModelArtifactStore::open(&path).expect("open");
            store.put("opaque-v1", artifact.clone()).expect("put");
            first_length = std::fs::metadata(&path).expect("metadata").len();
            assert!(matches!(
                store.put("opaque-v1", DataValue::Null),
                Err(ModelArtifactError::ReferenceConflict)
            ));
            store
                .put("opaque-v2", DataValue::Integer(2))
                .expect("put second");
        }
        {
            let file = OpenOptions::new()
                .write(true)
                .open(&path)
                .expect("open raw");
            file.set_len(first_length + 2).expect("truncate tail");
            file.sync_all().expect("sync");
        }
        {
            let store = ModelArtifactStore::open(&path).expect("recover");
            assert_eq!(store.len(), 1);
            assert_eq!(store.get("opaque-v1"), Some(&artifact));
        }
        std::fs::remove_file(path).expect("remove artifact file");
    }
}
}

// ---- module: model_registry ----
pub mod model_registry {
//! Versioned predictive-model lifecycle and held-out promotion gates.
//!
//! The registry tracks durable artifact references and evaluation provenance.
//! It never executes model artifacts; loading and prediction remain explicit
//! operations through the model-artifact store and trusted model implementations.

use crate::benchmark::ScoreDirection;
use crate::value::DataValue;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelCandidateSpec {
    pub id: String,
    pub version: u64,
    pub model_artifact_ref: String,
    pub environment_id: String,
    pub environment_version: String,
    pub training_dataset_id: String,
}

impl ModelCandidateSpec {
    fn validate(&self) -> Result<(), ModelRegistryError> {
        if self.id.trim().is_empty()
            || self.version == 0
            || self.model_artifact_ref.trim().is_empty()
            || self.environment_id.trim().is_empty()
            || self.environment_version.trim().is_empty()
            || self.training_dataset_id.trim().is_empty()
        {
            return Err(ModelRegistryError::InvalidSpec);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelEvaluation {
    pub evaluation_dataset_id: String,
    pub metric_id: String,
    pub direction: ScoreDirection,
    pub sample_count: usize,
    pub score: f64,
    pub resource_cost: f64,
    pub uncertainty_calibrated: bool,
}

impl ModelEvaluation {
    fn validate(&self) -> Result<(), ModelRegistryError> {
        if self.evaluation_dataset_id.trim().is_empty()
            || self.metric_id.trim().is_empty()
            || self.sample_count == 0
            || !self.score.is_finite()
            || !self.resource_cost.is_finite()
            || self.resource_cost < 0.0
        {
            return Err(ModelRegistryError::InvalidEvaluation);
        }
        Ok(())
    }

    fn utility(&self, policy: ModelPromotionPolicy) -> Result<f64, ModelRegistryError> {
        let directional_score = match self.direction {
            ScoreDirection::HigherIsBetter => self.score,
            ScoreDirection::LowerIsBetter => -self.score,
        };
        let utility = directional_score - policy.resource_cost_weight * self.resource_cost;
        if utility.is_finite() {
            Ok(utility)
        } else {
            Err(ModelRegistryError::NumericalOverflow)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelPromotionPolicy {
    pub minimum_evaluation_samples: usize,
    pub minimum_improvement: f64,
    pub resource_cost_weight: f64,
    pub require_calibrated_uncertainty: bool,
}

impl Default for ModelPromotionPolicy {
    fn default() -> Self {
        Self {
            minimum_evaluation_samples: 20,
            minimum_improvement: 0.01,
            resource_cost_weight: 0.0,
            require_calibrated_uncertainty: false,
        }
    }
}

impl ModelPromotionPolicy {
    pub fn validate(&self) -> Result<(), ModelRegistryError> {
        if self.minimum_evaluation_samples == 0
            || !self.minimum_improvement.is_finite()
            || self.minimum_improvement < 0.0
            || !self.resource_cost_weight.is_finite()
            || self.resource_cost_weight < 0.0
        {
            return Err(ModelRegistryError::InvalidPolicy);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelStatus {
    Candidate,
    Active,
    Rejected,
    Retired,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelRecord {
    pub spec: ModelCandidateSpec,
    pub status: ModelStatus,
    pub evaluation: Option<ModelEvaluation>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelRegistry {
    records: BTreeMap<(String, u64), ModelRecord>,
}

impl ModelRegistry {
    pub fn register_candidate(
        &mut self,
        spec: ModelCandidateSpec,
    ) -> Result<(), ModelRegistryError> {
        spec.validate()?;
        if self.records.contains_key(&(spec.id.clone(), spec.version)) {
            return Err(ModelRegistryError::DuplicateVersion);
        }
        if self
            .records
            .keys()
            .filter(|(id, _)| id == &spec.id)
            .any(|(_, version)| *version >= spec.version)
        {
            return Err(ModelRegistryError::VersionMustIncrease);
        }
        self.records.insert(
            (spec.id.clone(), spec.version),
            ModelRecord {
                spec,
                status: ModelStatus::Candidate,
                evaluation: None,
            },
        );
        Ok(())
    }

    pub fn evaluate_candidate(
        &mut self,
        id: &str,
        version: u64,
        evaluation: ModelEvaluation,
        policy: ModelPromotionPolicy,
    ) -> Result<(), ModelRegistryError> {
        policy.validate()?;
        evaluation.validate()?;
        let record = self
            .records
            .get_mut(&(id.to_owned(), version))
            .ok_or(ModelRegistryError::ModelNotFound)?;
        if record.status != ModelStatus::Candidate {
            return Err(ModelRegistryError::InvalidLifecycle);
        }
        if evaluation.evaluation_dataset_id == record.spec.training_dataset_id {
            return Err(ModelRegistryError::EvaluationReusesTrainingData);
        }
        if evaluation.sample_count < policy.minimum_evaluation_samples {
            record.evaluation = Some(evaluation);
            record.status = ModelStatus::Rejected;
            return Err(ModelRegistryError::InsufficientEvaluationSamples);
        }
        record.evaluation = Some(evaluation);
        Ok(())
    }

    pub fn promote(
        &mut self,
        id: &str,
        version: u64,
        policy: ModelPromotionPolicy,
    ) -> Result<(), ModelRegistryError> {
        policy.validate()?;
        let candidate_key = (id.to_owned(), version);
        let candidate = self
            .records
            .get(&candidate_key)
            .ok_or(ModelRegistryError::ModelNotFound)?;
        if candidate.status != ModelStatus::Candidate {
            return Err(ModelRegistryError::InvalidLifecycle);
        }
        let candidate_evaluation = candidate
            .evaluation
            .as_ref()
            .ok_or(ModelRegistryError::NotEvaluated)?;
        if policy.require_calibrated_uncertainty && !candidate_evaluation.uncertainty_calibrated {
            self.records
                .get_mut(&candidate_key)
                .ok_or(ModelRegistryError::ModelNotFound)?
                .status = ModelStatus::Rejected;
            return Err(ModelRegistryError::UncalibratedUncertainty);
        }
        if candidate_evaluation.sample_count < policy.minimum_evaluation_samples {
            self.records
                .get_mut(&candidate_key)
                .ok_or(ModelRegistryError::ModelNotFound)?
                .status = ModelStatus::Rejected;
            return Err(ModelRegistryError::InsufficientEvaluationSamples);
        }
        let candidate_utility = candidate_evaluation.utility(policy)?;
        let incumbent_key = self
            .records
            .values()
            .find(|record| record.spec.id == id && record.status == ModelStatus::Active)
            .map(|record| (record.spec.id.clone(), record.spec.version));

        if let Some(key) = incumbent_key.as_ref() {
            let incumbent = self
                .records
                .get(key)
                .ok_or(ModelRegistryError::ModelNotFound)?;
            if incumbent.spec.environment_id != candidate.spec.environment_id
                || incumbent.spec.environment_version != candidate.spec.environment_version
            {
                return Err(ModelRegistryError::IncompatibleEnvironment);
            }
            let incumbent_evaluation = incumbent
                .evaluation
                .as_ref()
                .ok_or(ModelRegistryError::NotEvaluated)?;
            if incumbent_evaluation.evaluation_dataset_id
                != candidate_evaluation.evaluation_dataset_id
                || incumbent_evaluation.metric_id != candidate_evaluation.metric_id
                || incumbent_evaluation.direction != candidate_evaluation.direction
            {
                return Err(ModelRegistryError::IncomparableEvaluations);
            }
            let incumbent_utility = incumbent_evaluation.utility(policy)?;
            if candidate_utility < incumbent_utility + policy.minimum_improvement {
                self.records
                    .get_mut(&candidate_key)
                    .ok_or(ModelRegistryError::ModelNotFound)?
                    .status = ModelStatus::Rejected;
                return Err(ModelRegistryError::InsufficientImprovement);
            }
        }

        if let Some(key) = incumbent_key {
            self.records
                .get_mut(&key)
                .ok_or(ModelRegistryError::ModelNotFound)?
                .status = ModelStatus::Retired;
        }
        self.records
            .get_mut(&candidate_key)
            .ok_or(ModelRegistryError::ModelNotFound)?
            .status = ModelStatus::Active;
        Ok(())
    }

    pub fn active(&self, id: &str) -> Option<&ModelRecord> {
        self.records
            .values()
            .find(|record| record.spec.id == id && record.status == ModelStatus::Active)
    }

    pub fn get(&self, id: &str, version: u64) -> Option<&ModelRecord> {
        self.records.get(&(id.to_owned(), version))
    }

    pub fn iter(&self) -> impl Iterator<Item = &ModelRecord> {
        self.records.values()
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn to_artifact_value(&self) -> DataValue {
        DataValue::object([
            ("artifact_version".to_owned(), DataValue::Integer(1)),
            (
                "models".to_owned(),
                DataValue::Sequence(self.records.values().map(record_to_value).collect()),
            ),
        ])
    }

    pub fn from_artifact_value(value: &DataValue) -> Result<Self, ModelRegistryError> {
        let fields = value
            .as_object()
            .ok_or(ModelRegistryError::InvalidSerializedState)?;
        if fields.len() != 2 || fields.get("artifact_version") != Some(&DataValue::Integer(1)) {
            return Err(ModelRegistryError::InvalidSerializedState);
        }
        let values = match fields.get("models") {
            Some(DataValue::Sequence(values)) => values,
            _ => return Err(ModelRegistryError::InvalidSerializedState),
        };
        let mut records = BTreeMap::new();
        let mut active_ids = BTreeSet::new();
        let mut max_versions: BTreeMap<String, u64> = BTreeMap::new();
        for value in values {
            let record = record_from_value(value)?;
            if record.status == ModelStatus::Active && !active_ids.insert(record.spec.id.clone()) {
                return Err(ModelRegistryError::InvalidSerializedState);
            }
            let max = max_versions.entry(record.spec.id.clone()).or_insert(0);
            if record.spec.version <= *max {
                return Err(ModelRegistryError::InvalidSerializedState);
            }
            *max = record.spec.version;
            let key = (record.spec.id.clone(), record.spec.version);
            if records.insert(key, record).is_some() {
                return Err(ModelRegistryError::InvalidSerializedState);
            }
        }
        Ok(Self { records })
    }
}

fn record_to_value(record: &ModelRecord) -> DataValue {
    let evaluation = match &record.evaluation {
        None => DataValue::Null,
        Some(value) => DataValue::object([
            (
                "evaluation_dataset_id".to_owned(),
                DataValue::Text(value.evaluation_dataset_id.clone()),
            ),
            (
                "metric_id".to_owned(),
                DataValue::Text(value.metric_id.clone()),
            ),
            (
                "direction".to_owned(),
                DataValue::Text(
                    match value.direction {
                        ScoreDirection::HigherIsBetter => "higher",
                        ScoreDirection::LowerIsBetter => "lower",
                    }
                    .to_owned(),
                ),
            ),
            (
                "sample_count".to_owned(),
                DataValue::Text(value.sample_count.to_string()),
            ),
            ("score".to_owned(), DataValue::Number(value.score)),
            (
                "resource_cost".to_owned(),
                DataValue::Number(value.resource_cost),
            ),
            (
                "uncertainty_calibrated".to_owned(),
                DataValue::Bool(value.uncertainty_calibrated),
            ),
        ]),
    };
    DataValue::object([
        ("id".to_owned(), DataValue::Text(record.spec.id.clone())),
        (
            "version".to_owned(),
            DataValue::Text(record.spec.version.to_string()),
        ),
        (
            "model_artifact_ref".to_owned(),
            DataValue::Text(record.spec.model_artifact_ref.clone()),
        ),
        (
            "environment_id".to_owned(),
            DataValue::Text(record.spec.environment_id.clone()),
        ),
        (
            "environment_version".to_owned(),
            DataValue::Text(record.spec.environment_version.clone()),
        ),
        (
            "training_dataset_id".to_owned(),
            DataValue::Text(record.spec.training_dataset_id.clone()),
        ),
        (
            "status".to_owned(),
            DataValue::Text(status_name(record.status).to_owned()),
        ),
        ("evaluation".to_owned(), evaluation),
    ])
}

fn record_from_value(value: &DataValue) -> Result<ModelRecord, ModelRegistryError> {
    let fields = value
        .as_object()
        .ok_or(ModelRegistryError::InvalidSerializedState)?;
    if fields.len() != 8 {
        return Err(ModelRegistryError::InvalidSerializedState);
    }
    let text = |name: &str| match fields.get(name) {
        Some(DataValue::Text(value)) => Ok(value.clone()),
        _ => Err(ModelRegistryError::InvalidSerializedState),
    };
    let version = text("version")?
        .parse()
        .map_err(|_| ModelRegistryError::InvalidSerializedState)?;
    let spec = ModelCandidateSpec {
        id: text("id")?,
        version,
        model_artifact_ref: text("model_artifact_ref")?,
        environment_id: text("environment_id")?,
        environment_version: text("environment_version")?,
        training_dataset_id: text("training_dataset_id")?,
    };
    spec.validate()?;
    let status = match text("status")?.as_str() {
        "candidate" => ModelStatus::Candidate,
        "active" => ModelStatus::Active,
        "rejected" => ModelStatus::Rejected,
        "retired" => ModelStatus::Retired,
        _ => return Err(ModelRegistryError::InvalidSerializedState),
    };
    let evaluation = match fields.get("evaluation") {
        Some(DataValue::Null) => None,
        Some(DataValue::Object(values)) if values.len() == 7 => {
            let text_value = |name: &str| match values.get(name) {
                Some(DataValue::Text(value)) => Ok(value.clone()),
                _ => Err(ModelRegistryError::InvalidSerializedState),
            };
            let direction = match text_value("direction")?.as_str() {
                "higher" => ScoreDirection::HigherIsBetter,
                "lower" => ScoreDirection::LowerIsBetter,
                _ => return Err(ModelRegistryError::InvalidSerializedState),
            };
            let sample_count = text_value("sample_count")?
                .parse()
                .map_err(|_| ModelRegistryError::InvalidSerializedState)?;
            let score = values
                .get("score")
                .and_then(DataValue::as_f64)
                .filter(|value| value.is_finite())
                .ok_or(ModelRegistryError::InvalidSerializedState)?;
            let resource_cost = values
                .get("resource_cost")
                .and_then(DataValue::as_f64)
                .filter(|value| value.is_finite())
                .ok_or(ModelRegistryError::InvalidSerializedState)?;
            let uncertainty_calibrated = match values.get("uncertainty_calibrated") {
                Some(DataValue::Bool(value)) => *value,
                _ => return Err(ModelRegistryError::InvalidSerializedState),
            };
            let evaluation = ModelEvaluation {
                evaluation_dataset_id: text_value("evaluation_dataset_id")?,
                metric_id: text_value("metric_id")?,
                direction,
                sample_count,
                score,
                resource_cost,
                uncertainty_calibrated,
            };
            evaluation.validate()?;
            if evaluation.evaluation_dataset_id == spec.training_dataset_id {
                return Err(ModelRegistryError::InvalidSerializedState);
            }
            Some(evaluation)
        }
        _ => return Err(ModelRegistryError::InvalidSerializedState),
    };
    if matches!(
        status,
        ModelStatus::Active | ModelStatus::Retired | ModelStatus::Rejected
    ) && evaluation.is_none()
    {
        return Err(ModelRegistryError::InvalidSerializedState);
    }
    Ok(ModelRecord {
        spec,
        status,
        evaluation,
    })
}

fn status_name(status: ModelStatus) -> &'static str {
    match status {
        ModelStatus::Candidate => "candidate",
        ModelStatus::Active => "active",
        ModelStatus::Rejected => "rejected",
        ModelStatus::Retired => "retired",
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelRegistryError {
    InvalidSpec,
    DuplicateVersion,
    VersionMustIncrease,
    InvalidEvaluation,
    InvalidPolicy,
    ModelNotFound,
    InvalidLifecycle,
    EvaluationReusesTrainingData,
    InsufficientEvaluationSamples,
    NotEvaluated,
    UncalibratedUncertainty,
    IncompatibleEnvironment,
    IncomparableEvaluations,
    InsufficientImprovement,
    NumericalOverflow,
    InvalidSerializedState,
}

impl std::fmt::Display for ModelRegistryError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidSpec => write!(formatter, "predictive model candidate is invalid"),
            Self::DuplicateVersion => write!(formatter, "predictive model version already exists"),
            Self::VersionMustIncrease => write!(
                formatter,
                "predictive model versions must increase monotonically"
            ),
            Self::InvalidEvaluation => write!(formatter, "predictive model evaluation is invalid"),
            Self::InvalidPolicy => {
                write!(formatter, "predictive model promotion policy is invalid")
            }
            Self::ModelNotFound => write!(formatter, "predictive model candidate was not found"),
            Self::InvalidLifecycle => write!(
                formatter,
                "predictive model lifecycle transition is invalid"
            ),
            Self::EvaluationReusesTrainingData => write!(
                formatter,
                "model evaluation must use data distinct from training"
            ),
            Self::InsufficientEvaluationSamples => {
                write!(formatter, "model evaluation has too few samples")
            }
            Self::NotEvaluated => write!(formatter, "predictive model has not been evaluated"),
            Self::UncalibratedUncertainty => write!(
                formatter,
                "model uncertainty is not calibrated to the required policy"
            ),
            Self::IncompatibleEnvironment => write!(
                formatter,
                "model candidates target different environment contracts"
            ),
            Self::IncomparableEvaluations => write!(
                formatter,
                "model candidates require the same metric and evaluation dataset"
            ),
            Self::InsufficientImprovement => write!(
                formatter,
                "candidate model did not exceed the improvement margin"
            ),
            Self::NumericalOverflow => write!(formatter, "model promotion utility overflowed"),
            Self::InvalidSerializedState => {
                write!(formatter, "serialized model registry is invalid")
            }
        }
    }
}

impl std::error::Error for ModelRegistryError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(version: u64) -> ModelCandidateSpec {
        ModelCandidateSpec {
            id: "world-model".to_owned(),
            version,
            model_artifact_ref: format!("world-model-v{version}"),
            environment_id: "grid".to_owned(),
            environment_version: "v1".to_owned(),
            training_dataset_id: format!("training-v{version}"),
        }
    }

    fn evaluation(dataset: &str, score: f64, calibrated: bool) -> ModelEvaluation {
        ModelEvaluation {
            evaluation_dataset_id: dataset.to_owned(),
            metric_id: "rmse".to_owned(),
            direction: ScoreDirection::LowerIsBetter,
            sample_count: 100,
            score,
            resource_cost: 2.0,
            uncertainty_calibrated: calibrated,
        }
    }

    fn policy() -> ModelPromotionPolicy {
        ModelPromotionPolicy {
            minimum_evaluation_samples: 20,
            minimum_improvement: 0.01,
            resource_cost_weight: 0.1,
            require_calibrated_uncertainty: true,
        }
    }

    #[test]
    fn promotion_requires_same_holdout_and_calibrated_uncertainty() {
        let mut registry = ModelRegistry::default();
        registry.register_candidate(spec(1)).expect("v1");
        registry
            .evaluate_candidate(
                "world-model",
                1,
                evaluation("holdout-1", 0.5, true),
                policy(),
            )
            .expect("evaluate v1");
        registry
            .promote("world-model", 1, policy())
            .expect("promote v1");

        registry.register_candidate(spec(2)).expect("v2");
        registry
            .evaluate_candidate(
                "world-model",
                2,
                evaluation("holdout-1", 0.4, false),
                policy(),
            )
            .expect("evaluate v2");
        assert_eq!(
            registry.promote("world-model", 2, policy()),
            Err(ModelRegistryError::UncalibratedUncertainty)
        );
        assert_eq!(
            registry
                .active("world-model")
                .map(|record| record.spec.version),
            Some(1)
        );
    }

    #[test]
    fn promotion_retires_incumbent_and_registry_round_trips() {
        let mut registry = ModelRegistry::default();
        registry.register_candidate(spec(1)).expect("v1");
        registry
            .evaluate_candidate("world-model", 1, evaluation("holdout", 0.6, true), policy())
            .expect("evaluate");
        registry
            .promote("world-model", 1, policy())
            .expect("promote");
        registry.register_candidate(spec(2)).expect("v2");
        registry
            .evaluate_candidate("world-model", 2, evaluation("holdout", 0.4, true), policy())
            .expect("evaluate");
        registry
            .promote("world-model", 2, policy())
            .expect("promote v2");
        assert_eq!(
            registry.get("world-model", 1).map(|record| record.status),
            Some(ModelStatus::Retired)
        );
        let restored =
            ModelRegistry::from_artifact_value(&registry.to_artifact_value()).expect("restore");
        assert_eq!(restored, registry);
    }
}
}

// ---- module: multi_outcome ----
pub mod multi_outcome {
//! Categorical-outcome experiment design and evidence-backed execution.
//!
//! Likelihoods and outcome classification are supplied by the environment
//! integration. The selector computes exact expected information gain for that
//! categorical model; it does not claim the declared probabilities are calibrated.

use crate::action::ActionProposal;
use crate::environment::EnvironmentAdapter;
use crate::experience_journal::ExperienceJournal;
use crate::model_artifact::{ModelArtifactError, ModelArtifactStore};
use crate::reasoning::{
    EvidenceRecord, HypothesisPolicy, HypothesisRecord, HypothesisRegistry, ReasoningError,
};
use crate::runtime::{run_receding_horizon, RuntimeConfig, RuntimeError, RuntimeReport};
use crate::value::DataValue;
use crate::world_model::EnsembleWorldModel;
use std::collections::BTreeSet;

const PROBABILITY_SUM_TOLERANCE: f64 = 1e-9;

#[derive(Clone, Debug, PartialEq)]
pub struct OutcomeLikelihood {
    pub outcome_id: String,
    pub probability_if_true: f64,
    pub probability_if_false: f64,
}

impl OutcomeLikelihood {
    fn validate(&self) -> Result<(), MultiOutcomeExperimentError> {
        if self.outcome_id.trim().is_empty()
            || !self.probability_if_true.is_finite()
            || self.probability_if_true <= 0.0
            || self.probability_if_true > 1.0
            || !self.probability_if_false.is_finite()
            || self.probability_if_false <= 0.0
            || self.probability_if_false > 1.0
        {
            return Err(MultiOutcomeExperimentError::InvalidLikelihoodModel);
        }
        let ratio = self.probability_if_true / self.probability_if_false;
        if !ratio.is_finite() || !ratio.ln().is_finite() {
            return Err(MultiOutcomeExperimentError::NumericalOverflow);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MultiOutcomeExperimentCandidate {
    pub id: String,
    pub specification: DataValue,
    pub outcomes: Vec<OutcomeLikelihood>,
    pub resource_cost: f64,
    /// Normalized caller-supplied risk estimate in [0, 1].
    pub risk: f64,
    pub irreversible: bool,
}

impl MultiOutcomeExperimentCandidate {
    pub fn validate(&self) -> Result<(), MultiOutcomeExperimentError> {
        if self.id.trim().is_empty()
            || self.outcomes.len() < 2
            || !self.resource_cost.is_finite()
            || self.resource_cost < 0.0
            || !self.risk.is_finite()
            || !(0.0..=1.0).contains(&self.risk)
        {
            return Err(MultiOutcomeExperimentError::InvalidCandidate);
        }
        self.specification
            .validate_finite()
            .map_err(|_| MultiOutcomeExperimentError::InvalidCandidate)?;

        let mut ids = BTreeSet::new();
        let mut true_total = 0.0;
        let mut false_total = 0.0;
        for outcome in &self.outcomes {
            outcome.validate()?;
            if !ids.insert(outcome.outcome_id.as_str()) {
                return Err(MultiOutcomeExperimentError::DuplicateOutcome);
            }
            true_total += outcome.probability_if_true;
            false_total += outcome.probability_if_false;
        }
        if !true_total.is_finite()
            || !false_total.is_finite()
            || (true_total - 1.0).abs() > PROBABILITY_SUM_TOLERANCE
            || (false_total - 1.0).abs() > PROBABILITY_SUM_TOLERANCE
        {
            return Err(MultiOutcomeExperimentError::InvalidLikelihoodModel);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiOutcomeSelectionPolicy {
    pub maximum_resource_cost: f64,
    pub maximum_risk: f64,
    pub resource_cost_weight: f64,
    pub risk_weight: f64,
    pub allow_irreversible: bool,
}

impl Default for MultiOutcomeSelectionPolicy {
    fn default() -> Self {
        Self {
            maximum_resource_cost: 100.0,
            maximum_risk: 0.25,
            resource_cost_weight: 0.01,
            risk_weight: 1.0,
            allow_irreversible: false,
        }
    }
}

impl MultiOutcomeSelectionPolicy {
    pub fn validate(&self) -> Result<(), MultiOutcomeExperimentError> {
        if !self.maximum_resource_cost.is_finite()
            || self.maximum_resource_cost < 0.0
            || !self.maximum_risk.is_finite()
            || !(0.0..=1.0).contains(&self.maximum_risk)
            || !self.resource_cost_weight.is_finite()
            || self.resource_cost_weight < 0.0
            || !self.risk_weight.is_finite()
            || self.risk_weight < 0.0
        {
            return Err(MultiOutcomeExperimentError::InvalidPolicy);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RankedMultiOutcomeExperiment {
    pub experiment_id: String,
    pub hypothesis_id: String,
    /// Entropy reduction in nats under the supplied categorical likelihood model.
    pub expected_information_gain: f64,
    pub risk_adjusted_utility: f64,
    pub resource_cost: f64,
    pub risk: f64,
    pub irreversible: bool,
}

impl RankedMultiOutcomeExperiment {
    pub fn is_worthwhile(&self) -> bool {
        self.risk_adjusted_utility > 0.0
    }
}

/// Ranks candidate interventions by categorical expected information gain,
/// subtracting declared cost and risk penalties.
pub fn rank_multi_outcome_experiments(
    hypothesis: &HypothesisRecord,
    candidates: &[MultiOutcomeExperimentCandidate],
    policy: MultiOutcomeSelectionPolicy,
) -> Result<Vec<RankedMultiOutcomeExperiment>, MultiOutcomeExperimentError> {
    policy.validate()?;
    let prior = hypothesis.posterior_probability;
    if hypothesis.spec.id.trim().is_empty() || !prior.is_finite() || !(0.0..=1.0).contains(&prior) {
        return Err(MultiOutcomeExperimentError::InvalidHypothesis);
    }

    let mut seen = BTreeSet::new();
    let mut ranked = Vec::new();
    for candidate in candidates {
        candidate.validate()?;
        if !seen.insert(candidate.id.as_str()) {
            return Err(MultiOutcomeExperimentError::DuplicateCandidate);
        }
        if candidate.resource_cost > policy.maximum_resource_cost
            || candidate.risk > policy.maximum_risk
            || (candidate.irreversible && !policy.allow_irreversible)
        {
            continue;
        }
        let information_gain = categorical_expected_information_gain(prior, &candidate.outcomes)?;
        let utility = information_gain
            - policy.resource_cost_weight * candidate.resource_cost
            - policy.risk_weight * candidate.risk;
        if !utility.is_finite() {
            return Err(MultiOutcomeExperimentError::NumericalOverflow);
        }
        ranked.push(RankedMultiOutcomeExperiment {
            experiment_id: candidate.id.clone(),
            hypothesis_id: hypothesis.spec.id.clone(),
            expected_information_gain: information_gain,
            risk_adjusted_utility: utility,
            resource_cost: candidate.resource_cost,
            risk: candidate.risk,
            irreversible: candidate.irreversible,
        });
    }
    ranked.sort_by(|left, right| {
        right
            .risk_adjusted_utility
            .total_cmp(&left.risk_adjusted_utility)
            .then_with(|| left.experiment_id.cmp(&right.experiment_id))
    });
    Ok(ranked)
}

fn categorical_expected_information_gain(
    prior: f64,
    outcomes: &[OutcomeLikelihood],
) -> Result<f64, MultiOutcomeExperimentError> {
    let prior_entropy = binary_entropy(prior);
    let mut expected_posterior_entropy = 0.0;
    for outcome in outcomes {
        let probability =
            prior * outcome.probability_if_true + (1.0 - prior) * outcome.probability_if_false;
        if !probability.is_finite() || probability < 0.0 {
            return Err(MultiOutcomeExperimentError::NumericalOverflow);
        }
        if probability == 0.0 {
            continue;
        }
        let posterior = prior * outcome.probability_if_true / probability;
        if !posterior.is_finite() || !(0.0..=1.0).contains(&posterior) {
            return Err(MultiOutcomeExperimentError::NumericalOverflow);
        }
        expected_posterior_entropy += probability * binary_entropy(posterior);
    }
    let information_gain = prior_entropy - expected_posterior_entropy;
    if !information_gain.is_finite() {
        return Err(MultiOutcomeExperimentError::NumericalOverflow);
    }
    // Floating-point summation can produce a tiny negative value for an
    // uninformative experiment whose theoretical information gain is zero.
    Ok(information_gain.max(0.0))
}

fn binary_entropy(probability: f64) -> f64 {
    if probability <= 0.0 || probability >= 1.0 {
        0.0
    } else {
        -probability * probability.ln() - (1.0 - probability) * (1.0 - probability).ln()
    }
}

#[derive(Clone, Debug)]
pub struct MultiOutcomeActionMapping {
    pub experiment_id: String,
    pub action: ActionProposal,
}

#[derive(Clone, Debug)]
pub struct MultiOutcomeExecutionConfig {
    pub runtime: RuntimeConfig,
    pub evidence_dataset_id: String,
    pub evidence_rationale: String,
    pub hypothesis_registry_artifact_ref: String,
}

pub struct MultiOutcomeExperimentContext<'a, A> {
    pub adapter: &'a mut A,
    pub model: &'a EnsembleWorldModel,
    pub hypotheses: &'a mut HypothesisRegistry,
    pub journal: &'a mut ExperienceJournal,
    pub artifact_store: &'a mut ModelArtifactStore,
}

#[derive(Clone, Debug)]
pub struct MultiOutcomeExperimentRequest<'a> {
    pub hypothesis_id: &'a str,
    pub candidates: &'a [MultiOutcomeExperimentCandidate],
    pub action_mappings: &'a [MultiOutcomeActionMapping],
    pub selection_policy: MultiOutcomeSelectionPolicy,
    pub hypothesis_policy: HypothesisPolicy,
    pub config: MultiOutcomeExecutionConfig,
}

pub struct MultiOutcomeExperimentCallbacks<U, C> {
    pub utility: U,
    /// Returns the ID of the categorical outcome observed in the final state.
    pub classify_outcome: C,
}

#[derive(Debug)]
pub struct MultiOutcomeExperimentReport {
    pub selected: RankedMultiOutcomeExperiment,
    pub ranked_candidates: Vec<RankedMultiOutcomeExperiment>,
    pub runtime: RuntimeReport,
    pub evidence_commit: MultiOutcomeEvidenceCommitOutcome,
}

#[derive(Debug)]
pub enum MultiOutcomeEvidenceCommitOutcome {
    Persisted {
        outcome_id: String,
        evidence: EvidenceRecord,
        hypothesis: HypothesisRecord,
    },
    UpdateRejected {
        outcome_id: String,
        evidence: EvidenceRecord,
        error: ReasoningError,
    },
    PersistenceFailed {
        outcome_id: String,
        evidence: EvidenceRecord,
        hypothesis: HypothesisRecord,
        error: ModelArtifactError,
    },
    ClassificationFailed {
        message: String,
    },
    UnknownObservedOutcome {
        outcome_id: String,
    },
}

impl MultiOutcomeEvidenceCommitOutcome {
    pub fn hypothesis(&self) -> Option<&HypothesisRecord> {
        match self {
            Self::Persisted { hypothesis, .. } | Self::PersistenceFailed { hypothesis, .. } => {
                Some(hypothesis)
            }
            Self::UpdateRejected { .. }
            | Self::ClassificationFailed { .. }
            | Self::UnknownObservedOutcome { .. } => None,
        }
    }

    pub fn is_persisted(&self) -> bool {
        matches!(self, Self::Persisted { .. })
    }
}

/// Selects and executes one intervention, then records evidence for the actual
/// categorical outcome. The runtime report is retained when classification,
/// hypothesis update, or artifact persistence fails after the environment effect.
pub fn run_multi_outcome_experiment<A, U, C>(
    context: MultiOutcomeExperimentContext<'_, A>,
    request: MultiOutcomeExperimentRequest<'_>,
    callbacks: MultiOutcomeExperimentCallbacks<U, C>,
) -> Result<MultiOutcomeExperimentReport, MultiOutcomeExperimentError>
where
    A: EnvironmentAdapter,
    U: Fn(&DataValue) -> f64,
    C: Fn(&DataValue) -> Result<String, String>,
{
    request.selection_policy.validate()?;
    request.hypothesis_policy.validate()?;
    request
        .config
        .runtime
        .validate()
        .map_err(MultiOutcomeExperimentError::Runtime)?;
    if request.config.runtime.maximum_steps != 1
        || request.config.evidence_dataset_id.trim().is_empty()
        || request.config.evidence_rationale.trim().is_empty()
        || request
            .config
            .hypothesis_registry_artifact_ref
            .trim()
            .is_empty()
    {
        return Err(MultiOutcomeExperimentError::InvalidConfiguration);
    }
    if context
        .artifact_store
        .get(&request.config.hypothesis_registry_artifact_ref)
        .is_some()
    {
        return Err(MultiOutcomeExperimentError::ArtifactReferenceAlreadyExists);
    }

    let hypothesis = context
        .hypotheses
        .get(request.hypothesis_id)
        .cloned()
        .ok_or(MultiOutcomeExperimentError::HypothesisNotFound)?;
    if hypothesis
        .evidence
        .iter()
        .any(|evidence| evidence.evidence_ref == request.config.runtime.execution_id)
    {
        return Err(MultiOutcomeExperimentError::EvidenceAlreadyRecorded);
    }
    if hypothesis.spec.source_dataset_id.as_deref()
        == Some(request.config.evidence_dataset_id.as_str())
        || hypothesis
            .evidence
            .iter()
            .any(|evidence| evidence.dataset_id == request.config.evidence_dataset_id)
    {
        return Err(MultiOutcomeExperimentError::EvidenceDatasetReused);
    }

    let ranked_candidates =
        rank_multi_outcome_experiments(&hypothesis, request.candidates, request.selection_policy)?;
    let selected = ranked_candidates
        .iter()
        .find(|candidate| candidate.is_worthwhile())
        .cloned()
        .ok_or(MultiOutcomeExperimentError::NoWorthwhileExperiment)?;
    let experiment = request
        .candidates
        .iter()
        .find(|candidate| candidate.id == selected.experiment_id)
        .ok_or(MultiOutcomeExperimentError::CandidateNotFound)?;

    // Preflight every possible evidence update before any external action.
    for outcome in &experiment.outcomes {
        outcome.validate()?;
    }

    let mut mapping_ids = BTreeSet::new();
    for mapping in request.action_mappings {
        if mapping.experiment_id.trim().is_empty()
            || !mapping_ids.insert(mapping.experiment_id.as_str())
        {
            return Err(MultiOutcomeExperimentError::InvalidActionMapping);
        }
    }
    let mapping = request
        .action_mappings
        .iter()
        .find(|mapping| mapping.experiment_id == selected.experiment_id)
        .ok_or(MultiOutcomeExperimentError::MissingActionMapping)?;

    let runtime = run_receding_horizon(
        context.adapter,
        context.model,
        std::slice::from_ref(&mapping.action),
        request.config.runtime.clone(),
        context.journal,
        callbacks.utility,
    )
    .map_err(MultiOutcomeExperimentError::Runtime)?;
    let last_step = runtime
        .steps
        .last()
        .ok_or(MultiOutcomeExperimentError::NoExecutedAction)?;
    if !last_step.outcome.completed {
        return Err(MultiOutcomeExperimentError::ExperimentIncomplete);
    }

    let evidence_commit = match (callbacks.classify_outcome)(&runtime.final_observation.payload) {
        Err(message) => MultiOutcomeEvidenceCommitOutcome::ClassificationFailed { message },
        Ok(outcome_id) => match experiment
            .outcomes
            .iter()
            .find(|item| item.outcome_id == outcome_id)
        {
            None => MultiOutcomeEvidenceCommitOutcome::UnknownObservedOutcome { outcome_id },
            Some(outcome) => {
                let log_likelihood_ratio =
                    (outcome.probability_if_true / outcome.probability_if_false).ln();
                let evidence = EvidenceRecord {
                    evidence_ref: request.config.runtime.execution_id.clone(),
                    dataset_id: request.config.evidence_dataset_id.clone(),
                    log_likelihood_ratio,
                    rationale: request.config.evidence_rationale.clone(),
                };
                match context.hypotheses.add_evidence(
                    request.hypothesis_id,
                    evidence.clone(),
                    request.hypothesis_policy,
                ) {
                    Err(error) => MultiOutcomeEvidenceCommitOutcome::UpdateRejected {
                        outcome_id,
                        evidence,
                        error,
                    },
                    Ok(updated) => {
                        let hypothesis = updated.clone();
                        match context.artifact_store.put_hypothesis_registry(
                            request.config.hypothesis_registry_artifact_ref,
                            context.hypotheses,
                        ) {
                            Ok(_) => MultiOutcomeEvidenceCommitOutcome::Persisted {
                                outcome_id,
                                evidence,
                                hypothesis,
                            },
                            Err(error) => MultiOutcomeEvidenceCommitOutcome::PersistenceFailed {
                                outcome_id,
                                evidence,
                                hypothesis,
                                error,
                            },
                        }
                    }
                }
            }
        },
    };

    Ok(MultiOutcomeExperimentReport {
        selected,
        ranked_candidates,
        runtime,
        evidence_commit,
    })
}

#[derive(Debug)]
pub enum MultiOutcomeExperimentError {
    InvalidCandidate,
    DuplicateOutcome,
    InvalidLikelihoodModel,
    InvalidPolicy,
    InvalidHypothesis,
    DuplicateCandidate,
    NumericalOverflow,
    InvalidConfiguration,
    ArtifactReferenceAlreadyExists,
    HypothesisNotFound,
    EvidenceAlreadyRecorded,
    EvidenceDatasetReused,
    NoWorthwhileExperiment,
    CandidateNotFound,
    InvalidActionMapping,
    MissingActionMapping,
    NoExecutedAction,
    ExperimentIncomplete,
    Selection(String),
    Runtime(RuntimeError),
    Reasoning(ReasoningError),
}

impl std::fmt::Display for MultiOutcomeExperimentError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidCandidate => write!(formatter, "multi-outcome experiment candidate is invalid"),
            Self::DuplicateOutcome => write!(formatter, "multi-outcome candidate contains a duplicate outcome ID"),
            Self::InvalidLikelihoodModel => write!(formatter, "categorical outcome probabilities must be positive and sum to one under both hypothesis states"),
            Self::InvalidPolicy => write!(formatter, "multi-outcome selection policy is invalid"),
            Self::InvalidHypothesis => write!(formatter, "multi-outcome target hypothesis is invalid"),
            Self::DuplicateCandidate => write!(formatter, "multi-outcome experiment ID is duplicated"),
            Self::NumericalOverflow => write!(formatter, "multi-outcome information gain or likelihood calculation overflowed"),
            Self::InvalidConfiguration => write!(formatter, "multi-outcome execution configuration is invalid"),
            Self::ArtifactReferenceAlreadyExists => write!(formatter, "hypothesis artifact reference already exists; use a fresh immutable reference"),
            Self::HypothesisNotFound => write!(formatter, "target hypothesis was not found"),
            Self::EvidenceAlreadyRecorded => write!(formatter, "execution ID is already used as evidence for this hypothesis"),
            Self::EvidenceDatasetReused => write!(formatter, "evidence dataset was already used for this hypothesis"),
            Self::NoWorthwhileExperiment => write!(formatter, "no eligible experiment has positive risk-adjusted information value"),
            Self::CandidateNotFound => write!(formatter, "selected multi-outcome candidate was not found"),
            Self::InvalidActionMapping => write!(formatter, "action mappings contain an empty or duplicate experiment ID"),
            Self::MissingActionMapping => write!(formatter, "selected experiment has no caller-supplied action mapping"),
            Self::NoExecutedAction => write!(formatter, "runtime returned no executed action"),
            Self::ExperimentIncomplete => write!(formatter, "environment did not complete the selected experiment action"),
            Self::Selection(message) => write!(formatter, "multi-outcome selection failed: {message}"),
            Self::Runtime(error) => write!(formatter, "multi-outcome runtime failed: {error}"),
            Self::Reasoning(error) => write!(formatter, "multi-outcome evidence update failed: {error}"),
        }
    }
}

impl From<ReasoningError> for MultiOutcomeExperimentError {
    fn from(error: ReasoningError) -> Self {
        Self::Reasoning(error)
    }
}

impl std::error::Error for MultiOutcomeExperimentError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::{
        ActionAuthorizationPolicy, ActionAuthorizer, ActionDescriptor, ActionRisk,
    };
    use crate::environment::{
        ActionOutcome, EnvironmentDescriptor, EnvironmentError, ObservationFrame,
    };
    use crate::learning::TransitionSample;
    use crate::planning::PlanningConfig;
    use crate::reasoning::{HypothesisSpec, HypothesisStatus};
    use crate::schema::{FieldSpec, SchemaDefinition, ValueKind};
    use crate::world_model::{ActionDeltaModel, PredictiveModel};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

    fn path(kind: &str) -> std::path::PathBuf {
        let id = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "5413-multi-outcome-{}-{kind}-{id}.bin",
            std::process::id()
        ))
    }

    fn candidate() -> MultiOutcomeExperimentCandidate {
        MultiOutcomeExperimentCandidate {
            id: "probe-advance".to_owned(),
            specification: DataValue::Text("apply one reversible advance action".to_owned()),
            outcomes: vec![
                OutcomeLikelihood {
                    outcome_id: "increase".to_owned(),
                    probability_if_true: 0.9,
                    probability_if_false: 0.1,
                },
                OutcomeLikelihood {
                    outcome_id: "unchanged".to_owned(),
                    probability_if_true: 0.1,
                    probability_if_false: 0.9,
                },
            ],
            resource_cost: 1.0,
            risk: 0.01,
            irreversible: false,
        }
    }

    #[test]
    fn categorical_information_gain_distinguishes_informative_and_uninformative_experiments() {
        let hypothesis = HypothesisRecord {
            spec: crate::reasoning::HypothesisSpec {
                id: "increase".to_owned(),
                claim: DataValue::Text("advance increases the state".to_owned()),
                description: "advance changes state".to_owned(),
                prior_probability: 0.5,
                source_dataset_id: None,
            },
            evidence: Vec::new(),
            status: HypothesisStatus::Candidate,
            posterior_probability: 0.5,
        };
        let informative = candidate();
        let uninformative = MultiOutcomeExperimentCandidate {
            id: "unrelated-probe".to_owned(),
            specification: DataValue::Null,
            outcomes: vec![
                OutcomeLikelihood {
                    outcome_id: "one".to_owned(),
                    probability_if_true: 0.5,
                    probability_if_false: 0.5,
                },
                OutcomeLikelihood {
                    outcome_id: "two".to_owned(),
                    probability_if_true: 0.5,
                    probability_if_false: 0.5,
                },
            ],
            resource_cost: 1.0,
            risk: 0.01,
            irreversible: false,
        };
        let ranked = rank_multi_outcome_experiments(
            &hypothesis,
            &[uninformative, informative],
            MultiOutcomeSelectionPolicy {
                maximum_resource_cost: 5.0,
                maximum_risk: 0.1,
                resource_cost_weight: 0.0,
                risk_weight: 0.0,
                allow_irreversible: false,
            },
        )
        .expect("rank");
        assert_eq!(ranked[0].experiment_id, "probe-advance");
        assert!(ranked[0].expected_information_gain > 0.0);
        assert_eq!(ranked[1].expected_information_gain, 0.0);
    }

    struct CounterEnvironment {
        descriptor: EnvironmentDescriptor,
        position: f64,
        sequence: u64,
        executions: usize,
    }

    impl CounterEnvironment {
        fn new() -> Self {
            Self {
                descriptor: EnvironmentDescriptor {
                    id: "multi-outcome-counter".to_owned(),
                    version: "v1".to_owned(),
                    observation_schemas: vec![SchemaDefinition {
                        id: "state".to_owned(),
                        version: 1,
                        fields: vec![FieldSpec {
                            name: "position".to_owned(),
                            kind: ValueKind::Number,
                            required: true,
                        }],
                        allow_additional_fields: false,
                    }],
                    actions: vec![ActionDescriptor {
                        id: "advance".to_owned(),
                        arguments: SchemaDefinition {
                            id: "empty".to_owned(),
                            version: 1,
                            fields: Vec::new(),
                            allow_additional_fields: false,
                        },
                        risk: ActionRisk::Reversible,
                    }],
                    supports_reset: false,
                },
                position: 0.0,
                sequence: 0,
                executions: 0,
            }
        }

        fn frame(&mut self) -> ObservationFrame {
            let frame = ObservationFrame {
                environment_id: "multi-outcome-counter".to_owned(),
                session_id: "multi-outcome-session".to_owned(),
                episode_id: "multi-outcome-episode".to_owned(),
                sequence: self.sequence,
                observed_at_millis: self.sequence,
                schema_id: "state".to_owned(),
                schema_version: 1,
                payload: DataValue::object([(
                    "position".to_owned(),
                    DataValue::Number(self.position),
                )]),
            };
            self.sequence += 1;
            frame
        }
    }

    impl EnvironmentAdapter for CounterEnvironment {
        fn descriptor(&self) -> &EnvironmentDescriptor {
            &self.descriptor
        }

        fn observe(&mut self) -> Result<ObservationFrame, EnvironmentError> {
            Ok(self.frame())
        }

        fn execute(
            &mut self,
            _action: crate::action::AuthorizedAction,
        ) -> Result<ActionOutcome, EnvironmentError> {
            self.position += 1.0;
            self.executions += 1;
            Ok(ActionOutcome {
                action_id: "advance".to_owned(),
                completed: true,
                observations: Vec::new(),
                feedback: DataValue::Null,
            })
        }
    }

    fn active_model() -> EnsembleWorldModel {
        let mut model = ActionDeltaModel::new("multi-outcome-model", 1).expect("model");
        model
            .fit(
                "training",
                &[
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(0.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(1.0))]),
                    },
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(2.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(3.0))]),
                    },
                ],
            )
            .expect("fit");
        EnsembleWorldModel::new(vec![Box::new(model) as Box<dyn PredictiveModel>])
            .expect("ensemble")
    }

    #[test]
    fn executes_selected_intervention_and_persists_categorical_evidence() {
        let journal_path = path("journal");
        let artifact_path = path("artifacts");
        let mut journal = ExperienceJournal::open(&journal_path).expect("journal");
        let mut artifacts = ModelArtifactStore::open(&artifact_path).expect("artifacts");
        let mut adapter = CounterEnvironment::new();
        let model = active_model();
        let mut hypotheses = HypothesisRegistry::default();
        let hypothesis_policy = HypothesisPolicy {
            minimum_evidence_count: 1,
            support_probability: 0.8,
            refutation_probability: 0.2,
        };
        hypotheses
            .insert(
                HypothesisSpec {
                    id: "advance-increases-position".to_owned(),
                    claim: DataValue::Text("advance increases position".to_owned()),
                    description: "advance increases position".to_owned(),
                    prior_probability: 0.5,
                    source_dataset_id: None,
                },
                hypothesis_policy,
            )
            .expect("hypothesis");
        let request = MultiOutcomeExperimentRequest {
            hypothesis_id: "advance-increases-position",
            candidates: &[candidate()],
            action_mappings: &[MultiOutcomeActionMapping {
                experiment_id: "probe-advance".to_owned(),
                action: ActionProposal {
                    action_id: "advance".to_owned(),
                    arguments: DataValue::object(std::iter::empty()),
                },
            }],
            selection_policy: MultiOutcomeSelectionPolicy {
                maximum_resource_cost: 5.0,
                maximum_risk: 0.1,
                resource_cost_weight: 0.0,
                risk_weight: 0.0,
                allow_irreversible: false,
            },
            hypothesis_policy,
            config: MultiOutcomeExecutionConfig {
                runtime: RuntimeConfig {
                    execution_id: "multi-outcome-run-1".to_owned(),
                    episode_id: "multi-outcome-episode".to_owned(),
                    maximum_steps: 1,
                    authorizer: ActionAuthorizer::new(ActionAuthorizationPolicy::new(
                        ActionRisk::Reversible,
                    )),
                    planning: PlanningConfig {
                        horizon: 1,
                        beam_width: 1,
                        uncertainty_penalty: 0.0,
                        uncalibrated_prediction_penalty: 0.0,
                    },
                },
                evidence_dataset_id: "multi-outcome-evidence-1".to_owned(),
                evidence_rationale: "categorical outcome observed after a reversible intervention"
                    .to_owned(),
                hypothesis_registry_artifact_ref: "multi-outcome-hypotheses-v1".to_owned(),
            },
        };
        let report = run_multi_outcome_experiment(
            MultiOutcomeExperimentContext {
                adapter: &mut adapter,
                model: &model,
                hypotheses: &mut hypotheses,
                journal: &mut journal,
                artifact_store: &mut artifacts,
            },
            request,
            MultiOutcomeExperimentCallbacks {
                utility: |state: &DataValue| -> f64 {
                    state
                        .get("position")
                        .and_then(DataValue::as_f64)
                        .unwrap_or(0.0)
                },
                classify_outcome: |state: &DataValue| -> Result<String, String> {
                    if state
                        .get("position")
                        .and_then(DataValue::as_f64)
                        .unwrap_or(0.0)
                        > 0.0
                    {
                        Ok("increase".to_owned())
                    } else {
                        Ok("unchanged".to_owned())
                    }
                },
            },
        )
        .expect("experiment");
        assert_eq!(report.selected.experiment_id, "probe-advance");
        assert_eq!(report.runtime.steps.len(), 1);
        assert!(matches!(
            report.evidence_commit,
            MultiOutcomeEvidenceCommitOutcome::Persisted { outcome_id, .. } if outcome_id == "increase"
        ));
        let restored = artifacts
            .load_hypothesis_registry("multi-outcome-hypotheses-v1", hypothesis_policy)
            .expect("restore hypothesis");
        assert_eq!(restored, hypotheses);
        drop(artifacts);
        drop(journal);
        std::fs::remove_file(journal_path).expect("journal cleanup");
        std::fs::remove_file(artifact_path).expect("artifact cleanup");
    }

    #[test]
    fn unknown_outcome_preserves_runtime_without_fabricating_evidence() {
        let journal_path = path("unknown-journal");
        let artifact_path = path("unknown-artifacts");
        let mut journal = ExperienceJournal::open(&journal_path).expect("journal");
        let mut artifacts = ModelArtifactStore::open(&artifact_path).expect("artifacts");
        let mut adapter = CounterEnvironment::new();
        let mut hypotheses = HypothesisRegistry::default();
        let hypothesis_policy = HypothesisPolicy {
            minimum_evidence_count: 1,
            support_probability: 0.8,
            refutation_probability: 0.2,
        };
        hypotheses
            .insert(
                HypothesisSpec {
                    id: "unknown-outcome-hypothesis".to_owned(),
                    claim: DataValue::Bool(true),
                    description: "test".to_owned(),
                    prior_probability: 0.5,
                    source_dataset_id: None,
                },
                hypothesis_policy,
            )
            .expect("hypothesis");
        let candidate = candidate();
        let request = MultiOutcomeExperimentRequest {
            hypothesis_id: "unknown-outcome-hypothesis",
            candidates: &[candidate],
            action_mappings: &[MultiOutcomeActionMapping {
                experiment_id: "probe-advance".to_owned(),
                action: ActionProposal {
                    action_id: "advance".to_owned(),
                    arguments: DataValue::object(std::iter::empty()),
                },
            }],
            selection_policy: MultiOutcomeSelectionPolicy {
                maximum_resource_cost: 5.0,
                maximum_risk: 0.1,
                resource_cost_weight: 0.0,
                risk_weight: 0.0,
                allow_irreversible: false,
            },
            hypothesis_policy,
            config: MultiOutcomeExecutionConfig {
                runtime: RuntimeConfig {
                    execution_id: "multi-outcome-run-unknown".to_owned(),
                    episode_id: "multi-outcome-episode".to_owned(),
                    maximum_steps: 1,
                    authorizer: ActionAuthorizer::new(ActionAuthorizationPolicy::new(
                        ActionRisk::Reversible,
                    )),
                    planning: PlanningConfig {
                        horizon: 1,
                        beam_width: 1,
                        uncertainty_penalty: 0.0,
                        uncalibrated_prediction_penalty: 0.0,
                    },
                },
                evidence_dataset_id: "multi-outcome-unknown-evidence".to_owned(),
                evidence_rationale: "test".to_owned(),
                hypothesis_registry_artifact_ref: "multi-outcome-unknown-hypotheses".to_owned(),
            },
        };
        let report = run_multi_outcome_experiment(
            MultiOutcomeExperimentContext {
                adapter: &mut adapter,
                model: &active_model(),
                hypotheses: &mut hypotheses,
                journal: &mut journal,
                artifact_store: &mut artifacts,
            },
            request,
            MultiOutcomeExperimentCallbacks {
                utility: |_: &DataValue| 0.0,
                classify_outcome: |_: &DataValue| Ok("unmodeled".to_owned()),
            },
        )
        .expect("experiment");
        assert_eq!(report.runtime.steps.len(), 1);
        assert!(matches!(
            report.evidence_commit,
            MultiOutcomeEvidenceCommitOutcome::UnknownObservedOutcome { outcome_id } if outcome_id == "unmodeled"
        ));
        assert!(hypotheses
            .get("unknown-outcome-hypothesis")
            .unwrap()
            .evidence
            .is_empty());
        drop(artifacts);
        drop(journal);
        std::fs::remove_file(journal_path).expect("journal cleanup");
        std::fs::remove_file(artifact_path).expect("artifact cleanup");
    }
}
}

// ---- module: planning ----
pub mod planning {
use crate::action::{ActionAuthorizer, ActionProposal};
use crate::environment::EnvironmentDescriptor;
use crate::value::DataValue;
use crate::world_model::{EnsembleWorldModel, WorldModelError};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanningConfig {
    pub horizon: usize,
    pub beam_width: usize,
    pub uncertainty_penalty: f64,
    /// Additional penalty for a prediction whose uncertainty is not calibrated.
    pub uncalibrated_prediction_penalty: f64,
}

impl Default for PlanningConfig {
    fn default() -> Self {
        Self {
            horizon: 3,
            beam_width: 8,
            uncertainty_penalty: 1.0,
            uncalibrated_prediction_penalty: 1.0,
        }
    }
}

impl PlanningConfig {
    pub fn validate(&self) -> Result<(), PlanningError> {
        if self.horizon == 0
            || self.beam_width == 0
            || !self.uncertainty_penalty.is_finite()
            || self.uncertainty_penalty < 0.0
            || !self.uncalibrated_prediction_penalty.is_finite()
            || self.uncalibrated_prediction_penalty < 0.0
        {
            return Err(PlanningError::InvalidConfiguration);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlanStep {
    pub action: ActionProposal,
    pub predicted_state: DataValue,
    pub prediction_uncertainty: f64,
    pub uncertainty_calibrated: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub steps: Vec<PlanStep>,
    pub expected_utility: f64,
    pub total_uncertainty: f64,
    pub objective_score: f64,
    pub expanded_nodes: u64,
    pub rejected_actions: u64,
}

#[derive(Clone)]
struct BeamNode {
    state: DataValue,
    steps: Vec<PlanStep>,
    cumulative_utility: f64,
    cumulative_uncertainty: f64,
}

impl BeamNode {
    fn score(&self, config: PlanningConfig) -> f64 {
        self.cumulative_utility - config.uncertainty_penalty * self.cumulative_uncertainty
    }
}

/// Performs bounded beam search against the learned ensemble.
///
/// The returned proposals are not execution capabilities. The caller must authorize
/// the selected action again immediately before execution; the environment remains
/// the final authority on current state, permissions, and action validity.
pub fn plan<F>(
    environment: &EnvironmentDescriptor,
    authorizer: ActionAuthorizer,
    model: &EnsembleWorldModel,
    current_state: &DataValue,
    candidate_actions: &[ActionProposal],
    config: PlanningConfig,
    utility: F,
) -> Result<Plan, PlanningError>
where
    F: Fn(&DataValue) -> f64,
{
    config.validate()?;
    environment
        .validate()
        .map_err(|error| PlanningError::InvalidEnvironment(error.to_string()))?;
    if candidate_actions.is_empty() {
        return Err(PlanningError::NoCandidateActions);
    }
    current_state
        .validate_finite()
        .map_err(|_| PlanningError::InvalidState)?;

    let mut frontier = vec![BeamNode {
        state: current_state.clone(),
        steps: Vec::new(),
        cumulative_utility: 0.0,
        cumulative_uncertainty: 0.0,
    }];
    let mut expanded_nodes = 0u64;
    let mut rejected_actions = 0u64;

    for _ in 0..config.horizon {
        let mut expanded = Vec::new();
        for node in &frontier {
            for candidate in candidate_actions {
                if authorizer
                    .authorize(environment, candidate.clone())
                    .is_err()
                {
                    rejected_actions = rejected_actions
                        .checked_add(1)
                        .ok_or(PlanningError::CounterOverflow)?;
                    continue;
                }

                let prediction = model
                    .predict(&candidate.action_id, &node.state)
                    .map_err(PlanningError::WorldModel)?;
                if prediction.fields.is_empty() {
                    continue;
                }

                let mut predicted_state = match &node.state {
                    DataValue::Object(fields) => fields.clone(),
                    _ => return Err(PlanningError::InvalidState),
                };
                let mut squared_uncertainty = 0.0;
                let mut estimate_count = 0usize;
                let mut calibrated = true;
                for (field, estimate) in &prediction.fields {
                    if !estimate.mean.is_finite() {
                        return Err(PlanningError::InvalidPrediction);
                    }
                    predicted_state.insert(field.clone(), DataValue::Number(estimate.mean));
                    let std_dev = estimate.total_std_dev();
                    if !std_dev.is_finite() {
                        return Err(PlanningError::InvalidPrediction);
                    }
                    squared_uncertainty += std_dev * std_dev;
                    estimate_count += 1;
                    calibrated &= estimate.uncertainty_calibrated;
                }
                if estimate_count == 0 {
                    continue;
                }
                let mut prediction_uncertainty =
                    (squared_uncertainty / estimate_count as f64).sqrt();
                if !calibrated {
                    prediction_uncertainty += config.uncalibrated_prediction_penalty;
                }

                let predicted_state = DataValue::Object(predicted_state);
                let step_utility = utility(&predicted_state);
                if !step_utility.is_finite() {
                    return Err(PlanningError::NonFiniteUtility);
                }

                let mut steps = node.steps.clone();
                steps.push(PlanStep {
                    action: candidate.clone(),
                    predicted_state: predicted_state.clone(),
                    prediction_uncertainty,
                    uncertainty_calibrated: calibrated,
                });
                expanded_nodes = expanded_nodes
                    .checked_add(1)
                    .ok_or(PlanningError::CounterOverflow)?;
                expanded.push(BeamNode {
                    state: predicted_state,
                    steps,
                    cumulative_utility: node.cumulative_utility + step_utility,
                    cumulative_uncertainty: node.cumulative_uncertainty + prediction_uncertainty,
                });
            }
        }

        if expanded.is_empty() {
            return Err(PlanningError::NoFeasiblePlan);
        }
        expanded.sort_by(|left, right| {
            right
                .score(config)
                .total_cmp(&left.score(config))
                .then_with(|| last_action_id(left).cmp(last_action_id(right)))
        });
        expanded.truncate(config.beam_width);
        frontier = expanded;
    }

    let best = frontier
        .into_iter()
        .next()
        .ok_or(PlanningError::NoFeasiblePlan)?;
    Ok(Plan {
        objective_score: best.score(config),
        steps: best.steps,
        expected_utility: best.cumulative_utility,
        total_uncertainty: best.cumulative_uncertainty,
        expanded_nodes,
        rejected_actions,
    })
}

fn last_action_id(node: &BeamNode) -> &str {
    node.steps
        .last()
        .map(|step| step.action.action_id.as_str())
        .unwrap_or("")
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanningError {
    InvalidConfiguration,
    InvalidEnvironment(String),
    InvalidState,
    InvalidPrediction,
    NonFiniteUtility,
    NoCandidateActions,
    NoFeasiblePlan,
    CounterOverflow,
    WorldModel(WorldModelError),
}

impl std::fmt::Display for PlanningError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfiguration => write!(formatter, "planning configuration is invalid"),
            Self::InvalidEnvironment(message) => {
                write!(formatter, "invalid environment: {message}")
            }
            Self::InvalidState => write!(formatter, "planning state must be a finite object"),
            Self::InvalidPrediction => {
                write!(formatter, "world model returned an invalid prediction")
            }
            Self::NonFiniteUtility => {
                write!(formatter, "utility function returned a non-finite score")
            }
            Self::NoCandidateActions => {
                write!(formatter, "at least one candidate action is required")
            }
            Self::NoFeasiblePlan => write!(formatter, "no feasible model-supported plan was found"),
            Self::CounterOverflow => write!(formatter, "planning counter is exhausted"),
            Self::WorldModel(error) => write!(formatter, "world-model prediction failed: {error}"),
        }
    }
}

impl std::error::Error for PlanningError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::{ActionAuthorizationPolicy, ActionDescriptor, ActionRisk};
    use crate::learning::TransitionSample;
    use crate::schema::SchemaDefinition;
    use crate::world_model::{ActionDeltaModel, EnsembleWorldModel, PredictiveModel};

    fn environment() -> EnvironmentDescriptor {
        EnvironmentDescriptor {
            id: "world".to_owned(),
            version: "1".to_owned(),
            observation_schemas: Vec::new(),
            actions: vec![
                ActionDescriptor {
                    id: "advance".to_owned(),
                    arguments: SchemaDefinition {
                        id: "empty".to_owned(),
                        version: 1,
                        fields: Vec::new(),
                        allow_additional_fields: false,
                    },
                    risk: ActionRisk::Reversible,
                },
                ActionDescriptor {
                    id: "danger".to_owned(),
                    arguments: SchemaDefinition {
                        id: "empty-danger".to_owned(),
                        version: 1,
                        fields: Vec::new(),
                        allow_additional_fields: false,
                    },
                    risk: ActionRisk::Irreversible,
                },
            ],
            supports_reset: false,
        }
    }

    #[test]
    fn beam_search_uses_model_predictions_and_filters_unsafe_actions() {
        let mut first = ActionDeltaModel::new("delta-a", 1).expect("model");
        first
            .fit(
                "train-a",
                &[
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(0.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(2.0))]),
                    },
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(2.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(4.0))]),
                    },
                ],
            )
            .expect("fit");
        let model = EnsembleWorldModel::new(vec![Box::new(first)]).expect("ensemble");
        let environment = environment();
        let plan = plan(
            &environment,
            ActionAuthorizer::new(ActionAuthorizationPolicy::new(ActionRisk::Reversible)),
            &model,
            &DataValue::object([("position".to_owned(), DataValue::Number(0.0))]),
            &[
                ActionProposal {
                    action_id: "advance".to_owned(),
                    arguments: DataValue::object(std::iter::empty()),
                },
                ActionProposal {
                    action_id: "danger".to_owned(),
                    arguments: DataValue::object(std::iter::empty()),
                },
            ],
            PlanningConfig {
                horizon: 2,
                beam_width: 2,
                uncertainty_penalty: 0.0,
                uncalibrated_prediction_penalty: 0.0,
            },
            |state| {
                state
                    .get("position")
                    .and_then(DataValue::as_f64)
                    .unwrap_or(0.0)
            },
        )
        .expect("plan");

        assert_eq!(plan.steps.len(), 2);
        assert_eq!(plan.steps[0].action.action_id, "advance");
        assert_eq!(plan.steps[1].action.action_id, "advance");
        assert_eq!(
            plan.steps[1]
                .predicted_state
                .get("position")
                .and_then(DataValue::as_f64),
            Some(4.0)
        );
        assert!(plan.rejected_actions > 0);
    }

    #[test]
    fn rejects_zero_horizon() {
        assert_eq!(
            PlanningConfig {
                horizon: 0,
                ..PlanningConfig::default()
            }
            .validate(),
            Err(PlanningError::InvalidConfiguration)
        );
    }
}
}

// ---- module: reasoning ----
pub mod reasoning {
//! Evidence-backed hypotheses with explicit, auditable belief updates.
//!
//! Evidence contributes caller-supplied log Bayes factors. Combining factors
//! assumes conditional independence given the hypothesis; this crate does not
//! discover causal effects or verify that evidence is independent.

use crate::value::DataValue;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HypothesisPolicy {
    pub minimum_evidence_count: usize,
    pub support_probability: f64,
    pub refutation_probability: f64,
}

impl Default for HypothesisPolicy {
    fn default() -> Self {
        Self {
            minimum_evidence_count: 2,
            support_probability: 0.95,
            refutation_probability: 0.05,
        }
    }
}

impl HypothesisPolicy {
    pub fn validate(&self) -> Result<(), ReasoningError> {
        if self.minimum_evidence_count == 0
            || !self.support_probability.is_finite()
            || !self.refutation_probability.is_finite()
            || self.refutation_probability <= 0.0
            || self.support_probability >= 1.0
            || self.refutation_probability >= self.support_probability
        {
            return Err(ReasoningError::InvalidPolicy);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HypothesisSpec {
    pub id: String,
    /// A typed, domain-independent claim. Interpretation belongs to the caller.
    pub claim: DataValue,
    pub description: String,
    pub prior_probability: f64,
    pub source_dataset_id: Option<String>,
}

impl HypothesisSpec {
    pub fn validate(&self) -> Result<(), ReasoningError> {
        if self.id.trim().is_empty()
            || self.description.trim().is_empty()
            || !self.prior_probability.is_finite()
            || self.prior_probability <= 0.0
            || self.prior_probability >= 1.0
            || self
                .source_dataset_id
                .as_ref()
                .is_some_and(|id| id.trim().is_empty())
        {
            return Err(ReasoningError::InvalidHypothesis);
        }
        self.claim
            .validate_finite()
            .map_err(|_| ReasoningError::InvalidHypothesis)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EvidenceRecord {
    pub evidence_ref: String,
    pub dataset_id: String,
    pub log_likelihood_ratio: f64,
    pub rationale: String,
}

impl EvidenceRecord {
    pub fn validate(&self) -> Result<(), ReasoningError> {
        if self.evidence_ref.trim().is_empty()
            || self.dataset_id.trim().is_empty()
            || self.rationale.trim().is_empty()
            || !self.log_likelihood_ratio.is_finite()
        {
            return Err(ReasoningError::InvalidEvidence);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HypothesisStatus {
    Candidate,
    Supported,
    Refuted,
    Inconclusive,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HypothesisRecord {
    pub spec: HypothesisSpec,
    pub evidence: Vec<EvidenceRecord>,
    pub status: HypothesisStatus,
    pub posterior_probability: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct HypothesisRegistry {
    records: BTreeMap<String, HypothesisRecord>,
}

impl HypothesisRegistry {
    pub fn insert(
        &mut self,
        spec: HypothesisSpec,
        policy: HypothesisPolicy,
    ) -> Result<(), ReasoningError> {
        spec.validate()?;
        policy.validate()?;
        if self.records.contains_key(&spec.id) {
            return Err(ReasoningError::DuplicateHypothesis);
        }
        let posterior_probability = spec.prior_probability;
        let record = HypothesisRecord {
            spec,
            evidence: Vec::new(),
            status: HypothesisStatus::Candidate,
            posterior_probability,
        };
        self.records.insert(record.spec.id.clone(), record);
        Ok(())
    }

    /// Adds one unique evidence item and recomputes the posterior and status.
    ///
    /// Evidence is combined in log-odds space. Callers must avoid double-counting
    /// dependent observations or evidence already represented by the prior.
    pub fn add_evidence(
        &mut self,
        hypothesis_id: &str,
        evidence: EvidenceRecord,
        policy: HypothesisPolicy,
    ) -> Result<&HypothesisRecord, ReasoningError> {
        policy.validate()?;
        evidence.validate()?;
        let record = self
            .records
            .get_mut(hypothesis_id)
            .ok_or(ReasoningError::HypothesisNotFound)?;
        if record
            .evidence
            .iter()
            .any(|existing| existing.evidence_ref == evidence.evidence_ref)
        {
            return Err(ReasoningError::DuplicateEvidence);
        }
        if record
            .evidence
            .iter()
            .any(|existing| existing.dataset_id == evidence.dataset_id)
        {
            return Err(ReasoningError::DuplicateEvidenceDataset);
        }
        if record.spec.source_dataset_id.as_deref() == Some(evidence.dataset_id.as_str()) {
            return Err(ReasoningError::EvidenceReusesSourceDataset);
        }

        let prior_log_odds = logit(record.spec.prior_probability);
        let evidence_log_ratio: f64 = record
            .evidence
            .iter()
            .map(|item| item.log_likelihood_ratio)
            .sum::<f64>()
            + evidence.log_likelihood_ratio;
        let posterior_log_odds = prior_log_odds + evidence_log_ratio;
        if !posterior_log_odds.is_finite() {
            return Err(ReasoningError::NumericalOverflow);
        }
        let posterior_probability = logistic(posterior_log_odds);

        record.evidence.push(evidence);
        record.posterior_probability = posterior_probability;
        record.status = classify(posterior_probability, record.evidence.len(), policy);
        Ok(record)
    }

    pub fn get(&self, id: &str) -> Option<&HypothesisRecord> {
        self.records.get(id)
    }

    pub fn iter(&self) -> impl Iterator<Item = &HypothesisRecord> {
        self.records.values()
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn to_artifact_value(&self) -> DataValue {
        DataValue::object([
            ("artifact_version".to_owned(), DataValue::Integer(1)),
            (
                "hypotheses".to_owned(),
                DataValue::Sequence(self.records.values().map(record_to_value).collect()),
            ),
        ])
    }

    pub fn from_artifact_value(
        value: &DataValue,
        policy: HypothesisPolicy,
    ) -> Result<Self, ReasoningError> {
        policy.validate()?;
        let fields = value
            .as_object()
            .ok_or(ReasoningError::InvalidSerializedState)?;
        if fields.len() != 2 || fields.get("artifact_version") != Some(&DataValue::Integer(1)) {
            return Err(ReasoningError::InvalidSerializedState);
        }
        let hypotheses = match fields.get("hypotheses") {
            Some(DataValue::Sequence(values)) => values,
            _ => return Err(ReasoningError::InvalidSerializedState),
        };
        let mut records = BTreeMap::new();
        for value in hypotheses {
            let record = record_from_value(value, policy)?;
            if records.insert(record.spec.id.clone(), record).is_some() {
                return Err(ReasoningError::InvalidSerializedState);
            }
        }
        Ok(Self { records })
    }
}

fn classify(probability: f64, evidence_count: usize, policy: HypothesisPolicy) -> HypothesisStatus {
    if evidence_count == 0 {
        HypothesisStatus::Candidate
    } else if evidence_count < policy.minimum_evidence_count {
        HypothesisStatus::Inconclusive
    } else if probability >= policy.support_probability {
        HypothesisStatus::Supported
    } else if probability <= policy.refutation_probability {
        HypothesisStatus::Refuted
    } else {
        HypothesisStatus::Inconclusive
    }
}

fn logit(probability: f64) -> f64 {
    (probability / (1.0 - probability)).ln()
}

fn logistic(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

fn record_to_value(record: &HypothesisRecord) -> DataValue {
    let source_dataset = record
        .spec
        .source_dataset_id
        .as_ref()
        .map(|value| DataValue::Text(value.clone()))
        .unwrap_or(DataValue::Null);
    let evidence = DataValue::Sequence(
        record
            .evidence
            .iter()
            .map(|item| {
                DataValue::object([
                    (
                        "evidence_ref".to_owned(),
                        DataValue::Text(item.evidence_ref.clone()),
                    ),
                    (
                        "dataset_id".to_owned(),
                        DataValue::Text(item.dataset_id.clone()),
                    ),
                    (
                        "log_likelihood_ratio".to_owned(),
                        DataValue::Number(item.log_likelihood_ratio),
                    ),
                    (
                        "rationale".to_owned(),
                        DataValue::Text(item.rationale.clone()),
                    ),
                ])
            })
            .collect(),
    );
    DataValue::object([
        ("id".to_owned(), DataValue::Text(record.spec.id.clone())),
        ("claim".to_owned(), record.spec.claim.clone()),
        (
            "description".to_owned(),
            DataValue::Text(record.spec.description.clone()),
        ),
        (
            "prior_probability".to_owned(),
            DataValue::Number(record.spec.prior_probability),
        ),
        ("source_dataset_id".to_owned(), source_dataset),
        ("evidence".to_owned(), evidence),
        (
            "posterior_probability".to_owned(),
            DataValue::Number(record.posterior_probability),
        ),
        (
            "status".to_owned(),
            DataValue::Text(status_name(record.status).to_owned()),
        ),
    ])
}

fn status_name(status: HypothesisStatus) -> &'static str {
    match status {
        HypothesisStatus::Candidate => "candidate",
        HypothesisStatus::Supported => "supported",
        HypothesisStatus::Refuted => "refuted",
        HypothesisStatus::Inconclusive => "inconclusive",
    }
}

fn text_field(fields: &BTreeMap<String, DataValue>, name: &str) -> Result<String, ReasoningError> {
    match fields.get(name) {
        Some(DataValue::Text(value)) => Ok(value.clone()),
        _ => Err(ReasoningError::InvalidSerializedState),
    }
}

fn numeric_field(fields: &BTreeMap<String, DataValue>, name: &str) -> Result<f64, ReasoningError> {
    fields
        .get(name)
        .and_then(DataValue::as_f64)
        .filter(|value| value.is_finite())
        .ok_or(ReasoningError::InvalidSerializedState)
}

fn record_from_value(
    value: &DataValue,
    policy: HypothesisPolicy,
) -> Result<HypothesisRecord, ReasoningError> {
    let fields = value
        .as_object()
        .ok_or(ReasoningError::InvalidSerializedState)?;
    if fields.len() != 8 {
        return Err(ReasoningError::InvalidSerializedState);
    }
    let id = text_field(fields, "id")?;
    let claim = fields
        .get("claim")
        .cloned()
        .ok_or(ReasoningError::InvalidSerializedState)?;
    let description = text_field(fields, "description")?;
    let prior_probability = numeric_field(fields, "prior_probability")?;
    let source_dataset_id = match fields.get("source_dataset_id") {
        Some(DataValue::Null) => None,
        Some(DataValue::Text(value)) if !value.trim().is_empty() => Some(value.clone()),
        _ => return Err(ReasoningError::InvalidSerializedState),
    };
    let spec = HypothesisSpec {
        id,
        claim,
        description,
        prior_probability,
        source_dataset_id,
    };
    spec.validate()?;

    let evidence_values = match fields.get("evidence") {
        Some(DataValue::Sequence(values)) => values,
        _ => return Err(ReasoningError::InvalidSerializedState),
    };
    let mut evidence = Vec::with_capacity(evidence_values.len());
    let mut seen_refs = BTreeSet::new();
    let mut seen_datasets = BTreeSet::new();
    let mut log_likelihood_sum = 0.0;
    for value in evidence_values {
        let item = value
            .as_object()
            .ok_or(ReasoningError::InvalidSerializedState)?;
        if item.len() != 4 {
            return Err(ReasoningError::InvalidSerializedState);
        }
        let record = EvidenceRecord {
            evidence_ref: text_field(item, "evidence_ref")?,
            dataset_id: text_field(item, "dataset_id")?,
            log_likelihood_ratio: numeric_field(item, "log_likelihood_ratio")?,
            rationale: text_field(item, "rationale")?,
        };
        record.validate()?;
        if !seen_refs.insert(record.evidence_ref.clone())
            || !seen_datasets.insert(record.dataset_id.clone())
            || spec.source_dataset_id.as_deref() == Some(record.dataset_id.as_str())
        {
            return Err(ReasoningError::InvalidSerializedState);
        }
        log_likelihood_sum += record.log_likelihood_ratio;
        evidence.push(record);
    }
    let expected_posterior = logistic(logit(spec.prior_probability) + log_likelihood_sum);
    let posterior_probability = numeric_field(fields, "posterior_probability")?;
    if (expected_posterior - posterior_probability).abs() > 1e-10 {
        return Err(ReasoningError::InvalidSerializedState);
    }
    let status = match text_field(fields, "status")?.as_str() {
        "candidate" => HypothesisStatus::Candidate,
        "supported" => HypothesisStatus::Supported,
        "refuted" => HypothesisStatus::Refuted,
        "inconclusive" => HypothesisStatus::Inconclusive,
        _ => return Err(ReasoningError::InvalidSerializedState),
    };
    if status != classify(posterior_probability, evidence.len(), policy) {
        return Err(ReasoningError::InvalidSerializedState);
    }
    Ok(HypothesisRecord {
        spec,
        evidence,
        status,
        posterior_probability,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReasoningError {
    InvalidPolicy,
    InvalidHypothesis,
    InvalidEvidence,
    DuplicateHypothesis,
    DuplicateEvidence,
    DuplicateEvidenceDataset,
    EvidenceReusesSourceDataset,
    HypothesisNotFound,
    NumericalOverflow,
    InvalidSerializedState,
}

impl std::fmt::Display for ReasoningError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidPolicy => write!(formatter, "hypothesis decision policy is invalid"),
            Self::InvalidHypothesis => write!(formatter, "hypothesis specification is invalid"),
            Self::InvalidEvidence => write!(formatter, "evidence record is invalid"),
            Self::DuplicateHypothesis => write!(formatter, "hypothesis ID already exists"),
            Self::DuplicateEvidence => write!(formatter, "evidence reference was already applied"),
            Self::DuplicateEvidenceDataset => write!(
                formatter,
                "evidence dataset was already used for this hypothesis"
            ),
            Self::EvidenceReusesSourceDataset => {
                write!(formatter, "evidence reuses the hypothesis source dataset")
            }
            Self::HypothesisNotFound => write!(formatter, "hypothesis was not found"),
            Self::NumericalOverflow => write!(formatter, "evidence accumulation overflowed"),
            Self::InvalidSerializedState => {
                write!(formatter, "serialized hypothesis registry is invalid")
            }
        }
    }
}

impl std::error::Error for ReasoningError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy() -> HypothesisPolicy {
        HypothesisPolicy {
            minimum_evidence_count: 2,
            support_probability: 0.9,
            refutation_probability: 0.1,
        }
    }

    fn spec() -> HypothesisSpec {
        HypothesisSpec {
            id: "friction-increases-deceleration".to_owned(),
            claim: DataValue::object([
                (
                    "relation".to_owned(),
                    DataValue::Text("friction -> deceleration".to_owned()),
                ),
                (
                    "direction".to_owned(),
                    DataValue::Text("positive".to_owned()),
                ),
            ]),
            description:
                "Higher friction is associated with greater deceleration in this environment"
                    .to_owned(),
            prior_probability: 0.5,
            source_dataset_id: Some("discovery-set".to_owned()),
        }
    }

    fn evidence(reference: &str, dataset: &str, log_bf: f64) -> EvidenceRecord {
        EvidenceRecord {
            evidence_ref: reference.to_owned(),
            dataset_id: dataset.to_owned(),
            log_likelihood_ratio: log_bf,
            rationale: "Pre-registered comparison outcome".to_owned(),
        }
    }

    #[test]
    fn independent_evidence_updates_posterior_and_decision() {
        let mut registry = HypothesisRegistry::default();
        registry.insert(spec(), policy()).expect("insert");
        let first = registry
            .add_evidence(
                "friction-increases-deceleration",
                evidence("trial-1", "validation-1", 2.0),
                policy(),
            )
            .expect("evidence");
        assert_eq!(first.status, HypothesisStatus::Inconclusive);
        let second = registry
            .add_evidence(
                "friction-increases-deceleration",
                evidence("trial-2", "validation-2", 2.0),
                policy(),
            )
            .expect("second evidence");
        assert_eq!(second.status, HypothesisStatus::Supported);
        assert!(second.posterior_probability > 0.9);
    }

    #[test]
    fn duplicate_or_training_set_evidence_is_rejected() {
        let mut registry = HypothesisRegistry::default();
        registry.insert(spec(), policy()).expect("insert");
        registry
            .add_evidence(
                "friction-increases-deceleration",
                evidence("trial-1", "validation-1", 1.0),
                policy(),
            )
            .expect("first");
        assert_eq!(
            registry.add_evidence(
                "friction-increases-deceleration",
                evidence("trial-1", "validation-2", 1.0),
                policy(),
            ),
            Err(ReasoningError::DuplicateEvidence)
        );
        assert_eq!(
            registry.add_evidence(
                "friction-increases-deceleration",
                evidence("trial-2", "discovery-set", 1.0),
                policy(),
            ),
            Err(ReasoningError::EvidenceReusesSourceDataset)
        );
    }

    #[test]
    fn prevents_double_counting_different_evidence_refs_from_same_dataset() {
        let mut registry = HypothesisRegistry::default();
        registry.insert(spec(), policy()).expect("insert");
        registry
            .add_evidence(
                "friction-increases-deceleration",
                evidence("trial-1", "validation-shared", 1.0),
                policy(),
            )
            .expect("first");
        assert_eq!(
            registry.add_evidence(
                "friction-increases-deceleration",
                evidence("trial-2", "validation-shared", 1.0),
                policy(),
            ),
            Err(ReasoningError::DuplicateEvidenceDataset)
        );
    }

    #[test]
    fn registry_artifact_round_trips_and_rejects_corrupt_posterior() {
        let mut registry = HypothesisRegistry::default();
        registry.insert(spec(), policy()).expect("insert");
        registry
            .add_evidence(
                "friction-increases-deceleration",
                evidence("trial-1", "validation-1", 2.0),
                policy(),
            )
            .expect("evidence");
        let artifact = registry.to_artifact_value();
        let restored =
            HypothesisRegistry::from_artifact_value(&artifact, policy()).expect("restore");
        assert_eq!(restored, registry);

        let corrupt = DataValue::object([
            ("artifact_version".to_owned(), DataValue::Integer(1)),
            ("hypotheses".to_owned(), DataValue::Sequence(Vec::new())),
            ("unexpected".to_owned(), DataValue::Null),
        ]);
        assert_eq!(
            HypothesisRegistry::from_artifact_value(&corrupt, policy()),
            Err(ReasoningError::InvalidSerializedState)
        );
    }
}
}

// ---- module: representation ----
pub mod representation {
use crate::schema::{SchemaDefinition, SchemaDefinitionError};
use crate::value::DataValue;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RepresentationKind {
    Relational,
    Temporal,
    Symbolic,
    Statistical,
    Vector,
    Procedure,
    Custom(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepresentationSpec {
    pub id: String,
    pub version: u64,
    pub kind: RepresentationKind,
    pub schema: SchemaDefinition,
    pub description: String,
    pub training_set_id: String,
    pub evidence_refs: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepresentationStatus {
    Candidate,
    Active,
    Rejected,
    Retired,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvaluationPolicy {
    pub minimum_validation_samples: usize,
    pub minimum_valid_fraction: f64,
}

impl EvaluationPolicy {
    pub fn validate(&self) -> Result<(), RegistryError> {
        if self.minimum_validation_samples == 0
            || !self.minimum_valid_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.minimum_valid_fraction)
        {
            return Err(RegistryError::InvalidEvaluationPolicy);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RepresentationEvaluation {
    pub evaluation_set_id: String,
    pub policy: EvaluationPolicy,
    pub evaluated_samples: usize,
    pub valid_samples: usize,
    pub valid_fraction: f64,
    pub passed: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RepresentationRecord {
    pub spec: RepresentationSpec,
    pub status: RepresentationStatus,
    pub evaluation: Option<RepresentationEvaluation>,
}

#[derive(Clone, Debug, Default)]
pub struct RepresentationRegistry {
    records: std::collections::BTreeMap<(String, u64), RepresentationRecord>,
}

impl RepresentationRegistry {
    pub fn register_candidate(&mut self, spec: RepresentationSpec) -> Result<(), RegistryError> {
        if spec.id.trim().is_empty() {
            return Err(RegistryError::EmptyId);
        }
        if spec.version == 0 {
            return Err(RegistryError::ZeroVersion);
        }
        if spec.training_set_id.trim().is_empty() {
            return Err(RegistryError::EmptyTrainingSetId);
        }
        spec.schema
            .validate_definition()
            .map_err(|_| RegistryError::InvalidSerializedState)?;

        let key = (spec.id.clone(), spec.version);
        if self.records.contains_key(&key) {
            return Err(RegistryError::VersionAlreadyExists {
                id: spec.id,
                version: spec.version,
            });
        }

        self.records.insert(
            key,
            RepresentationRecord {
                spec,
                status: RepresentationStatus::Candidate,
                evaluation: None,
            },
        );
        Ok(())
    }

    pub fn evaluate_candidate(
        &mut self,
        id: &str,
        version: u64,
        evaluation_set_id: impl Into<String>,
        validation_samples: &[DataValue],
        policy: EvaluationPolicy,
    ) -> Result<RepresentationEvaluation, RegistryError> {
        policy.validate()?;
        let evaluation_set_id = evaluation_set_id.into();
        if evaluation_set_id.trim().is_empty() {
            return Err(RegistryError::EmptyEvaluationSetId);
        }

        let key = (id.to_owned(), version);
        let (schema, training_set_id) = {
            let record = self
                .records
                .get(&key)
                .ok_or_else(|| RegistryError::NotFound {
                    id: id.to_owned(),
                    version,
                })?;
            if record.status != RepresentationStatus::Candidate {
                return Err(RegistryError::NotCandidate {
                    id: id.to_owned(),
                    version,
                });
            }
            (
                record.spec.schema.clone(),
                record.spec.training_set_id.clone(),
            )
        };
        if training_set_id == evaluation_set_id {
            return Err(RegistryError::EvaluationSetLeakage);
        }

        let valid_samples = validation_samples
            .iter()
            .filter(|sample| schema.validate(sample).is_ok())
            .count();
        let evaluated_samples = validation_samples.len();
        let valid_fraction = if evaluated_samples == 0 {
            0.0
        } else {
            valid_samples as f64 / evaluated_samples as f64
        };
        let passed = evaluated_samples >= policy.minimum_validation_samples
            && valid_fraction >= policy.minimum_valid_fraction;

        let evaluation = RepresentationEvaluation {
            evaluation_set_id,
            policy,
            evaluated_samples,
            valid_samples,
            valid_fraction,
            passed,
        };
        if let Some(record) = self.records.get_mut(&key) {
            record.evaluation = Some(evaluation.clone());
        }
        Ok(evaluation)
    }

    pub fn promote(&mut self, id: &str, version: u64) -> Result<(), RegistryError> {
        let key = (id.to_owned(), version);
        let target = self
            .records
            .get(&key)
            .ok_or_else(|| RegistryError::NotFound {
                id: id.to_owned(),
                version,
            })?;

        if target.status != RepresentationStatus::Candidate {
            return Err(RegistryError::NotCandidate {
                id: id.to_owned(),
                version,
            });
        }
        match &target.evaluation {
            None => return Err(RegistryError::MissingEvaluation),
            Some(evaluation) if !evaluation.passed => {
                return Err(RegistryError::EvaluationFailed);
            }
            Some(_) => {}
        }

        for ((record_id, _), record) in &mut self.records {
            if record_id == id && record.status == RepresentationStatus::Active {
                record.status = RepresentationStatus::Retired;
            }
        }

        if let Some(record) = self.records.get_mut(&key) {
            record.status = RepresentationStatus::Active;
        }
        Ok(())
    }

    pub fn reject(&mut self, id: &str, version: u64) -> Result<(), RegistryError> {
        let record = self
            .records
            .get_mut(&(id.to_owned(), version))
            .ok_or_else(|| RegistryError::NotFound {
                id: id.to_owned(),
                version,
            })?;

        if record.status != RepresentationStatus::Candidate {
            return Err(RegistryError::NotCandidate {
                id: id.to_owned(),
                version,
            });
        }
        record.status = RepresentationStatus::Rejected;
        Ok(())
    }

    pub fn get(&self, id: &str, version: u64) -> Option<&RepresentationRecord> {
        self.records.get(&(id.to_owned(), version))
    }

    /// Encodes registry records and evaluation evidence into a versioned data value.
    pub fn to_artifact_value(&self) -> DataValue {
        DataValue::object([
            ("artifact_version".to_owned(), DataValue::Integer(1)),
            (
                "records".to_owned(),
                DataValue::Sequence(self.records.values().map(record_to_value).collect()),
            ),
        ])
    }

    /// Restores all registry records while checking lifecycle and evaluation invariants.
    pub fn from_artifact_value(value: &DataValue) -> Result<Self, RegistryError> {
        let fields = value
            .as_object()
            .ok_or(RegistryError::InvalidSerializedState)?;
        if fields.len() != 2 || fields.get("artifact_version") != Some(&DataValue::Integer(1)) {
            return Err(RegistryError::InvalidSerializedState);
        }
        let encoded_records = match fields.get("records") {
            Some(DataValue::Sequence(records)) => records,
            _ => return Err(RegistryError::InvalidSerializedState),
        };

        let mut records = std::collections::BTreeMap::new();
        let mut active_ids = std::collections::BTreeSet::new();
        for encoded in encoded_records {
            let record = record_from_value(encoded)?;
            if record.status == RepresentationStatus::Active
                && !active_ids.insert(record.spec.id.clone())
            {
                return Err(RegistryError::InvalidSerializedState);
            }
            let key = (record.spec.id.clone(), record.spec.version);
            if records.insert(key, record).is_some() {
                return Err(RegistryError::InvalidSerializedState);
            }
        }
        Ok(Self { records })
    }

    pub fn active(&self, id: &str) -> Option<&RepresentationRecord> {
        self.records
            .iter()
            .find(|((record_id, _), record)| {
                record_id == id && record.status == RepresentationStatus::Active
            })
            .map(|(_, record)| record)
    }
}

fn record_to_value(record: &RepresentationRecord) -> DataValue {
    let kind = match &record.spec.kind {
        RepresentationKind::Relational => "relational".to_owned(),
        RepresentationKind::Temporal => "temporal".to_owned(),
        RepresentationKind::Symbolic => "symbolic".to_owned(),
        RepresentationKind::Statistical => "statistical".to_owned(),
        RepresentationKind::Vector => "vector".to_owned(),
        RepresentationKind::Procedure => "procedure".to_owned(),
        RepresentationKind::Custom(value) => format!("custom:{value}"),
    };
    let schema = DataValue::object([
        (
            "id".to_owned(),
            DataValue::Text(record.spec.schema.id.clone()),
        ),
        (
            "version".to_owned(),
            DataValue::Text(record.spec.schema.version.to_string()),
        ),
        (
            "allow_additional_fields".to_owned(),
            DataValue::Bool(record.spec.schema.allow_additional_fields),
        ),
        (
            "fields".to_owned(),
            DataValue::Sequence(
                record
                    .spec
                    .schema
                    .fields
                    .iter()
                    .map(|field| {
                        DataValue::object([
                            ("name".to_owned(), DataValue::Text(field.name.clone())),
                            (
                                "kind".to_owned(),
                                DataValue::Text(value_kind_name(field.kind).to_owned()),
                            ),
                            ("required".to_owned(), DataValue::Bool(field.required)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ]);
    let evaluation = match &record.evaluation {
        None => DataValue::Null,
        Some(value) => DataValue::object([
            (
                "evaluation_set_id".to_owned(),
                DataValue::Text(value.evaluation_set_id.clone()),
            ),
            (
                "minimum_validation_samples".to_owned(),
                DataValue::Text(value.policy.minimum_validation_samples.to_string()),
            ),
            (
                "minimum_valid_fraction".to_owned(),
                DataValue::Number(value.policy.minimum_valid_fraction),
            ),
            (
                "evaluated_samples".to_owned(),
                DataValue::Text(value.evaluated_samples.to_string()),
            ),
            (
                "valid_samples".to_owned(),
                DataValue::Text(value.valid_samples.to_string()),
            ),
            (
                "valid_fraction".to_owned(),
                DataValue::Number(value.valid_fraction),
            ),
            ("passed".to_owned(), DataValue::Bool(value.passed)),
        ]),
    };
    DataValue::object([
        ("id".to_owned(), DataValue::Text(record.spec.id.clone())),
        (
            "version".to_owned(),
            DataValue::Text(record.spec.version.to_string()),
        ),
        ("kind".to_owned(), DataValue::Text(kind)),
        ("schema".to_owned(), schema),
        (
            "description".to_owned(),
            DataValue::Text(record.spec.description.clone()),
        ),
        (
            "training_set_id".to_owned(),
            DataValue::Text(record.spec.training_set_id.clone()),
        ),
        (
            "evidence_refs".to_owned(),
            DataValue::Sequence(
                record
                    .spec
                    .evidence_refs
                    .iter()
                    .cloned()
                    .map(DataValue::Text)
                    .collect(),
            ),
        ),
        (
            "status".to_owned(),
            DataValue::Text(status_name(record.status).to_owned()),
        ),
        ("evaluation".to_owned(), evaluation),
    ])
}

fn status_name(status: RepresentationStatus) -> &'static str {
    match status {
        RepresentationStatus::Candidate => "candidate",
        RepresentationStatus::Active => "active",
        RepresentationStatus::Rejected => "rejected",
        RepresentationStatus::Retired => "retired",
    }
}

fn value_kind_name(kind: crate::schema::ValueKind) -> &'static str {
    use crate::schema::ValueKind::*;
    match kind {
        Any => "any",
        Null => "null",
        Boolean => "boolean",
        Integer => "integer",
        Number => "number",
        Text => "text",
        Sequence => "sequence",
        Object => "object",
        BlobRef => "blob_ref",
    }
}

fn parse_value_kind(value: &str) -> Result<crate::schema::ValueKind, RegistryError> {
    use crate::schema::ValueKind::*;
    match value {
        "any" => Ok(Any),
        "null" => Ok(Null),
        "boolean" => Ok(Boolean),
        "integer" => Ok(Integer),
        "number" => Ok(Number),
        "text" => Ok(Text),
        "sequence" => Ok(Sequence),
        "object" => Ok(Object),
        "blob_ref" => Ok(BlobRef),
        _ => Err(RegistryError::InvalidSerializedState),
    }
}

fn object_fields(
    value: &DataValue,
) -> Result<&std::collections::BTreeMap<String, DataValue>, RegistryError> {
    value
        .as_object()
        .ok_or(RegistryError::InvalidSerializedState)
}

fn text_field(
    fields: &std::collections::BTreeMap<String, DataValue>,
    name: &str,
) -> Result<String, RegistryError> {
    match fields.get(name) {
        Some(DataValue::Text(value)) => Ok(value.clone()),
        _ => Err(RegistryError::InvalidSerializedState),
    }
}

fn u64_field(
    fields: &std::collections::BTreeMap<String, DataValue>,
    name: &str,
) -> Result<u64, RegistryError> {
    text_field(fields, name)?
        .parse()
        .map_err(|_| RegistryError::InvalidSerializedState)
}

fn bool_field(
    fields: &std::collections::BTreeMap<String, DataValue>,
    name: &str,
) -> Result<bool, RegistryError> {
    match fields.get(name) {
        Some(DataValue::Bool(value)) => Ok(*value),
        _ => Err(RegistryError::InvalidSerializedState),
    }
}

fn record_from_value(value: &DataValue) -> Result<RepresentationRecord, RegistryError> {
    use crate::schema::{FieldSpec, SchemaDefinition};
    let fields = object_fields(value)?;
    if fields.len() != 9 {
        return Err(RegistryError::InvalidSerializedState);
    }
    let id = text_field(fields, "id")?;
    let version = u64_field(fields, "version")?;
    let kind_text = text_field(fields, "kind")?;
    let kind = match kind_text.as_str() {
        "relational" => RepresentationKind::Relational,
        "temporal" => RepresentationKind::Temporal,
        "symbolic" => RepresentationKind::Symbolic,
        "statistical" => RepresentationKind::Statistical,
        "vector" => RepresentationKind::Vector,
        "procedure" => RepresentationKind::Procedure,
        value if value.starts_with("custom:") => RepresentationKind::Custom(value[7..].to_owned()),
        _ => return Err(RegistryError::InvalidSerializedState),
    };

    let schema_fields = object_fields(
        fields
            .get("schema")
            .ok_or(RegistryError::InvalidSerializedState)?,
    )?;
    if schema_fields.len() != 4 {
        return Err(RegistryError::InvalidSerializedState);
    }
    let schema_id = text_field(schema_fields, "id")?;
    let schema_version = u64_field(schema_fields, "version")?;
    let allow_additional_fields = bool_field(schema_fields, "allow_additional_fields")?;
    let encoded_fields = match schema_fields.get("fields") {
        Some(DataValue::Sequence(values)) => values,
        _ => return Err(RegistryError::InvalidSerializedState),
    };
    let mut decoded_fields = Vec::with_capacity(encoded_fields.len());
    for encoded in encoded_fields {
        let field = object_fields(encoded)?;
        if field.len() != 3 {
            return Err(RegistryError::InvalidSerializedState);
        }
        decoded_fields.push(FieldSpec {
            name: text_field(field, "name")?,
            kind: parse_value_kind(&text_field(field, "kind")?)?,
            required: bool_field(field, "required")?,
        });
    }
    let schema = SchemaDefinition {
        id: schema_id,
        version: schema_version,
        fields: decoded_fields,
        allow_additional_fields,
    };
    schema
        .validate_definition()
        .map_err(RegistryError::InvalidSchema)?;

    let description = text_field(fields, "description")?;
    let training_set_id = text_field(fields, "training_set_id")?;
    let evidence_refs = match fields.get("evidence_refs") {
        Some(DataValue::Sequence(values)) => values
            .iter()
            .map(|value| match value {
                DataValue::Text(value) => Ok(value.clone()),
                _ => Err(RegistryError::InvalidSerializedState),
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => return Err(RegistryError::InvalidSerializedState),
    };
    let status = match text_field(fields, "status")?.as_str() {
        "candidate" => RepresentationStatus::Candidate,
        "active" => RepresentationStatus::Active,
        "rejected" => RepresentationStatus::Rejected,
        "retired" => RepresentationStatus::Retired,
        _ => return Err(RegistryError::InvalidSerializedState),
    };
    let evaluation = match fields.get("evaluation") {
        Some(DataValue::Null) => None,
        Some(DataValue::Object(values)) if values.len() == 7 => {
            let evaluation_set_id = text_field(values, "evaluation_set_id")?;
            let policy = EvaluationPolicy {
                minimum_validation_samples: usize::try_from(u64_field(
                    values,
                    "minimum_validation_samples",
                )?)
                .map_err(|_| RegistryError::InvalidSerializedState)?,
                minimum_valid_fraction: values
                    .get("minimum_valid_fraction")
                    .and_then(DataValue::as_f64)
                    .ok_or(RegistryError::InvalidSerializedState)?,
            };
            policy.validate()?;
            let evaluated_samples = usize::try_from(u64_field(values, "evaluated_samples")?)
                .map_err(|_| RegistryError::InvalidSerializedState)?;
            let valid_samples = usize::try_from(u64_field(values, "valid_samples")?)
                .map_err(|_| RegistryError::InvalidSerializedState)?;
            let valid_fraction = values
                .get("valid_fraction")
                .and_then(DataValue::as_f64)
                .ok_or(RegistryError::InvalidSerializedState)?;
            let passed = bool_field(values, "passed")?;
            let calculated_fraction = if evaluated_samples == 0 {
                0.0
            } else {
                valid_samples as f64 / evaluated_samples as f64
            };
            let calculated_passed = evaluated_samples >= policy.minimum_validation_samples
                && calculated_fraction >= policy.minimum_valid_fraction;
            if evaluation_set_id.trim().is_empty()
                || evaluation_set_id == training_set_id
                || valid_samples > evaluated_samples
                || !valid_fraction.is_finite()
                || (valid_fraction - calculated_fraction).abs() > f64::EPSILON
                || passed != calculated_passed
            {
                return Err(RegistryError::InvalidSerializedState);
            }
            Some(RepresentationEvaluation {
                evaluation_set_id,
                policy,
                evaluated_samples,
                valid_samples,
                valid_fraction,
                passed,
            })
        }
        _ => return Err(RegistryError::InvalidSerializedState),
    };

    if id.trim().is_empty()
        || version == 0
        || training_set_id.trim().is_empty()
        || matches!(
            status,
            RepresentationStatus::Active | RepresentationStatus::Retired
        ) && !evaluation.as_ref().is_some_and(|value| value.passed)
    {
        return Err(RegistryError::InvalidSerializedState);
    }

    Ok(RepresentationRecord {
        spec: RepresentationSpec {
            id,
            version,
            kind,
            schema,
            description,
            training_set_id,
            evidence_refs,
        },
        status,
        evaluation,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegistryError {
    EmptyId,
    ZeroVersion,
    InvalidSchema(SchemaDefinitionError),
    VersionAlreadyExists { id: String, version: u64 },
    NotFound { id: String, version: u64 },
    NotCandidate { id: String, version: u64 },
    EmptyEvaluationSetId,
    EmptyTrainingSetId,
    EvaluationSetLeakage,
    InvalidEvaluationPolicy,
    MissingEvaluation,
    EvaluationFailed,
    InvalidSerializedState,
}

impl std::fmt::Display for RegistryError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyId => write!(formatter, "representation id must not be empty"),
            Self::ZeroVersion => {
                write!(
                    formatter,
                    "representation version must be greater than zero"
                )
            }
            Self::InvalidSchema(error) => {
                write!(formatter, "invalid representation schema: {error}")
            }
            Self::VersionAlreadyExists { id, version } => {
                write!(formatter, "representation {id}@{version} already exists")
            }
            Self::NotFound { id, version } => {
                write!(formatter, "representation {id}@{version} was not found")
            }
            Self::NotCandidate { id, version } => {
                write!(
                    formatter,
                    "representation {id}@{version} is not a candidate"
                )
            }
            Self::EmptyEvaluationSetId => write!(formatter, "evaluation set id must not be empty"),
            Self::EmptyTrainingSetId => write!(formatter, "training set id must not be empty"),
            Self::EvaluationSetLeakage => {
                write!(formatter, "evaluation set must differ from training set")
            }
            Self::InvalidEvaluationPolicy => write!(formatter, "evaluation policy is invalid"),
            Self::MissingEvaluation => write!(formatter, "candidate has not been evaluated"),
            Self::EvaluationFailed => write!(formatter, "candidate did not pass evaluation"),
            Self::InvalidSerializedState => {
                write!(formatter, "serialized representation registry is invalid")
            }
        }
    }
}

impl std::error::Error for RegistryError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{FieldSpec, ValueKind};

    fn spec(version: u64) -> RepresentationSpec {
        RepresentationSpec {
            id: "state-model".to_owned(),
            version,
            kind: RepresentationKind::Relational,
            schema: SchemaDefinition {
                id: format!("state-model-schema-v{version}"),
                version,
                fields: vec![FieldSpec {
                    name: "state".to_owned(),
                    kind: ValueKind::Object,
                    required: true,
                }],
                allow_additional_fields: false,
            },
            description: "A candidate state representation".to_owned(),
            training_set_id: "training-set".to_owned(),
            evidence_refs: Vec::new(),
        }
    }

    #[test]
    fn registry_artifact_round_trip_preserves_status_and_evaluation() {
        let mut registry = RepresentationRegistry::default();
        registry.register_candidate(spec(1)).expect("candidate v1");
        registry
            .evaluate_candidate(
                "state-model",
                1,
                "held-out-v1",
                &[DataValue::object([(
                    "state".to_owned(),
                    DataValue::Object(std::collections::BTreeMap::new()),
                )])],
                EvaluationPolicy {
                    minimum_validation_samples: 1,
                    minimum_valid_fraction: 1.0,
                },
            )
            .expect("evaluate");
        registry.promote("state-model", 1).expect("promote");
        registry.register_candidate(spec(2)).expect("candidate v2");

        let restored = RepresentationRegistry::from_artifact_value(&registry.to_artifact_value())
            .expect("restore");
        assert_eq!(
            restored
                .active("state-model")
                .map(|record| record.spec.version),
            Some(1)
        );
        assert_eq!(
            restored.get("state-model", 2).map(|record| record.status),
            Some(RepresentationStatus::Candidate)
        );
        assert_eq!(
            restored
                .active("state-model")
                .and_then(|record| record.evaluation.as_ref())
                .map(|evaluation| evaluation.evaluation_set_id.as_str()),
            Some("held-out-v1")
        );
    }

    #[test]
    fn registry_artifact_rejects_unknown_version() {
        let value = DataValue::object([
            ("artifact_version".to_owned(), DataValue::Integer(9)),
            ("records".to_owned(), DataValue::Sequence(Vec::new())),
        ]);
        assert!(matches!(
            RepresentationRegistry::from_artifact_value(&value),
            Err(RegistryError::InvalidSerializedState)
        ));
    }

    #[test]
    fn promotion_requires_held_out_evaluation() {
        let mut registry = RepresentationRegistry::default();
        registry.register_candidate(spec(1)).expect("candidate");
        assert_eq!(
            registry.promote("state-model", 1),
            Err(RegistryError::MissingEvaluation)
        );
    }

    #[test]
    fn rejects_evaluation_on_training_dataset() {
        let mut registry = RepresentationRegistry::default();
        registry.register_candidate(spec(1)).expect("candidate");

        assert_eq!(
            registry.evaluate_candidate(
                "state-model",
                1,
                "training-set",
                &[],
                EvaluationPolicy {
                    minimum_validation_samples: 1,
                    minimum_valid_fraction: 1.0,
                },
            ),
            Err(RegistryError::EvaluationSetLeakage)
        );
    }

    #[test]
    fn failed_evaluation_blocks_promotion() {
        let mut registry = RepresentationRegistry::default();
        registry.register_candidate(spec(1)).expect("candidate");
        let evaluation = registry
            .evaluate_candidate(
                "state-model",
                1,
                "held-out-invalid",
                &[DataValue::object([(
                    "unexpected".to_owned(),
                    DataValue::Bool(true),
                )])],
                EvaluationPolicy {
                    minimum_validation_samples: 1,
                    minimum_valid_fraction: 1.0,
                },
            )
            .expect("evaluation should be recorded");

        assert!(!evaluation.passed);
        assert_eq!(evaluation.valid_samples, 0);
        assert_eq!(
            registry.promote("state-model", 1),
            Err(RegistryError::EvaluationFailed)
        );
    }

    #[test]
    fn insufficient_validation_samples_cannot_pass() {
        let mut registry = RepresentationRegistry::default();
        registry.register_candidate(spec(1)).expect("candidate");
        let evaluation = registry
            .evaluate_candidate(
                "state-model",
                1,
                "held-out-too-small",
                &[DataValue::object([(
                    "state".to_owned(),
                    DataValue::Object(std::collections::BTreeMap::new()),
                )])],
                EvaluationPolicy {
                    minimum_validation_samples: 2,
                    minimum_valid_fraction: 1.0,
                },
            )
            .expect("evaluation should be recorded");

        assert_eq!(evaluation.valid_fraction, 1.0);
        assert!(!evaluation.passed);
    }

    #[test]
    fn promotion_retires_previous_active_version() {
        let mut registry = RepresentationRegistry::default();
        registry.register_candidate(spec(1)).expect("candidate v1");
        registry
            .evaluate_candidate(
                "state-model",
                1,
                "held-out-a",
                &[DataValue::object([(
                    "state".to_owned(),
                    DataValue::Object(std::collections::BTreeMap::new()),
                )])],
                EvaluationPolicy {
                    minimum_validation_samples: 1,
                    minimum_valid_fraction: 1.0,
                },
            )
            .expect("evaluate v1");
        registry.promote("state-model", 1).expect("promote v1");
        registry.register_candidate(spec(2)).expect("candidate v2");
        registry
            .evaluate_candidate(
                "state-model",
                2,
                "held-out-b",
                &[DataValue::object([(
                    "state".to_owned(),
                    DataValue::Object(std::collections::BTreeMap::new()),
                )])],
                EvaluationPolicy {
                    minimum_validation_samples: 1,
                    minimum_valid_fraction: 1.0,
                },
            )
            .expect("evaluate v2");
        registry.promote("state-model", 2).expect("promote v2");

        assert_eq!(
            registry.get("state-model", 1).map(|record| record.status),
            Some(RepresentationStatus::Retired)
        );
        assert_eq!(
            registry
                .active("state-model")
                .map(|record| record.spec.version),
            Some(2)
        );
    }
}
}

// ---- module: research_cycle ----
pub mod research_cycle {
//! Integrated hypothesis experimentation and predictive-model improvement cycle.
//!
//! External action mappings, validation samples, likelihoods, outcome classifiers,
//! and metric evaluation remain supplied by the environment integration.

use crate::action::ActionProposal;
use crate::environment::EnvironmentAdapter;
use crate::experience_journal::ExperienceJournal;
use crate::experiment_selection::{
    rank_experiments, ExperimentCandidate, ExperimentSelectionError, ExperimentSelectionPolicy,
    RankedExperiment,
};
use crate::learning::{extract_transition_samples, TransitionSample};
use crate::model_artifact::{ModelArtifactError, ModelArtifactStore};
use crate::model_registry::{
    ModelCandidateSpec, ModelEvaluation, ModelPromotionPolicy, ModelRecord, ModelRegistry,
    ModelRegistryError, ModelStatus,
};
use crate::reasoning::{
    EvidenceRecord, HypothesisPolicy, HypothesisRecord, HypothesisRegistry, ReasoningError,
};
use crate::runtime::{run_receding_horizon, RuntimeConfig, RuntimeError, RuntimeReport};
use crate::value::DataValue;
use crate::world_model::{
    EnsembleWorldModel, PredictiveModel, TrainablePredictiveModel, WorldModelError,
};
use std::collections::BTreeSet;

#[derive(Clone, Debug)]
pub struct ExperimentActionMapping {
    pub experiment_id: String,
    pub action: ActionProposal,
}

#[derive(Clone, Debug)]
pub struct ExperimentExecutionConfig {
    pub runtime: RuntimeConfig,
    pub evidence_dataset_id: String,
    pub evidence_rationale: String,
    pub hypothesis_registry_artifact_ref: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LearningCycleConfig {
    pub episode_id: String,
    pub training_dataset_id: String,
    pub validation_dataset_id: String,
    pub model_id: String,
    pub model_version: u64,
    pub model_artifact_ref: String,
    pub model_registry_artifact_ref: String,
    pub environment_id: String,
    pub environment_version: String,
}

impl LearningCycleConfig {
    fn validate(&self) -> Result<(), AutonomousResearchError> {
        if self.episode_id.trim().is_empty()
            || self.training_dataset_id.trim().is_empty()
            || self.validation_dataset_id.trim().is_empty()
            || self.training_dataset_id == self.validation_dataset_id
            || self.model_id.trim().is_empty()
            || self.model_version == 0
            || self.model_artifact_ref.trim().is_empty()
            || self.model_registry_artifact_ref.trim().is_empty()
            || self.environment_id.trim().is_empty()
            || self.environment_version.trim().is_empty()
        {
            return Err(AutonomousResearchError::InvalidConfiguration);
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct AutonomousResearchConfig {
    pub experiment: ExperimentExecutionConfig,
    pub learning: LearningCycleConfig,
}

impl AutonomousResearchConfig {
    pub fn validate(&self) -> Result<(), AutonomousResearchError> {
        self.learning.validate()?;
        if self.experiment.runtime.episode_id != self.learning.episode_id
            || self.experiment.runtime.maximum_steps != 1
            || self.experiment.evidence_dataset_id.trim().is_empty()
            || self.experiment.evidence_rationale.trim().is_empty()
            || self
                .experiment
                .hypothesis_registry_artifact_ref
                .trim()
                .is_empty()
            || self.experiment.hypothesis_registry_artifact_ref == self.learning.model_artifact_ref
            || self.experiment.hypothesis_registry_artifact_ref
                == self.learning.model_registry_artifact_ref
            || self.learning.model_artifact_ref == self.learning.model_registry_artifact_ref
            || self.experiment.evidence_dataset_id == self.learning.training_dataset_id
            || self.experiment.evidence_dataset_id == self.learning.validation_dataset_id
        {
            return Err(AutonomousResearchError::InvalidConfiguration);
        }
        self.experiment
            .runtime
            .validate()
            .map_err(AutonomousResearchError::Runtime)?;
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LearningCycleReport {
    pub model_id: String,
    pub model_version: u64,
    pub training_samples: usize,
    pub validation_samples: usize,
    pub evaluation: ModelEvaluation,
    pub status: ModelStatus,
    pub promoted: bool,
}

#[derive(Debug)]
pub struct AutonomousResearchReport {
    pub selected: RankedExperiment,
    pub ranked_candidates: Vec<RankedExperiment>,
    pub runtime: RuntimeReport,
    pub evidence: EvidenceRecord,
    pub evidence_commit: EvidenceCommitOutcome,
    /// Experiment results remain available even when candidate training or
    /// promotion is rejected after the environment effect has occurred.
    pub learning: Result<LearningCycleReport, LearningCycleError>,
}

/// Result of updating the in-memory hypothesis and persisting its immutable snapshot.
#[derive(Debug)]
pub enum EvidenceCommitOutcome {
    Persisted {
        hypothesis: HypothesisRecord,
    },
    UpdateRejected {
        error: ReasoningError,
    },
    PersistenceFailed {
        hypothesis: HypothesisRecord,
        error: ModelArtifactError,
    },
}

impl EvidenceCommitOutcome {
    pub fn hypothesis(&self) -> Option<&HypothesisRecord> {
        match self {
            Self::Persisted { hypothesis } | Self::PersistenceFailed { hypothesis, .. } => {
                Some(hypothesis)
            }
            Self::UpdateRejected { .. } => None,
        }
    }

    pub fn is_persisted(&self) -> bool {
        matches!(self, Self::Persisted { .. })
    }
}

/// Applies evidence to a staged registry and publishes it in memory only after
/// the immutable snapshot is durable. A failed write remains observable through
/// the returned outcome without leaving the caller's registry ahead of storage.
fn commit_hypothesis_evidence(
    registry: &mut HypothesisRegistry,
    hypothesis_id: &str,
    evidence: EvidenceRecord,
    policy: HypothesisPolicy,
    artifact_store: &mut ModelArtifactStore,
    artifact_ref: &str,
) -> EvidenceCommitOutcome {
    let mut candidate_registry = registry.clone();
    let hypothesis = match candidate_registry
        .add_evidence(hypothesis_id, evidence, policy)
        .cloned()
    {
        Ok(hypothesis) => hypothesis,
        Err(error) => return EvidenceCommitOutcome::UpdateRejected { error },
    };

    match artifact_store.put_hypothesis_registry(artifact_ref, &candidate_registry) {
        Ok(_) => {
            *registry = candidate_registry;
            EvidenceCommitOutcome::Persisted { hypothesis }
        }
        Err(error) => EvidenceCommitOutcome::PersistenceFailed { hypothesis, error },
    }
}

/// Runs one bounded experiment and then attempts one held-out model improvement.
///
/// The function preflights contracts and immutable references before executing
/// an environment action. The hypothesis update is persisted immediately after
/// the experiment. Model learning is a separate result in the returned report.
pub struct AutonomousResearchContext<'a, A, T> {
    pub adapter: &'a mut A,
    pub active_model: &'a EnsembleWorldModel,
    pub candidate_model: &'a mut T,
    pub hypothesis_registry: &'a mut HypothesisRegistry,
    pub journal: &'a mut ExperienceJournal,
    pub artifact_store: &'a mut ModelArtifactStore,
    pub model_registry: &'a mut ModelRegistry,
}

pub struct AutonomousResearchRequest<'a> {
    pub hypothesis_id: &'a str,
    pub experiments: &'a [ExperimentCandidate],
    pub action_mappings: &'a [ExperimentActionMapping],
    pub validation_samples: &'a [TransitionSample],
    pub selection_policy: ExperimentSelectionPolicy,
    pub hypothesis_policy: HypothesisPolicy,
    pub promotion_policy: ModelPromotionPolicy,
    pub config: AutonomousResearchConfig,
}

pub struct AutonomousResearchCallbacks<U, O, E> {
    pub utility: U,
    pub positive_outcome: O,
    pub evaluate: E,
}

pub fn run_autonomous_research_cycle<A, T, U, O, E>(
    context: AutonomousResearchContext<'_, A, T>,
    request: AutonomousResearchRequest<'_>,
    callbacks: AutonomousResearchCallbacks<U, O, E>,
) -> Result<AutonomousResearchReport, AutonomousResearchError>
where
    A: EnvironmentAdapter,
    T: TrainablePredictiveModel,
    U: Fn(&DataValue) -> f64,
    O: Fn(&DataValue) -> bool,
    E: FnOnce(&T, &[TransitionSample]) -> Result<ModelEvaluation, String>,
{
    let AutonomousResearchContext {
        adapter,
        active_model,
        candidate_model,
        hypothesis_registry,
        journal,
        artifact_store,
        model_registry,
    } = context;
    let AutonomousResearchRequest {
        hypothesis_id,
        experiments,
        action_mappings,
        validation_samples,
        selection_policy,
        hypothesis_policy,
        promotion_policy,
        config,
    } = request;
    let AutonomousResearchCallbacks {
        utility,
        positive_outcome,
        evaluate,
    } = callbacks;
    config.validate()?;
    selection_policy
        .validate()
        .map_err(AutonomousResearchError::Selection)?;
    hypothesis_policy
        .validate()
        .map_err(AutonomousResearchError::Reasoning)?;
    promotion_policy
        .validate()
        .map_err(AutonomousResearchError::ModelRegistry)?;
    if validation_samples.is_empty() {
        return Err(AutonomousResearchError::EmptyValidationSet);
    }

    let descriptor = adapter.descriptor();
    descriptor
        .validate()
        .map_err(|error| AutonomousResearchError::Environment(error.to_string()))?;
    if descriptor.id != config.learning.environment_id
        || descriptor.version != config.learning.environment_version
    {
        return Err(AutonomousResearchError::EnvironmentMismatch);
    }

    let identity = candidate_model.identity();
    if identity.id != config.learning.model_id || identity.version != config.learning.model_version
    {
        return Err(AutonomousResearchError::ModelIdentityMismatch);
    }
    if model_registry.iter().any(|record| {
        record.spec.id == config.learning.model_id
            && record.spec.version >= config.learning.model_version
    }) {
        return Err(AutonomousResearchError::ModelVersionMustIncrease);
    }

    for reference in [
        config.experiment.hypothesis_registry_artifact_ref.as_str(),
        config.learning.model_artifact_ref.as_str(),
        config.learning.model_registry_artifact_ref.as_str(),
    ] {
        if artifact_store.get(reference).is_some() {
            return Err(AutonomousResearchError::ArtifactReferenceAlreadyExists);
        }
    }

    let hypothesis = hypothesis_registry
        .get(hypothesis_id)
        .cloned()
        .ok_or(AutonomousResearchError::HypothesisNotFound)?;
    if hypothesis
        .evidence
        .iter()
        .any(|item| item.evidence_ref == config.experiment.runtime.execution_id)
    {
        return Err(AutonomousResearchError::EvidenceAlreadyRecorded);
    }
    if hypothesis.spec.source_dataset_id.as_deref()
        == Some(config.experiment.evidence_dataset_id.as_str())
        || hypothesis
            .evidence
            .iter()
            .any(|item| item.dataset_id == config.experiment.evidence_dataset_id)
    {
        return Err(AutonomousResearchError::EvidenceDatasetReused);
    }

    let ranked_candidates = rank_experiments(&hypothesis, experiments, selection_policy)
        .map_err(AutonomousResearchError::Selection)?;
    let selected = ranked_candidates
        .iter()
        .find(|candidate| candidate.is_worthwhile())
        .cloned()
        .ok_or(AutonomousResearchError::NoWorthwhileExperiment)?;
    let experiment = experiments
        .iter()
        .find(|candidate| candidate.id == selected.experiment_id)
        .ok_or(AutonomousResearchError::InvalidActionMapping)?;
    if experiment.observation_probability_if_true <= 0.0
        || experiment.observation_probability_if_true >= 1.0
        || experiment.observation_probability_if_false <= 0.0
        || experiment.observation_probability_if_false >= 1.0
    {
        return Err(AutonomousResearchError::InvalidLikelihoodModel);
    }

    // Calculate both possible log-likelihood ratios before any external effect.
    // Subtracting logarithms avoids overflow from dividing tiny probabilities.
    let positive_log_likelihood_ratio = experiment.observation_probability_if_true.ln()
        - experiment.observation_probability_if_false.ln();
    let negative_log_likelihood_ratio = (-experiment.observation_probability_if_true).ln_1p()
        - (-experiment.observation_probability_if_false).ln_1p();
    let prior_log_odds =
        hypothesis.spec.prior_probability.ln() - (-hypothesis.spec.prior_probability).ln_1p();
    let existing_evidence_log_ratio = hypothesis
        .evidence
        .iter()
        .map(|record| record.log_likelihood_ratio)
        .sum::<f64>();
    if !positive_log_likelihood_ratio.is_finite()
        || !negative_log_likelihood_ratio.is_finite()
        || !existing_evidence_log_ratio.is_finite()
        || !(prior_log_odds + existing_evidence_log_ratio + positive_log_likelihood_ratio)
            .is_finite()
        || !(prior_log_odds + existing_evidence_log_ratio + negative_log_likelihood_ratio)
            .is_finite()
    {
        return Err(AutonomousResearchError::NumericalOverflow);
    }

    let mut mapping_ids = BTreeSet::new();
    for mapping in action_mappings {
        if mapping.experiment_id.trim().is_empty()
            || !mapping_ids.insert(mapping.experiment_id.as_str())
        {
            return Err(AutonomousResearchError::InvalidActionMapping);
        }
    }
    let mapping = action_mappings
        .iter()
        .find(|mapping| mapping.experiment_id == selected.experiment_id)
        .ok_or(AutonomousResearchError::MissingActionMapping)?;

    let runtime = run_receding_horizon(
        adapter,
        active_model,
        std::slice::from_ref(&mapping.action),
        config.experiment.runtime.clone(),
        journal,
        utility,
    )
    .map_err(AutonomousResearchError::Runtime)?;
    let last_step = runtime
        .steps
        .last()
        .ok_or(AutonomousResearchError::NoExecutedAction)?;
    if !last_step.outcome.completed {
        return Err(AutonomousResearchError::ExperimentIncomplete {
            runtime: Box::new(runtime),
        });
    }

    let positive = positive_outcome(&runtime.final_observation.payload);
    let log_likelihood_ratio = if positive {
        positive_log_likelihood_ratio
    } else {
        negative_log_likelihood_ratio
    };

    let evidence = EvidenceRecord {
        evidence_ref: config.experiment.runtime.execution_id.clone(),
        dataset_id: config.experiment.evidence_dataset_id.clone(),
        log_likelihood_ratio,
        rationale: config.experiment.evidence_rationale.clone(),
    };
    // The environment effect is already recorded. Preserve its report even if
    // in-memory evidence validation or durable snapshot storage subsequently fails.
    let evidence_commit = commit_hypothesis_evidence(
        hypothesis_registry,
        hypothesis_id,
        evidence.clone(),
        hypothesis_policy,
        artifact_store,
        &config.experiment.hypothesis_registry_artifact_ref,
    );

    let learning = run_learning_cycle(
        candidate_model,
        LearningCycleResources {
            records: journal.records(),
            validation_samples,
            config: &config.learning,
            policy: promotion_policy,
            artifact_store,
            registry: model_registry,
        },
        evaluate,
    );

    Ok(AutonomousResearchReport {
        selected,
        ranked_candidates,
        runtime,
        evidence,
        evidence_commit,
        learning,
    })
}

struct LearningCycleResources<'a> {
    records: &'a [crate::experience::ExperienceRecord],
    validation_samples: &'a [TransitionSample],
    config: &'a LearningCycleConfig,
    policy: ModelPromotionPolicy,
    artifact_store: &'a mut ModelArtifactStore,
    registry: &'a mut ModelRegistry,
}

fn run_learning_cycle<T, E>(
    model: &mut T,
    resources: LearningCycleResources<'_>,
    evaluate: E,
) -> Result<LearningCycleReport, LearningCycleError>
where
    T: TrainablePredictiveModel,
    E: FnOnce(&T, &[TransitionSample]) -> Result<ModelEvaluation, String>,
{
    let LearningCycleResources {
        records,
        validation_samples,
        config,
        policy,
        artifact_store,
        registry,
    } = resources;
    policy.validate().map_err(LearningCycleError::Registry)?;
    if config.training_dataset_id == config.validation_dataset_id {
        return Err(LearningCycleError::DatasetLeakage);
    }
    if validation_samples.is_empty() {
        return Err(LearningCycleError::EmptyValidationSet);
    }
    let training_samples = extract_transition_samples(records, &config.episode_id);
    if training_samples.is_empty() {
        return Err(LearningCycleError::WorldModel(
            WorldModelError::NoCompletedTransitions,
        ));
    }
    if training_samples.len() > u32::MAX as usize || validation_samples.len() > u32::MAX as usize {
        return Err(LearningCycleError::DatasetTooLarge);
    }

    model
        .fit_samples(&config.training_dataset_id, &training_samples)
        .map_err(LearningCycleError::WorldModel)?;
    let evaluation =
        evaluate(model, validation_samples).map_err(LearningCycleError::EvaluationFailed)?;
    if evaluation.evaluation_dataset_id != config.validation_dataset_id
        || evaluation.sample_count != validation_samples.len()
    {
        return Err(LearningCycleError::EvaluationProvenanceMismatch);
    }

    artifact_store
        .put_model(&config.model_artifact_ref, &*model as &dyn PredictiveModel)
        .map_err(LearningCycleError::Artifact)?;
    let spec = ModelCandidateSpec {
        id: config.model_id.clone(),
        version: config.model_version,
        model_artifact_ref: config.model_artifact_ref.clone(),
        environment_id: config.environment_id.clone(),
        environment_version: config.environment_version.clone(),
        training_dataset_id: config.training_dataset_id.clone(),
    };

    // Lifecycle mutations happen on a private snapshot. The live registry is
    // replaced only after its immutable artifact has been persisted successfully.
    let mut candidate_registry = registry.clone();
    artifact_store
        .register_model_candidate(&mut candidate_registry, spec)
        .map_err(LearningCycleError::Artifact)?;

    if let Err(error) = candidate_registry.evaluate_candidate(
        &config.model_id,
        config.model_version,
        evaluation.clone(),
        policy,
    ) {
        persist_model_registry(
            artifact_store,
            registry,
            candidate_registry,
            &config.model_registry_artifact_ref,
        )?;
        if error != ModelRegistryError::InsufficientEvaluationSamples {
            return Err(LearningCycleError::Registry(error));
        }
        return learning_report(
            registry,
            &config.model_id,
            config.model_version,
            training_samples.len(),
            validation_samples.len(),
            evaluation,
            false,
        );
    }

    let promoted = match candidate_registry.promote(&config.model_id, config.model_version, policy)
    {
        Ok(()) => true,
        Err(
            ModelRegistryError::InsufficientImprovement
            | ModelRegistryError::UncalibratedUncertainty,
        ) => false,
        Err(error) => {
            persist_model_registry(
                artifact_store,
                registry,
                candidate_registry,
                &config.model_registry_artifact_ref,
            )?;
            return Err(LearningCycleError::Registry(error));
        }
    };
    persist_model_registry(
        artifact_store,
        registry,
        candidate_registry,
        &config.model_registry_artifact_ref,
    )?;
    learning_report(
        registry,
        &config.model_id,
        config.model_version,
        training_samples.len(),
        validation_samples.len(),
        evaluation,
        promoted,
    )
}

fn persist_model_registry(
    artifact_store: &mut ModelArtifactStore,
    registry: &mut ModelRegistry,
    candidate_registry: ModelRegistry,
    artifact_ref: &str,
) -> Result<(), LearningCycleError> {
    artifact_store
        .put_model_registry(artifact_ref, &candidate_registry)
        .map_err(LearningCycleError::Artifact)?;
    *registry = candidate_registry;
    Ok(())
}

fn learning_report(
    registry: &ModelRegistry,
    model_id: &str,
    model_version: u64,
    training_samples: usize,
    validation_samples: usize,
    evaluation: ModelEvaluation,
    promoted: bool,
) -> Result<LearningCycleReport, LearningCycleError> {
    let record: &ModelRecord =
        registry
            .get(model_id, model_version)
            .ok_or(LearningCycleError::Registry(
                ModelRegistryError::ModelNotFound,
            ))?;
    Ok(LearningCycleReport {
        model_id: model_id.to_owned(),
        model_version,
        training_samples,
        validation_samples,
        evaluation,
        status: record.status,
        promoted,
    })
}

#[derive(Debug)]
pub enum LearningCycleError {
    EmptyValidationSet,
    DatasetLeakage,
    DatasetTooLarge,
    EvaluationFailed(String),
    EvaluationProvenanceMismatch,
    WorldModel(WorldModelError),
    Registry(ModelRegistryError),
    Artifact(ModelArtifactError),
}

impl std::fmt::Display for LearningCycleError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyValidationSet => write!(
                formatter,
                "learning cycle requires held-out validation transitions"
            ),
            Self::DatasetLeakage => {
                write!(formatter, "training and validation dataset IDs must differ")
            }
            Self::DatasetTooLarge => write!(
                formatter,
                "learning-cycle dataset exceeds supported sample counts"
            ),
            Self::EvaluationFailed(message) => {
                write!(formatter, "candidate evaluation failed: {message}")
            }
            Self::EvaluationProvenanceMismatch => write!(
                formatter,
                "evaluator dataset ID or sample count does not match the supplied holdout"
            ),
            Self::WorldModel(error) => write!(formatter, "candidate fitting failed: {error}"),
            Self::Registry(error) => write!(formatter, "model lifecycle operation failed: {error}"),
            Self::Artifact(error) => write!(formatter, "model artifact operation failed: {error}"),
        }
    }
}
impl std::error::Error for LearningCycleError {}

#[derive(Debug)]
pub enum AutonomousResearchError {
    InvalidConfiguration,
    EmptyValidationSet,
    Environment(String),
    EnvironmentMismatch,
    ModelIdentityMismatch,
    ModelVersionMustIncrease,
    ArtifactReferenceAlreadyExists,
    HypothesisNotFound,
    EvidenceAlreadyRecorded,
    EvidenceDatasetReused,
    NoWorthwhileExperiment,
    InvalidLikelihoodModel,
    InvalidActionMapping,
    MissingActionMapping,
    NoExecutedAction,
    ExperimentIncomplete { runtime: Box<RuntimeReport> },
    NumericalOverflow,
    Selection(ExperimentSelectionError),
    Reasoning(ReasoningError),
    Runtime(RuntimeError),
    ModelRegistry(ModelRegistryError),
    Artifact(ModelArtifactError),
}

impl AutonomousResearchError {
    /// Returns the durable execution report when an environment action did not
    /// complete. The report is available for reconciliation and recovery; it
    /// must not be interpreted as completed experimental evidence.
    pub fn runtime_report(&self) -> Option<&RuntimeReport> {
        match self {
            Self::ExperimentIncomplete { runtime } => Some(runtime.as_ref()),
            _ => None,
        }
    }
}

impl std::fmt::Display for AutonomousResearchError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfiguration => write!(formatter, "autonomous research configuration is invalid"),
            Self::EmptyValidationSet => write!(formatter, "autonomous research requires held-out validation transitions"),
            Self::Environment(message) => write!(formatter, "environment descriptor is invalid: {message}"),
            Self::EnvironmentMismatch => write!(formatter, "candidate model environment contract does not match the adapter"),
            Self::ModelIdentityMismatch => write!(formatter, "candidate predictive model identity does not match the learning-cycle configuration"),
            Self::ModelVersionMustIncrease => write!(formatter, "candidate model version must exceed every registered version"),
            Self::ArtifactReferenceAlreadyExists => write!(formatter, "research cycle requires fresh immutable artifact references"),
            Self::HypothesisNotFound => write!(formatter, "target hypothesis was not found"),
            Self::EvidenceAlreadyRecorded => write!(formatter, "execution ID is already recorded as evidence for this hypothesis"),
            Self::EvidenceDatasetReused => write!(formatter, "evidence dataset was already used for this hypothesis"),
            Self::NoWorthwhileExperiment => write!(formatter, "no candidate passes safety constraints with positive adjusted utility"),
            Self::InvalidLikelihoodModel => write!(formatter, "selected experiment requires likelihoods strictly between zero and one"),
            Self::InvalidActionMapping => write!(formatter, "experiment action mapping is empty or duplicated"),
            Self::MissingActionMapping => write!(formatter, "selected experiment has no caller-supplied action mapping"),
            Self::NoExecutedAction => write!(formatter, "runtime returned no executed action"),
            Self::ExperimentIncomplete { .. } => write!(formatter, "environment did not complete the selected experiment action"),
            Self::NumericalOverflow => write!(formatter, "experiment likelihood ratio overflowed"),
            Self::Selection(error) => write!(formatter, "experiment selection failed: {error}"),
            Self::Reasoning(error) => write!(formatter, "hypothesis update failed: {error}"),
            Self::Runtime(error) => write!(formatter, "experiment runtime failed: {error}"),
            Self::ModelRegistry(error) => write!(formatter, "model promotion policy is invalid: {error}"),
            Self::Artifact(error) => write!(formatter, "artifact operation failed: {error}"),
        }
    }
}
impl std::error::Error for AutonomousResearchError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::{
        ActionAuthorizationPolicy, ActionAuthorizer, ActionDescriptor, ActionProposal, ActionRisk,
        AuthorizedAction,
    };
    use crate::benchmark::ScoreDirection;
    use crate::environment::{
        ActionOutcome, EnvironmentDescriptor, EnvironmentError, ObservationFrame,
    };
    use crate::model_registry::ModelEvaluation as RegistryEvaluation;
    use crate::planning::PlanningConfig;
    use crate::reasoning::HypothesisSpec;
    use crate::schema::{FieldSpec, SchemaDefinition, ValueKind};
    use crate::world_model::{evaluate_model, ActionDeltaModel};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    fn temporary_path(label: &str) -> std::path::PathBuf {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "5413-research-cycle-{}-{label}-{id}.bin",
            std::process::id()
        ))
    }

    struct CounterEnvironment {
        descriptor: EnvironmentDescriptor,
        position: f64,
        sequence: u64,
        complete_actions: bool,
    }

    impl CounterEnvironment {
        fn new() -> Self {
            Self {
                descriptor: EnvironmentDescriptor {
                    id: "research-counter".to_owned(),
                    version: "v1".to_owned(),
                    observation_schemas: vec![SchemaDefinition {
                        id: "counter-state".to_owned(),
                        version: 1,
                        fields: vec![FieldSpec {
                            name: "position".to_owned(),
                            kind: ValueKind::Number,
                            required: true,
                        }],
                        allow_additional_fields: false,
                    }],
                    actions: vec![ActionDescriptor {
                        id: "advance".to_owned(),
                        arguments: SchemaDefinition {
                            id: "empty-arguments".to_owned(),
                            version: 1,
                            fields: Vec::new(),
                            allow_additional_fields: false,
                        },
                        risk: ActionRisk::Reversible,
                    }],
                    supports_reset: false,
                },
                position: 0.0,
                sequence: 0,
                complete_actions: true,
            }
        }

        fn frame(&mut self) -> ObservationFrame {
            let frame = ObservationFrame {
                environment_id: "research-counter".to_owned(),
                session_id: "research-session".to_owned(),
                episode_id: "research-episode".to_owned(),
                sequence: self.sequence,
                observed_at_millis: self.sequence,
                schema_id: "counter-state".to_owned(),
                schema_version: 1,
                payload: DataValue::object([(
                    "position".to_owned(),
                    DataValue::Number(self.position),
                )]),
            };
            self.sequence += 1;
            frame
        }
    }

    impl EnvironmentAdapter for CounterEnvironment {
        fn descriptor(&self) -> &EnvironmentDescriptor {
            &self.descriptor
        }

        fn observe(&mut self) -> Result<ObservationFrame, EnvironmentError> {
            Ok(self.frame())
        }

        fn execute(
            &mut self,
            _action: AuthorizedAction,
        ) -> Result<ActionOutcome, EnvironmentError> {
            self.position += 1.0;
            Ok(ActionOutcome {
                action_id: "advance".to_owned(),
                completed: self.complete_actions,
                observations: Vec::new(),
                feedback: DataValue::Null,
            })
        }
    }

    fn active_model() -> EnsembleWorldModel {
        let mut model = ActionDeltaModel::new("research-active", 1).expect("active model");
        model
            .fit(
                "active-training-v1",
                &[
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(0.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(1.0))]),
                    },
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(5.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(6.0))]),
                    },
                ],
            )
            .expect("fit active model");
        EnsembleWorldModel::new(vec![Box::new(model)]).expect("active ensemble")
    }

    #[test]
    fn failed_hypothesis_snapshot_does_not_publish_evidence_in_memory() {
        let path = temporary_path("hypothesis-transaction");
        let mut artifact_store = ModelArtifactStore::open(&path).expect("artifact store");
        artifact_store
            .put("occupied-hypothesis-reference", DataValue::Null)
            .expect("occupy immutable hypothesis reference");

        let policy = HypothesisPolicy {
            minimum_evidence_count: 1,
            support_probability: 0.8,
            refutation_probability: 0.2,
        };
        let mut registry = HypothesisRegistry::default();
        registry
            .insert(
                HypothesisSpec {
                    id: "transactional-hypothesis".to_owned(),
                    claim: DataValue::Text("an advance increases position".to_owned()),
                    description: "transactional evidence persistence test".to_owned(),
                    prior_probability: 0.5,
                    source_dataset_id: Some("discovery-source".to_owned()),
                },
                policy,
            )
            .expect("insert hypothesis");
        let before = registry.clone();

        let outcome = commit_hypothesis_evidence(
            &mut registry,
            "transactional-hypothesis",
            EvidenceRecord {
                evidence_ref: "execution-1".to_owned(),
                dataset_id: "independent-evidence-1".to_owned(),
                log_likelihood_ratio: 2.0,
                rationale: "predeclared observation classification".to_owned(),
            },
            policy,
            &mut artifact_store,
            "occupied-hypothesis-reference",
        );

        match outcome {
            EvidenceCommitOutcome::PersistenceFailed { hypothesis, error } => {
                assert_eq!(hypothesis.evidence.len(), 1);
                assert!(matches!(error, ModelArtifactError::ReferenceConflict));
            }
            EvidenceCommitOutcome::Persisted { .. } => {
                panic!("conflicting immutable reference must reject persistence")
            }
            EvidenceCommitOutcome::UpdateRejected { error } => {
                panic!("valid evidence update was unexpectedly rejected: {error}")
            }
        }
        assert_eq!(registry, before);
        assert!(registry
            .get("transactional-hypothesis")
            .expect("incumbent hypothesis")
            .evidence
            .is_empty());
        assert_eq!(
            artifact_store.get("occupied-hypothesis-reference"),
            Some(&DataValue::Null)
        );

        drop(artifact_store);
        std::fs::remove_file(path).expect("remove artifact store");
    }

    #[test]
    fn failed_registry_snapshot_does_not_publish_candidate_promotion_in_memory() {
        let path = temporary_path("registry-transaction");
        let mut artifact_store = ModelArtifactStore::open(&path).expect("artifact store");
        let mut incumbent_model =
            ActionDeltaModel::new("transactional-model", 1).expect("incumbent");
        incumbent_model
            .fit(
                "training-v1",
                &[
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(0.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(1.0))]),
                    },
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(5.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(6.0))]),
                    },
                ],
            )
            .expect("fit incumbent");
        let mut candidate_model =
            ActionDeltaModel::new("transactional-model", 2).expect("candidate");
        candidate_model
            .fit(
                "training-v2",
                &[
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(0.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(1.0))]),
                    },
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(5.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(6.0))]),
                    },
                ],
            )
            .expect("fit candidate");
        artifact_store
            .put_model("transaction-model-v1", &incumbent_model)
            .expect("persist incumbent");
        artifact_store
            .put_model("transaction-model-v2", &candidate_model)
            .expect("persist candidate");

        let policy = ModelPromotionPolicy {
            minimum_evaluation_samples: 2,
            minimum_improvement: 0.0,
            resource_cost_weight: 0.0,
            require_calibrated_uncertainty: false,
        };
        let mut registry = ModelRegistry::default();
        artifact_store
            .register_model_candidate(
                &mut registry,
                ModelCandidateSpec {
                    id: "transactional-model".to_owned(),
                    version: 1,
                    model_artifact_ref: "transaction-model-v1".to_owned(),
                    environment_id: "counter".to_owned(),
                    environment_version: "v1".to_owned(),
                    training_dataset_id: "training-v1".to_owned(),
                },
            )
            .expect("register incumbent");
        registry
            .evaluate_candidate(
                "transactional-model",
                1,
                RegistryEvaluation {
                    evaluation_dataset_id: "holdout-v1".to_owned(),
                    metric_id: "rmse".to_owned(),
                    direction: ScoreDirection::LowerIsBetter,
                    sample_count: 2,
                    score: 1.0,
                    resource_cost: 0.0,
                    uncertainty_calibrated: true,
                },
                policy,
            )
            .expect("evaluate incumbent");
        registry
            .promote("transactional-model", 1, policy)
            .expect("promote incumbent");

        let mut staged_registry = registry.clone();
        artifact_store
            .register_model_candidate(
                &mut staged_registry,
                ModelCandidateSpec {
                    id: "transactional-model".to_owned(),
                    version: 2,
                    model_artifact_ref: "transaction-model-v2".to_owned(),
                    environment_id: "counter".to_owned(),
                    environment_version: "v1".to_owned(),
                    training_dataset_id: "training-v2".to_owned(),
                },
            )
            .expect("register candidate");
        staged_registry
            .evaluate_candidate(
                "transactional-model",
                2,
                RegistryEvaluation {
                    evaluation_dataset_id: "holdout-v1".to_owned(),
                    metric_id: "rmse".to_owned(),
                    direction: ScoreDirection::LowerIsBetter,
                    sample_count: 2,
                    score: 0.5,
                    resource_cost: 0.0,
                    uncertainty_calibrated: true,
                },
                policy,
            )
            .expect("evaluate candidate");
        staged_registry
            .promote("transactional-model", 2, policy)
            .expect("stage candidate promotion");

        artifact_store
            .put("occupied-registry-reference", DataValue::Null)
            .expect("occupy immutable registry reference");
        let incumbent_snapshot = registry.clone();
        assert!(matches!(
            persist_model_registry(
                &mut artifact_store,
                &mut registry,
                staged_registry,
                "occupied-registry-reference",
            ),
            Err(LearningCycleError::Artifact(
                ModelArtifactError::ReferenceConflict
            ))
        ));
        assert_eq!(registry, incumbent_snapshot);
        assert_eq!(
            registry
                .active("transactional-model")
                .map(|record| record.spec.version),
            Some(1)
        );
        assert_eq!(
            registry
                .get("transactional-model", 1)
                .map(|record| record.status),
            Some(ModelStatus::Active)
        );
        assert_eq!(registry.get("transactional-model", 2), None);

        drop(artifact_store);
        std::fs::remove_file(path).expect("remove artifact store");
    }

    #[test]
    fn research_cycle_preserves_execution_report_when_later_learning_fails() {
        let journal_path = temporary_path("journal");
        let artifact_path = temporary_path("artifacts");
        let mut journal = ExperienceJournal::open(&journal_path).expect("journal");
        let mut artifact_store = ModelArtifactStore::open(&artifact_path).expect("artifacts");
        let mut adapter = CounterEnvironment::new();
        let mut candidate_model =
            ActionDeltaModel::new("research-candidate", 1).expect("candidate model");
        let mut hypothesis_registry = HypothesisRegistry::default();
        let hypothesis_policy = HypothesisPolicy {
            minimum_evidence_count: 1,
            support_probability: 0.8,
            refutation_probability: 0.2,
        };
        hypothesis_registry
            .insert(
                HypothesisSpec {
                    id: "advance-increases-position".to_owned(),
                    claim: DataValue::Text("advance increases position".to_owned()),
                    description: "one advance increases the position observation".to_owned(),
                    prior_probability: 0.5,
                    source_dataset_id: Some("initial-discovery".to_owned()),
                },
                hypothesis_policy,
            )
            .expect("hypothesis");

        let experiments = [ExperimentCandidate {
            id: "advance-once".to_owned(),
            specification: DataValue::Text("apply one reversible advance action".to_owned()),
            observation_probability_if_true: 0.9,
            observation_probability_if_false: 0.1,
            resource_cost: 1.0,
            risk: 0.01,
            irreversible: false,
        }];
        let action_mappings = [ExperimentActionMapping {
            experiment_id: "advance-once".to_owned(),
            action: ActionProposal {
                action_id: "advance".to_owned(),
                arguments: DataValue::Object(Default::default()),
            },
        }];
        let validation_samples = [
            TransitionSample {
                action_id: "advance".to_owned(),
                before: DataValue::object([("position".to_owned(), DataValue::Number(10.0))]),
                after: DataValue::object([("position".to_owned(), DataValue::Number(11.0))]),
            },
            TransitionSample {
                action_id: "advance".to_owned(),
                before: DataValue::object([("position".to_owned(), DataValue::Number(20.0))]),
                after: DataValue::object([("position".to_owned(), DataValue::Number(21.0))]),
            },
        ];
        let promotion_policy = ModelPromotionPolicy {
            minimum_evaluation_samples: 2,
            minimum_improvement: 0.0,
            resource_cost_weight: 0.0,
            require_calibrated_uncertainty: false,
        };

        let mut model_registry = ModelRegistry::default();
        let report = run_autonomous_research_cycle(
            AutonomousResearchContext {
                adapter: &mut adapter,
                active_model: &active_model(),
                candidate_model: &mut candidate_model,
                hypothesis_registry: &mut hypothesis_registry,
                journal: &mut journal,
                artifact_store: &mut artifact_store,
                model_registry: &mut model_registry,
            },
            AutonomousResearchRequest {
                hypothesis_id: "advance-increases-position",
                experiments: &experiments,
                action_mappings: &action_mappings,
                validation_samples: &validation_samples,
                selection_policy: ExperimentSelectionPolicy {
                    maximum_resource_cost: 10.0,
                    maximum_risk: 0.1,
                    resource_cost_weight: 0.0,
                    risk_weight: 0.0,
                    allow_irreversible: false,
                },
                hypothesis_policy,
                promotion_policy,
                config: AutonomousResearchConfig {
                    experiment: ExperimentExecutionConfig {
                        runtime: RuntimeConfig {
                            execution_id: "research-run-1".to_owned(),
                            episode_id: "research-episode".to_owned(),
                            maximum_steps: 1,
                            authorizer: ActionAuthorizer::new(ActionAuthorizationPolicy::new(
                                ActionRisk::Reversible,
                            )),
                            planning: PlanningConfig {
                                horizon: 1,
                                beam_width: 1,
                                uncertainty_penalty: 0.0,
                                uncalibrated_prediction_penalty: 0.0,
                            },
                        },
                        evidence_dataset_id: "experiment-evidence-v1".to_owned(),
                        evidence_rationale: "final position observed after intervention".to_owned(),
                        hypothesis_registry_artifact_ref: "hypotheses-after-run-1".to_owned(),
                    },
                    learning: LearningCycleConfig {
                        episode_id: "research-episode".to_owned(),
                        training_dataset_id: "episode-training-v1".to_owned(),
                        validation_dataset_id: "model-holdout-v1".to_owned(),
                        model_id: "research-candidate".to_owned(),
                        model_version: 1,
                        model_artifact_ref: "research-candidate-artifact-v1".to_owned(),
                        model_registry_artifact_ref: "model-registry-after-run-1".to_owned(),
                        environment_id: "research-counter".to_owned(),
                        environment_version: "v1".to_owned(),
                    },
                },
            },
            AutonomousResearchCallbacks {
                utility: |state: &DataValue| {
                    state
                        .get("position")
                        .and_then(DataValue::as_f64)
                        .unwrap_or(0.0)
                },
                positive_outcome: |state: &DataValue| {
                    state
                        .get("position")
                        .and_then(DataValue::as_f64)
                        .is_some_and(|position| position > 0.0)
                },
                evaluate: |model: &ActionDeltaModel, samples: &[TransitionSample]| {
                    let measured = evaluate_model(model, "model-holdout-v1", samples)
                        .map_err(|error| error.to_string())?;
                    Ok(RegistryEvaluation {
                        evaluation_dataset_id: measured.evaluation_dataset_id,
                        metric_id: "rmse".to_owned(),
                        direction: ScoreDirection::LowerIsBetter,
                        sample_count: measured.evaluated_transitions,
                        score: measured.root_mean_squared_error,
                        resource_cost: 1.0,
                        uncertainty_calibrated: measured.calibrated_predictions
                            == measured.predicted_fields,
                    })
                },
            },
        )
        .expect("research cycle");

        assert_eq!(report.runtime.steps.len(), 1);
        assert_eq!(
            report
                .runtime
                .final_observation
                .payload
                .get("position")
                .and_then(DataValue::as_f64),
            Some(1.0)
        );
        let updated_hypothesis = report
            .evidence_commit
            .hypothesis()
            .expect("hypothesis evidence update");
        assert!(report.evidence_commit.is_persisted());
        assert_eq!(
            updated_hypothesis.status,
            crate::reasoning::HypothesisStatus::Supported
        );
        assert!((updated_hypothesis.posterior_probability - 0.9).abs() < 1e-12);
        let learning = report.learning.expect("learning outcome");
        assert!(learning.promoted);
        assert_eq!(learning.training_samples, 1);
        assert_eq!(learning.validation_samples, 2);

        let restored_hypotheses = artifact_store
            .load_hypothesis_registry("hypotheses-after-run-1", hypothesis_policy)
            .expect("restore hypothesis registry");
        assert_eq!(restored_hypotheses, hypothesis_registry);
        let restored_models = artifact_store
            .load_model_registry("model-registry-after-run-1")
            .expect("restore model registry");
        assert_eq!(
            restored_models
                .active("research-candidate")
                .map(|record| record.spec.version),
            Some(1)
        );

        // A successful environment effect must remain reportable when a later
        // candidate-evaluation stage fails. The incumbent registry entry must
        // remain active and no candidate artifact may be published.
        hypothesis_registry
            .insert(
                HypothesisSpec {
                    id: "advance-increases-position-v2".to_owned(),
                    claim: DataValue::Text("advance increases the position observation".to_owned()),
                    description: "independent hypothesis for the injected learning failure"
                        .to_owned(),
                    prior_probability: 0.5,
                    source_dataset_id: Some("independent-discovery-v2".to_owned()),
                },
                hypothesis_policy,
            )
            .expect("second hypothesis");
        let mut second_candidate_model =
            ActionDeltaModel::new("research-candidate", 2).expect("second candidate model");
        let second_report = run_autonomous_research_cycle(
            AutonomousResearchContext {
                adapter: &mut adapter,
                active_model: &active_model(),
                candidate_model: &mut second_candidate_model,
                hypothesis_registry: &mut hypothesis_registry,
                journal: &mut journal,
                artifact_store: &mut artifact_store,
                model_registry: &mut model_registry,
            },
            AutonomousResearchRequest {
                hypothesis_id: "advance-increases-position-v2",
                experiments: &experiments,
                action_mappings: &action_mappings,
                validation_samples: &validation_samples,
                selection_policy: ExperimentSelectionPolicy {
                    maximum_resource_cost: 10.0,
                    maximum_risk: 0.1,
                    resource_cost_weight: 0.0,
                    risk_weight: 0.0,
                    allow_irreversible: false,
                },
                hypothesis_policy,
                promotion_policy,
                config: AutonomousResearchConfig {
                    experiment: ExperimentExecutionConfig {
                        runtime: RuntimeConfig {
                            execution_id: "research-run-2".to_owned(),
                            episode_id: "research-episode".to_owned(),
                            maximum_steps: 1,
                            authorizer: ActionAuthorizer::new(ActionAuthorizationPolicy::new(
                                ActionRisk::Reversible,
                            )),
                            planning: PlanningConfig {
                                horizon: 1,
                                beam_width: 1,
                                uncertainty_penalty: 0.0,
                                uncalibrated_prediction_penalty: 0.0,
                            },
                        },
                        evidence_dataset_id: "experiment-evidence-v2".to_owned(),
                        evidence_rationale: "second intervention outcome".to_owned(),
                        hypothesis_registry_artifact_ref: "hypotheses-after-run-2".to_owned(),
                    },
                    learning: LearningCycleConfig {
                        episode_id: "research-episode".to_owned(),
                        training_dataset_id: "episode-training-v2".to_owned(),
                        validation_dataset_id: "model-holdout-v2".to_owned(),
                        model_id: "research-candidate".to_owned(),
                        model_version: 2,
                        model_artifact_ref: "research-candidate-artifact-v2".to_owned(),
                        model_registry_artifact_ref: "model-registry-after-run-2".to_owned(),
                        environment_id: "research-counter".to_owned(),
                        environment_version: "v1".to_owned(),
                    },
                },
            },
            AutonomousResearchCallbacks {
                utility: |state: &DataValue| {
                    state
                        .get("position")
                        .and_then(DataValue::as_f64)
                        .unwrap_or(0.0)
                },
                positive_outcome: |state: &DataValue| {
                    state
                        .get("position")
                        .and_then(DataValue::as_f64)
                        .is_some_and(|position| position > 0.0)
                },
                evaluate: |_model: &ActionDeltaModel, _samples: &[TransitionSample]| {
                    Err("injected held-out evaluation failure".to_owned())
                },
            },
        )
        .expect("execution report survives learning failure");

        assert_eq!(second_report.runtime.steps.len(), 1);
        assert!(second_report.runtime.steps[0].outcome.completed);
        assert_eq!(
            second_report
                .runtime
                .final_observation
                .payload
                .get("position")
                .and_then(DataValue::as_f64),
            Some(2.0)
        );
        assert!(second_report.evidence_commit.is_persisted());
        assert!(matches!(
            second_report.learning,
            Err(LearningCycleError::EvaluationFailed(message))
                if message == "injected held-out evaluation failure"
        ));
        assert_eq!(
            model_registry
                .active("research-candidate")
                .map(|record| record.spec.version),
            Some(1)
        );
        assert_eq!(model_registry.len(), 1);
        assert!(artifact_store
            .get("research-candidate-artifact-v2")
            .is_none());

        // An adapter may report an incomplete action after a real effect has
        // occurred. Preserve its journaled runtime report, but do not classify
        // the observation as evidence or train/promote a candidate from it.
        adapter.complete_actions = false;
        hypothesis_registry
            .insert(
                HypothesisSpec {
                    id: "advance-increases-position-v3".to_owned(),
                    claim: DataValue::Text("advance increases the position observation".to_owned()),
                    description: "hypothesis for an incomplete execution".to_owned(),
                    prior_probability: 0.5,
                    source_dataset_id: Some("independent-discovery-v3".to_owned()),
                },
                hypothesis_policy,
            )
            .expect("third hypothesis");
        let mut third_candidate_model =
            ActionDeltaModel::new("research-candidate", 3).expect("third candidate model");
        let incomplete = run_autonomous_research_cycle(
            AutonomousResearchContext {
                adapter: &mut adapter,
                active_model: &active_model(),
                candidate_model: &mut third_candidate_model,
                hypothesis_registry: &mut hypothesis_registry,
                journal: &mut journal,
                artifact_store: &mut artifact_store,
                model_registry: &mut model_registry,
            },
            AutonomousResearchRequest {
                hypothesis_id: "advance-increases-position-v3",
                experiments: &experiments,
                action_mappings: &action_mappings,
                validation_samples: &validation_samples,
                selection_policy: ExperimentSelectionPolicy {
                    maximum_resource_cost: 10.0,
                    maximum_risk: 0.1,
                    resource_cost_weight: 0.0,
                    risk_weight: 0.0,
                    allow_irreversible: false,
                },
                hypothesis_policy,
                promotion_policy,
                config: AutonomousResearchConfig {
                    experiment: ExperimentExecutionConfig {
                        runtime: RuntimeConfig {
                            execution_id: "research-run-3".to_owned(),
                            episode_id: "research-episode".to_owned(),
                            maximum_steps: 1,
                            authorizer: ActionAuthorizer::new(ActionAuthorizationPolicy::new(
                                ActionRisk::Reversible,
                            )),
                            planning: PlanningConfig {
                                horizon: 1,
                                beam_width: 1,
                                uncertainty_penalty: 0.0,
                                uncalibrated_prediction_penalty: 0.0,
                            },
                        },
                        evidence_dataset_id: "experiment-evidence-v3".to_owned(),
                        evidence_rationale: "incomplete intervention must not become evidence"
                            .to_owned(),
                        hypothesis_registry_artifact_ref: "hypotheses-after-run-3".to_owned(),
                    },
                    learning: LearningCycleConfig {
                        episode_id: "research-episode".to_owned(),
                        training_dataset_id: "episode-training-v3".to_owned(),
                        validation_dataset_id: "model-holdout-v3".to_owned(),
                        model_id: "research-candidate".to_owned(),
                        model_version: 3,
                        model_artifact_ref: "research-candidate-artifact-v3".to_owned(),
                        model_registry_artifact_ref: "model-registry-after-run-3".to_owned(),
                        environment_id: "research-counter".to_owned(),
                        environment_version: "v1".to_owned(),
                    },
                },
            },
            AutonomousResearchCallbacks {
                utility: |state: &DataValue| {
                    state
                        .get("position")
                        .and_then(DataValue::as_f64)
                        .unwrap_or(0.0)
                },
                positive_outcome: |state: &DataValue| {
                    state
                        .get("position")
                        .and_then(DataValue::as_f64)
                        .is_some_and(|position| position > 0.0)
                },
                evaluate: |_model: &ActionDeltaModel, _samples: &[TransitionSample]| {
                    panic!("incomplete experiments must not reach candidate evaluation")
                },
            },
        )
        .expect_err("incomplete environment outcome must reject the experiment");
        let runtime = incomplete
            .runtime_report()
            .expect("incomplete action retains its runtime report");
        assert_eq!(runtime.steps.len(), 1);
        assert_eq!(
            runtime.termination,
            crate::runtime::RuntimeTermination::EnvironmentReportedIncomplete
        );
        assert!(!runtime.steps[0].outcome.completed);
        assert_eq!(runtime.steps[0].action_id, "advance");
        assert_eq!(
            runtime
                .final_observation
                .payload
                .get("position")
                .and_then(DataValue::as_f64),
            Some(3.0)
        );
        assert!(hypothesis_registry
            .get("advance-increases-position-v3")
            .expect("third hypothesis remains")
            .evidence
            .is_empty());
        assert_eq!(model_registry.len(), 1);
        assert!(artifact_store
            .get("research-candidate-artifact-v3")
            .is_none());

        drop(artifact_store);
        drop(journal);

        let restored_journal = ExperienceJournal::open(&journal_path).expect("restore journal");
        assert!(restored_journal.records().iter().any(|record| {
            matches!(
                &record.event,
                crate::experience::ExperienceEvent::ActionCompleted(outcome)
                    if outcome.action_id == "advance" && !outcome.completed
            )
        }));
        assert!(restored_journal.records().iter().any(|record| {
            matches!(
                &record.event,
                crate::experience::ExperienceEvent::Observation(observation)
                    if observation.episode_id == "research-episode"
                        && observation.payload.get("position").and_then(DataValue::as_f64)
                            == Some(3.0)
            )
        }));
        drop(restored_journal);

        std::fs::remove_file(journal_path).expect("remove journal");
        std::fs::remove_file(artifact_path).expect("remove artifacts");
    }
}
}

// ---- module: runtime ----
pub mod runtime {
//! Safe, bounded receding-horizon execution over an environment adapter.
//!
//! Each action is planned from fresh state. A durable idempotent intent is
//! appended before invoking the adapter. Reusing an execution ID is blocked:
//! generic adapters cannot promise exactly-once external side effects.

use crate::action::{ActionAuthorizer, ActionProposal};
use crate::environment::{
    ActionOutcome, EnvironmentAdapter, EnvironmentDescriptor, ObservationFrame,
};
use crate::experience::ExperienceEvent;
use crate::experience_journal::{ExperienceJournal, IdempotentAppendOutcome, JournalError};
use crate::planning::{plan, PlanningConfig, PlanningError};
use crate::value::DataValue;
use crate::world_model::EnsembleWorldModel;

#[derive(Clone, Debug)]
pub struct RuntimeConfig {
    pub execution_id: String,
    pub episode_id: String,
    pub maximum_steps: usize,
    pub authorizer: ActionAuthorizer,
    pub planning: PlanningConfig,
}

impl RuntimeConfig {
    pub fn validate(&self) -> Result<(), RuntimeError> {
        if self.execution_id.trim().is_empty()
            || self.episode_id.trim().is_empty()
            || self.maximum_steps == 0
        {
            return Err(RuntimeError::InvalidConfiguration);
        }
        if self.planning.horizon == 0
            || self.planning.beam_width == 0
            || !self.planning.uncertainty_penalty.is_finite()
            || self.planning.uncertainty_penalty < 0.0
            || !self.planning.uncalibrated_prediction_penalty.is_finite()
            || self.planning.uncalibrated_prediction_penalty < 0.0
        {
            return Err(RuntimeError::InvalidConfiguration);
        }
        Ok(())
    }

    fn key(&self, suffix: &str) -> String {
        format!("5413/runtime/{}/{}", self.execution_id, suffix)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeTermination {
    StepLimitReached,
    EnvironmentReportedIncomplete,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PredictionErrorMetrics {
    pub numeric_fields: usize,
    pub mean_absolute_error: Option<f64>,
    pub root_mean_squared_error: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeStepReport {
    pub step_index: usize,
    pub action_id: String,
    pub predicted_state: DataValue,
    pub observed_state: DataValue,
    pub prediction_error: PredictionErrorMetrics,
    pub outcome: ActionOutcome,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeReport {
    pub initial_observation: ObservationFrame,
    pub final_observation: ObservationFrame,
    pub steps: Vec<RuntimeStepReport>,
    pub termination: RuntimeTermination,
}

/// Executes only the first action from each plan and replans from the actual
/// next observation. Action arguments remain caller-supplied.
pub fn run_receding_horizon<A, F>(
    adapter: &mut A,
    model: &EnsembleWorldModel,
    candidate_actions: &[ActionProposal],
    config: RuntimeConfig,
    journal: &mut ExperienceJournal,
    utility: F,
) -> Result<RuntimeReport, RuntimeError>
where
    A: EnvironmentAdapter,
    F: Fn(&DataValue) -> f64,
{
    run_receding_horizon_with_selector(
        adapter,
        model,
        config,
        journal,
        |_, _| Ok(candidate_actions.to_vec()),
        utility,
    )
}

/// Executes a bounded episode while obtaining candidate actions from the latest
/// validated observation. The selector is called again after every action and
/// observation, allowing active exploration to adapt to newly measured state.
pub fn run_receding_horizon_with_selector<A, F, S>(
    adapter: &mut A,
    model: &EnsembleWorldModel,
    config: RuntimeConfig,
    journal: &mut ExperienceJournal,
    mut select_actions: S,
    utility: F,
) -> Result<RuntimeReport, RuntimeError>
where
    A: EnvironmentAdapter,
    F: Fn(&DataValue) -> f64,
    S: FnMut(&EnvironmentDescriptor, &DataValue) -> Result<Vec<ActionProposal>, String>,
{
    config.validate()?;
    let descriptor = adapter.descriptor().clone();
    descriptor
        .validate()
        .map_err(|error| RuntimeError::Environment(error.to_string()))?;

    let start_key = config.key("started");
    if journal.has_idempotency_key(&start_key) {
        return Err(RuntimeError::ExecutionAlreadyStarted);
    }

    let initial_observation = adapter
        .observe()
        .map_err(|error| RuntimeError::Environment(error.to_string()))?;
    validate_observation(&descriptor, &initial_observation, &config.episode_id)?;
    match journal.append_idempotent(
        start_key.as_str(),
        &config.episode_id,
        ExperienceEvent::Observation(initial_observation.clone()),
    )? {
        IdempotentAppendOutcome::Appended { .. } => {}
        IdempotentAppendOutcome::AlreadyPresent { .. } => {
            return Err(RuntimeError::ExecutionAlreadyStarted);
        }
    }

    let mut current_observation = initial_observation.clone();
    let mut steps = Vec::with_capacity(config.maximum_steps);
    let mut termination = RuntimeTermination::StepLimitReached;

    for step_index in 0..config.maximum_steps {
        let current_descriptor = adapter.descriptor();
        if current_descriptor.id != descriptor.id
            || current_descriptor.version != descriptor.version
        {
            return Err(RuntimeError::EnvironmentDescriptorChanged);
        }

        let candidate_actions = select_actions(&descriptor, &current_observation.payload)
            .map_err(RuntimeError::ActionSelection)?;
        if candidate_actions.is_empty() {
            return Err(RuntimeError::ActionSelection(
                "selector returned no eligible action proposals".to_owned(),
            ));
        }
        let selected_plan = plan(
            &descriptor,
            config.authorizer,
            model,
            &current_observation.payload,
            &candidate_actions,
            config.planning,
            &utility,
        )
        .map_err(RuntimeError::Planning)?;
        let selected = selected_plan
            .steps
            .first()
            .ok_or(RuntimeError::PlannerReturnedEmptyPlan)?;
        let proposal = selected.action.clone();
        let predicted_state = selected.predicted_state.clone();

        // Re-authorize immediately before recording intent and executing.
        let authorized = config
            .authorizer
            .authorize(&descriptor, proposal.clone())
            .map_err(|error| RuntimeError::Authorization(error.to_string()))?;

        let intent_key = config.key(&format!("step/{step_index}/intent"));
        match journal.append_idempotent(
            intent_key.as_str(),
            &config.episode_id,
            ExperienceEvent::ActionProposed {
                action_id: proposal.action_id.clone(),
                arguments: proposal.arguments.clone(),
            },
        )? {
            IdempotentAppendOutcome::Appended { .. } => {}
            IdempotentAppendOutcome::AlreadyPresent { .. } => {
                return Err(RuntimeError::DuplicateExecutionIntent { step_index });
            }
        }

        // An adapter error after the intent is durable has ambiguous side-effect status.
        let outcome = adapter
            .execute(authorized)
            .map_err(|error| RuntimeError::ExecutionOutcomeAmbiguous(error.to_string()))?;

        // Persist the raw outcome even when it violates the requested action contract.
        append_once(
            journal,
            &config.key(&format!("step/{step_index}/completed")),
            &config.episode_id,
            ExperienceEvent::ActionCompleted(outcome.clone()),
        )?;
        if outcome.action_id != proposal.action_id {
            return Err(RuntimeError::OutcomeActionMismatch {
                expected: proposal.action_id,
                actual: outcome.action_id,
            });
        }

        for (index, observation) in outcome.observations.iter().enumerate() {
            validate_observation(&descriptor, observation, &config.episode_id)?;
            append_once(
                journal,
                &config.key(&format!("step/{step_index}/adapter-observation/{index}")),
                &config.episode_id,
                ExperienceEvent::Observation(observation.clone()),
            )?;
        }

        let observed = adapter
            .observe()
            .map_err(|error| RuntimeError::Environment(error.to_string()))?;
        validate_observation(&descriptor, &observed, &config.episode_id)?;
        append_once(
            journal,
            &config.key(&format!("step/{step_index}/observation")),
            &config.episode_id,
            ExperienceEvent::Observation(observed.clone()),
        )?;

        let prediction_error = prediction_error(&predicted_state, &observed.payload);
        append_once(
            journal,
            &config.key(&format!("step/{step_index}/prediction-evaluation")),
            &config.episode_id,
            ExperienceEvent::PredictionEvaluated {
                action_id: proposal.action_id.clone(),
                predicted: predicted_state.clone(),
                observed: observed.payload.clone(),
            },
        )?;

        steps.push(RuntimeStepReport {
            step_index,
            action_id: proposal.action_id,
            predicted_state,
            observed_state: observed.payload.clone(),
            prediction_error,
            outcome: outcome.clone(),
        });
        current_observation = observed;

        if !outcome.completed {
            termination = RuntimeTermination::EnvironmentReportedIncomplete;
            break;
        }
    }

    Ok(RuntimeReport {
        initial_observation,
        final_observation: current_observation,
        steps,
        termination,
    })
}

fn validate_observation(
    descriptor: &EnvironmentDescriptor,
    observation: &ObservationFrame,
    expected_episode_id: &str,
) -> Result<(), RuntimeError> {
    descriptor
        .validate_observation(observation)
        .map_err(|error| RuntimeError::Environment(error.to_string()))?;
    if observation.episode_id != expected_episode_id {
        return Err(RuntimeError::EpisodeMismatch {
            expected: expected_episode_id.to_owned(),
            actual: observation.episode_id.clone(),
        });
    }
    observation
        .payload
        .validate_finite()
        .map_err(|_| RuntimeError::InvalidObservation)
}

fn append_once(
    journal: &mut ExperienceJournal,
    key: &str,
    episode_id: &str,
    event: ExperienceEvent,
) -> Result<(), RuntimeError> {
    match journal.append_idempotent(key, episode_id, event)? {
        IdempotentAppendOutcome::Appended { .. }
        | IdempotentAppendOutcome::AlreadyPresent { .. } => Ok(()),
    }
}

fn prediction_error(predicted: &DataValue, observed: &DataValue) -> PredictionErrorMetrics {
    let mut absolute_error = 0.0;
    let mut squared_error = 0.0;
    let mut fields = 0usize;

    if let (Some(predicted), Some(observed)) = (predicted.as_object(), observed.as_object()) {
        for (name, predicted_value) in predicted {
            let Some(predicted_number) = predicted_value.as_f64() else {
                continue;
            };
            let Some(observed_number) = observed.get(name).and_then(DataValue::as_f64) else {
                continue;
            };
            let error = predicted_number - observed_number;
            absolute_error += error.abs();
            squared_error += error * error;
            fields += 1;
        }
    }

    PredictionErrorMetrics {
        numeric_fields: fields,
        mean_absolute_error: (fields > 0).then_some(absolute_error / fields as f64),
        root_mean_squared_error: (fields > 0).then_some((squared_error / fields as f64).sqrt()),
    }
}

#[derive(Debug)]
pub enum RuntimeError {
    InvalidConfiguration,
    ExecutionAlreadyStarted,
    DuplicateExecutionIntent { step_index: usize },
    Environment(String),
    EnvironmentDescriptorChanged,
    Authorization(String),
    ActionSelection(String),
    Planning(PlanningError),
    PlannerReturnedEmptyPlan,
    ExecutionOutcomeAmbiguous(String),
    OutcomeActionMismatch { expected: String, actual: String },
    EpisodeMismatch { expected: String, actual: String },
    InvalidObservation,
    Journal(JournalError),
}

impl From<JournalError> for RuntimeError {
    fn from(error: JournalError) -> Self {
        Self::Journal(error)
    }
}

impl std::fmt::Display for RuntimeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfiguration => write!(formatter, "runtime configuration is invalid"),
            Self::ExecutionAlreadyStarted => write!(formatter, "execution ID has already been used; automatic replay is blocked"),
            Self::DuplicateExecutionIntent { step_index } => write!(formatter, "step {step_index} already has a durable intent; automatic replay is blocked"),
            Self::Environment(message) => write!(formatter, "environment operation failed: {message}"),
            Self::EnvironmentDescriptorChanged => write!(formatter, "environment descriptor changed during execution"),
            Self::Authorization(message) => write!(formatter, "action authorization failed: {message}"),
            Self::ActionSelection(message) => write!(formatter, "action selector failed: {message}"),
            Self::Planning(error) => write!(formatter, "planning failed: {error}"),
            Self::PlannerReturnedEmptyPlan => write!(formatter, "planner returned no first step"),
            Self::ExecutionOutcomeAmbiguous(message) => write!(formatter, "adapter execution failed after durable intent; side-effect status is ambiguous: {message}"),
            Self::OutcomeActionMismatch { expected, actual } => write!(formatter, "adapter completed action {actual}, but runtime requested {expected}"),
            Self::EpisodeMismatch { expected, actual } => write!(formatter, "observation episode mismatch: expected {expected}, received {actual}"),
            Self::InvalidObservation => write!(formatter, "observation contains non-finite values"),
            Self::Journal(error) => write!(formatter, "journal operation failed: {error}"),
        }
    }
}

impl std::error::Error for RuntimeError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::{ActionAuthorizationPolicy, ActionDescriptor, ActionRisk};
    use crate::environment::{EnvironmentDescriptor, EnvironmentError};
    use crate::learning::TransitionSample;
    use crate::schema::{FieldSpec, SchemaDefinition, ValueKind};
    use crate::world_model::{ActionDeltaModel, PredictiveModel};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn test_path() -> std::path::PathBuf {
        let id = NEXT_FILE_ID.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("5413-runtime-{}-{id}.bin", std::process::id()))
    }

    struct CounterEnvironment {
        descriptor: EnvironmentDescriptor,
        position: f64,
        sequence: u64,
        executed: usize,
    }

    impl CounterEnvironment {
        fn new() -> Self {
            Self {
                descriptor: EnvironmentDescriptor {
                    id: "counter".to_owned(),
                    version: "v1".to_owned(),
                    observation_schemas: vec![SchemaDefinition {
                        id: "counter-state".to_owned(),
                        version: 1,
                        fields: vec![FieldSpec {
                            name: "position".to_owned(),
                            kind: ValueKind::Number,
                            required: true,
                        }],
                        allow_additional_fields: false,
                    }],
                    actions: vec![ActionDescriptor {
                        id: "advance".to_owned(),
                        arguments: SchemaDefinition {
                            id: "empty-args".to_owned(),
                            version: 1,
                            fields: Vec::new(),
                            allow_additional_fields: false,
                        },
                        risk: ActionRisk::Reversible,
                    }],
                    supports_reset: false,
                },
                position: 0.0,
                sequence: 0,
                executed: 0,
            }
        }

        fn next_frame(&mut self) -> ObservationFrame {
            let frame = ObservationFrame {
                environment_id: "counter".to_owned(),
                session_id: "session-1".to_owned(),
                episode_id: "episode-1".to_owned(),
                sequence: self.sequence,
                observed_at_millis: self.sequence,
                schema_id: "counter-state".to_owned(),
                schema_version: 1,
                payload: DataValue::object([(
                    "position".to_owned(),
                    DataValue::Number(self.position),
                )]),
            };
            self.sequence += 1;
            frame
        }
    }

    impl EnvironmentAdapter for CounterEnvironment {
        fn descriptor(&self) -> &EnvironmentDescriptor {
            &self.descriptor
        }

        fn observe(&mut self) -> Result<ObservationFrame, EnvironmentError> {
            Ok(self.next_frame())
        }

        fn execute(
            &mut self,
            _action: crate::action::AuthorizedAction,
        ) -> Result<ActionOutcome, EnvironmentError> {
            self.position += 1.0;
            self.executed += 1;
            Ok(ActionOutcome {
                action_id: "advance".to_owned(),
                completed: true,
                observations: Vec::new(),
                feedback: DataValue::Null,
            })
        }
    }

    fn trained_model() -> EnsembleWorldModel {
        let mut learner = ActionDeltaModel::new("counter-delta", 1).expect("model");
        learner
            .fit(
                "training",
                &[
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(0.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(1.0))]),
                    },
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(3.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(4.0))]),
                    },
                ],
            )
            .expect("fit");
        EnsembleWorldModel::new(vec![Box::new(learner) as Box<dyn PredictiveModel>])
            .expect("ensemble")
    }

    fn config(execution_id: &str, maximum_steps: usize) -> RuntimeConfig {
        RuntimeConfig {
            execution_id: execution_id.to_owned(),
            episode_id: "episode-1".to_owned(),
            maximum_steps,
            authorizer: ActionAuthorizer::new(ActionAuthorizationPolicy::new(
                ActionRisk::Reversible,
            )),
            planning: PlanningConfig {
                horizon: 2,
                beam_width: 2,
                uncertainty_penalty: 0.0,
                uncalibrated_prediction_penalty: 0.0,
            },
        }
    }

    fn actions() -> [ActionProposal; 1] {
        [ActionProposal {
            action_id: "advance".to_owned(),
            arguments: DataValue::object(std::iter::empty()),
        }]
    }

    #[test]
    fn runtime_replans_and_measures_predictions() {
        let path = test_path();
        let mut journal = ExperienceJournal::open(&path).expect("journal");
        let mut environment = CounterEnvironment::new();
        let report = run_receding_horizon(
            &mut environment,
            &trained_model(),
            &actions(),
            config("run-1", 2),
            &mut journal,
            |state| {
                state
                    .get("position")
                    .and_then(DataValue::as_f64)
                    .unwrap_or(0.0)
            },
        )
        .expect("runtime");
        assert_eq!(report.steps.len(), 2);
        assert_eq!(environment.executed, 2);
        assert_eq!(
            report
                .final_observation
                .payload
                .get("position")
                .and_then(DataValue::as_f64),
            Some(2.0)
        );
        assert!(report.steps.iter().all(|step| {
            step.prediction_error.mean_absolute_error == Some(0.0)
                && step.prediction_error.root_mean_squared_error == Some(0.0)
        }));
        assert_eq!(journal.records().len(), 9);

        let retry = run_receding_horizon(
            &mut environment,
            &trained_model(),
            &actions(),
            config("run-1", 1),
            &mut journal,
            |_| 1.0,
        );
        assert!(matches!(retry, Err(RuntimeError::ExecutionAlreadyStarted)));
        assert_eq!(environment.executed, 2);
        drop(journal);
        std::fs::remove_file(path).expect("cleanup");
    }

    #[test]
    fn retry_is_blocked_before_observation_or_execution() {
        let path = test_path();
        let mut journal = ExperienceJournal::open(&path).expect("journal");
        let mut environment = CounterEnvironment::new();
        let world = trained_model();
        let cfg = config("blocked", 1);
        run_receding_horizon(
            &mut environment,
            &world,
            &actions(),
            cfg.clone(),
            &mut journal,
            |_| 1.0,
        )
        .expect("first run");
        let sequence_before_retry = environment.sequence;
        let retry = run_receding_horizon(
            &mut environment,
            &world,
            &actions(),
            cfg,
            &mut journal,
            |_| 1.0,
        );
        assert!(matches!(retry, Err(RuntimeError::ExecutionAlreadyStarted)));
        assert_eq!(environment.sequence, sequence_before_retry);
        assert_eq!(environment.executed, 1);
        drop(journal);
        std::fs::remove_file(path).expect("cleanup");
    }
}
}

// ---- module: safe_exploration ----
pub mod safe_exploration {
//! Reset-aware, globally budgeted multi-episode active exploration.
//!
//! This supervisor executes one action per runtime invocation so it can account
//! for the selected proposal's declared resource cost before starting another
//! action. It requires an explicit environment reset contract for multi-episode
//! runs and preserves completed results when later work fails.

use crate::active_exploration::{
    run_model_disagreement_exploration, ActiveExplorationReport, ActiveExplorationRequest,
};
use crate::environment::{EnvironmentAdapter, LifecycleOutcome};
use crate::experience::ExperienceEvent;
use crate::experience_journal::{ExperienceJournal, IdempotentAppendOutcome};
use crate::experiment_selection::{
    ExperimentSelectionError, ModelExplorationCandidate, ModelExplorationPolicy,
};
use crate::runtime::{RuntimeConfig, RuntimeStepReport};
use crate::value::DataValue;
use crate::world_model::EnsembleWorldModel;
use std::collections::BTreeSet;

#[derive(Clone, Debug)]
pub struct SafeExplorationRequest {
    pub candidate_actions: Vec<ModelExplorationCandidate>,
    pub maximum_actions_per_plan: usize,
    pub selection_policy: ModelExplorationPolicy,
    /// Supplies the initial episode ID and a base execution ID. Each step gets
    /// a derived unique execution ID; this config's maximum_steps is ignored.
    pub runtime: RuntimeConfig,
    pub maximum_episodes: usize,
    pub maximum_steps_per_episode: usize,
    pub maximum_total_steps: usize,
    pub maximum_total_resource_cost: f64,
}

impl SafeExplorationRequest {
    pub fn validate(
        &self,
        adapter: &impl EnvironmentAdapter,
        model: &EnsembleWorldModel,
    ) -> Result<(), SafeExplorationError> {
        self.runtime
            .validate()
            .map_err(|_| SafeExplorationError::InvalidRequest)?;
        self.selection_policy
            .validate()
            .map_err(SafeExplorationError::Selection)?;
        if self.candidate_actions.is_empty()
            || self.maximum_actions_per_plan == 0
            || self.maximum_episodes == 0
            || self.maximum_steps_per_episode == 0
            || self.maximum_total_steps == 0
            || !self.maximum_total_resource_cost.is_finite()
            || self.maximum_total_resource_cost < 0.0
            || self.runtime.maximum_steps != 1
            || model.len() < 2
        {
            return Err(SafeExplorationError::InvalidRequest);
        }
        let mut candidate_ids = BTreeSet::new();
        for candidate in &self.candidate_actions {
            candidate
                .validate()
                .map_err(SafeExplorationError::Selection)?;
            if !candidate_ids.insert(candidate.id.as_str()) {
                return Err(SafeExplorationError::Selection(
                    ExperimentSelectionError::DuplicateCandidate,
                ));
            }
        }
        if self.maximum_episodes > 1 && !adapter.descriptor().supports_reset {
            return Err(SafeExplorationError::ResetUnsupported);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SafeExplorationTermination {
    EpisodeBudgetReached,
    StepBudgetReached,
    ResourceBudgetReached,
    StoppedAfterFailure,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SafeExplorationFailure {
    ResetFailed(String),
    ResetJournalFailed(String),
    ResetIntentAlreadyPresent,
    ResetReturnedEmptyEpisodeId,
    ResetReusedEpisodeId(String),
    DescriptorChangedAfterReset,
    ExplorationFailed(String),
    RuntimeReportShapeMismatch,
    ActionReportedIncomplete,
    MissingActionIntent,
    SelectedActionMissingFromRanking,
    NumericalOverflow,
}

#[derive(Debug)]
pub struct SafeExplorationEpisodeReport {
    pub episode_index: usize,
    pub episode_id: String,
    /// The reset result that created this episode; absent for the initial episode.
    pub reset_before: Option<LifecycleOutcome>,
    pub rankings: Vec<crate::experiment_selection::ModelExplorationRanking>,
    pub steps: Vec<RuntimeStepReport>,
    pub resource_cost: f64,
}

#[derive(Debug)]
pub struct SafeExplorationReport {
    pub episodes: Vec<SafeExplorationEpisodeReport>,
    pub total_steps: usize,
    pub total_resource_cost: f64,
    pub termination: SafeExplorationTermination,
    pub failure: Option<SafeExplorationFailure>,
}

/// Runs multiple bounded exploration episodes under one total step and cost
/// budget. Each step is a separate one-step active-exploration run so the
/// supervisor can account for the exact selected proposal before continuing.
///
/// Reset is called only between episodes and only when the descriptor declares
/// reset support. A reset's returned episode ID is validated and used for the
/// next runtime call. Reset outcomes are reported here; the current journal
/// event schema does not persist lifecycle-reset events.
pub fn run_safe_exploration<A, U>(
    adapter: &mut A,
    model: &EnsembleWorldModel,
    request: SafeExplorationRequest,
    journal: &mut ExperienceJournal,
    utility: U,
) -> Result<SafeExplorationReport, SafeExplorationError>
where
    A: EnvironmentAdapter,
    U: Fn(&DataValue) -> f64,
{
    request.validate(adapter, model)?;
    let initial_descriptor = adapter.descriptor().clone();
    initial_descriptor
        .validate()
        .map_err(|error| SafeExplorationError::InvalidEnvironment(error.to_string()))?;

    let mut episode_ids = BTreeSet::new();
    episode_ids.insert(request.runtime.episode_id.clone());
    let mut current_episode_id = request.runtime.episode_id.clone();
    let mut episodes = Vec::with_capacity(request.maximum_episodes);
    let mut total_steps = 0usize;
    let mut total_resource_cost = 0.0;
    let mut termination = SafeExplorationTermination::EpisodeBudgetReached;
    let mut failure = None;

    for episode_index in 0..request.maximum_episodes {
        let reset_before = if episode_index == 0 {
            None
        } else {
            let previous_episode_id = current_episode_id.clone();
            let intent_key = format!(
                "{}/episode/{episode_index}/reset/requested",
                request.runtime.execution_id
            );
            let intent = ExperienceEvent::EnvironmentResetStarted {
                previous_episode_id: previous_episode_id.clone(),
            };
            match journal.append_idempotent(&intent_key, &previous_episode_id, intent) {
                Ok(IdempotentAppendOutcome::Appended { .. }) => {}
                Ok(IdempotentAppendOutcome::AlreadyPresent { .. }) => {
                    failure = Some(SafeExplorationFailure::ResetIntentAlreadyPresent);
                    termination = SafeExplorationTermination::StoppedAfterFailure;
                    break;
                }
                Err(error) => {
                    failure = Some(SafeExplorationFailure::ResetJournalFailed(
                        error.to_string(),
                    ));
                    termination = SafeExplorationTermination::StoppedAfterFailure;
                    break;
                }
            }

            let outcome = match adapter.reset() {
                Ok(outcome) => outcome,
                Err(error) => {
                    failure = Some(SafeExplorationFailure::ResetFailed(error.to_string()));
                    termination = SafeExplorationTermination::StoppedAfterFailure;
                    break;
                }
            };
            if outcome.episode_id.trim().is_empty() {
                failure = Some(SafeExplorationFailure::ResetReturnedEmptyEpisodeId);
                termination = SafeExplorationTermination::StoppedAfterFailure;
                episodes.push(SafeExplorationEpisodeReport {
                    episode_index,
                    episode_id: outcome.episode_id.clone(),
                    reset_before: Some(outcome),
                    rankings: Vec::new(),
                    steps: Vec::new(),
                    resource_cost: 0.0,
                });
                break;
            }

            let completion_key = format!(
                "{}/episode/{episode_index}/reset/completed",
                request.runtime.execution_id
            );
            let completion = ExperienceEvent::EnvironmentResetCompleted {
                previous_episode_id: previous_episode_id.clone(),
                new_episode_id: outcome.episode_id.clone(),
            };
            match journal.append_idempotent(&completion_key, &outcome.episode_id, completion) {
                Ok(IdempotentAppendOutcome::Appended { .. })
                | Ok(IdempotentAppendOutcome::AlreadyPresent { .. }) => {}
                Err(error) => {
                    failure = Some(SafeExplorationFailure::ResetJournalFailed(
                        error.to_string(),
                    ));
                    termination = SafeExplorationTermination::StoppedAfterFailure;
                    episodes.push(SafeExplorationEpisodeReport {
                        episode_index,
                        episode_id: outcome.episode_id.clone(),
                        reset_before: Some(outcome),
                        rankings: Vec::new(),
                        steps: Vec::new(),
                        resource_cost: 0.0,
                    });
                    break;
                }
            }

            if !episode_ids.insert(outcome.episode_id.clone()) {
                failure = Some(SafeExplorationFailure::ResetReusedEpisodeId(
                    outcome.episode_id.clone(),
                ));
                termination = SafeExplorationTermination::StoppedAfterFailure;
                episodes.push(SafeExplorationEpisodeReport {
                    episode_index,
                    episode_id: outcome.episode_id.clone(),
                    reset_before: Some(outcome),
                    rankings: Vec::new(),
                    steps: Vec::new(),
                    resource_cost: 0.0,
                });
                break;
            }
            if adapter.descriptor() != &initial_descriptor {
                failure = Some(SafeExplorationFailure::DescriptorChangedAfterReset);
                termination = SafeExplorationTermination::StoppedAfterFailure;
                episodes.push(SafeExplorationEpisodeReport {
                    episode_index,
                    episode_id: outcome.episode_id.clone(),
                    reset_before: Some(outcome),
                    rankings: Vec::new(),
                    steps: Vec::new(),
                    resource_cost: 0.0,
                });
                break;
            }
            current_episode_id = outcome.episode_id.clone();
            Some(outcome)
        };

        let mut episode = SafeExplorationEpisodeReport {
            episode_index,
            episode_id: current_episode_id.clone(),
            reset_before,
            rankings: Vec::new(),
            steps: Vec::new(),
            resource_cost: 0.0,
        };

        for step_index in 0..request.maximum_steps_per_episode {
            if total_steps >= request.maximum_total_steps {
                termination = SafeExplorationTermination::StepBudgetReached;
                break;
            }
            let remaining_cost = request.maximum_total_resource_cost - total_resource_cost;
            if remaining_cost < 0.0 {
                termination = SafeExplorationTermination::ResourceBudgetReached;
                break;
            }

            let eligible_candidates: Vec<ModelExplorationCandidate> = request
                .candidate_actions
                .iter()
                .filter(|candidate| {
                    candidate.resource_cost <= remaining_cost
                        && candidate.resource_cost <= request.selection_policy.maximum_resource_cost
                })
                .cloned()
                .collect();
            if eligible_candidates.is_empty() {
                termination = SafeExplorationTermination::ResourceBudgetReached;
                break;
            }

            let mut selection_policy = request.selection_policy;
            selection_policy.maximum_resource_cost =
                selection_policy.maximum_resource_cost.min(remaining_cost);
            let mut runtime = request.runtime.clone();
            runtime.episode_id = current_episode_id.clone();
            runtime.maximum_steps = 1;
            runtime.execution_id = format!(
                "{}/episode/{episode_index}/step/{step_index}",
                request.runtime.execution_id
            );

            let before_journal_len = journal.len();
            let exploration = run_model_disagreement_exploration(
                adapter,
                model,
                ActiveExplorationRequest {
                    candidate_actions: eligible_candidates,
                    maximum_actions_per_plan: request.maximum_actions_per_plan,
                    selection_policy,
                    runtime,
                },
                journal,
                &utility,
            );
            let ActiveExplorationReport { rankings, runtime } = match exploration {
                Ok(report) => report,
                Err(error) => {
                    failure = Some(SafeExplorationFailure::ExplorationFailed(error.to_string()));
                    termination = SafeExplorationTermination::StoppedAfterFailure;
                    break;
                }
            };

            if runtime.steps.len() != 1 || rankings.len() != 1 {
                failure = Some(SafeExplorationFailure::RuntimeReportShapeMismatch);
                termination = SafeExplorationTermination::StoppedAfterFailure;
                break;
            }
            let step = runtime
                .steps
                .into_iter()
                .next()
                .ok_or(SafeExplorationError::InternalInvariant)?;
            let ranking = rankings
                .into_iter()
                .next()
                .ok_or(SafeExplorationError::InternalInvariant)?;

            let action_intent = journal.records()[before_journal_len..]
                .iter()
                .find_map(|record| match &record.event {
                    ExperienceEvent::ActionProposed {
                        action_id,
                        arguments,
                    } if action_id == &step.action_id => Some((action_id, arguments)),
                    _ => None,
                });
            let Some((action_id, arguments)) = action_intent else {
                failure = Some(SafeExplorationFailure::MissingActionIntent);
                termination = SafeExplorationTermination::StoppedAfterFailure;
                break;
            };
            // The planner chooses an ActionProposal, not the candidate ID. If
            // two candidate IDs map to the same proposal, charge the largest
            // declared cost because the selection provenance is ambiguous.
            let selected_cost = ranking
                .ranked_actions
                .iter()
                .filter(|candidate| {
                    candidate.action.action_id == *action_id
                        && candidate.action.arguments == *arguments
                })
                .map(|candidate| candidate.resource_cost)
                .reduce(f64::max);
            let Some(selected_cost) = selected_cost else {
                failure = Some(SafeExplorationFailure::SelectedActionMissingFromRanking);
                termination = SafeExplorationTermination::StoppedAfterFailure;
                break;
            };

            let next_episode_cost = episode.resource_cost + selected_cost;
            let next_total_cost = total_resource_cost + selected_cost;
            if !next_episode_cost.is_finite()
                || !next_total_cost.is_finite()
                || next_total_cost > request.maximum_total_resource_cost
            {
                failure = Some(SafeExplorationFailure::NumericalOverflow);
                termination = SafeExplorationTermination::StoppedAfterFailure;
                break;
            }
            episode.resource_cost = next_episode_cost;
            total_resource_cost = next_total_cost;
            total_steps += 1;
            episode.rankings.push(ranking);
            episode.steps.push(step);

            if episode
                .steps
                .last()
                .is_some_and(|step| !step.outcome.completed)
            {
                failure = Some(SafeExplorationFailure::ActionReportedIncomplete);
                termination = SafeExplorationTermination::StoppedAfterFailure;
                break;
            }
        }

        let episode_has_steps = !episode.steps.is_empty();
        episodes.push(episode);
        if failure.is_some() {
            break;
        }
        if total_steps >= request.maximum_total_steps {
            termination = SafeExplorationTermination::StepBudgetReached;
            break;
        }
        if termination == SafeExplorationTermination::ResourceBudgetReached {
            break;
        }
        if !episode_has_steps && episode_index + 1 < request.maximum_episodes {
            termination = SafeExplorationTermination::StoppedAfterFailure;
            break;
        }
    }

    Ok(SafeExplorationReport {
        episodes,
        total_steps,
        total_resource_cost,
        termination,
        failure,
    })
}

#[derive(Debug)]
pub enum SafeExplorationError {
    InvalidRequest,
    ResetUnsupported,
    InvalidEnvironment(String),
    Selection(crate::experiment_selection::ExperimentSelectionError),
    InternalInvariant,
}

impl std::fmt::Display for SafeExplorationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidRequest => write!(formatter, "safe-exploration request is invalid"),
            Self::ResetUnsupported => write!(
                formatter,
                "multi-episode safe exploration requires declared environment reset support"
            ),
            Self::InvalidEnvironment(message) => write!(
                formatter,
                "safe-exploration environment is invalid: {message}"
            ),
            Self::Selection(error) => write!(
                formatter,
                "safe-exploration selection policy is invalid: {error}"
            ),
            Self::InternalInvariant => write!(
                formatter,
                "safe-exploration runtime report violated an internal invariant"
            ),
        }
    }
}

impl std::error::Error for SafeExplorationError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::{
        ActionAuthorizationPolicy, ActionAuthorizer, ActionDescriptor, ActionProposal, ActionRisk,
    };
    use crate::environment::{
        ActionOutcome, EnvironmentDescriptor, EnvironmentError, ObservationFrame,
    };
    use crate::experiment_selection::ModelExplorationCandidate;
    use crate::learning::TransitionSample;
    use crate::planning::PlanningConfig;
    use crate::schema::{FieldSpec, SchemaDefinition, ValueKind};
    use crate::world_model::{ActionDeltaModel, PredictiveModel};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_PATH: AtomicU64 = AtomicU64::new(0);

    fn path(label: &str) -> std::path::PathBuf {
        let id = NEXT_PATH.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "5413-safe-exploration-{}-{label}-{id}.bin",
            std::process::id()
        ))
    }

    struct ResettableCounter {
        descriptor: EnvironmentDescriptor,
        position: f64,
        sequence: u64,
        episode_number: usize,
        executions: usize,
    }

    impl ResettableCounter {
        fn new(supports_reset: bool) -> Self {
            Self {
                descriptor: EnvironmentDescriptor {
                    id: "safe-counter".to_owned(),
                    version: "v1".to_owned(),
                    observation_schemas: vec![SchemaDefinition {
                        id: "state".to_owned(),
                        version: 1,
                        fields: vec![FieldSpec {
                            name: "position".to_owned(),
                            kind: ValueKind::Number,
                            required: true,
                        }],
                        allow_additional_fields: false,
                    }],
                    actions: vec![ActionDescriptor {
                        id: "advance".to_owned(),
                        arguments: SchemaDefinition {
                            id: "empty".to_owned(),
                            version: 1,
                            fields: Vec::new(),
                            allow_additional_fields: false,
                        },
                        risk: ActionRisk::Reversible,
                    }],
                    supports_reset,
                },
                position: 0.0,
                sequence: 0,
                episode_number: 0,
                executions: 0,
            }
        }

        fn episode_id(&self) -> String {
            format!("safe-episode-{}", self.episode_number)
        }

        fn frame(&mut self) -> ObservationFrame {
            let frame = ObservationFrame {
                environment_id: "safe-counter".to_owned(),
                session_id: "safe-session".to_owned(),
                episode_id: self.episode_id(),
                sequence: self.sequence,
                observed_at_millis: self.sequence,
                schema_id: "state".to_owned(),
                schema_version: 1,
                payload: DataValue::object([(
                    "position".to_owned(),
                    DataValue::Number(self.position),
                )]),
            };
            self.sequence += 1;
            frame
        }
    }

    impl EnvironmentAdapter for ResettableCounter {
        fn descriptor(&self) -> &EnvironmentDescriptor {
            &self.descriptor
        }

        fn observe(&mut self) -> Result<ObservationFrame, EnvironmentError> {
            Ok(self.frame())
        }

        fn execute(
            &mut self,
            _action: crate::action::AuthorizedAction,
        ) -> Result<ActionOutcome, EnvironmentError> {
            self.position += 1.0;
            self.executions += 1;
            Ok(ActionOutcome {
                action_id: "advance".to_owned(),
                completed: true,
                observations: Vec::new(),
                feedback: DataValue::Null,
            })
        }

        fn reset(&mut self) -> Result<LifecycleOutcome, EnvironmentError> {
            if !self.descriptor.supports_reset {
                return Err(EnvironmentError::UnsupportedOperation("reset"));
            }
            self.position = 0.0;
            self.sequence = 0;
            self.episode_number += 1;
            Ok(LifecycleOutcome {
                episode_id: self.episode_id(),
            })
        }
    }

    fn model() -> EnsembleWorldModel {
        let mut first = ActionDeltaModel::new("safe-model-a", 1).expect("first");
        first
            .fit(
                "safe-training",
                &[
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(0.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(1.0))]),
                    },
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(1.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(2.0))]),
                    },
                ],
            )
            .expect("fit first");
        let mut second = ActionDeltaModel::new("safe-model-b", 1).expect("second");
        second
            .fit(
                "safe-training",
                &[
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(0.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(1.5))]),
                    },
                    TransitionSample {
                        action_id: "advance".to_owned(),
                        before: DataValue::object([(
                            "position".to_owned(),
                            DataValue::Number(1.0),
                        )]),
                        after: DataValue::object([("position".to_owned(), DataValue::Number(2.5))]),
                    },
                ],
            )
            .expect("fit second");
        EnsembleWorldModel::new(vec![
            Box::new(first) as Box<dyn PredictiveModel>,
            Box::new(second) as Box<dyn PredictiveModel>,
        ])
        .expect("ensemble")
    }

    fn request(episodes: usize, total_steps: usize, total_cost: f64) -> SafeExplorationRequest {
        SafeExplorationRequest {
            candidate_actions: vec![ModelExplorationCandidate {
                id: "advance-once".to_owned(),
                action: ActionProposal {
                    action_id: "advance".to_owned(),
                    arguments: DataValue::object(std::iter::empty()),
                },
                resource_cost: 1.0,
            }],
            maximum_actions_per_plan: 1,
            selection_policy: ModelExplorationPolicy {
                maximum_resource_cost: 100.0,
                maximum_action_risk: ActionRisk::Reversible,
                task_utility_weight: 1.0,
                disagreement_weight: 1.0,
                resource_cost_weight: 0.0,
                risk_weight: 0.0,
            },
            runtime: RuntimeConfig {
                execution_id: "safe-run".to_owned(),
                episode_id: "safe-episode-0".to_owned(),
                maximum_steps: 1,
                authorizer: ActionAuthorizer::new(ActionAuthorizationPolicy::new(
                    ActionRisk::Reversible,
                )),
                planning: PlanningConfig {
                    horizon: 1,
                    beam_width: 1,
                    uncertainty_penalty: 0.0,
                    uncalibrated_prediction_penalty: 0.0,
                },
            },
            maximum_episodes: episodes,
            maximum_steps_per_episode: 2,
            maximum_total_steps: total_steps,
            maximum_total_resource_cost: total_cost,
        }
    }

    #[test]
    fn runs_multiple_reset_episodes_with_unique_journal_execution_ids() {
        let journal_path = path("episodes");
        let mut journal = ExperienceJournal::open(&journal_path).expect("journal");
        let mut environment = ResettableCounter::new(true);
        let report = run_safe_exploration(
            &mut environment,
            &model(),
            request(2, 4, 4.0),
            &mut journal,
            |state| {
                state
                    .get("position")
                    .and_then(DataValue::as_f64)
                    .unwrap_or(0.0)
            },
        )
        .expect("safe exploration");
        assert_eq!(report.episodes.len(), 2);
        assert_eq!(report.episodes[0].episode_id, "safe-episode-0");
        assert_eq!(report.episodes[1].episode_id, "safe-episode-1");
        assert!(report.episodes[0].reset_before.is_none());
        assert_eq!(
            report.episodes[1]
                .reset_before
                .as_ref()
                .map(|item| item.episode_id.as_str()),
            Some("safe-episode-1")
        );
        assert_eq!(report.total_steps, 4);
        assert_eq!(report.total_resource_cost, 4.0);
        assert_eq!(environment.executions, 4);
        assert_eq!(
            report.termination,
            SafeExplorationTermination::StepBudgetReached
        );
        let reset_events: Vec<_> = journal
            .records()
            .iter()
            .filter_map(|record| match &record.event {
                ExperienceEvent::EnvironmentResetStarted {
                    previous_episode_id,
                } => Some((
                    record.episode_id.as_str(),
                    "started",
                    previous_episode_id.as_str(),
                    "",
                )),
                ExperienceEvent::EnvironmentResetCompleted {
                    previous_episode_id,
                    new_episode_id,
                } => Some((
                    record.episode_id.as_str(),
                    "completed",
                    previous_episode_id.as_str(),
                    new_episode_id.as_str(),
                )),
                _ => None,
            })
            .collect();
        assert_eq!(
            reset_events,
            vec![
                ("safe-episode-0", "started", "safe-episode-0", ""),
                (
                    "safe-episode-1",
                    "completed",
                    "safe-episode-0",
                    "safe-episode-1"
                ),
            ]
        );
        drop(journal);
        let restored = ExperienceJournal::open(&journal_path).expect("journal should reopen");
        assert_eq!(restored.records().len(), 22);
        assert!(matches!(
            restored
                .replay_episode("safe-episode-1")
                .next()
                .map(|record| &record.event),
            Some(ExperienceEvent::EnvironmentResetCompleted { .. })
        ));
        drop(restored);
        std::fs::remove_file(journal_path).expect("journal cleanup");
    }

    #[test]
    fn refuses_multi_episode_execution_without_declared_reset_support() {
        let journal_path = path("no-reset");
        let mut journal = ExperienceJournal::open(&journal_path).expect("journal");
        let mut environment = ResettableCounter::new(false);
        let result = run_safe_exploration(
            &mut environment,
            &model(),
            request(2, 4, 4.0),
            &mut journal,
            |_| 0.0,
        );
        assert!(matches!(
            result,
            Err(SafeExplorationError::ResetUnsupported)
        ));
        assert_eq!(environment.executions, 0);
        assert!(journal.is_empty());
        drop(journal);
        std::fs::remove_file(journal_path).expect("journal cleanup");
    }

    #[test]
    fn enforces_one_global_resource_budget_across_steps() {
        let journal_path = path("resource-budget");
        let mut journal = ExperienceJournal::open(&journal_path).expect("journal");
        let mut environment = ResettableCounter::new(true);
        let report = run_safe_exploration(
            &mut environment,
            &model(),
            request(1, 5, 1.0),
            &mut journal,
            |_| 0.0,
        )
        .expect("safe exploration");
        assert_eq!(report.total_steps, 1);
        assert_eq!(report.total_resource_cost, 1.0);
        assert_eq!(
            report.termination,
            SafeExplorationTermination::ResourceBudgetReached
        );
        assert_eq!(environment.executions, 1);
        drop(journal);
        std::fs::remove_file(journal_path).expect("journal cleanup");
    }
}
}

// ---- module: schema ----
pub mod schema {
use crate::value::{DataValue, DataValueError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueKind {
    Any,
    Null,
    Boolean,
    Integer,
    Number,
    Text,
    Sequence,
    Object,
    BlobRef,
}

impl ValueKind {
    fn accepts(self, value: &DataValue) -> bool {
        match self {
            Self::Any => true,
            Self::Null => matches!(value, DataValue::Null),
            Self::Boolean => matches!(value, DataValue::Bool(_)),
            Self::Integer => matches!(value, DataValue::Integer(_)),
            Self::Number => matches!(value, DataValue::Integer(_) | DataValue::Number(_)),
            Self::Text => matches!(value, DataValue::Text(_)),
            Self::Sequence => matches!(value, DataValue::Sequence(_)),
            Self::Object => matches!(value, DataValue::Object(_)),
            Self::BlobRef => matches!(value, DataValue::BlobRef(_)),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldSpec {
    pub name: String,
    pub kind: ValueKind,
    pub required: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchemaDefinition {
    pub id: String,
    pub version: u64,
    pub fields: Vec<FieldSpec>,
    pub allow_additional_fields: bool,
}

impl SchemaDefinition {
    pub fn validate_definition(&self) -> Result<(), SchemaDefinitionError> {
        if self.id.trim().is_empty() {
            return Err(SchemaDefinitionError::EmptyId);
        }
        if self.version == 0 {
            return Err(SchemaDefinitionError::ZeroVersion);
        }

        let mut names = std::collections::BTreeSet::new();
        for field in &self.fields {
            if field.name.trim().is_empty() {
                return Err(SchemaDefinitionError::EmptyFieldName);
            }
            if !names.insert(field.name.as_str()) {
                return Err(SchemaDefinitionError::DuplicateField(field.name.clone()));
            }
        }
        Ok(())
    }

    pub fn validate(&self, value: &DataValue) -> Result<(), SchemaValidationError> {
        self.validate_definition()
            .map_err(SchemaValidationError::InvalidDefinition)?;
        value
            .validate_finite()
            .map_err(SchemaValidationError::InvalidValue)?;

        let object = value
            .as_object()
            .ok_or(SchemaValidationError::ExpectedObject)?;

        for field in &self.fields {
            match object.get(&field.name) {
                Some(value) if !field.kind.accepts(value) => {
                    return Err(SchemaValidationError::TypeMismatch {
                        field: field.name.clone(),
                        expected: field.kind,
                        actual: value.kind_name(),
                    });
                }
                None if field.required => {
                    return Err(SchemaValidationError::MissingRequiredField(
                        field.name.clone(),
                    ));
                }
                _ => {}
            }
        }

        if !self.allow_additional_fields {
            for name in object.keys() {
                if !self.fields.iter().any(|field| field.name == *name) {
                    return Err(SchemaValidationError::UnknownField(name.clone()));
                }
            }
        }

        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SchemaDefinitionError {
    EmptyId,
    ZeroVersion,
    EmptyFieldName,
    DuplicateField(String),
}

impl std::fmt::Display for SchemaDefinitionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyId => write!(formatter, "schema id must not be empty"),
            Self::ZeroVersion => write!(formatter, "schema version must be greater than zero"),
            Self::EmptyFieldName => write!(formatter, "schema field name must not be empty"),
            Self::DuplicateField(name) => write!(formatter, "duplicate schema field: {name}"),
        }
    }
}

impl std::error::Error for SchemaDefinitionError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SchemaValidationError {
    InvalidDefinition(SchemaDefinitionError),
    InvalidValue(DataValueError),
    ExpectedObject,
    MissingRequiredField(String),
    UnknownField(String),
    TypeMismatch {
        field: String,
        expected: ValueKind,
        actual: &'static str,
    },
}

impl std::fmt::Display for SchemaValidationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidDefinition(error) => write!(formatter, "invalid schema: {error}"),
            Self::InvalidValue(error) => write!(formatter, "invalid value: {error}"),
            Self::ExpectedObject => write!(formatter, "schema payload must be an object"),
            Self::MissingRequiredField(field) => {
                write!(formatter, "missing required field: {field}")
            }
            Self::UnknownField(field) => write!(formatter, "unknown field: {field}"),
            Self::TypeMismatch {
                field,
                expected,
                actual,
            } => write!(
                formatter,
                "field {field} expected {expected:?}, received {actual}"
            ),
        }
    }
}

impl std::error::Error for SchemaValidationError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::DataValue;
    use std::collections::BTreeMap;

    fn schema() -> SchemaDefinition {
        SchemaDefinition {
            id: "sample-state".to_owned(),
            version: 1,
            fields: vec![
                FieldSpec {
                    name: "count".to_owned(),
                    kind: ValueKind::Integer,
                    required: true,
                },
                FieldSpec {
                    name: "label".to_owned(),
                    kind: ValueKind::Text,
                    required: false,
                },
            ],
            allow_additional_fields: false,
        }
    }

    #[test]
    fn validates_dynamic_object_payload() {
        let payload = DataValue::Object(BTreeMap::from([(
            "count".to_owned(),
            DataValue::Integer(3),
        )]));
        assert!(schema().validate(&payload).is_ok());
    }

    #[test]
    fn rejects_unknown_fields_when_schema_is_closed() {
        let payload = DataValue::Object(BTreeMap::from([
            ("count".to_owned(), DataValue::Integer(3)),
            ("unexpected".to_owned(), DataValue::Bool(true)),
        ]));
        assert_eq!(
            schema().validate(&payload),
            Err(SchemaValidationError::UnknownField("unexpected".to_owned()))
        );
    }

    #[test]
    fn rejects_non_finite_nested_numbers() {
        let payload = DataValue::Object(BTreeMap::from([(
            "count".to_owned(),
            DataValue::Sequence(vec![DataValue::Number(f64::NAN)]),
        )]));
        assert!(matches!(
            schema().validate(&payload),
            Err(SchemaValidationError::InvalidValue(_))
        ));
    }
}
}

// ---- module: structure ----
pub mod structure {
use crate::value::DataValue;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiscoveryLimits {
    pub maximum_depth: usize,
    pub maximum_nodes: usize,
}

impl Default for DiscoveryLimits {
    fn default() -> Self {
        Self {
            maximum_depth: 128,
            maximum_nodes: 1_000_000,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiscoveredKind {
    Unknown,
    Any,
    Null,
    Boolean,
    Integer,
    Number,
    Text,
    Sequence,
    Object,
    BlobRef,
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct StructureNode {
    /// Number of values represented by this node. For sequence elements, this is
    /// the total number of observed elements rather than the number of sequences.
    pub observations: u64,
    pub null_observations: u64,
    pub kind: Option<DiscoveredKind>,
    pub fields: BTreeMap<String, StructureNode>,
    pub sequence_element: Option<Box<StructureNode>>,
}

impl StructureNode {
    pub fn is_optional_within(&self, parent_observations: u64) -> bool {
        self.observations < parent_observations
    }

    pub fn field_is_required(&self, name: &str) -> Option<bool> {
        self.fields
            .get(name)
            .map(|field| field.observations == self.observations)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructureProfile {
    pub sample_count: u64,
    pub visited_nodes: usize,
    pub root: StructureNode,
}

/// Infers a recursive structural profile from heterogeneous observations.
///
/// Object fields are unioned across samples, missing fields remain visible through
/// their lower observation count, number/integer mixtures widen to Number, and
/// incompatible types widen to Any. This describes structure, not semantics.
pub fn infer_recursive_structure(
    samples: &[DataValue],
    limits: DiscoveryLimits,
) -> Result<StructureProfile, StructureDiscoveryError> {
    if samples.is_empty() {
        return Err(StructureDiscoveryError::NoSamples);
    }
    if limits.maximum_depth == 0 || limits.maximum_nodes == 0 {
        return Err(StructureDiscoveryError::InvalidLimits);
    }

    let mut root = StructureNode::default();
    let mut visited_nodes = 0usize;
    for (sample_index, sample) in samples.iter().enumerate() {
        sample
            .validate_finite()
            .map_err(|_| StructureDiscoveryError::NonFiniteSample { sample_index })?;
        observe(&mut root, sample, 0, limits, &mut visited_nodes)?;
    }

    Ok(StructureProfile {
        sample_count: u64::try_from(samples.len())
            .map_err(|_| StructureDiscoveryError::CountOverflow)?,
        visited_nodes,
        root,
    })
}

fn observe(
    node: &mut StructureNode,
    value: &DataValue,
    depth: usize,
    limits: DiscoveryLimits,
    visited_nodes: &mut usize,
) -> Result<(), StructureDiscoveryError> {
    if depth > limits.maximum_depth {
        return Err(StructureDiscoveryError::MaximumDepthExceeded {
            maximum: limits.maximum_depth,
        });
    }
    *visited_nodes = visited_nodes
        .checked_add(1)
        .ok_or(StructureDiscoveryError::CountOverflow)?;
    if *visited_nodes > limits.maximum_nodes {
        return Err(StructureDiscoveryError::MaximumNodesExceeded {
            maximum: limits.maximum_nodes,
        });
    }

    node.observations = node
        .observations
        .checked_add(1)
        .ok_or(StructureDiscoveryError::CountOverflow)?;
    let observed_kind = kind_of(value);
    node.kind = Some(match node.kind {
        None => observed_kind,
        Some(previous) => merge_kinds(previous, observed_kind),
    });

    match value {
        DataValue::Null => {
            node.null_observations = node
                .null_observations
                .checked_add(1)
                .ok_or(StructureDiscoveryError::CountOverflow)?;
        }
        DataValue::Object(fields) => {
            for (name, field_value) in fields {
                observe(
                    node.fields.entry(name.clone()).or_default(),
                    field_value,
                    depth + 1,
                    limits,
                    visited_nodes,
                )?;
            }
        }
        DataValue::Sequence(values) => {
            if !values.is_empty() {
                let element = node
                    .sequence_element
                    .get_or_insert_with(|| Box::new(StructureNode::default()));
                for item in values {
                    observe(element, item, depth + 1, limits, visited_nodes)?;
                }
            }
        }
        DataValue::Bool(_)
        | DataValue::Integer(_)
        | DataValue::Number(_)
        | DataValue::Text(_)
        | DataValue::BlobRef(_) => {}
    }
    Ok(())
}

fn kind_of(value: &DataValue) -> DiscoveredKind {
    match value {
        DataValue::Null => DiscoveredKind::Null,
        DataValue::Bool(_) => DiscoveredKind::Boolean,
        DataValue::Integer(_) => DiscoveredKind::Integer,
        DataValue::Number(_) => DiscoveredKind::Number,
        DataValue::Text(_) => DiscoveredKind::Text,
        DataValue::Sequence(_) => DiscoveredKind::Sequence,
        DataValue::Object(_) => DiscoveredKind::Object,
        DataValue::BlobRef(_) => DiscoveredKind::BlobRef,
    }
}

fn merge_kinds(left: DiscoveredKind, right: DiscoveredKind) -> DiscoveredKind {
    use DiscoveredKind::*;
    match (left, right) {
        (Unknown, kind) | (kind, Unknown) => kind,
        (Any, _) | (_, Any) => Any,
        (Null, kind) | (kind, Null) => kind,
        (Integer, Number) | (Number, Integer) => Number,
        (left, right) if left == right => left,
        _ => Any,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TemporalFieldProfile {
    pub field: String,
    pub transition_count: usize,
    pub missing_transition_count: usize,
    pub mean_delta: f64,
    /// Population variance across the observed consecutive deltas.
    pub variance: f64,
    pub minimum_delta: f64,
    pub maximum_delta: f64,
    /// Fraction of adjacent non-zero deltas whose signs differ.
    pub direction_change_rate: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TemporalProfile {
    pub observation_count: usize,
    pub fields: Vec<TemporalFieldProfile>,
}

/// Summarizes consecutive numeric changes in a caller-ordered observation stream.
///
/// The input order is treated as temporal order. This function does not infer
/// timestamps, resample irregular intervals, or interpolate missing fields.
pub fn analyze_temporal_sequence(
    observations: &[DataValue],
) -> Result<TemporalProfile, StructureDiscoveryError> {
    if observations.len() < 2 {
        return Err(StructureDiscoveryError::InsufficientTemporalSamples);
    }
    for (sample_index, observation) in observations.iter().enumerate() {
        observation
            .validate_finite()
            .map_err(|_| StructureDiscoveryError::NonFiniteSample { sample_index })?;
        if observation.as_object().is_none() {
            return Err(StructureDiscoveryError::ExpectedObjectObservation { sample_index });
        }
    }

    let mut deltas: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for pair in observations.windows(2) {
        let before = pair[0]
            .as_object()
            .ok_or(StructureDiscoveryError::ExpectedObjectObservation { sample_index: 0 })?;
        let after = pair[1]
            .as_object()
            .ok_or(StructureDiscoveryError::ExpectedObjectObservation { sample_index: 1 })?;
        for (name, before_value) in before {
            let (Some(before_number), Some(after_number)) = (
                before_value.as_f64(),
                after.get(name).and_then(DataValue::as_f64),
            ) else {
                continue;
            };
            let delta = after_number - before_number;
            if !delta.is_finite() {
                return Err(StructureDiscoveryError::NumericalOverflow);
            }
            deltas.entry(name.clone()).or_default().push(delta);
        }
    }
    if deltas.is_empty() {
        return Err(StructureDiscoveryError::NoNumericTemporalFields);
    }

    let total_transitions = observations.len() - 1;
    let mut fields = Vec::with_capacity(deltas.len());
    for (name, values) in deltas {
        let count = values.len() as f64;
        let mean = values.iter().sum::<f64>() / count;
        let variance = values
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / count;
        let minimum = values.iter().copied().fold(f64::INFINITY, f64::min);
        let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let signs: Vec<i8> = values
            .iter()
            .filter_map(|value| {
                if *value > 0.0 {
                    Some(1)
                } else if *value < 0.0 {
                    Some(-1)
                } else {
                    None
                }
            })
            .collect();
        let direction_changes = signs.windows(2).filter(|pair| pair[0] != pair[1]).count();
        let direction_change_rate = if signs.len() < 2 {
            0.0
        } else {
            direction_changes as f64 / (signs.len() - 1) as f64
        };
        if !mean.is_finite()
            || !variance.is_finite()
            || !minimum.is_finite()
            || !maximum.is_finite()
            || !direction_change_rate.is_finite()
        {
            return Err(StructureDiscoveryError::NumericalOverflow);
        }
        let transition_count = values.len();
        fields.push(TemporalFieldProfile {
            field: name,
            transition_count,
            missing_transition_count: total_transitions - transition_count,
            mean_delta: mean,
            variance,
            minimum_delta: minimum,
            maximum_delta: maximum,
            direction_change_rate,
        });
    }
    Ok(TemporalProfile {
        observation_count: observations.len(),
        fields,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnresolvedReferencePolicy {
    AllowExternal,
    RequireKnownEntity,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelationEdge {
    pub source_id: String,
    pub relation_field: String,
    pub target_id: String,
    pub target_is_known: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelationshipGraph {
    pub entity_ids: Vec<String>,
    pub edges: Vec<RelationEdge>,
}

/// Extracts directed relationships from caller-declared identity and reference fields.
///
/// Identity/reference values may be non-empty text, integer, or blob references;
/// reference fields may also contain a sequence of such identifiers. Field names
/// are never guessed from suffixes or domain conventions.
pub fn discover_relationships(
    entities: &[DataValue],
    identity_field: &str,
    relation_fields: &[String],
    unresolved_policy: UnresolvedReferencePolicy,
) -> Result<RelationshipGraph, StructureDiscoveryError> {
    if entities.is_empty() || identity_field.trim().is_empty() || relation_fields.is_empty() {
        return Err(StructureDiscoveryError::InvalidRelationConfiguration);
    }
    let mut relation_names = BTreeSet::new();
    if relation_fields
        .iter()
        .any(|field| field.trim().is_empty() || !relation_names.insert(field.as_str()))
    {
        return Err(StructureDiscoveryError::InvalidRelationConfiguration);
    }

    let mut identities = BTreeSet::new();
    let mut parsed = Vec::with_capacity(entities.len());
    for (sample_index, entity) in entities.iter().enumerate() {
        let object = entity
            .as_object()
            .ok_or(StructureDiscoveryError::InvalidEntity { sample_index })?;
        let identity_value =
            object
                .get(identity_field)
                .ok_or(StructureDiscoveryError::MissingIdentity {
                    sample_index,
                    field: identity_field.to_owned(),
                })?;
        let identity =
            identifier_value(identity_value).ok_or(StructureDiscoveryError::InvalidIdentity {
                sample_index,
                field: identity_field.to_owned(),
            })?;
        if !identities.insert(identity.clone()) {
            return Err(StructureDiscoveryError::DuplicateIdentity(identity));
        }
        parsed.push((identity, object));
    }

    let mut edges = Vec::new();
    for (source_id, object) in &parsed {
        for relation_field in relation_fields {
            let Some(value) = object.get(relation_field) else {
                continue;
            };
            let references: Vec<&DataValue> = match value {
                DataValue::Null => Vec::new(),
                DataValue::Sequence(values) => values.iter().collect(),
                scalar => vec![scalar],
            };
            for reference in references {
                let target_id = identifier_value(reference).ok_or(
                    StructureDiscoveryError::InvalidReference {
                        source_id: source_id.clone(),
                        field: relation_field.clone(),
                    },
                )?;
                let target_is_known = identities.contains(&target_id);
                if !target_is_known
                    && unresolved_policy == UnresolvedReferencePolicy::RequireKnownEntity
                {
                    return Err(StructureDiscoveryError::UnresolvedReference {
                        source_id: source_id.clone(),
                        field: relation_field.clone(),
                        target_id,
                    });
                }
                edges.push(RelationEdge {
                    source_id: source_id.clone(),
                    relation_field: relation_field.clone(),
                    target_id,
                    target_is_known,
                });
            }
        }
    }
    edges.sort_by(|left, right| {
        (&left.source_id, &left.relation_field, &left.target_id).cmp(&(
            &right.source_id,
            &right.relation_field,
            &right.target_id,
        ))
    });
    Ok(RelationshipGraph {
        entity_ids: identities.into_iter().collect(),
        edges,
    })
}

fn identifier_value(value: &DataValue) -> Option<String> {
    match value {
        DataValue::Text(value) if !value.trim().is_empty() => Some(value.clone()),
        DataValue::Integer(value) => Some(value.to_string()),
        DataValue::BlobRef(value) if !value.trim().is_empty() => Some(value.clone()),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldProfilePolicy {
    pub minimum_samples: usize,
    pub identifier_uniqueness_threshold: f64,
    pub maximum_categorical_cardinality: usize,
}

impl Default for FieldProfilePolicy {
    fn default() -> Self {
        Self {
            minimum_samples: 10,
            identifier_uniqueness_threshold: 0.95,
            maximum_categorical_cardinality: 32,
        }
    }
}

impl FieldProfilePolicy {
    pub fn validate(&self) -> Result<(), StructureDiscoveryError> {
        if self.minimum_samples == 0
            || !self.identifier_uniqueness_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.identifier_uniqueness_threshold)
            || self.maximum_categorical_cardinality == 0
        {
            return Err(StructureDiscoveryError::InvalidFieldProfilePolicy);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldRole {
    Unknown,
    NumericMeasure,
    BooleanFlag,
    Categorical,
    IdentifierCandidate,
    Structured,
    Heterogeneous,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FieldProfile {
    pub name: String,
    pub sample_count: usize,
    /// Number of samples containing the field, including explicit null values.
    pub observed_count: usize,
    /// Number of samples where the field was absent.
    pub missing_count: usize,
    pub null_count: usize,
    pub unique_value_count: usize,
    pub uniqueness_ratio: f64,
    pub type_counts: BTreeMap<String, usize>,
    pub role: FieldRole,
    pub numeric_mean: Option<f64>,
    pub numeric_variance: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SemanticProfile {
    pub sample_count: usize,
    pub fields: Vec<FieldProfile>,
}

/// Produces statistical field-role candidates without consulting field names.
///
/// The results are heuristics over observed distributions, not semantic labels
/// or guarantees that a text field is truly an identifier.
pub fn profile_fields(
    samples: &[DataValue],
    policy: FieldProfilePolicy,
) -> Result<SemanticProfile, StructureDiscoveryError> {
    policy.validate()?;
    if samples.len() < policy.minimum_samples {
        return Err(StructureDiscoveryError::InsufficientSemanticSamples {
            minimum: policy.minimum_samples,
            actual: samples.len(),
        });
    }

    let mut field_values: BTreeMap<String, Vec<Option<DataValue>>> = BTreeMap::new();
    for (sample_index, sample) in samples.iter().enumerate() {
        sample
            .validate_finite()
            .map_err(|_| StructureDiscoveryError::NonFiniteSample { sample_index })?;
        let object = sample
            .as_object()
            .ok_or(StructureDiscoveryError::ExpectedObjectSample { sample_index })?;
        for values in field_values.values_mut() {
            values.push(None);
        }
        for (name, value) in object {
            let values = field_values
                .entry(name.clone())
                .or_insert_with(|| vec![None; sample_index + 1]);
            if values.len() != sample_index + 1 {
                return Err(StructureDiscoveryError::CountOverflow);
            }
            values[sample_index] = Some(value.clone());
        }
    }

    let mut fields = Vec::with_capacity(field_values.len());
    for (name, values) in field_values {
        let mut unique_values: Vec<DataValue> = Vec::new();
        let mut type_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut numeric_values = Vec::new();
        let mut non_null_count = 0usize;
        let mut null_count = 0usize;
        let mut observed_count = 0usize;
        let mut non_null_unique_count = 0usize;

        for value in values.iter().flatten() {
            observed_count += 1;
            let type_name = match value {
                DataValue::Null => {
                    null_count += 1;
                    "null"
                }
                DataValue::Bool(_) => {
                    non_null_count += 1;
                    "boolean"
                }
                DataValue::Integer(_) => {
                    non_null_count += 1;
                    "integer"
                }
                DataValue::Number(_) => {
                    non_null_count += 1;
                    "number"
                }
                DataValue::Text(_) => {
                    non_null_count += 1;
                    "text"
                }
                DataValue::Sequence(_) => {
                    non_null_count += 1;
                    "sequence"
                }
                DataValue::Object(_) => {
                    non_null_count += 1;
                    "object"
                }
                DataValue::BlobRef(_) => {
                    non_null_count += 1;
                    "blob_ref"
                }
            };
            *type_counts.entry(type_name.to_owned()).or_insert(0) += 1;
            if !unique_values.iter().any(|existing| existing == value) {
                unique_values.push(value.clone());
                if !matches!(value, DataValue::Null) {
                    non_null_unique_count += 1;
                }
            }
            if let Some(number) = value.as_f64() {
                numeric_values.push(number);
            }
        }

        let missing_count = samples.len() - observed_count;
        let uniqueness_ratio = if non_null_count == 0 {
            0.0
        } else {
            non_null_unique_count as f64 / non_null_count as f64
        };
        let kinds: BTreeSet<&str> = type_counts
            .keys()
            .map(String::as_str)
            .filter(|kind| *kind != "null")
            .collect();
        let role = if kinds.is_empty() {
            FieldRole::Unknown
        } else if kinds
            .iter()
            .all(|kind| *kind == "integer" || *kind == "number")
        {
            FieldRole::NumericMeasure
        } else if kinds.len() == 1 && kinds.contains("boolean") {
            FieldRole::BooleanFlag
        } else if kinds.len() == 1 && kinds.contains("text") {
            if uniqueness_ratio >= policy.identifier_uniqueness_threshold
                && non_null_unique_count > policy.maximum_categorical_cardinality
            {
                FieldRole::IdentifierCandidate
            } else {
                FieldRole::Categorical
            }
        } else if kinds
            .iter()
            .all(|kind| *kind == "object" || *kind == "sequence")
        {
            FieldRole::Structured
        } else {
            FieldRole::Heterogeneous
        };

        let (numeric_mean, numeric_variance) =
            if role == FieldRole::NumericMeasure && !numeric_values.is_empty() {
                let count = numeric_values.len() as f64;
                let mean = numeric_values.iter().sum::<f64>() / count;
                let variance = numeric_values
                    .iter()
                    .map(|value| (value - mean).powi(2))
                    .sum::<f64>()
                    / count;
                if !mean.is_finite() || !variance.is_finite() {
                    return Err(StructureDiscoveryError::NumericalOverflow);
                }
                (Some(mean), Some(variance))
            } else {
                (None, None)
            };

        fields.push(FieldProfile {
            name,
            sample_count: samples.len(),
            observed_count,
            missing_count,
            null_count,
            unique_value_count: unique_values.len(),
            uniqueness_ratio,
            type_counts,
            role,
            numeric_mean,
            numeric_variance,
        });
    }
    Ok(SemanticProfile {
        sample_count: samples.len(),
        fields,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StructureDiscoveryError {
    NoSamples,
    InvalidLimits,
    MaximumDepthExceeded {
        maximum: usize,
    },
    MaximumNodesExceeded {
        maximum: usize,
    },
    NonFiniteSample {
        sample_index: usize,
    },
    CountOverflow,
    InsufficientTemporalSamples,
    ExpectedObjectObservation {
        sample_index: usize,
    },
    NoNumericTemporalFields,
    NumericalOverflow,
    InvalidRelationConfiguration,
    InvalidEntity {
        sample_index: usize,
    },
    MissingIdentity {
        sample_index: usize,
        field: String,
    },
    InvalidIdentity {
        sample_index: usize,
        field: String,
    },
    DuplicateIdentity(String),
    InvalidReference {
        source_id: String,
        field: String,
    },
    UnresolvedReference {
        source_id: String,
        field: String,
        target_id: String,
    },
    InvalidFieldProfilePolicy,
    InsufficientSemanticSamples {
        minimum: usize,
        actual: usize,
    },
    ExpectedObjectSample {
        sample_index: usize,
    },
}

impl std::fmt::Display for StructureDiscoveryError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoSamples => write!(formatter, "at least one observation is required"),
            Self::InvalidLimits => write!(formatter, "discovery limits must be greater than zero"),
            Self::MaximumDepthExceeded { maximum } => {
                write!(
                    formatter,
                    "observation nesting exceeds maximum depth {maximum}"
                )
            }
            Self::MaximumNodesExceeded { maximum } => {
                write!(
                    formatter,
                    "observation structure exceeds maximum node count {maximum}"
                )
            }
            Self::NonFiniteSample { sample_index } => {
                write!(
                    formatter,
                    "sample {sample_index} contains a non-finite number"
                )
            }
            Self::CountOverflow => write!(formatter, "structure discovery counter is exhausted"),
            Self::InsufficientTemporalSamples => write!(
                formatter,
                "temporal profiling requires at least two ordered observations"
            ),
            Self::ExpectedObjectObservation { sample_index } => write!(
                formatter,
                "temporal observation {sample_index} must be an object"
            ),
            Self::NoNumericTemporalFields => write!(
                formatter,
                "no numeric fields are shared by consecutive observations"
            ),
            Self::NumericalOverflow => write!(formatter, "discovery statistic overflowed"),
            Self::InvalidRelationConfiguration => {
                write!(formatter, "relationship discovery configuration is invalid")
            }
            Self::InvalidEntity { sample_index } => {
                write!(formatter, "entity {sample_index} must be an object")
            }
            Self::MissingIdentity {
                sample_index,
                field,
            } => write!(
                formatter,
                "entity {sample_index} is missing identity field {field}"
            ),
            Self::InvalidIdentity {
                sample_index,
                field,
            } => write!(
                formatter,
                "entity {sample_index} has an invalid identity in field {field}"
            ),
            Self::DuplicateIdentity(id) => write!(formatter, "entity identity {id} is duplicated"),
            Self::InvalidReference { source_id, field } => write!(
                formatter,
                "entity {source_id} has an invalid reference in field {field}"
            ),
            Self::UnresolvedReference {
                source_id,
                field,
                target_id,
            } => write!(
                formatter,
                "entity {source_id} field {field} references unknown entity {target_id}"
            ),
            Self::InvalidFieldProfilePolicy => {
                write!(formatter, "field profiling policy is invalid")
            }
            Self::InsufficientSemanticSamples { minimum, actual } => write!(
                formatter,
                "field profiling needs at least {minimum} samples; received {actual}"
            ),
            Self::ExpectedObjectSample { sample_index } => write!(
                formatter,
                "field profiling sample {sample_index} must be an object"
            ),
        }
    }
}

impl std::error::Error for StructureDiscoveryError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_nested_objects_optional_fields_and_numeric_widening() {
        let samples = vec![
            DataValue::object([
                (
                    "agent".to_owned(),
                    DataValue::object([
                        ("position".to_owned(), DataValue::Integer(4)),
                        ("label".to_owned(), DataValue::Text("ready".to_owned())),
                    ]),
                ),
                (
                    "sensors".to_owned(),
                    DataValue::Sequence(vec![DataValue::Number(1.0), DataValue::Number(2.0)]),
                ),
            ]),
            DataValue::object([
                (
                    "agent".to_owned(),
                    DataValue::object([("position".to_owned(), DataValue::Number(4.5))]),
                ),
                (
                    "sensors".to_owned(),
                    DataValue::Sequence(vec![DataValue::Number(3.0)]),
                ),
            ]),
        ];

        let profile =
            infer_recursive_structure(&samples, DiscoveryLimits::default()).expect("profile");
        let agent = profile.root.fields.get("agent").expect("agent");
        let position = agent.fields.get("position").expect("position");
        let label = agent.fields.get("label").expect("label");
        assert_eq!(position.kind, Some(DiscoveredKind::Number));
        assert_eq!(label.kind, Some(DiscoveredKind::Text));
        assert!(agent
            .field_is_required("position")
            .expect("position required"));
        assert!(!agent.field_is_required("label").expect("label optional"));
        let sensors = profile.root.fields.get("sensors").expect("sensors");
        assert_eq!(
            sensors
                .sequence_element
                .as_deref()
                .and_then(|node| node.kind),
            Some(DiscoveredKind::Number)
        );
    }

    #[test]
    fn incompatible_types_generalize_to_any_and_null_is_tracked() {
        let profile = infer_recursive_structure(
            &[
                DataValue::object([("value".to_owned(), DataValue::Null)]),
                DataValue::object([("value".to_owned(), DataValue::Text("present".to_owned()))]),
                DataValue::object([("value".to_owned(), DataValue::Bool(true))]),
            ],
            DiscoveryLimits::default(),
        )
        .expect("profile");
        let value = profile.root.fields.get("value").expect("value");
        assert_eq!(value.kind, Some(DiscoveredKind::Any));
        assert_eq!(value.null_observations, 1);
    }

    #[test]
    fn temporal_profile_measures_numeric_deltas_and_missing_transitions() {
        let observations = vec![
            DataValue::object([
                ("position".to_owned(), DataValue::Number(0.0)),
                ("temperature".to_owned(), DataValue::Number(10.0)),
            ]),
            DataValue::object([
                ("position".to_owned(), DataValue::Number(1.0)),
                ("temperature".to_owned(), DataValue::Number(11.0)),
            ]),
            DataValue::object([("position".to_owned(), DataValue::Number(3.0))]),
            DataValue::object([
                ("position".to_owned(), DataValue::Number(2.0)),
                ("temperature".to_owned(), DataValue::Number(14.0)),
            ]),
            DataValue::object([("position".to_owned(), DataValue::Number(2.5))]),
        ];
        let profile = analyze_temporal_sequence(&observations).expect("temporal profile");
        let position = profile
            .fields
            .iter()
            .find(|field| field.field == "position")
            .unwrap();
        assert_eq!(position.transition_count, 4);
        assert_eq!(position.missing_transition_count, 0);
        assert!((position.mean_delta - 0.625).abs() < 1e-12);
        assert!((position.direction_change_rate - (2.0 / 3.0)).abs() < 1e-12);

        let temperature = profile
            .fields
            .iter()
            .find(|field| field.field == "temperature")
            .unwrap();
        assert_eq!(temperature.transition_count, 1);
        assert_eq!(temperature.missing_transition_count, 3);
    }

    #[test]
    fn relational_discovery_uses_declared_fields_and_unresolved_policy() {
        let entities = vec![
            DataValue::object([
                ("key".to_owned(), DataValue::Text("agent-a".to_owned())),
                (
                    "links".to_owned(),
                    DataValue::Sequence(vec![
                        DataValue::Text("agent-b".to_owned()),
                        DataValue::Text("external-resource".to_owned()),
                    ]),
                ),
            ]),
            DataValue::object([
                ("key".to_owned(), DataValue::Text("agent-b".to_owned())),
                ("links".to_owned(), DataValue::Null),
            ]),
        ];
        let graph = discover_relationships(
            &entities,
            "key",
            &["links".to_owned()],
            UnresolvedReferencePolicy::AllowExternal,
        )
        .expect("relationship graph");
        assert_eq!(
            graph.entity_ids,
            vec!["agent-a".to_owned(), "agent-b".to_owned()]
        );
        assert_eq!(graph.edges.len(), 2);
        assert!(graph.edges.iter().any(|edge| edge.target_is_known));
        assert!(graph.edges.iter().any(|edge| !edge.target_is_known));

        assert!(matches!(
            discover_relationships(
                &entities,
                "key",
                &["links".to_owned()],
                UnresolvedReferencePolicy::RequireKnownEntity,
            ),
            Err(StructureDiscoveryError::UnresolvedReference { .. })
        ));
    }

    #[test]
    fn field_profiling_identifies_distributional_roles_and_missingness() {
        let samples: Vec<DataValue> = (0..20)
            .map(|index| {
                let mut fields = BTreeMap::new();
                fields.insert("measure".to_owned(), DataValue::Number(index as f64));
                fields.insert("flag".to_owned(), DataValue::Bool(index % 2 == 0));
                fields.insert(
                    "entity-key".to_owned(),
                    DataValue::Text(format!("entity-{index}")),
                );
                fields.insert(
                    "category".to_owned(),
                    DataValue::Text(if index % 2 == 0 { "red" } else { "blue" }.to_owned()),
                );
                if index % 2 == 0 {
                    fields.insert("optional".to_owned(), DataValue::Text("present".to_owned()));
                }
                DataValue::Object(fields)
            })
            .collect();
        let profile = profile_fields(
            &samples,
            FieldProfilePolicy {
                minimum_samples: 10,
                identifier_uniqueness_threshold: 0.95,
                maximum_categorical_cardinality: 4,
            },
        )
        .expect("semantic profile");
        let role = |name: &str| {
            profile
                .fields
                .iter()
                .find(|field| field.name == name)
                .unwrap()
                .role
        };
        assert_eq!(role("measure"), FieldRole::NumericMeasure);
        assert_eq!(role("flag"), FieldRole::BooleanFlag);
        assert_eq!(role("entity-key"), FieldRole::IdentifierCandidate);
        assert_eq!(role("category"), FieldRole::Categorical);
        let optional = profile
            .fields
            .iter()
            .find(|field| field.name == "optional")
            .unwrap();
        assert_eq!(optional.missing_count, 10);
        assert_eq!(optional.observed_count, 10);
    }

    #[test]
    fn enforces_depth_and_node_limits() {
        let nested = DataValue::object([(
            "outer".to_owned(),
            DataValue::object([("inner".to_owned(), DataValue::Integer(1))]),
        )]);
        assert!(matches!(
            infer_recursive_structure(
                &[nested],
                DiscoveryLimits {
                    maximum_depth: 1,
                    maximum_nodes: 100,
                }
            ),
            Err(StructureDiscoveryError::MaximumDepthExceeded { .. })
        ));
        assert!(matches!(
            infer_recursive_structure(
                &[DataValue::Sequence(vec![
                    DataValue::Integer(1),
                    DataValue::Integer(2),
                ])],
                DiscoveryLimits {
                    maximum_depth: 8,
                    maximum_nodes: 2,
                }
            ),
            Err(StructureDiscoveryError::MaximumNodesExceeded { .. })
        ));
    }
}
}

// ---- module: value ----
pub mod value {
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq)]
pub enum DataValue {
    Null,
    Bool(bool),
    Integer(i64),
    Number(f64),
    Text(String),
    Sequence(Vec<DataValue>),
    Object(BTreeMap<String, DataValue>),
    BlobRef(String),
}

impl DataValue {
    pub fn object(entries: impl IntoIterator<Item = (String, DataValue)>) -> Self {
        Self::Object(entries.into_iter().collect())
    }

    pub fn as_object(&self) -> Option<&BTreeMap<String, DataValue>> {
        match self {
            Self::Object(values) => Some(values),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&DataValue> {
        self.as_object()?.get(key)
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Integer(value) => Some(*value as f64),
            Self::Number(value) => Some(*value),
            _ => None,
        }
    }

    pub fn validate_finite(&self) -> Result<(), DataValueError> {
        self.validate_finite_at("$")
    }

    fn validate_finite_at(&self, path: &str) -> Result<(), DataValueError> {
        match self {
            Self::Number(value) if !value.is_finite() => Err(DataValueError::NonFiniteNumber {
                path: path.to_owned(),
            }),
            Self::Sequence(values) => {
                for (index, value) in values.iter().enumerate() {
                    value.validate_finite_at(&format!("{path}[{index}]"))?;
                }
                Ok(())
            }
            Self::Object(values) => {
                for (key, value) in values {
                    value.validate_finite_at(&format!("{path}.{key}"))?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Null => "null",
            Self::Bool(_) => "boolean",
            Self::Integer(_) => "integer",
            Self::Number(_) => "number",
            Self::Text(_) => "text",
            Self::Sequence(_) => "sequence",
            Self::Object(_) => "object",
            Self::BlobRef(_) => "blob reference",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DataValueError {
    NonFiniteNumber { path: String },
}

impl std::fmt::Display for DataValueError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFiniteNumber { path } => {
                write!(formatter, "non-finite number at {path}")
            }
        }
    }
}

impl std::error::Error for DataValueError {}
}

// ---- module: world_model ----
pub mod world_model {
use crate::experience::ExperienceRecord;
use crate::learning::{
    extract_transition_samples, LearningError, NumericDeltaModel, TransitionSample,
};
use crate::value::DataValue;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ModelIdentity {
    pub id: String,
    pub version: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldEstimate {
    pub mean: f64,
    pub aleatoric_std_dev: f64,
    pub epistemic_std_dev: f64,
    pub sample_count: u64,
    /// False means the available data is insufficient to claim calibrated uncertainty.
    pub uncertainty_calibrated: bool,
}

impl FieldEstimate {
    pub fn total_std_dev(&self) -> f64 {
        (self.aleatoric_std_dev.powi(2) + self.epistemic_std_dev.powi(2)).sqrt()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelPrediction {
    pub contributors: Vec<ModelIdentity>,
    pub fields: BTreeMap<String, FieldEstimate>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelFitReport {
    pub samples_seen: u64,
    pub trainable_fields: usize,
}

pub trait PredictiveModel: Send + Sync {
    fn identity(&self) -> &ModelIdentity;

    fn fit(
        &mut self,
        training_dataset_id: &str,
        samples: &[TransitionSample],
    ) -> Result<ModelFitReport, WorldModelError>;

    fn predict(
        &self,
        action_id: &str,
        current_state: &DataValue,
    ) -> Result<ModelPrediction, WorldModelError>;

    fn training_dataset_id(&self) -> Option<&str>;

    fn training_samples(&self) -> u64;
    fn to_artifact_value(&self) -> Result<DataValue, WorldModelError>;
}

/// Statistical baseline that estimates action-conditioned numeric deltas.
pub struct ActionDeltaModel {
    identity: ModelIdentity,
    learner: NumericDeltaModel,
    training_dataset_id: Option<String>,
}

impl ActionDeltaModel {
    pub fn new(id: impl Into<String>, version: u64) -> Result<Self, WorldModelError> {
        let id = id.into();
        validate_identity(&id, version)?;
        Ok(Self {
            identity: ModelIdentity { id, version },
            learner: NumericDeltaModel::default(),
            training_dataset_id: None,
        })
    }
}

impl PredictiveModel for ActionDeltaModel {
    fn identity(&self) -> &ModelIdentity {
        &self.identity
    }

    fn fit(
        &mut self,
        training_dataset_id: &str,
        samples: &[TransitionSample],
    ) -> Result<ModelFitReport, WorldModelError> {
        validate_training_set(training_dataset_id, samples)?;
        let mut learner = NumericDeltaModel::default();
        let mut fields = BTreeSet::new();
        for sample in samples {
            let before = sample
                .before
                .as_object()
                .ok_or(WorldModelError::ExpectedObjectState)?;
            let after = sample
                .after
                .as_object()
                .ok_or(WorldModelError::ExpectedObjectState)?;
            for (name, before_value) in before {
                if before_value.as_f64().is_some()
                    && after.get(name).and_then(DataValue::as_f64).is_some()
                {
                    fields.insert(name.clone());
                }
            }
            learner
                .observe_transition(sample)
                .map_err(map_learning_error)?;
        }

        self.learner = learner;
        self.training_dataset_id = Some(training_dataset_id.to_owned());
        Ok(ModelFitReport {
            samples_seen: to_u64(samples.len())?,
            trainable_fields: fields.len(),
        })
    }

    fn predict(
        &self,
        action_id: &str,
        current_state: &DataValue,
    ) -> Result<ModelPrediction, WorldModelError> {
        ensure_fitted(self.training_dataset_id())?;
        let predictions = self
            .learner
            .predict_next(action_id, current_state)
            .map_err(map_learning_error)?;
        let fields = predictions
            .into_iter()
            .map(|(name, prediction)| {
                let calibrated = prediction.sample_count >= 2;
                let epistemic_std_dev = if calibrated {
                    prediction.delta_standard_deviation / (prediction.sample_count as f64).sqrt()
                } else {
                    0.0
                };
                (
                    name,
                    FieldEstimate {
                        mean: prediction.predicted_value,
                        aleatoric_std_dev: prediction.delta_standard_deviation,
                        epistemic_std_dev,
                        sample_count: prediction.sample_count,
                        uncertainty_calibrated: calibrated,
                    },
                )
            })
            .collect();
        Ok(ModelPrediction {
            contributors: vec![self.identity.clone()],
            fields,
        })
    }

    fn training_dataset_id(&self) -> Option<&str> {
        self.training_dataset_id.as_deref()
    }

    fn training_samples(&self) -> u64 {
        self.learner.transitions_seen()
    }

    fn to_artifact_value(&self) -> Result<DataValue, WorldModelError> {
        let training_dataset_id = self
            .training_dataset_id
            .as_ref()
            .ok_or(WorldModelError::NotFitted)?;
        Ok(DataValue::object([
            ("artifact_version".to_owned(), DataValue::Integer(1)),
            (
                "model_type".to_owned(),
                DataValue::Text("action_delta".to_owned()),
            ),
            ("id".to_owned(), DataValue::Text(self.identity.id.clone())),
            (
                "model_version".to_owned(),
                DataValue::Text(self.identity.version.to_string()),
            ),
            (
                "training_dataset_id".to_owned(),
                DataValue::Text(training_dataset_id.clone()),
            ),
            ("learner".to_owned(), self.learner.to_artifact_value()),
        ]))
    }
}

/// Batch ridge-regression model with dynamically discovered state and action features.
///
/// Each numeric output is modeled as its previous value plus a learned delta. Missing
/// input features are represented as zero; callers should keep observation schemas
/// stable or explicitly model missingness in their environment representation.
pub struct ContextualLinearModel {
    identity: ModelIdentity,
    regularization: f64,
    feature_names: Vec<String>,
    fields: BTreeMap<String, LinearFieldModel>,
    training_dataset_id: Option<String>,
    training_samples: u64,
}

#[derive(Clone, Debug)]
struct LinearFieldModel {
    coefficients: Vec<f64>,
    residual_std_dev: f64,
    sample_count: u64,
    uncertainty_calibrated: bool,
}

impl ContextualLinearModel {
    pub fn new(
        id: impl Into<String>,
        version: u64,
        regularization: f64,
    ) -> Result<Self, WorldModelError> {
        let id = id.into();
        validate_identity(&id, version)?;
        if !regularization.is_finite() || regularization < 0.0 {
            return Err(WorldModelError::InvalidRegularization);
        }
        Ok(Self {
            identity: ModelIdentity { id, version },
            regularization,
            feature_names: Vec::new(),
            fields: BTreeMap::new(),
            training_dataset_id: None,
            training_samples: 0,
        })
    }
}

impl PredictiveModel for ContextualLinearModel {
    fn identity(&self) -> &ModelIdentity {
        &self.identity
    }

    fn fit(
        &mut self,
        training_dataset_id: &str,
        samples: &[TransitionSample],
    ) -> Result<ModelFitReport, WorldModelError> {
        validate_training_set(training_dataset_id, samples)?;

        let mut feature_set = BTreeSet::new();
        for sample in samples {
            sample
                .before
                .validate_finite()
                .map_err(|_| WorldModelError::NonFiniteTrainingData)?;
            sample
                .after
                .validate_finite()
                .map_err(|_| WorldModelError::NonFiniteTrainingData)?;
            let before = sample
                .before
                .as_object()
                .ok_or(WorldModelError::ExpectedObjectState)?;
            let after = sample
                .after
                .as_object()
                .ok_or(WorldModelError::ExpectedObjectState)?;
            feature_set.insert(action_feature(&sample.action_id));
            for (name, value) in before {
                if value.as_f64().is_some() && after.get(name).and_then(DataValue::as_f64).is_some()
                {
                    feature_set.insert(state_feature(name));
                }
            }
        }

        let feature_names: Vec<String> = feature_set.into_iter().collect();
        let mut rows_by_target: BTreeMap<String, Vec<(Vec<f64>, f64)>> = BTreeMap::new();
        for sample in samples {
            let before = sample
                .before
                .as_object()
                .ok_or(WorldModelError::ExpectedObjectState)?;
            let after = sample
                .after
                .as_object()
                .ok_or(WorldModelError::ExpectedObjectState)?;
            let features = feature_vector(&feature_names, &sample.action_id, &sample.before)?;
            for (name, before_value) in before {
                let Some(before_number) = before_value.as_f64() else {
                    continue;
                };
                let Some(after_number) = after.get(name).and_then(DataValue::as_f64) else {
                    continue;
                };
                let delta = after_number - before_number;
                if !delta.is_finite() {
                    return Err(WorldModelError::NonFiniteTrainingData);
                }
                rows_by_target
                    .entry(name.clone())
                    .or_default()
                    .push((features.clone(), delta));
            }
        }

        let mut fitted_fields = BTreeMap::new();
        for (name, rows) in rows_by_target {
            let fitted = fit_linear_field(&rows, self.regularization)?;
            fitted_fields.insert(name, fitted);
        }
        if fitted_fields.is_empty() {
            return Err(WorldModelError::NoTrainableFields);
        }

        self.feature_names = feature_names;
        self.fields = fitted_fields;
        self.training_dataset_id = Some(training_dataset_id.to_owned());
        self.training_samples = to_u64(samples.len())?;
        Ok(ModelFitReport {
            samples_seen: self.training_samples,
            trainable_fields: self.fields.len(),
        })
    }

    fn predict(
        &self,
        action_id: &str,
        current_state: &DataValue,
    ) -> Result<ModelPrediction, WorldModelError> {
        ensure_fitted(self.training_dataset_id())?;
        current_state
            .validate_finite()
            .map_err(|_| WorldModelError::NonFinitePrediction)?;
        let current = current_state
            .as_object()
            .ok_or(WorldModelError::ExpectedObjectState)?;
        let features = feature_vector(&self.feature_names, action_id, current_state)?;
        let mut predictions = BTreeMap::new();

        for (name, model) in &self.fields {
            let Some(current_value) = current.get(name).and_then(DataValue::as_f64) else {
                continue;
            };
            let delta = dot(&model.coefficients, &features)?;
            let mean = current_value + delta;
            if !mean.is_finite() {
                return Err(WorldModelError::NonFinitePrediction);
            }
            let epistemic_std_dev = if model.sample_count == 0 {
                0.0
            } else {
                model.residual_std_dev / (model.sample_count as f64).sqrt()
            };
            predictions.insert(
                name.clone(),
                FieldEstimate {
                    mean,
                    aleatoric_std_dev: model.residual_std_dev,
                    epistemic_std_dev,
                    sample_count: model.sample_count,
                    uncertainty_calibrated: model.uncertainty_calibrated,
                },
            );
        }

        Ok(ModelPrediction {
            contributors: vec![self.identity.clone()],
            fields: predictions,
        })
    }

    fn training_dataset_id(&self) -> Option<&str> {
        self.training_dataset_id.as_deref()
    }

    fn training_samples(&self) -> u64 {
        self.training_samples
    }

    fn to_artifact_value(&self) -> Result<DataValue, WorldModelError> {
        let training_dataset_id = self
            .training_dataset_id
            .as_ref()
            .ok_or(WorldModelError::NotFitted)?;
        let features = DataValue::Sequence(
            self.feature_names
                .iter()
                .cloned()
                .map(DataValue::Text)
                .collect(),
        );
        let fields = DataValue::Object(
            self.fields
                .iter()
                .map(|(name, field)| {
                    (
                        name.clone(),
                        DataValue::object([
                            (
                                "coefficients".to_owned(),
                                DataValue::Sequence(
                                    field
                                        .coefficients
                                        .iter()
                                        .copied()
                                        .map(DataValue::Number)
                                        .collect(),
                                ),
                            ),
                            (
                                "residual_std_dev".to_owned(),
                                DataValue::Number(field.residual_std_dev),
                            ),
                            (
                                "sample_count".to_owned(),
                                DataValue::Text(field.sample_count.to_string()),
                            ),
                            (
                                "uncertainty_calibrated".to_owned(),
                                DataValue::Bool(field.uncertainty_calibrated),
                            ),
                        ]),
                    )
                })
                .collect(),
        );
        Ok(DataValue::object([
            ("artifact_version".to_owned(), DataValue::Integer(1)),
            (
                "model_type".to_owned(),
                DataValue::Text("contextual_linear".to_owned()),
            ),
            ("id".to_owned(), DataValue::Text(self.identity.id.clone())),
            (
                "model_version".to_owned(),
                DataValue::Text(self.identity.version.to_string()),
            ),
            (
                "training_dataset_id".to_owned(),
                DataValue::Text(training_dataset_id.clone()),
            ),
            (
                "training_samples".to_owned(),
                DataValue::Text(self.training_samples.to_string()),
            ),
            (
                "regularization".to_owned(),
                DataValue::Number(self.regularization),
            ),
            ("features".to_owned(), features),
            ("fields".to_owned(), fields),
        ]))
    }
}

/// Combines independently trained models. Between-model disagreement contributes
/// to epistemic uncertainty; within-model residual spread contributes to aleatoric
/// uncertainty. This is an empirical ensemble, not a Bayesian posterior.
pub struct EnsembleWorldModel {
    models: Vec<Box<dyn PredictiveModel>>,
}

impl EnsembleWorldModel {
    pub fn new(models: Vec<Box<dyn PredictiveModel>>) -> Result<Self, WorldModelError> {
        if models.is_empty() {
            return Err(WorldModelError::EmptyEnsemble);
        }
        let mut identities = BTreeSet::new();
        for model in &models {
            let identity = model.identity();
            validate_identity(&identity.id, identity.version)?;
            if !identities.insert(identity.clone()) {
                return Err(WorldModelError::DuplicateModelIdentity(identity.id.clone()));
            }
            ensure_fitted(model.training_dataset_id())?;
        }
        Ok(Self { models })
    }

    pub fn len(&self) -> usize {
        self.models.len()
    }

    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    pub fn predict(
        &self,
        action_id: &str,
        current_state: &DataValue,
    ) -> Result<ModelPrediction, WorldModelError> {
        let predictions: Vec<ModelPrediction> = self
            .models
            .iter()
            .map(|model| model.predict(action_id, current_state))
            .collect::<Result<_, _>>()?;

        let mut contributors = Vec::new();
        let mut estimates_by_field: BTreeMap<String, Vec<FieldEstimate>> = BTreeMap::new();
        for prediction in predictions {
            contributors.extend(prediction.contributors);
            for (name, estimate) in prediction.fields {
                estimates_by_field.entry(name).or_default().push(estimate);
            }
        }

        let mut fields = BTreeMap::new();
        for (name, estimates) in estimates_by_field {
            let count = estimates.len() as f64;
            let mean = estimates.iter().map(|estimate| estimate.mean).sum::<f64>() / count;
            let between_model_variance = estimates
                .iter()
                .map(|estimate| (estimate.mean - mean).powi(2))
                .sum::<f64>()
                / count;
            let aleatoric_variance = estimates
                .iter()
                .map(|estimate| estimate.aleatoric_std_dev.powi(2))
                .sum::<f64>()
                / count;
            let within_epistemic_variance = estimates
                .iter()
                .map(|estimate| estimate.epistemic_std_dev.powi(2))
                .sum::<f64>()
                / count;
            let aleatoric_std_dev = aleatoric_variance.sqrt();
            let epistemic_std_dev = (between_model_variance + within_epistemic_variance).sqrt();
            if !mean.is_finite() || !aleatoric_std_dev.is_finite() || !epistemic_std_dev.is_finite()
            {
                return Err(WorldModelError::NonFinitePrediction);
            }
            fields.insert(
                name,
                FieldEstimate {
                    mean,
                    aleatoric_std_dev,
                    epistemic_std_dev,
                    sample_count: estimates
                        .iter()
                        .map(|estimate| estimate.sample_count)
                        .min()
                        .unwrap_or(0),
                    uncertainty_calibrated: estimates.len() == self.models.len()
                        && estimates
                            .iter()
                            .all(|estimate| estimate.uncertainty_calibrated),
                },
            );
        }

        Ok(ModelPrediction {
            contributors,
            fields,
        })
    }

    pub fn training_dataset_ids(&self) -> Vec<&str> {
        self.models
            .iter()
            .filter_map(|model| model.training_dataset_id())
            .collect()
    }
}

/// Restores a built-in predictive model from a versioned parameter artifact.
pub fn restore_predictive_model(
    artifact: &DataValue,
) -> Result<Box<dyn PredictiveModel>, WorldModelError> {
    let fields = artifact
        .as_object()
        .ok_or(WorldModelError::InvalidArtifact)?;
    if fields.get("artifact_version") != Some(&DataValue::Integer(1)) {
        return Err(WorldModelError::UnsupportedArtifactVersion);
    }
    let model_type = match fields.get("model_type") {
        Some(DataValue::Text(value)) => value.as_str(),
        _ => return Err(WorldModelError::InvalidArtifact),
    };
    let id = match fields.get("id") {
        Some(DataValue::Text(value)) if !value.trim().is_empty() => value.clone(),
        _ => return Err(WorldModelError::InvalidArtifact),
    };
    let version = parse_artifact_u64(fields.get("model_version"))?;
    validate_identity(&id, version)?;
    let training_dataset_id = match fields.get("training_dataset_id") {
        Some(DataValue::Text(value)) if !value.trim().is_empty() => value.clone(),
        _ => return Err(WorldModelError::InvalidArtifact),
    };
    match model_type {
        "action_delta" => {
            if fields.len() != 6 {
                return Err(WorldModelError::InvalidArtifact);
            }
            let learner = NumericDeltaModel::from_artifact_value(
                fields
                    .get("learner")
                    .ok_or(WorldModelError::InvalidArtifact)?,
            )
            .map_err(map_learning_error)?;
            if learner.transitions_seen() == 0 {
                return Err(WorldModelError::InvalidArtifact);
            }
            Ok(Box::new(ActionDeltaModel {
                identity: ModelIdentity { id, version },
                learner,
                training_dataset_id: Some(training_dataset_id),
            }))
        }
        "contextual_linear" => {
            if fields.len() != 9 {
                return Err(WorldModelError::InvalidArtifact);
            }
            let training_samples = parse_artifact_u64(fields.get("training_samples"))?;
            let regularization = fields
                .get("regularization")
                .and_then(DataValue::as_f64)
                .ok_or(WorldModelError::InvalidArtifact)?;
            if training_samples == 0 || !regularization.is_finite() || regularization < 0.0 {
                return Err(WorldModelError::InvalidArtifact);
            }
            let feature_names = match fields.get("features") {
                Some(DataValue::Sequence(features)) => {
                    let mut names = Vec::new();
                    let mut unique = BTreeSet::new();
                    for feature in features {
                        let DataValue::Text(name) = feature else {
                            return Err(WorldModelError::InvalidArtifact);
                        };
                        if name.trim().is_empty() || !unique.insert(name.clone()) {
                            return Err(WorldModelError::InvalidArtifact);
                        }
                        names.push(name.clone());
                    }
                    names
                }
                _ => return Err(WorldModelError::InvalidArtifact),
            };
            let serialized_fields = match fields.get("fields") {
                Some(DataValue::Object(values)) if !values.is_empty() => values,
                _ => return Err(WorldModelError::InvalidArtifact),
            };
            let mut restored_fields = BTreeMap::new();
            for (name, value) in serialized_fields {
                if name.trim().is_empty() {
                    return Err(WorldModelError::InvalidArtifact);
                }
                let values = value.as_object().ok_or(WorldModelError::InvalidArtifact)?;
                if values.len() != 4 {
                    return Err(WorldModelError::InvalidArtifact);
                }
                let coefficients = match values.get("coefficients") {
                    Some(DataValue::Sequence(values))
                        if values.len() == feature_names.len() + 1 =>
                    {
                        values
                            .iter()
                            .map(|value| {
                                value
                                    .as_f64()
                                    .filter(|number| number.is_finite())
                                    .ok_or(WorldModelError::InvalidArtifact)
                            })
                            .collect::<Result<Vec<_>, _>>()?
                    }
                    _ => return Err(WorldModelError::InvalidArtifact),
                };
                let residual_std_dev = values
                    .get("residual_std_dev")
                    .and_then(DataValue::as_f64)
                    .ok_or(WorldModelError::InvalidArtifact)?;
                let sample_count = parse_artifact_u64(values.get("sample_count"))?;
                let uncertainty_calibrated = match values.get("uncertainty_calibrated") {
                    Some(DataValue::Bool(value)) => *value,
                    _ => return Err(WorldModelError::InvalidArtifact),
                };
                if !residual_std_dev.is_finite()
                    || residual_std_dev < 0.0
                    || sample_count == 0
                    || sample_count > training_samples
                {
                    return Err(WorldModelError::InvalidArtifact);
                }
                restored_fields.insert(
                    name.clone(),
                    LinearFieldModel {
                        coefficients,
                        residual_std_dev,
                        sample_count,
                        uncertainty_calibrated,
                    },
                );
            }
            Ok(Box::new(ContextualLinearModel {
                identity: ModelIdentity { id, version },
                regularization,
                feature_names,
                fields: restored_fields,
                training_dataset_id: Some(training_dataset_id),
                training_samples,
            }))
        }
        _ => Err(WorldModelError::UnknownModelType(model_type.to_owned())),
    }
}

fn parse_artifact_u64(value: Option<&DataValue>) -> Result<u64, WorldModelError> {
    match value {
        Some(DataValue::Text(value)) => value.parse().map_err(|_| WorldModelError::InvalidArtifact),
        _ => Err(WorldModelError::InvalidArtifact),
    }
}

/// A predictive model that can be fitted from validated transition samples.
///
/// The default episode helper uses the journal's conservative transition
/// reconstruction rules; incomplete or mismatched actions are not trained on.
pub trait TrainablePredictiveModel: PredictiveModel {
    fn fit_samples(
        &mut self,
        dataset_id: &str,
        samples: &[TransitionSample],
    ) -> Result<ModelFitReport, WorldModelError>;

    fn fit_from_episode(
        &mut self,
        dataset_id: &str,
        records: &[ExperienceRecord],
        episode_id: &str,
    ) -> Result<ModelFitReport, WorldModelError> {
        let samples = extract_transition_samples(records, episode_id);
        if samples.is_empty() {
            return Err(WorldModelError::NoCompletedTransitions);
        }
        self.fit_samples(dataset_id, &samples)
    }
}

impl TrainablePredictiveModel for ActionDeltaModel {
    fn fit_samples(
        &mut self,
        dataset_id: &str,
        samples: &[TransitionSample],
    ) -> Result<ModelFitReport, WorldModelError> {
        ActionDeltaModel::fit(self, dataset_id, samples)
    }
}

impl TrainablePredictiveModel for ContextualLinearModel {
    fn fit_samples(
        &mut self,
        dataset_id: &str,
        samples: &[TransitionSample],
    ) -> Result<ModelFitReport, WorldModelError> {
        ContextualLinearModel::fit(self, dataset_id, samples)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelEvaluation {
    pub evaluation_dataset_id: String,
    pub evaluated_transitions: usize,
    pub predicted_fields: usize,
    pub mean_absolute_error: f64,
    pub root_mean_squared_error: f64,
    pub mean_predicted_std_dev: f64,
    pub calibrated_predictions: usize,
    pub empirical_coverage_95: Option<f64>,
}

pub fn evaluate_model<M: PredictiveModel + ?Sized>(
    model: &M,
    evaluation_dataset_id: &str,
    samples: &[TransitionSample],
) -> Result<ModelEvaluation, WorldModelError> {
    let training_id = model
        .training_dataset_id()
        .ok_or(WorldModelError::NotFitted)?;
    if training_id == evaluation_dataset_id {
        return Err(WorldModelError::EvaluationDatasetLeakage);
    }
    evaluate_predictions(evaluation_dataset_id, samples, |action, state| {
        model.predict(action, state)
    })
}

pub fn evaluate_ensemble(
    ensemble: &EnsembleWorldModel,
    evaluation_dataset_id: &str,
    samples: &[TransitionSample],
) -> Result<ModelEvaluation, WorldModelError> {
    if ensemble
        .training_dataset_ids()
        .contains(&evaluation_dataset_id)
    {
        return Err(WorldModelError::EvaluationDatasetLeakage);
    }
    evaluate_predictions(evaluation_dataset_id, samples, |action, state| {
        ensemble.predict(action, state)
    })
}

fn evaluate_predictions(
    evaluation_dataset_id: &str,
    samples: &[TransitionSample],
    mut predict: impl FnMut(&str, &DataValue) -> Result<ModelPrediction, WorldModelError>,
) -> Result<ModelEvaluation, WorldModelError> {
    if evaluation_dataset_id.trim().is_empty() {
        return Err(WorldModelError::InvalidEvaluationDatasetId);
    }
    if samples.is_empty() {
        return Err(WorldModelError::NoEvaluationSamples);
    }

    let mut absolute_error = 0.0;
    let mut squared_error = 0.0;
    let mut predicted_std_dev = 0.0;
    let mut predicted_fields = 0usize;
    let mut calibrated_predictions = 0usize;
    let mut covered_predictions = 0usize;

    for sample in samples {
        let prediction = predict(&sample.action_id, &sample.before)?;
        for (name, estimate) in prediction.fields {
            let Some(actual) = sample.after.get(&name).and_then(DataValue::as_f64) else {
                continue;
            };
            let error = estimate.mean - actual;
            let std_dev = estimate.total_std_dev();
            if !error.is_finite() || !std_dev.is_finite() {
                return Err(WorldModelError::NonFinitePrediction);
            }
            absolute_error += error.abs();
            squared_error += error * error;
            predicted_std_dev += std_dev;
            predicted_fields += 1;
            if estimate.uncertainty_calibrated {
                calibrated_predictions += 1;
                if error.abs() <= 1.96 * std_dev {
                    covered_predictions += 1;
                }
            }
        }
    }

    if predicted_fields == 0 {
        return Err(WorldModelError::NoEvaluationPredictions);
    }
    let count = predicted_fields as f64;
    Ok(ModelEvaluation {
        evaluation_dataset_id: evaluation_dataset_id.to_owned(),
        evaluated_transitions: samples.len(),
        predicted_fields,
        mean_absolute_error: absolute_error / count,
        root_mean_squared_error: (squared_error / count).sqrt(),
        mean_predicted_std_dev: predicted_std_dev / count,
        calibrated_predictions,
        empirical_coverage_95: if calibrated_predictions == 0 {
            None
        } else {
            Some(covered_predictions as f64 / calibrated_predictions as f64)
        },
    })
}

fn validate_identity(id: &str, version: u64) -> Result<(), WorldModelError> {
    if id.trim().is_empty() || version == 0 {
        return Err(WorldModelError::InvalidModelIdentity);
    }
    Ok(())
}

fn validate_training_set(
    dataset_id: &str,
    samples: &[TransitionSample],
) -> Result<(), WorldModelError> {
    if dataset_id.trim().is_empty() {
        return Err(WorldModelError::InvalidTrainingDatasetId);
    }
    if samples.is_empty() {
        return Err(WorldModelError::NoTrainingSamples);
    }
    Ok(())
}

fn ensure_fitted(dataset_id: Option<&str>) -> Result<(), WorldModelError> {
    if dataset_id.is_none() {
        Err(WorldModelError::NotFitted)
    } else {
        Ok(())
    }
}

fn to_u64(value: usize) -> Result<u64, WorldModelError> {
    u64::try_from(value).map_err(|_| WorldModelError::SampleCountOverflow)
}

fn map_learning_error(error: LearningError) -> WorldModelError {
    WorldModelError::Learning(error.to_string())
}

fn action_feature(action_id: &str) -> String {
    format!("action:{action_id}")
}

fn state_feature(field: &str) -> String {
    format!("state:{field}")
}

fn feature_vector(
    feature_names: &[String],
    action_id: &str,
    state: &DataValue,
) -> Result<Vec<f64>, WorldModelError> {
    let object = state
        .as_object()
        .ok_or(WorldModelError::ExpectedObjectState)?;
    let mut vector = vec![0.0; feature_names.len() + 1];
    vector[0] = 1.0;
    for (index, feature) in feature_names.iter().enumerate() {
        if feature == &action_feature(action_id) {
            vector[index + 1] = 1.0;
        } else if let Some(field) = feature.strip_prefix("state:") {
            if let Some(value) = object.get(field).and_then(DataValue::as_f64) {
                vector[index + 1] = value;
            }
        }
    }
    if vector.iter().any(|value| !value.is_finite()) {
        return Err(WorldModelError::NonFinitePrediction);
    }
    Ok(vector)
}

fn fit_linear_field(
    rows: &[(Vec<f64>, f64)],
    regularization: f64,
) -> Result<LinearFieldModel, WorldModelError> {
    if rows.is_empty() {
        return Err(WorldModelError::NoTrainableFields);
    }
    let dimensions = rows[0].0.len();
    if dimensions == 0
        || rows.iter().any(|(features, target)| {
            features.len() != dimensions
                || !target.is_finite()
                || features.iter().any(|value| !value.is_finite())
        })
    {
        return Err(WorldModelError::InvalidTrainingMatrix);
    }

    let mut gram = vec![vec![0.0; dimensions]; dimensions];
    let mut cross = vec![0.0; dimensions];
    for (features, target) in rows {
        for row in 0..dimensions {
            cross[row] += features[row] * target;
            for column in 0..dimensions {
                gram[row][column] += features[row] * features[column];
            }
        }
    }
    for (diagonal, row) in gram.iter_mut().enumerate().skip(1) {
        row[diagonal] += regularization;
    }

    let coefficients = solve_linear_system(gram, cross)?;
    let mut squared_residuals = 0.0;
    for (features, target) in rows {
        let prediction = dot(&coefficients, features)?;
        squared_residuals += (prediction - target).powi(2);
    }
    let residual_std_dev = (squared_residuals / rows.len() as f64).sqrt();
    if !residual_std_dev.is_finite() {
        return Err(WorldModelError::NonFinitePrediction);
    }

    let sample_count = to_u64(rows.len())?;
    Ok(LinearFieldModel {
        coefficients,
        residual_std_dev,
        sample_count,
        uncertainty_calibrated: rows.len() > dimensions,
    })
}

fn solve_linear_system(
    mut matrix: Vec<Vec<f64>>,
    mut right_hand_side: Vec<f64>,
) -> Result<Vec<f64>, WorldModelError> {
    let dimensions = right_hand_side.len();
    if matrix.len() != dimensions || matrix.iter().any(|row| row.len() != dimensions) {
        return Err(WorldModelError::InvalidTrainingMatrix);
    }

    for pivot in 0..dimensions {
        let best_row = (pivot..dimensions)
            .max_by(|left, right| {
                matrix[*left][pivot]
                    .abs()
                    .total_cmp(&matrix[*right][pivot].abs())
            })
            .ok_or(WorldModelError::SingularTrainingMatrix)?;
        if matrix[best_row][pivot].abs() <= f64::EPSILON {
            return Err(WorldModelError::SingularTrainingMatrix);
        }
        matrix.swap(pivot, best_row);
        right_hand_side.swap(pivot, best_row);

        let scale = matrix[pivot][pivot];
        for value in matrix[pivot].iter_mut().skip(pivot) {
            *value /= scale;
        }
        right_hand_side[pivot] /= scale;

        for row in 0..dimensions {
            if row == pivot {
                continue;
            }
            let factor = matrix[row][pivot];
            for column in pivot..dimensions {
                matrix[row][column] -= factor * matrix[pivot][column];
            }
            right_hand_side[row] -= factor * right_hand_side[pivot];
        }
    }

    if right_hand_side.iter().any(|value| !value.is_finite()) {
        return Err(WorldModelError::NonFinitePrediction);
    }
    Ok(right_hand_side)
}

fn dot(left: &[f64], right: &[f64]) -> Result<f64, WorldModelError> {
    if left.len() != right.len() {
        return Err(WorldModelError::InvalidTrainingMatrix);
    }
    let result = left
        .iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum::<f64>();
    if result.is_finite() {
        Ok(result)
    } else {
        Err(WorldModelError::NonFinitePrediction)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorldModelError {
    InvalidModelIdentity,
    InvalidTrainingDatasetId,
    InvalidEvaluationDatasetId,
    InvalidRegularization,
    NoTrainingSamples,
    NoEvaluationSamples,
    NoTrainableFields,
    NoEvaluationPredictions,
    NotFitted,
    ExpectedObjectState,
    NonFiniteTrainingData,
    NonFinitePrediction,
    InvalidTrainingMatrix,
    SingularTrainingMatrix,
    SampleCountOverflow,
    EvaluationDatasetLeakage,
    EmptyEnsemble,
    DuplicateModelIdentity(String),
    Learning(String),
    InvalidArtifact,
    UnsupportedArtifactVersion,
    NoCompletedTransitions,
    UnknownModelType(String),
}

impl std::fmt::Display for WorldModelError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidModelIdentity => write!(
                formatter,
                "model identity must have a non-empty id and positive version"
            ),
            Self::InvalidTrainingDatasetId => {
                write!(formatter, "training dataset id must not be empty")
            }
            Self::InvalidEvaluationDatasetId => {
                write!(formatter, "evaluation dataset id must not be empty")
            }
            Self::InvalidRegularization => write!(
                formatter,
                "ridge regularization must be finite and non-negative"
            ),
            Self::NoTrainingSamples => {
                write!(formatter, "at least one training transition is required")
            }
            Self::NoEvaluationSamples => {
                write!(formatter, "at least one held-out transition is required")
            }
            Self::NoTrainableFields => write!(
                formatter,
                "training data contains no numeric transition targets"
            ),
            Self::NoEvaluationPredictions => {
                write!(formatter, "model produced no evaluable numeric predictions")
            }
            Self::NotFitted => write!(formatter, "model has not been fitted"),
            Self::ExpectedObjectState => write!(formatter, "world-model states must be objects"),
            Self::NonFiniteTrainingData => write!(
                formatter,
                "training data contains a non-finite numeric value"
            ),
            Self::NonFinitePrediction => {
                write!(formatter, "model produced a non-finite prediction")
            }
            Self::InvalidTrainingMatrix => write!(
                formatter,
                "training matrix dimensions or values are invalid"
            ),
            Self::SingularTrainingMatrix => write!(
                formatter,
                "training matrix is singular; use positive regularization or more varied data"
            ),
            Self::SampleCountOverflow => {
                write!(formatter, "sample count exceeds the supported range")
            }
            Self::EvaluationDatasetLeakage => write!(
                formatter,
                "evaluation dataset id must differ from the model's training dataset id"
            ),
            Self::EmptyEnsemble => write!(
                formatter,
                "an ensemble must contain at least one fitted model"
            ),
            Self::DuplicateModelIdentity(id) => {
                write!(formatter, "ensemble contains duplicate model identity {id}")
            }
            Self::Learning(message) => write!(formatter, "baseline learner failed: {message}"),
            Self::InvalidArtifact => write!(
                formatter,
                "predictive model artifact is malformed or invalid"
            ),
            Self::UnsupportedArtifactVersion => write!(
                formatter,
                "predictive model artifact version is unsupported"
            ),
            Self::NoCompletedTransitions => write!(
                formatter,
                "episode contains no completed action transitions with valid subsequent observations"
            ),
            Self::UnknownModelType(model_type) => write!(
                formatter,
                "predictive model type {model_type} is not supported"
            ),
        }
    }
}

impl std::error::Error for WorldModelError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(action: &str, before: f64, after: f64) -> TransitionSample {
        TransitionSample {
            action_id: action.to_owned(),
            before: DataValue::object([("position".to_owned(), DataValue::Number(before))]),
            after: DataValue::object([("position".to_owned(), DataValue::Number(after))]),
        }
    }

    #[test]
    fn statistical_model_predicts_mean_delta_and_uncertainty() {
        let mut model = ActionDeltaModel::new("delta", 1).expect("identity");
        model
            .fit(
                "training-a",
                &[sample("advance", 0.0, 2.0), sample("advance", 4.0, 6.0)],
            )
            .expect("fit");
        let prediction = model
            .predict(
                "advance",
                &DataValue::object([("position".to_owned(), DataValue::Number(10.0))]),
            )
            .expect("predict");
        let estimate = prediction.fields.get("position").expect("position");
        assert_eq!(estimate.mean, 12.0);
        assert_eq!(estimate.sample_count, 2);
        assert!(estimate.uncertainty_calibrated);
    }

    #[test]
    fn contextual_model_learns_from_state_features() {
        let mut model = ContextualLinearModel::new("contextual", 1, 1e-6).expect("model");
        let samples = vec![
            TransitionSample {
                action_id: "move".to_owned(),
                before: DataValue::object([
                    ("position".to_owned(), DataValue::Number(0.0)),
                    ("velocity".to_owned(), DataValue::Number(1.0)),
                ]),
                after: DataValue::object([
                    ("position".to_owned(), DataValue::Number(1.0)),
                    ("velocity".to_owned(), DataValue::Number(1.0)),
                ]),
            },
            TransitionSample {
                action_id: "move".to_owned(),
                before: DataValue::object([
                    ("position".to_owned(), DataValue::Number(2.0)),
                    ("velocity".to_owned(), DataValue::Number(3.0)),
                ]),
                after: DataValue::object([
                    ("position".to_owned(), DataValue::Number(5.0)),
                    ("velocity".to_owned(), DataValue::Number(3.0)),
                ]),
            },
            TransitionSample {
                action_id: "move".to_owned(),
                before: DataValue::object([
                    ("position".to_owned(), DataValue::Number(8.0)),
                    ("velocity".to_owned(), DataValue::Number(2.0)),
                ]),
                after: DataValue::object([
                    ("position".to_owned(), DataValue::Number(10.0)),
                    ("velocity".to_owned(), DataValue::Number(2.0)),
                ]),
            },
            TransitionSample {
                action_id: "move".to_owned(),
                before: DataValue::object([
                    ("position".to_owned(), DataValue::Number(10.0)),
                    ("velocity".to_owned(), DataValue::Number(4.0)),
                ]),
                after: DataValue::object([
                    ("position".to_owned(), DataValue::Number(14.0)),
                    ("velocity".to_owned(), DataValue::Number(4.0)),
                ]),
            },
        ];
        model.fit("training", &samples).expect("fit");
        let prediction = model
            .predict(
                "move",
                &DataValue::object([
                    ("position".to_owned(), DataValue::Number(20.0)),
                    ("velocity".to_owned(), DataValue::Number(5.0)),
                ]),
            )
            .expect("predict");
        let position = prediction.fields.get("position").expect("position");
        assert!((position.mean - 25.0).abs() < 1e-4);
    }

    #[test]
    fn ensemble_disagreement_is_reported_as_epistemic_uncertainty() {
        let mut first = ActionDeltaModel::new("first", 1).expect("model");
        first
            .fit(
                "training-a",
                &[sample("advance", 0.0, 1.0), sample("advance", 1.0, 2.0)],
            )
            .expect("fit");
        let mut second = ActionDeltaModel::new("second", 1).expect("model");
        second
            .fit(
                "training-b",
                &[sample("advance", 0.0, 3.0), sample("advance", 1.0, 4.0)],
            )
            .expect("fit");

        let ensemble =
            EnsembleWorldModel::new(vec![Box::new(first), Box::new(second)]).expect("ensemble");
        let prediction = ensemble
            .predict(
                "advance",
                &DataValue::object([("position".to_owned(), DataValue::Number(4.0))]),
            )
            .expect("predict");
        let estimate = prediction.fields.get("position").expect("position");
        assert_eq!(estimate.mean, 6.0);
        assert_eq!(estimate.epistemic_std_dev, 1.0);
    }

    #[test]
    fn held_out_evaluation_rejects_training_dataset_reuse() {
        let mut model = ActionDeltaModel::new("delta", 1).expect("model");
        model
            .fit(
                "training",
                &[sample("advance", 0.0, 1.0), sample("advance", 1.0, 2.0)],
            )
            .expect("fit");
        assert_eq!(
            evaluate_model(&model, "training", &[sample("advance", 2.0, 3.0)]),
            Err(WorldModelError::EvaluationDatasetLeakage)
        );
        let report =
            evaluate_model(&model, "validation", &[sample("advance", 2.0, 3.0)]).expect("eval");
        assert_eq!(report.predicted_fields, 1);
        assert_eq!(report.mean_absolute_error, 0.0);
    }
}
}

// ---- public crate exports ----
pub use action::{
    ActionAuthorizationPolicy, ActionAuthorizer, ActionDescriptor, ActionProposal, ActionRisk,
    AuthorizationError, AuthorizedAction,
};
pub use active_exploration::{
    run_model_disagreement_exploration, ActiveExplorationError, ActiveExplorationReport,
    ActiveExplorationRequest,
};
pub use benchmark::{
    BenchmarkError, FewShotTransferCurve, LearningEfficiencyBenchmark, LearningEfficiencyCurve,
    LearningEfficiencyPoint, LearningEfficiencySummary, NegativeTransferDiagnosis,
    NegativeTransferPolicy, ScoreDirection, TransferAdaptationPoint, TransferBenchmark,
    TransferEvaluation, TransferMatrix, TransferMatrixCell, TransferSummary,
};
pub use benchmark_protocol::{
    run_benchmark_protocol, BenchmarkProtocol, BenchmarkProtocolError, BenchmarkProtocolExecutor,
    BenchmarkProtocolReport, BenchmarkSeedPlan, BenchmarkStrategyRole, BenchmarkTrialRecord,
    BenchmarkTrialRequest, BenchmarkTrialResult,
};
pub use calibration::{
    CalibratedPrediction, ConformalCalibrationError, ConformalCalibrator, FieldCalibration,
    PredictionInterval,
};
pub use causal::{
    AssignmentDesign, CausalEffectEstimate, CausalError, MultiArmEffectEstimate,
    MultiArmRandomizationInference, MultiArmRandomizationInferencePolicy, PairedOutcome,
    PairedRandomizationInference, PairedRandomizedStudy, RandomizationInferencePolicy,
    RandomizedArmOutcome, RandomizedMultiArmEstimate, RandomizedMultiArmStudy,
};
pub use checkpoint::{
    restore_state, CheckpointAppendOutcome, CheckpointError, CheckpointSnapshot, CheckpointStore,
    RestorationReport, RestoreError, RestoreTarget,
};
pub use discovery::{
    propose_representation, DiscoveryError, DiscoverySummary, RepresentationProposal,
};
pub use environment::{
    ActionOutcome, EnvironmentAdapter, EnvironmentDescriptor, EnvironmentError, LifecycleOutcome,
    ObservationFrame,
};
pub use experience::{ExperienceEvent, ExperienceLedger, ExperienceRecord, LedgerError};
pub use experience_journal::{ExperienceJournal, IdempotentAppendOutcome, JournalError};
pub use experiment_selection::{
    rank_model_disagreement_actions, ExperimentSelectionError, ExperimentSelectionPolicy,
    ModelExplorationCandidate, ModelExplorationPolicy, ModelExplorationRanking,
    RankedExplorationAction,
};
pub use experimentation::{
    rank_experiments, ExperimentCandidate, ExperimentError, ExperimentPolicy, ExperimentRanking,
    ExperimentScore,
};
pub use learning::{FieldPrediction, LearningError, NumericDeltaModel, TransitionSample};
pub use mapping::{
    FieldMapping, MappingError, MappingReport, MappingResult, MappingTransform,
    RepresentationMapping, RepresentationRef,
};
pub use meta_learning::{
    execute_strategy_graph, synthesize_strategy_dags, synthesize_unary_strategy_chains,
    InputBinding, OperatorCatalogue, OperatorSpec, PortSpec, StrategyDagSynthesisPolicy,
    StrategyError, StrategyEvaluation, StrategyExecutionError, StrategyExecutionReport,
    StrategyGraph, StrategyNode, StrategyOperatorExecutor, StrategyPolicy, StrategyRecord,
    StrategyRegistry, StrategySpec, StrategyStatus, StrategySynthesisError,
    StrategySynthesisPolicy, StrategySynthesisResult, SynthesizedStrategy,
};
pub use model_artifact::{ArtifactPutOutcome, ModelArtifactError, ModelArtifactStore};
pub use model_registry::{
    ModelCandidateSpec, ModelEvaluation as RegistryModelEvaluation, ModelPromotionPolicy,
    ModelRecord, ModelRegistry, ModelRegistryError, ModelStatus,
};
pub use multi_outcome::{
    rank_multi_outcome_experiments, run_multi_outcome_experiment, MultiOutcomeActionMapping,
    MultiOutcomeEvidenceCommitOutcome, MultiOutcomeExecutionConfig,
    MultiOutcomeExperimentCallbacks, MultiOutcomeExperimentCandidate,
    MultiOutcomeExperimentContext, MultiOutcomeExperimentError, MultiOutcomeExperimentReport,
    MultiOutcomeExperimentRequest, MultiOutcomeSelectionPolicy, OutcomeLikelihood,
    RankedMultiOutcomeExperiment,
};
pub use planning::{plan, Plan, PlanStep, PlanningConfig, PlanningError};
pub use reasoning::{
    EvidenceRecord, HypothesisPolicy, HypothesisRecord, HypothesisRegistry, HypothesisSpec,
    HypothesisStatus, ReasoningError,
};
pub use representation::{
    EvaluationPolicy, RegistryError, RepresentationEvaluation, RepresentationKind,
    RepresentationRecord, RepresentationRegistry, RepresentationSpec, RepresentationStatus,
};
pub use research_cycle::{
    run_autonomous_research_cycle, AutonomousResearchCallbacks, AutonomousResearchConfig,
    AutonomousResearchContext, AutonomousResearchError, AutonomousResearchReport,
    AutonomousResearchRequest, EvidenceCommitOutcome, ExperimentActionMapping,
    ExperimentExecutionConfig, LearningCycleConfig, LearningCycleError, LearningCycleReport,
};
pub use runtime::{
    run_receding_horizon, run_receding_horizon_with_selector, PredictionErrorMetrics,
    RuntimeConfig, RuntimeError, RuntimeReport, RuntimeStepReport, RuntimeTermination,
};
pub use safe_exploration::{
    run_safe_exploration, SafeExplorationEpisodeReport, SafeExplorationError,
    SafeExplorationFailure, SafeExplorationReport, SafeExplorationRequest,
    SafeExplorationTermination,
};
pub use schema::{
    FieldSpec, SchemaDefinition, SchemaDefinitionError, SchemaValidationError, ValueKind,
};
pub use structure::{
    analyze_temporal_sequence, discover_relationships, infer_recursive_structure, profile_fields,
    DiscoveredKind, DiscoveryLimits, FieldProfile, FieldProfilePolicy, FieldRole, RelationEdge,
    RelationshipGraph, SemanticProfile, StructureDiscoveryError, StructureNode, StructureProfile,
    TemporalFieldProfile, TemporalProfile, UnresolvedReferencePolicy,
};
pub use value::{DataValue, DataValueError};
pub use world_model::{
    evaluate_ensemble, evaluate_model, restore_predictive_model, ActionDeltaModel,
    ContextualLinearModel, EnsembleWorldModel, FieldEstimate, ModelEvaluation, ModelFitReport,
    ModelIdentity, ModelPrediction, PredictiveModel, TrainablePredictiveModel, WorldModelError,
};

// ---- autonomous research demo ----
//! End-to-end experiment → evidence → model-training → promotion demonstration.

use crate::action::{
    ActionAuthorizationPolicy, ActionAuthorizer, ActionDescriptor, ActionProposal, ActionRisk,
    AuthorizedAction,
};
use crate::benchmark::ScoreDirection;
use crate::environment::{
    ActionOutcome, EnvironmentAdapter, EnvironmentDescriptor, EnvironmentError, ObservationFrame,
};
use crate::experience_journal::ExperienceJournal;
use crate::experiment_selection::{ExperimentCandidate, ExperimentSelectionPolicy};
use crate::learning::TransitionSample;
use crate::model_artifact::ModelArtifactStore;
use crate::model_registry::{
    ModelEvaluation as RegistryEvaluation, ModelPromotionPolicy, ModelRegistry,
};
use crate::planning::PlanningConfig;
use crate::reasoning::{HypothesisPolicy, HypothesisRegistry, HypothesisSpec};
use crate::research_cycle::{
    run_autonomous_research_cycle, AutonomousResearchCallbacks, AutonomousResearchConfig,
    AutonomousResearchContext, AutonomousResearchRequest, ExperimentActionMapping,
    ExperimentExecutionConfig, LearningCycleConfig,
};
use crate::schema::{FieldSpec, SchemaDefinition, ValueKind};
use crate::world_model::{
    evaluate_model, ActionDeltaModel, EnsembleWorldModel, PredictiveModel,
};
use crate::{DataValue, RuntimeConfig};
use std::error::Error;
use std::path::PathBuf;

struct CounterEnvironment {
    descriptor: EnvironmentDescriptor,
    position: f64,
    sequence: u64,
}

impl CounterEnvironment {
    fn new() -> Self {
        Self {
            descriptor: EnvironmentDescriptor {
                id: "counter-environment".to_owned(),
                version: "v1".to_owned(),
                observation_schemas: vec![SchemaDefinition {
                    id: "counter-state".to_owned(),
                    version: 1,
                    fields: vec![FieldSpec {
                        name: "position".to_owned(),
                        kind: ValueKind::Number,
                        required: true,
                    }],
                    allow_additional_fields: false,
                }],
                actions: vec![ActionDescriptor {
                    id: "advance".to_owned(),
                    arguments: SchemaDefinition {
                        id: "empty-arguments".to_owned(),
                        version: 1,
                        fields: Vec::new(),
                        allow_additional_fields: false,
                    },
                    risk: ActionRisk::Reversible,
                }],
                supports_reset: false,
            },
            position: 0.0,
            sequence: 0,
        }
    }

    fn frame(&mut self) -> ObservationFrame {
        let frame = ObservationFrame {
            environment_id: "counter-environment".to_owned(),
            session_id: "counter-session".to_owned(),
            episode_id: "research-episode".to_owned(),
            sequence: self.sequence,
            observed_at_millis: self.sequence,
            schema_id: "counter-state".to_owned(),
            schema_version: 1,
            payload: DataValue::object([("position".to_owned(), DataValue::Number(self.position))]),
        };
        self.sequence += 1;
        frame
    }
}

impl EnvironmentAdapter for CounterEnvironment {
    fn descriptor(&self) -> &EnvironmentDescriptor {
        &self.descriptor
    }

    fn observe(&mut self) -> Result<ObservationFrame, EnvironmentError> {
        Ok(self.frame())
    }

    fn execute(&mut self, _action: AuthorizedAction) -> Result<ActionOutcome, EnvironmentError> {
        self.position += 1.0;
        Ok(ActionOutcome {
            action_id: "advance".to_owned(),
            completed: true,
            observations: Vec::new(),
            feedback: DataValue::Null,
        })
    }
}

fn active_world_model() -> Result<EnsembleWorldModel, Box<dyn Error>> {
    let mut model = ActionDeltaModel::new("counter-world-model", 1)?;
    model.fit(
        "seed-training-v1",
        &[transition(0.0, 1.0), transition(4.0, 5.0)],
    )?;
    Ok(EnsembleWorldModel::new(vec![
        Box::new(model) as Box<dyn PredictiveModel>
    ])?)
}

fn transition(before: f64, after: f64) -> TransitionSample {
    TransitionSample {
        action_id: "advance".to_owned(),
        before: DataValue::object([("position".to_owned(), DataValue::Number(before))]),
        after: DataValue::object([("position".to_owned(), DataValue::Number(after))]),
    }
}

fn temp_file(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("5413-{name}-{}.bin", std::process::id()))
}

fn run_autonomous_research_demo() -> Result<(), Box<dyn Error>> {
    let journal_path = temp_file("autonomous-research-journal");
    let artifacts_path = temp_file("autonomous-research-artifacts");
    let mut journal = ExperienceJournal::open(&journal_path)?;
    let mut artifacts = ModelArtifactStore::open(&artifacts_path)?;
    let mut environment = CounterEnvironment::new();
    let mut candidate_model = ActionDeltaModel::new("counter-world-model", 2)?;
    let mut hypotheses = HypothesisRegistry::default();
    let mut model_registry = ModelRegistry::default();

    let hypothesis_policy = HypothesisPolicy {
        minimum_evidence_count: 1,
        support_probability: 0.8,
        refutation_probability: 0.2,
    };
    hypotheses.insert(
        HypothesisSpec {
            id: "advance-increases-position".to_owned(),
            claim: DataValue::Text("advance increases position".to_owned()),
            description: "A single advance action increases the observed position".to_owned(),
            prior_probability: 0.5,
            source_dataset_id: Some("initial-discovery-v1".to_owned()),
        },
        hypothesis_policy,
    )?;

    let experiment = ExperimentCandidate {
        id: "advance-once".to_owned(),
        specification: DataValue::Text("execute one reversible advance action".to_owned()),
        observation_probability_if_true: 0.9,
        observation_probability_if_false: 0.1,
        resource_cost: 1.0,
        risk: 0.01,
        irreversible: false,
    };
    let mapping = ExperimentActionMapping {
        experiment_id: experiment.id.clone(),
        action: ActionProposal {
            action_id: "advance".to_owned(),
            arguments: DataValue::Object(Default::default()),
        },
    };
    let validation_samples = [transition(10.0, 11.0), transition(20.0, 21.0)];

    let report = run_autonomous_research_cycle(
        AutonomousResearchContext {
            adapter: &mut environment,
            active_model: &active_world_model()?,
            candidate_model: &mut candidate_model,
            hypothesis_registry: &mut hypotheses,
            journal: &mut journal,
            artifact_store: &mut artifacts,
            model_registry: &mut model_registry,
        },
        AutonomousResearchRequest {
            hypothesis_id: "advance-increases-position",
            experiments: &[experiment],
            action_mappings: &[mapping],
            validation_samples: &validation_samples,
            selection_policy: ExperimentSelectionPolicy {
                maximum_resource_cost: 10.0,
                maximum_risk: 0.1,
                resource_cost_weight: 0.0,
                risk_weight: 0.0,
                allow_irreversible: false,
            },
            hypothesis_policy,
            promotion_policy: ModelPromotionPolicy {
                minimum_evaluation_samples: 2,
                minimum_improvement: 0.0,
                resource_cost_weight: 0.0,
                require_calibrated_uncertainty: false,
            },
            config: AutonomousResearchConfig {
                experiment: ExperimentExecutionConfig {
                    runtime: RuntimeConfig {
                        execution_id: "counter-research-run-1".to_owned(),
                        episode_id: "research-episode".to_owned(),
                        maximum_steps: 1,
                        authorizer: ActionAuthorizer::new(ActionAuthorizationPolicy::new(
                            ActionRisk::Reversible,
                        )),
                        planning: PlanningConfig {
                            horizon: 1,
                            beam_width: 1,
                            uncertainty_penalty: 0.0,
                            uncalibrated_prediction_penalty: 0.0,
                        },
                    },
                    evidence_dataset_id: "experiment-evidence-v1".to_owned(),
                    evidence_rationale: "Final position was measured after the intervention"
                        .to_owned(),
                    hypothesis_registry_artifact_ref: "hypothesis-registry-after-run-1".to_owned(),
                },
                learning: LearningCycleConfig {
                    episode_id: "research-episode".to_owned(),
                    training_dataset_id: "episode-training-v1".to_owned(),
                    validation_dataset_id: "model-holdout-v1".to_owned(),
                    model_id: "counter-world-model".to_owned(),
                    model_version: 2,
                    model_artifact_ref: "counter-world-model-v2".to_owned(),
                    model_registry_artifact_ref: "model-registry-after-run-1".to_owned(),
                    environment_id: "counter-environment".to_owned(),
                    environment_version: "v1".to_owned(),
                },
            },
        },
        AutonomousResearchCallbacks {
            utility: |state: &DataValue| {
                state
                    .get("position")
                    .and_then(DataValue::as_f64)
                    .unwrap_or(0.0)
            },
            positive_outcome: |state: &DataValue| {
                state
                    .get("position")
                    .and_then(DataValue::as_f64)
                    .is_some_and(|position| position > 0.0)
            },
            evaluate: |model: &ActionDeltaModel, samples: &[TransitionSample]| {
                let metrics = evaluate_model(model, "model-holdout-v1", samples)
                    .map_err(|error| error.to_string())?;
                Ok(RegistryEvaluation {
                    evaluation_dataset_id: metrics.evaluation_dataset_id,
                    metric_id: "rmse".to_owned(),
                    direction: ScoreDirection::LowerIsBetter,
                    sample_count: metrics.evaluated_transitions,
                    score: metrics.root_mean_squared_error,
                    resource_cost: 1.0,
                    uncertainty_calibrated: metrics.calibrated_predictions
                        == metrics.predicted_fields,
                })
            },
        },
    )?;

    let learning = report.learning?;
    let restored_hypotheses =
        artifacts.load_hypothesis_registry("hypothesis-registry-after-run-1", hypothesis_policy)?;
    let restored_models = artifacts.load_model_registry("model-registry-after-run-1")?;
    let active_version = restored_models
        .active("counter-world-model")
        .map(|record| record.spec.version)
        .unwrap_or(0);

    println!("selected experiment: {}", report.selected.experiment_id);
    let updated_hypothesis = report
        .evidence_commit
        .hypothesis()
        .ok_or("hypothesis evidence update was rejected")?;
    if !report.evidence_commit.is_persisted() {
        return Err("hypothesis evidence snapshot was not persisted".into());
    }
    println!(
        "hypothesis posterior: {:.3} ({:?})",
        restored_hypotheses
            .get("advance-increases-position")
            .map(|record| record.posterior_probability)
            .unwrap_or(0.0),
        updated_hypothesis.status
    );
    println!(
        "model: v{}; trained on {} episode transition(s); validation RMSE {:.4}",
        learning.model_version, learning.training_samples, learning.evaluation.score
    );
    println!("active model version after restoration: {active_version}");

    drop(artifacts);
    drop(journal);
    std::fs::remove_file(journal_path)?;
    std::fs::remove_file(artifacts_path)?;
    Ok(())
}


// ---- selectable demos ----
pub mod demos {
    // ---- demo: active_exploration_demo ----
    pub mod active_exploration_demo {
    //! Runs bounded active exploration using ensemble disagreement on every fresh observation.
    
    use crate::action::{
        ActionAuthorizationPolicy, ActionAuthorizer, ActionDescriptor, ActionProposal, ActionRisk,
        AuthorizedAction,
    };
    use crate::active_exploration::{
        run_model_disagreement_exploration, ActiveExplorationRequest,
    };
    use crate::environment::{
        ActionOutcome, EnvironmentAdapter, EnvironmentDescriptor, EnvironmentError, ObservationFrame,
    };
    use crate::experience_journal::ExperienceJournal;
    use crate::experiment_selection::{ModelExplorationCandidate, ModelExplorationPolicy};
    use crate::learning::TransitionSample;
    use crate::planning::PlanningConfig;
    use crate::schema::{FieldSpec, SchemaDefinition, ValueKind};
    use crate::world_model::{ActionDeltaModel, EnsembleWorldModel, PredictiveModel};
    use crate::{DataValue, RuntimeConfig};
    use std::error::Error;
    use std::path::PathBuf;
    
    struct CounterEnvironment {
        descriptor: EnvironmentDescriptor,
        position: f64,
        sequence: u64,
    }
    
    impl CounterEnvironment {
        fn new() -> Self {
            Self {
                descriptor: EnvironmentDescriptor {
                    id: "active-counter".to_owned(),
                    version: "v1".to_owned(),
                    observation_schemas: vec![SchemaDefinition {
                        id: "counter-state".to_owned(),
                        version: 1,
                        fields: vec![FieldSpec {
                            name: "position".to_owned(),
                            kind: ValueKind::Number,
                            required: true,
                        }],
                        allow_additional_fields: false,
                    }],
                    actions: vec![
                        ActionDescriptor {
                            id: "advance".to_owned(),
                            arguments: empty_arguments("advance-args"),
                            risk: ActionRisk::Reversible,
                        },
                        ActionDescriptor {
                            id: "wait".to_owned(),
                            arguments: empty_arguments("wait-args"),
                            risk: ActionRisk::ReadOnly,
                        },
                    ],
                    supports_reset: false,
                },
                position: 0.0,
                sequence: 0,
            }
        }
    
        fn frame(&mut self) -> ObservationFrame {
            let frame = ObservationFrame {
                environment_id: "active-counter".to_owned(),
                session_id: "active-session".to_owned(),
                episode_id: "active-exploration-episode".to_owned(),
                sequence: self.sequence,
                observed_at_millis: self.sequence,
                schema_id: "counter-state".to_owned(),
                schema_version: 1,
                payload: DataValue::object([("position".to_owned(), DataValue::Number(self.position))]),
            };
            self.sequence += 1;
            frame
        }
    }
    
    impl EnvironmentAdapter for CounterEnvironment {
        fn descriptor(&self) -> &EnvironmentDescriptor {
            &self.descriptor
        }
    
        fn observe(&mut self) -> Result<ObservationFrame, EnvironmentError> {
            Ok(self.frame())
        }
    
        fn execute(&mut self, action: AuthorizedAction) -> Result<ActionOutcome, EnvironmentError> {
            match action.action_id() {
                "advance" => self.position += 1.0,
                "wait" => {}
                action_id => {
                    return Err(EnvironmentError::InvalidAction(format!(
                        "unsupported action {action_id}"
                    )))
                }
            }
            Ok(ActionOutcome {
                action_id: action.action_id().to_owned(),
                completed: true,
                observations: Vec::new(),
                feedback: DataValue::Null,
            })
        }
    }
    
    fn empty_arguments(id: &str) -> SchemaDefinition {
        SchemaDefinition {
            id: id.to_owned(),
            version: 1,
            fields: Vec::new(),
            allow_additional_fields: false,
        }
    }
    
    fn sample(action_id: &str, before: f64, after: f64) -> TransitionSample {
        TransitionSample {
            action_id: action_id.to_owned(),
            before: DataValue::object([("position".to_owned(), DataValue::Number(before))]),
            after: DataValue::object([("position".to_owned(), DataValue::Number(after))]),
        }
    }
    
    fn trained_ensemble() -> Result<EnsembleWorldModel, Box<dyn Error>> {
        let mut first = ActionDeltaModel::new("counter-model-a", 1)?;
        first.fit(
            "counter-training-a",
            &[
                sample("advance", 0.0, 1.0),
                sample("advance", 10.0, 11.0),
                sample("wait", 0.0, 0.0),
                sample("wait", 10.0, 10.0),
            ],
        )?;
    
        let mut second = ActionDeltaModel::new("counter-model-b", 1)?;
        second.fit(
            "counter-training-b",
            &[
                sample("advance", 0.0, 3.0),
                sample("advance", 10.0, 13.0),
                sample("wait", 0.0, 0.0),
                sample("wait", 10.0, 10.0),
            ],
        )?;
    
        Ok(EnsembleWorldModel::new(vec![
            Box::new(first) as Box<dyn PredictiveModel>,
            Box::new(second) as Box<dyn PredictiveModel>,
        ])?)
    }
    
    fn journal_path() -> PathBuf {
        std::env::temp_dir().join(format!(
            "5413-active-exploration-{}.bin",
            std::process::id()
        ))
    }
    
    pub fn run() -> Result<(), Box<dyn Error>> {
        let path = journal_path();
        let mut journal = ExperienceJournal::open(&path)?;
        let mut environment = CounterEnvironment::new();
        let candidates = vec![
            ModelExplorationCandidate {
                id: "advance".to_owned(),
                action: ActionProposal {
                    action_id: "advance".to_owned(),
                    arguments: DataValue::object(std::iter::empty()),
                },
                resource_cost: 1.0,
            },
            ModelExplorationCandidate {
                id: "wait".to_owned(),
                action: ActionProposal {
                    action_id: "wait".to_owned(),
                    arguments: DataValue::object(std::iter::empty()),
                },
                resource_cost: 0.25,
            },
        ];
    
        let report = run_model_disagreement_exploration(
            &mut environment,
            &trained_ensemble()?,
            ActiveExplorationRequest {
                candidate_actions: candidates,
                maximum_actions_per_plan: 2,
                selection_policy: ModelExplorationPolicy {
                    maximum_resource_cost: 5.0,
                    maximum_action_risk: ActionRisk::Reversible,
                    task_utility_weight: 0.1,
                    disagreement_weight: 1.0,
                    resource_cost_weight: 0.01,
                    risk_weight: 0.1,
                },
                runtime: RuntimeConfig {
                    execution_id: "active-exploration-demo-1".to_owned(),
                    episode_id: "active-exploration-episode".to_owned(),
                    maximum_steps: 3,
                    authorizer: ActionAuthorizer::new(ActionAuthorizationPolicy::new(
                        ActionRisk::Reversible,
                    )),
                    planning: PlanningConfig {
                        horizon: 2,
                        beam_width: 4,
                        uncertainty_penalty: 0.1,
                        uncalibrated_prediction_penalty: 0.0,
                    },
                },
            },
            &mut journal,
            |state| {
                state
                    .get("position")
                    .and_then(DataValue::as_f64)
                    .unwrap_or(0.0)
            },
        )?;
    
        for (step, ranking) in report.rankings.iter().enumerate() {
            let selected = ranking
                .ranked_actions
                .first()
                .ok_or("active exploration returned an empty ranking")?;
            println!(
                "step {}: selected {} (disagreement {:.3}, score {:.3})",
                step + 1,
                selected.candidate_id,
                selected.model_disagreement,
                selected.score
            );
        }
        let final_position = report
            .runtime
            .final_observation
            .payload
            .get("position")
            .and_then(DataValue::as_f64)
            .unwrap_or(0.0);
        println!(
            "executed {} bounded step(s); final position {:.1}; journal records {}",
            report.runtime.steps.len(),
            final_position,
            journal.len()
        );
    
        drop(journal);
        std::fs::remove_file(path)?;
        Ok(())
    }
    }

    // ---- demo: experience_journal_demo ----
    pub mod experience_journal_demo {
    use crate::{
        DataValue, ExperienceEvent, ExperienceJournal, IdempotentAppendOutcome, ObservationFrame,
    };
    use std::error::Error;
    use std::fs;
    use std::path::PathBuf;
    
    pub fn run() -> Result<(), Box<dyn Error>> {
        let path: PathBuf = std::env::temp_dir().join(format!(
            "5413-experience-journal-demo-{}.bin",
            std::process::id()
        ));
        if path.exists() {
            fs::remove_file(&path)?;
        }
    
        let action_event = ExperienceEvent::ActionProposed {
            action_id: "inspect".to_owned(),
            arguments: DataValue::object([(
                "target".to_owned(),
                DataValue::Text("environment-state".to_owned()),
            )]),
        };
        let observation_event = ExperienceEvent::Observation(ObservationFrame {
            environment_id: "example-world".to_owned(),
            session_id: "session-001".to_owned(),
            episode_id: "episode-001".to_owned(),
            sequence: 0,
            observed_at_millis: 1_000,
            schema_id: "world-state".to_owned(),
            schema_version: 1,
            payload: DataValue::object([("status".to_owned(), DataValue::Text("ready".to_owned()))]),
        });
    
        {
            let mut journal = ExperienceJournal::open(&path)?;
            let first = journal.append_idempotent(
                "episode-001/action/inspect",
                "episode-001",
                action_event.clone(),
            )?;
            let retry =
                journal.append_idempotent("episode-001/action/inspect", "episode-001", action_event)?;
            journal.append_idempotent(
                "episode-001/observation/0",
                "episode-001",
                observation_event,
            )?;
    
            assert_eq!(first, IdempotentAppendOutcome::Appended { sequence: 0 });
            assert_eq!(
                retry,
                IdempotentAppendOutcome::AlreadyPresent { sequence: 0 }
            );
            println!("synchronized {} unique events", journal.len());
        }
    
        {
            let mut journal = ExperienceJournal::open(&path)?;
            let replayed_action = journal.append_idempotent(
                "episode-001/action/inspect",
                "episode-001",
                ExperienceEvent::ActionProposed {
                    action_id: "inspect".to_owned(),
                    arguments: DataValue::object([(
                        "target".to_owned(),
                        DataValue::Text("environment-state".to_owned()),
                    )]),
                },
            )?;
            let episode_events = journal.replay_episode("episode-001").count();
            println!(
                "reopened with {} events; episode replay returned {}; retry result: {:?}",
                journal.len(),
                episode_events,
                replayed_action
            );
        }
    
        fs::remove_file(path)?;
        Ok(())
    }
    }

    // ---- demo: finite_state_demo ----
    pub mod finite_state_demo {
    use crate::{
        ActionAuthorizationPolicy, ActionAuthorizer, ActionDescriptor, ActionOutcome, ActionProposal,
        ActionRisk, DataValue, EnvironmentAdapter, EnvironmentDescriptor, EnvironmentError,
        ExperienceEvent, ExperienceLedger, FieldSpec, ObservationFrame, SchemaDefinition, ValueKind,
    };
    use std::collections::BTreeMap;
    use std::error::Error;
    
    struct WorkflowSimulator {
        descriptor: EnvironmentDescriptor,
        phase: String,
        episode_id: String,
        sequence: u64,
    }
    
    impl WorkflowSimulator {
        fn new() -> Self {
            let observation_schema = SchemaDefinition {
                id: "workflow-state".to_owned(),
                version: 1,
                fields: vec![
                    FieldSpec {
                        name: "phase".to_owned(),
                        kind: ValueKind::Text,
                        required: true,
                    },
                    FieldSpec {
                        name: "terminal".to_owned(),
                        kind: ValueKind::Boolean,
                        required: true,
                    },
                ],
                allow_additional_fields: false,
            };
            let action_arguments = SchemaDefinition {
                id: "workflow-action-arguments".to_owned(),
                version: 1,
                fields: Vec::new(),
                allow_additional_fields: false,
            };
    
            Self {
                descriptor: EnvironmentDescriptor {
                    id: "finite-state-workflow".to_owned(),
                    version: "1".to_owned(),
                    observation_schemas: vec![observation_schema],
                    actions: vec![
                        ActionDescriptor {
                            id: "begin".to_owned(),
                            arguments: action_arguments.clone(),
                            risk: ActionRisk::Reversible,
                        },
                        ActionDescriptor {
                            id: "finish".to_owned(),
                            arguments: action_arguments,
                            risk: ActionRisk::Reversible,
                        },
                    ],
                    supports_reset: true,
                },
                phase: "idle".to_owned(),
                episode_id: "workflow-episode-0".to_owned(),
                sequence: 0,
            }
        }
    
        fn frame(&mut self) -> Result<ObservationFrame, EnvironmentError> {
            let sequence = self.sequence;
            self.sequence = self
                .sequence
                .checked_add(1)
                .ok_or_else(|| EnvironmentError::Internal("sequence exhausted".to_owned()))?;
    
            Ok(ObservationFrame {
                environment_id: self.descriptor.id.clone(),
                session_id: "workflow-demo-session".to_owned(),
                episode_id: self.episode_id.clone(),
                sequence,
                observed_at_millis: sequence.saturating_mul(500),
                schema_id: "workflow-state".to_owned(),
                schema_version: 1,
                payload: DataValue::Object(BTreeMap::from([
                    ("phase".to_owned(), DataValue::Text(self.phase.clone())),
                    (
                        "terminal".to_owned(),
                        DataValue::Bool(self.phase == "complete"),
                    ),
                ])),
            })
        }
    }
    
    impl EnvironmentAdapter for WorkflowSimulator {
        fn descriptor(&self) -> &EnvironmentDescriptor {
            &self.descriptor
        }
    
        fn observe(&mut self) -> Result<ObservationFrame, EnvironmentError> {
            self.frame()
        }
    
        fn execute(
            &mut self,
            action: crate::AuthorizedAction,
        ) -> Result<ActionOutcome, EnvironmentError> {
            self.descriptor.validate_authorized_action(&action)?;
    
            match action.action_id() {
                "begin" if self.phase == "idle" => self.phase = "active".to_owned(),
                "finish" if self.phase == "active" => self.phase = "complete".to_owned(),
                "begin" | "finish" => {
                    return Err(EnvironmentError::InvalidAction(format!(
                        "transition {} is not allowed from phase {}",
                        action.action_id(),
                        self.phase
                    )));
                }
                unknown => {
                    return Err(EnvironmentError::InvalidAction(format!(
                        "unknown action: {unknown}"
                    )));
                }
            }
    
            let observation = self.frame()?;
            Ok(ActionOutcome {
                action_id: action.action_id().to_owned(),
                completed: true,
                observations: vec![observation],
                feedback: DataValue::Object(BTreeMap::from([(
                    "phase".to_owned(),
                    DataValue::Text(self.phase.clone()),
                )])),
            })
        }
    
        fn reset(&mut self) -> Result<crate::LifecycleOutcome, EnvironmentError> {
            self.phase = "idle".to_owned();
            self.episode_id = "workflow-episode-reset".to_owned();
            self.sequence = 0;
            Ok(crate::LifecycleOutcome {
                episode_id: self.episode_id.clone(),
            })
        }
    }
    
    pub fn run() -> Result<(), Box<dyn Error>> {
        let mut environment = WorkflowSimulator::new();
        let descriptor = environment.descriptor().clone();
        descriptor.validate()?;
    
        let authorizer = ActionAuthorizer::new(ActionAuthorizationPolicy::new(ActionRisk::Reversible));
        let mut ledger = ExperienceLedger::default();
    
        let mut observation = environment.observe()?;
        descriptor.validate_observation(&observation)?;
        ledger.append(
            observation.episode_id.clone(),
            ExperienceEvent::Observation(observation.clone()),
        )?;
    
        for action_id in ["begin", "finish"] {
            let proposal = ActionProposal {
                action_id: action_id.to_owned(),
                arguments: DataValue::Object(BTreeMap::new()),
            };
            ledger.append(
                observation.episode_id.clone(),
                ExperienceEvent::ActionProposed {
                    action_id: proposal.action_id.clone(),
                    arguments: proposal.arguments.clone(),
                },
            )?;
    
            let authorized = authorizer.authorize(&descriptor, proposal)?;
            let outcome = environment.execute(authorized)?;
            observation = outcome
                .observations
                .first()
                .cloned()
                .ok_or("workflow action returned no observation")?;
            descriptor.validate_observation(&observation)?;
            ledger.append(
                observation.episode_id.clone(),
                ExperienceEvent::ActionCompleted(outcome),
            )?;
            ledger.append(
                observation.episode_id.clone(),
                ExperienceEvent::Observation(observation.clone()),
            )?;
        }
    
        println!(
            "workflow reached phase {:?}; recorded {} experience events",
            observation.payload.get("phase"),
            ledger.len()
        );
        Ok(())
    }
    }

    // ---- demo: representation_discovery_demo ----
    pub mod representation_discovery_demo {
    use crate::{
        propose_representation, DataValue, EvaluationPolicy, FieldMapping, FieldSpec, MappingTransform,
        RepresentationKind, RepresentationMapping, RepresentationRef, RepresentationRegistry,
        RepresentationSpec, SchemaDefinition, ValueKind,
    };
    use std::error::Error;
    
    pub fn run() -> Result<(), Box<dyn Error>> {
        let training_samples = vec![
            DataValue::object([
                ("distance".to_owned(), DataValue::Integer(2)),
                ("category".to_owned(), DataValue::Text("near".to_owned())),
            ]),
            DataValue::object([("distance".to_owned(), DataValue::Number(4.0))]),
        ];
    
        let proposal = propose_representation(
            "observed-environment-state",
            1,
            RepresentationKind::Relational,
            "A schema inferred from environment observations",
            "training-observation-batch",
            vec!["episode:alpha".to_owned(), "episode:beta".to_owned()],
            &training_samples,
        )?;
    
        let mut registry = RepresentationRegistry::default();
        registry.register_candidate(proposal.spec.clone())?;
    
        let held_out_samples = vec![DataValue::object([(
            "distance".to_owned(),
            DataValue::Number(6.0),
        )])];
        let evaluation = registry.evaluate_candidate(
            "observed-environment-state",
            1,
            "held-out-observation-batch",
            &held_out_samples,
            EvaluationPolicy {
                minimum_validation_samples: 1,
                minimum_valid_fraction: 1.0,
            },
        )?;
        if !evaluation.passed {
            return Err("discovered representation failed held-out evaluation".into());
        }
        registry.promote("observed-environment-state", 1)?;
    
        let target = RepresentationSpec {
            id: "normalized-state".to_owned(),
            version: 1,
            kind: RepresentationKind::Statistical,
            schema: SchemaDefinition {
                id: "normalized-state-schema".to_owned(),
                version: 1,
                fields: vec![
                    FieldSpec {
                        name: "scaled_distance".to_owned(),
                        kind: ValueKind::Number,
                        required: true,
                    },
                    FieldSpec {
                        name: "context".to_owned(),
                        kind: ValueKind::Text,
                        required: true,
                    },
                ],
                allow_additional_fields: false,
            },
            description: "A second representation with normalized numeric data".to_owned(),
            training_set_id: "normalization-training-batch".to_owned(),
            evidence_refs: vec!["normalization-config:1".to_owned()],
        };
    
        let mapping = RepresentationMapping {
            id: "state-to-normalized-state".to_owned(),
            version: 1,
            source: RepresentationRef::from_spec(&proposal.spec),
            target: RepresentationRef::from_spec(&target),
            fields: vec![
                FieldMapping {
                    source_field: Some("distance".to_owned()),
                    target_field: "scaled_distance".to_owned(),
                    transform: MappingTransform::NumericAffine {
                        scale: 0.1,
                        offset: 0.0,
                    },
                },
                FieldMapping {
                    source_field: None,
                    target_field: "context".to_owned(),
                    transform: MappingTransform::Constant(DataValue::Text("normalized".to_owned())),
                },
            ],
        };
    
        let mapped = mapping.apply(&proposal.spec, &target, &held_out_samples[0])?;
        println!(
            "discovered {} fields from {} samples ({} optional); held-out validity {:.0}%",
            proposal.summary.discovered_field_count,
            proposal.summary.sample_count,
            proposal.summary.optional_field_count,
            evaluation.valid_fraction * 100.0
        );
        println!(
            "promoted representation {}@{} and mapped held-out data to {:?} (source coverage {:.0}%)",
            proposal.spec.id,
            proposal.spec.version,
            mapped.value,
            mapped.report.source_coverage * 100.0
        );
        Ok(())
    }
    }

    // ---- demo: simulator_demo ----
    pub mod simulator_demo {
    use crate::{
        ActionAuthorizationPolicy, ActionAuthorizer, ActionDescriptor, ActionOutcome, ActionProposal,
        ActionRisk, DataValue, EnvironmentAdapter, EnvironmentDescriptor, EnvironmentError,
        ExperienceEvent, ExperienceLedger, FieldSpec, NumericDeltaModel, ObservationFrame,
        SchemaDefinition, TransitionSample, ValueKind,
    };
    use std::collections::BTreeMap;
    use std::error::Error;
    
    struct ParticleSimulator {
        descriptor: EnvironmentDescriptor,
        position: f64,
        velocity: f64,
        acceleration: f64,
        step: u64,
        observation_sequence: u64,
    }
    
    impl ParticleSimulator {
        fn new() -> Self {
            let observation_schema = SchemaDefinition {
                id: "particle-state".to_owned(),
                version: 1,
                fields: vec![
                    FieldSpec {
                        name: "position".to_owned(),
                        kind: ValueKind::Number,
                        required: true,
                    },
                    FieldSpec {
                        name: "velocity".to_owned(),
                        kind: ValueKind::Number,
                        required: true,
                    },
                    FieldSpec {
                        name: "step".to_owned(),
                        kind: ValueKind::Integer,
                        required: true,
                    },
                ],
                allow_additional_fields: false,
            };
    
            let action_arguments = SchemaDefinition {
                id: "advance-arguments".to_owned(),
                version: 1,
                fields: Vec::new(),
                allow_additional_fields: false,
            };
    
            Self {
                descriptor: EnvironmentDescriptor {
                    id: "one-dimensional-particle-simulator".to_owned(),
                    version: "1".to_owned(),
                    observation_schemas: vec![observation_schema],
                    actions: vec![ActionDescriptor {
                        id: "advance".to_owned(),
                        arguments: action_arguments,
                        risk: ActionRisk::Reversible,
                    }],
                    supports_reset: true,
                },
                position: 0.0,
                velocity: 1.0,
                acceleration: 0.25,
                step: 0,
                observation_sequence: 0,
            }
        }
    
        fn current_frame(&mut self) -> Result<ObservationFrame, EnvironmentError> {
            let sequence = self.observation_sequence;
            self.observation_sequence = self
                .observation_sequence
                .checked_add(1)
                .ok_or_else(|| EnvironmentError::Internal("observation sequence exhausted".into()))?;
    
            let payload = DataValue::Object(BTreeMap::from([
                ("position".to_owned(), DataValue::Number(self.position)),
                ("velocity".to_owned(), DataValue::Number(self.velocity)),
                ("step".to_owned(), DataValue::Integer(self.step as i64)),
            ]));
    
            Ok(ObservationFrame {
                environment_id: self.descriptor.id.clone(),
                session_id: "demo-session".to_owned(),
                episode_id: "particle-episode-0".to_owned(),
                sequence,
                observed_at_millis: self.step.saturating_mul(1_000),
                schema_id: "particle-state".to_owned(),
                schema_version: 1,
                payload,
            })
        }
    }
    
    impl EnvironmentAdapter for ParticleSimulator {
        fn descriptor(&self) -> &EnvironmentDescriptor {
            &self.descriptor
        }
    
        fn observe(&mut self) -> Result<ObservationFrame, EnvironmentError> {
            self.current_frame()
        }
    
        fn execute(
            &mut self,
            action: crate::AuthorizedAction,
        ) -> Result<ActionOutcome, EnvironmentError> {
            self.descriptor.validate_authorized_action(&action)?;
            if action.action_id() != "advance" {
                return Err(EnvironmentError::InvalidAction(format!(
                    "unsupported action: {}",
                    action.action_id()
                )));
            }
    
            self.position += self.velocity;
            self.velocity += self.acceleration;
            self.step = self
                .step
                .checked_add(1)
                .ok_or_else(|| EnvironmentError::Internal("simulation step exhausted".into()))?;
    
            let observation = self.current_frame()?;
            Ok(ActionOutcome {
                action_id: "advance".to_owned(),
                completed: true,
                observations: vec![observation],
                feedback: DataValue::Object(BTreeMap::from([(
                    "simulated".to_owned(),
                    DataValue::Bool(true),
                )])),
            })
        }
    
        fn reset(&mut self) -> Result<crate::LifecycleOutcome, EnvironmentError> {
            self.position = 0.0;
            self.velocity = 1.0;
            self.step = 0;
            self.observation_sequence = 0;
            Ok(crate::LifecycleOutcome {
                episode_id: "particle-episode-reset".to_owned(),
            })
        }
    }
    
    pub fn run() -> Result<(), Box<dyn Error>> {
        let mut environment = ParticleSimulator::new();
        let descriptor = environment.descriptor().clone();
        descriptor.validate()?;
    
        let authorizer = ActionAuthorizer::new(ActionAuthorizationPolicy::new(ActionRisk::Reversible));
        let mut ledger = ExperienceLedger::default();
        let mut learner = NumericDeltaModel::default();
    
        let mut previous = environment.observe()?;
        descriptor.validate_observation(&previous)?;
        ledger.append(
            previous.episode_id.clone(),
            ExperienceEvent::Observation(previous.clone()),
        )?;
    
        for _ in 0..6 {
            let proposal = ActionProposal {
                action_id: "advance".to_owned(),
                arguments: DataValue::Object(BTreeMap::new()),
            };
            ledger.append(
                previous.episode_id.clone(),
                ExperienceEvent::ActionProposed {
                    action_id: proposal.action_id.clone(),
                    arguments: proposal.arguments.clone(),
                },
            )?;
    
            let authorized = authorizer.authorize(&descriptor, proposal)?;
            let outcome = environment.execute(authorized)?;
            let next = outcome
                .observations
                .first()
                .cloned()
                .ok_or("simulator action returned no observation")?;
            descriptor.validate_observation(&next)?;
    
            learner.observe_transition(&TransitionSample {
                action_id: "advance".to_owned(),
                before: previous.payload.clone(),
                after: next.payload.clone(),
            })?;
    
            ledger.append(
                next.episode_id.clone(),
                ExperienceEvent::ActionCompleted(outcome),
            )?;
            ledger.append(
                next.episode_id.clone(),
                ExperienceEvent::Observation(next.clone()),
            )?;
    
            let predictions = learner.predict_next("advance", &next.payload)?;
            if let Some(prediction) = predictions.get("position") {
                println!(
                    "step {}: learned next position {:.3} ({} samples, delta stddev {:.3})",
                    next.sequence,
                    prediction.predicted_value,
                    prediction.sample_count,
                    prediction.delta_standard_deviation
                );
            }
    
            previous = next;
        }
    
        println!(
            "recorded {} experience events across {} learned transitions",
            ledger.len(),
            learner.transitions_seen()
        );
        Ok(())
    }
    }

    // ---- demo: world_model_demo ----
    pub mod world_model_demo {
    use crate::action::{
        ActionAuthorizationPolicy, ActionAuthorizer, ActionDescriptor, ActionProposal, ActionRisk,
    };
    use crate::environment::EnvironmentDescriptor;
    use crate::experimentation::{rank_experiments, ExperimentCandidate, ExperimentPolicy};
    use crate::learning::TransitionSample;
    use crate::planning::{plan, PlanningConfig};
    use crate::schema::SchemaDefinition;
    use crate::value::DataValue;
    use crate::world_model::{
        evaluate_ensemble, ActionDeltaModel, ContextualLinearModel, EnsembleWorldModel, PredictiveModel,
    };
    use std::error::Error;
    
    fn state(position: f64, velocity: f64) -> DataValue {
        DataValue::object([
            ("position".to_owned(), DataValue::Number(position)),
            ("velocity".to_owned(), DataValue::Number(velocity)),
        ])
    }
    
    fn transition(
        action_id: &str,
        position: f64,
        velocity: f64,
        next_position: f64,
        next_velocity: f64,
    ) -> TransitionSample {
        TransitionSample {
            action_id: action_id.to_owned(),
            before: state(position, velocity),
            after: state(next_position, next_velocity),
        }
    }
    
    fn environment() -> EnvironmentDescriptor {
        let action_schema = SchemaDefinition {
            id: "empty-action-arguments".to_owned(),
            version: 1,
            fields: Vec::new(),
            allow_additional_fields: false,
        };
        EnvironmentDescriptor {
            id: "toy-dynamics".to_owned(),
            version: "1".to_owned(),
            observation_schemas: Vec::new(),
            actions: vec![
                ActionDescriptor {
                    id: "advance".to_owned(),
                    arguments: action_schema.clone(),
                    risk: ActionRisk::Reversible,
                },
                ActionDescriptor {
                    id: "boost".to_owned(),
                    arguments: action_schema,
                    risk: ActionRisk::Reversible,
                },
            ],
            supports_reset: false,
        }
    }
    
    pub fn run() -> Result<(), Box<dyn Error>> {
        let training = vec![
            transition("advance", 0.0, 1.0, 1.0, 1.0),
            transition("advance", 2.0, 2.0, 4.0, 2.0),
            transition("advance", 3.0, 4.0, 7.0, 4.0),
            transition("advance", 7.0, 3.0, 10.0, 3.0),
            transition("boost", 0.0, 1.0, 1.0, 2.0),
            transition("boost", 1.0, 2.0, 3.0, 3.0),
            transition("boost", 3.0, 3.0, 6.0, 4.0),
            transition("boost", 6.0, 4.0, 10.0, 5.0),
        ];
    
        let mut statistical = ActionDeltaModel::new("action-delta", 1)?;
        statistical.fit("training-v1", &training)?;
        let mut contextual = ContextualLinearModel::new("contextual-ridge", 1, 1e-6)?;
        contextual.fit("training-v1", &training)?;
        let held_out = vec![
            transition("advance", 0.0, 5.0, 5.0, 5.0),
            transition("boost", 0.0, 5.0, 5.0, 6.0),
        ];
        let ensemble = EnsembleWorldModel::new(vec![
            Box::new(statistical) as Box<dyn PredictiveModel>,
            Box::new(contextual) as Box<dyn PredictiveModel>,
        ])?;
    
        let evaluation = evaluate_ensemble(&ensemble, "validation-v1", &held_out)?;
        println!(
            "held-out RMSE {:.3}; mean predicted stddev {:.3}; calibrated coverage {:?}",
            evaluation.root_mean_squared_error,
            evaluation.mean_predicted_std_dev,
            evaluation.empirical_coverage_95
        );
    
        let environment = environment();
        let current = state(0.0, 2.0);
        let candidates = vec![
            ActionProposal {
                action_id: "advance".to_owned(),
                arguments: DataValue::object(std::iter::empty()),
            },
            ActionProposal {
                action_id: "boost".to_owned(),
                arguments: DataValue::object(std::iter::empty()),
            },
        ];
    
        let experiments = rank_experiments(
            &environment,
            &current,
            &[
                ExperimentCandidate {
                    proposal: candidates[0].clone(),
                    expected_utility: 1.0,
                    estimated_cost: 1.0,
                },
                ExperimentCandidate {
                    proposal: candidates[1].clone(),
                    expected_utility: 1.0,
                    estimated_cost: 1.2,
                },
            ],
            &ensemble,
            ExperimentPolicy::default(),
        )?;
        if let Some(best) = experiments.ranked.first() {
            println!(
                "next experiment: {}; disagreement proxy {:.3}; score {:.3}",
                best.proposal.action_id, best.information_gain_proxy, best.score
            );
        }
    
        let authorizer = ActionAuthorizer::new(ActionAuthorizationPolicy::new(ActionRisk::Reversible));
        let plan = plan(
            &environment,
            authorizer,
            &ensemble,
            &current,
            &candidates,
            PlanningConfig {
                horizon: 3,
                beam_width: 4,
                uncertainty_penalty: 0.2,
                uncalibrated_prediction_penalty: 2.0,
            },
            |predicted| {
                predicted
                    .get("position")
                    .and_then(DataValue::as_f64)
                    .unwrap_or_default()
            },
        )?;
        println!(
            "planned {} steps; expected cumulative utility {:.3}; uncertainty {:.3}; first action {}",
            plan.steps.len(),
            plan.expected_utility,
            plan.total_uncertainty,
            plan.steps
                .first()
                .map(|step| step.action.action_id.as_str())
                .unwrap_or("none")
        );
        Ok(())
    }
    }
}


// ---- executable entry point ----
fn main() {
    let demo = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "autonomous-research".to_owned());

    if demo == "--help" || demo == "-h" {
        println!(
            "5413 — adaptive learning runtime\n\nUsage:\n  ./5413 [demo]\n\nDemos:\n  autonomous-research (default)\n  active-exploration\n  experience-journal\n  finite-state\n  representation-discovery\n  simulator\n  world-model\n\nBuild:\n  rustc --edition=2021 -O 5413.rs -o 5413\n\nTests:\n  rustc --edition=2021 --test 5413.rs -o 5413-tests && ./5413-tests"
        );
        return;
    }

    let result: Result<(), Box<dyn std::error::Error>> = match demo.as_str() {
        "autonomous-research" | "research" => run_autonomous_research_demo(),
        "active-exploration" => demos::active_exploration_demo::run(),
        "experience-journal" => demos::experience_journal_demo::run(),
        "finite-state" => demos::finite_state_demo::run(),
        "representation-discovery" => demos::representation_discovery_demo::run(),
        "simulator" => demos::simulator_demo::run(),
        "world-model" => demos::world_model_demo::run(),
        other => {
            eprintln!("Unknown demo: {other}. Run ./5413 --help for available demos.");
            std::process::exit(2);
        }
    };

    if let Err(error) = result {
        eprintln!("5413 failed: {error}");
        std::process::exit(1);
    }
}
