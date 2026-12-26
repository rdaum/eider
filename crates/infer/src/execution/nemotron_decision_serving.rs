//! Serving engine for Nemotron 3.5 Decision (`NemotronForDecision`).

use crate::nemotron_decision::{
    NemotronDecisionAttentionLayout, NemotronDecisionModel, NemotronDecisionPrefixCache,
    NemotronDecisionWorkspace,
};
use eider_runtime::cache::SequenceCacheConfig;
use eider_runtime::decision::{
    DecisionBranchLogits, DecisionCompletion, DecisionPromptQuestion, DecisionRequest,
    DecisionTimings, DecisionUsage, answers_from_logits_with_temperatures,
};
use eider_runtime::engine::{
    EngineAdmission, EngineCancelOutcome, EngineCapabilities, EngineDecisionAdmission,
    EngineDecisionFailed, EngineDecisionFinished, EngineError, EngineLifecycleEvent,
    EngineRequestId, EngineResult, EngineService, EngineTick,
};
use eider_runtime::request::ChatRequest;
use eider_runtime::scheduler::SchedulerConfig;
use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant};

struct ActiveDecision {
    request: DecisionRequest,
    next_branch: usize,
    logits: Vec<DecisionBranchLogits>,
    timings: DecisionTimings,
}

/// Decision-only `EngineService` backed by [`NemotronDecisionModel`].
pub struct NemotronDecisionService<'m> {
    model: &'m NemotronDecisionModel,
    workspace: NemotronDecisionWorkspace,
    prefixes: NemotronDecisionPrefixCache,
    config: SchedulerConfig,
    next_id: u64,
    queue: VecDeque<EngineRequestId>,
    active: BTreeMap<EngineRequestId, ActiveDecision>,
}

impl<'m> NemotronDecisionService<'m> {
    /// Creates a decision serving engine honoring the configured prefix-cache
    /// device-memory budget (`--retained-prefix-gib`).
    pub fn new_with_cache_config(
        model: &'m NemotronDecisionModel,
        config: SchedulerConfig,
        sequence_cache: SequenceCacheConfig,
    ) -> crate::InferenceResult<Self> {
        let initial_cap = config.prefill_token_capacity.clamp(512, 8192);
        let workspace = model.new_workspace(initial_cap)?;
        Ok(Self {
            model,
            workspace,
            prefixes: NemotronDecisionPrefixCache::new(sequence_cache.max_retained_bytes),
            config,
            next_id: 1,
            queue: VecDeque::new(),
            active: BTreeMap::new(),
        })
    }

    #[cfg(test)]
    pub(crate) fn retained_prefix_count(&self) -> usize {
        self.prefixes.len()
    }

    fn advance_one(
        &mut self,
        group: &mut ActiveDecision,
    ) -> Result<Option<DecisionCompletion>, String> {
        let c = self.model.config();
        let remaining = &group.request.branches[group.next_branch..];
        let prefix = &group.request.prefix_tokens;
        let max_branches = self.config.decision_branch_capacity.clamp(1, 64);
        let token_budget = self.config.prefill_token_capacity.max(1);

        let prefix_ready =
            if c.attention_layout == NemotronDecisionAttentionLayout::StateSeesNoQuestions {
                if self.workspace.has_cached_prefix(prefix) {
                    self.prefixes.touch(prefix);
                    true
                } else if self.prefixes.enabled() {
                    let started = Instant::now();
                    let hit = self
                        .prefixes
                        .restore_exact(self.model, &mut self.workspace, prefix)
                        .map_err(|error| error.to_string())?;
                    if hit {
                        group.timings.branch_fork += started.elapsed();
                    }
                    hit
                } else {
                    false
                }
            } else {
                false
            };

        let wave_count = match c.attention_layout {
            NemotronDecisionAttentionLayout::StateSeesOwnQuestion => {
                let mut total = 0usize;
                let mut count = 0usize;
                for branch in remaining.iter().take(max_branches) {
                    let read_len = prefix.len() + branch.suffix_tokens.len();
                    if count > 0 && total + read_len > token_budget {
                        break;
                    }
                    total += read_len;
                    count += 1;
                }
                count.max(1)
            }
            NemotronDecisionAttentionLayout::StateSeesNoQuestions => {
                let mut total = if prefix_ready { 0 } else { prefix.len() };
                let mut count = 0usize;
                let mut candidates = 0usize;
                for branch in remaining.iter().take(max_branches) {
                    let next_tokens = total + branch.suffix_tokens.len();
                    let next_candidates = candidates + branch.label_token_ids.len();
                    if count > 0
                        && (next_tokens > token_budget
                            || next_candidates > c.max_candidates_per_read)
                    {
                        break;
                    }
                    total = next_tokens;
                    candidates = next_candidates;
                    count += 1;
                }
                count.max(1)
            }
        };

        let wave = &remaining[..wave_count];
        let suffixes = wave
            .iter()
            .map(|branch| branch.suffix_tokens.as_slice())
            .collect::<Vec<_>>();

        let started = Instant::now();
        let raw_outputs = match c.attention_layout {
            NemotronDecisionAttentionLayout::StateSeesOwnQuestion => self
                .model
                .score_own_question_wave(&mut self.workspace, prefix, &suffixes),
            NemotronDecisionAttentionLayout::StateSeesNoQuestions => self
                .model
                .score_shared_state_wave(&mut self.workspace, prefix, &suffixes),
        }
        .map_err(|error| error.to_string())?;
        let wave_elapsed = started.elapsed();

        if c.attention_layout == NemotronDecisionAttentionLayout::StateSeesNoQuestions
            && !prefix_ready
        {
            // A cold shared-state wave fuses prefix and suffix tokens into one
            // pass; split wall-clock time proportionally so `shared_prefill`
            // reflects cold state work without inflating `branch_fork`.
            let suffix_tokens: usize = wave.iter().map(|branch| branch.suffix_tokens.len()).sum();
            let total_tokens = prefix.len() + suffix_tokens;
            let prefix_nanos =
                (wave_elapsed.as_nanos() * prefix.len() as u128) / total_tokens.max(1) as u128;
            let prefix_time = Duration::from_nanos(prefix_nanos.min(u64::MAX as u128) as u64);
            group.timings.shared_prefill += prefix_time;
            group.timings.branch_inference += wave_elapsed.saturating_sub(prefix_time);

            if self.prefixes.enabled() {
                let retain_started = Instant::now();
                self.prefixes
                    .retain(self.model, &self.workspace, prefix)
                    .map_err(|error| error.to_string())?;
                group.timings.shared_prefill += retain_started.elapsed();
            }
        } else {
            group.timings.branch_inference += wave_elapsed;
        }

        for (branch, all_logits) in wave.iter().zip(raw_outputs) {
            let selected = self
                .model
                .extract_branch_logits(&all_logits, &branch.label_token_ids)
                .map_err(|error| error.to_string())?;
            group.logits.push(DecisionBranchLogits {
                question_id: branch.question_id.clone(),
                logits: selected,
            });
            group.next_branch += 1;
        }

        if group.next_branch < group.request.branches.len() {
            return Ok(None);
        }

        let answers =
            answers_from_logits_with_temperatures(&group.request, &group.logits, |question| {
                match question {
                    DecisionPromptQuestion::Choice { .. } => c.choice_temperature,
                    DecisionPromptQuestion::Score { .. } => c.score_temperature,
                    DecisionPromptQuestion::Noul { .. } => c.noul_temperature,
                }
            })
            .map_err(|error| error.to_string())?;

        let input_tokens = match c.attention_layout {
            NemotronDecisionAttentionLayout::StateSeesOwnQuestion => group
                .request
                .branches
                .iter()
                .map(|b| group.request.prefix_tokens.len() + b.suffix_tokens.len())
                .sum(),
            NemotronDecisionAttentionLayout::StateSeesNoQuestions => {
                group.request.logical_input_tokens()
            }
        };

        Ok(Some(DecisionCompletion {
            answers,
            branch_logits: std::mem::take(&mut group.logits),
            usage: DecisionUsage {
                input_tokens,
                output_tokens: 0,
            },
            timings: group.timings,
            released_sequence_device_bytes: 0,
        }))
    }
}

impl EngineService for NemotronDecisionService<'_> {
    fn capabilities(&self) -> EngineCapabilities {
        EngineCapabilities { decisions: true }
    }

    fn add_request(&mut self, _request: ChatRequest) -> EngineResult<EngineAdmission> {
        Err(EngineError::message(
            "Nemotron 3.5 Decision is a decision-only model and does not support text generation; use /v1/decisions",
        ))
    }

    fn add_decision(&mut self, request: DecisionRequest) -> EngineResult<EngineDecisionAdmission> {
        let c = self.model.config();
        let max_context = self.config.max_context_tokens.min(c.max_input_tokens);
        request
            .validate_nemotron_decision(
                self.model.label_token_ids(),
                c.vocab_size,
                max_context,
                c.readout_token_id,
                Some(c.state_end_token_id),
                c.max_questions,
            )
            .map_err(EngineError::new)?;
        let id = EngineRequestId::new(self.next_id);
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| EngineError::message("request IDs exhausted"))?;
        let input_tokens = match c.attention_layout {
            NemotronDecisionAttentionLayout::StateSeesOwnQuestion => request
                .branches
                .iter()
                .map(|b| request.prefix_tokens.len() + b.suffix_tokens.len())
                .sum(),
            NemotronDecisionAttentionLayout::StateSeesNoQuestions => request.logical_input_tokens(),
        };
        let branches = request.branches.len();
        self.active.insert(
            id,
            ActiveDecision {
                request,
                next_branch: 0,
                logits: Vec::with_capacity(branches),
                timings: DecisionTimings::default(),
            },
        );
        self.queue.push_back(id);
        Ok(EngineDecisionAdmission {
            request_id: id,
            input_tokens,
            branches,
        })
    }

    fn tick(
        &mut self,
        _on_lifecycle: &mut dyn FnMut(EngineLifecycleEvent),
    ) -> EngineResult<EngineTick> {
        let mut tick = EngineTick::default();
        let Some(id) = self.queue.pop_front() else {
            return Ok(tick);
        };
        let Some(mut group) = self.active.remove(&id) else {
            return Ok(tick);
        };
        let outcome = self.advance_one(&mut group);
        let _ = self.model.synchronize();
        match outcome {
            Ok(Some(completion)) => tick.decisions_finished.push(EngineDecisionFinished {
                request_id: id,
                completion,
            }),
            Ok(None) => {
                self.active.insert(id, group);
                self.queue.push_back(id);
            }
            Err(message) => tick.decisions_failed.push(EngineDecisionFailed {
                request_id: id,
                message,
                released_sequence_device_bytes: 0,
            }),
        }
        Ok(tick)
    }

    fn cancel_request(&mut self, id: EngineRequestId) -> EngineCancelOutcome {
        if self.active.remove(&id).is_some() {
            self.queue.retain(|queued| *queued != id);
            EngineCancelOutcome::Cancelled {
                released_sequence_device_bytes: 0,
            }
        } else {
            EngineCancelOutcome::NotFound
        }
    }

    fn active_sequence_count(&self) -> usize {
        self.active.len()
    }
}
