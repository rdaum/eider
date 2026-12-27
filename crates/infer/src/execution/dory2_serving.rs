//! Dory 2.0 generative serving with hybrid KV + GDP prefix caching and
//! self-speculative (`loop_draft`) decoding.

use crate::dory2::{
    Dory2KvCacheMode, Dory2Model, Dory2PrefillWorkspace, Dory2PrefixCache, Dory2Sequence,
    MAX_VERIFY_TOKENS,
};
use eider_cuda::{Error, Result};
use eider_runtime::cache::SequenceCacheConfig;
use eider_runtime::chat::CheckpointChatTemplate;
use eider_runtime::chat_output::{ChatOutputCodec, ChatOutputEvent};
use eider_runtime::engine::{
    EngineAdmission, EngineAdmissionProgress, EngineCancelOutcome, EngineDelta, EngineError,
    EngineFinished, EngineLifecycleEvent, EnginePrefillProgress, EngineRequestId, EngineResult,
    EngineService, EngineTick, EngineVerificationProgress,
};
use eider_runtime::request::{ChatFinishReason, ChatRequest, ChatUsage};
use eider_runtime::sampling::{DenseProposal, Sampler, TokenHistory};
use eider_runtime::scheduler::{RequestConfig, SchedulerConfig};
use eider_runtime::stop::StopBuffer;
use std::collections::{BTreeMap, VecDeque};
use std::time::Instant;

struct Request<'a> {
    prompt: Vec<u32>,
    /// Strict-prefix retention boundaries `< prompt.len()` (preamble and prompt tail).
    retain_points: Vec<usize>,
    next_retain: usize,
    position: usize,
    sequence: Option<Dory2Sequence>,
    generation: RequestConfig,
    last_token: Option<u32>,
    committed_tokens: Vec<u32>,
    sampler: Sampler,
    history: TokenHistory,
    output: ChatOutputCodec<'a>,
    stop: StopBuffer,
    usage: ChatUsage,
    called_tools: bool,
}

impl Request<'_> {
    fn next_retain_target(&self) -> Option<usize> {
        self.retain_points.get(self.next_retain).copied()
    }

    fn skip_retained_through(&mut self, restored: usize) {
        while self
            .retain_points
            .get(self.next_retain)
            .is_some_and(|&pos| pos <= restored)
        {
            self.next_retain += 1;
        }
    }

    fn prefill_chunk_len(&self, budget: usize) -> usize {
        let remaining = self.prompt.len().saturating_sub(self.position);
        let mut rows = budget.min(remaining);
        if let Some(target) = self.next_retain_target()
            && target > self.position
        {
            rows = rows.min(target - self.position);
        }
        rows
    }
}

fn build_retain_points(
    prompt_len: usize,
    conversation_start: Option<usize>,
    enabled: bool,
) -> Vec<usize> {
    if !enabled || prompt_len <= 1 {
        return Vec::new();
    }
    // Dory 2.0's hybrid prefix cache snapshots arbitrary exact lengths (no KV
    // page alignment required), so retain only the shared preamble boundary and
    // the exact prompt tail without splitting short incremental tails.
    let mut points = Vec::with_capacity(2);
    if let Some(start) = conversation_start
        && start > 0
        && start < prompt_len - 1
    {
        points.push(start);
    }
    points.push(prompt_len - 1);
    points
}

/// Generative chat `EngineService` backed by [`Dory2Model`].
pub(crate) struct Dory2ChatService<'m, 't> {
    model: &'m Dory2Model,
    template: &'t CheckpointChatTemplate,
    config: SchedulerConfig,
    workspace: Dory2PrefillWorkspace,
    prefixes: Dory2PrefixCache,
    /// Number of 1-loop self-speculative draft tokens per verify cycle (`0` disables `loop_draft`).
    drafts: usize,
    idle_sequence: Option<Dory2Sequence>,
    next_id: u64,
    waiting: VecDeque<EngineRequestId>,
    requests: BTreeMap<EngineRequestId, Request<'t>>,
}

impl<'m, 't> Dory2ChatService<'m, 't> {
    pub(crate) fn new(
        model: &'m Dory2Model,
        template: &'t CheckpointChatTemplate,
        config: SchedulerConfig,
        cache: SequenceCacheConfig,
    ) -> Result<Self> {
        config.validate()?;
        if config.max_context_tokens > model.config().max_position_embeddings {
            return Err(error("scheduler context exceeds checkpoint context"));
        }
        let drafts = if model.config().n_recurrent_loops > 1
            && model.kv_mode() == Dory2KvCacheMode::PerLoop
        {
            config.speculative_drafts.min(MAX_VERIFY_TOKENS - 1)
        } else {
            0
        };
        let enable_self_spec = drafts > 0;
        let mut workspace = model.new_workspace(config.prefill_token_capacity)?;
        model.warm_prefill_plans(&mut workspace)?;
        let idle_sequence = if config.max_active_sequences == 1 {
            let capacity = config.max_context_tokens.min(32_768);
            let mut sequence = model.new_sequence(capacity, enable_self_spec)?;
            let warm_rows = config.prefill_token_capacity.min(32).min(capacity);
            model.prefill_hidden(&mut workspace, &mut sequence, &vec![0; warm_rows])?;
            if warm_rows < capacity {
                model.decode(&mut workspace, &mut sequence, 0)?;
            }
            sequence.reset(model)?;
            tracing::info!(
                reserved_tokens = capacity,
                reserved_bytes = sequence.device_bytes(),
                loops = model.config().n_recurrent_loops,
                kv_mode = model.kv_mode().as_str(),
                loop_draft_tokens = drafts,
                "prepared Dory 2.0 decode workspace"
            );
            Some(sequence)
        } else {
            None
        };
        Ok(Self {
            model,
            template,
            config,
            workspace,
            prefixes: model.new_prefix_cache(cache.max_retained_bytes),
            drafts,
            idle_sequence,
            next_id: 1,
            waiting: VecDeque::new(),
            requests: BTreeMap::new(),
        })
    }

    fn add(&mut self, request: ChatRequest) -> Result<EngineAdmission> {
        request.generation.validate()?;
        if request.stop_sequences.iter().any(String::is_empty) {
            return Err(error("empty stop sequence"));
        }
        let prompt = self.template.render_and_tokenize(
            &request.messages,
            &request.tools,
            request.template,
        )?;
        let total = prompt
            .token_ids
            .len()
            .checked_add(request.generation.max_new_tokens)
            .ok_or_else(|| error("prompt plus completion length overflow"))?;
        if prompt.token_ids.is_empty() || total > self.config.max_context_tokens {
            return Err(error(format!(
                "request requires {total} tokens; context limit is {}",
                self.config.max_context_tokens
            )));
        }
        let starts_in_reasoning = prompt.text.trim_end().ends_with("<think>");
        let retain_points = build_retain_points(
            prompt.token_ids.len(),
            prompt.conversation_start,
            self.prefixes.enabled(),
        );
        let id = EngineRequestId::new(self.next_id);
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| error("request IDs exhausted"))?;
        let admission = EngineAdmission {
            request_id: id,
            prompt_tokens: prompt.token_ids.len(),
            max_output_tokens: request.generation.max_new_tokens,
        };
        let output = ChatOutputCodec::new(
            self.template.tokenizer(),
            &request.tools,
            starts_in_reasoning,
        )?;
        let sampler = Sampler::new(request.generation.sampling)?;
        let history = TokenHistory::from_tokens(prompt.token_ids.iter().copied());
        let committed_tokens = prompt.token_ids.clone();
        self.requests.insert(
            id,
            Request {
                prompt: prompt.token_ids,
                retain_points,
                next_retain: 0,
                position: 0,
                sequence: None,
                generation: request.generation,
                last_token: None,
                committed_tokens,
                sampler,
                history,
                output,
                stop: StopBuffer::new(request.stop_sequences),
                usage: ChatUsage {
                    prompt_tokens: admission.prompt_tokens,
                    ..ChatUsage::default()
                },
                called_tools: false,
            },
        );
        self.waiting.push_back(id);
        Ok(admission)
    }

    fn run_tick(&mut self, lifecycle: &mut dyn FnMut(EngineLifecycleEvent)) -> Result<EngineTick> {
        let started = Instant::now();
        let mut tick = EngineTick::default();
        let enable_self_spec = self.drafts > 0;

        // 1) Admit queued requests and restore matching hybrid prefix checkpoints.
        while self.active_sequence_count() < self.config.max_active_sequences {
            let Some(&id) = self.waiting.front() else {
                break;
            };
            let request = self.requests.get_mut(&id).expect("queued request");
            let allocation = Instant::now();
            let required = (request.prompt.len() + request.generation.max_new_tokens).max(1);
            let mut sequence = if let Some(mut sequence) = self
                .idle_sequence
                .take()
                .filter(|s| s.capacity() >= required && s.has_draft() == enable_self_spec)
            {
                sequence.reset(self.model)?;
                sequence
            } else {
                let capacity = if self.config.max_active_sequences == 1 {
                    (if required < 8192 {
                        required.next_power_of_two()
                    } else {
                        required.next_multiple_of(8192)
                    })
                    .min(self.config.max_context_tokens)
                } else {
                    required
                };
                self.model.new_sequence(capacity, enable_self_spec)?
            };
            let allocation_duration = allocation.elapsed();
            let restore = Instant::now();
            let cached = self
                .prefixes
                .restore(self.model, &mut sequence, &request.prompt)?;
            let checkpoint_copy_duration = restore.elapsed();
            request.position = cached;
            request.usage.cached_prompt_tokens = cached;
            request.skip_retained_through(cached);
            let bytes = sequence.device_bytes();
            request.sequence = Some(sequence);
            self.waiting.pop_front();
            lifecycle(EngineLifecycleEvent::Admitted(EngineAdmissionProgress {
                request_id: id,
                sequence_device_bytes: bytes,
                cached_prompt_tokens: cached,
                allocation_duration,
                checkpoint_copy_duration,
                admitted_after_tick_start: started.elapsed(),
            }));
        }

        // 2) Decode active requests (with self-speculative `loop_draft` when enabled).
        let mut done = Vec::new();
        let mut decode_budget = self.config.decode_capacity;
        for (&id, request) in &mut self.requests {
            if request.sequence.is_none() {
                continue;
            }
            if request.generation.max_new_tokens == 0 {
                done.push((id, ChatFinishReason::Length));
                continue;
            }
            if request.position != request.prompt.len() || decode_budget == 0 {
                continue;
            }
            decode_budget -= 1;
            let remaining = request.generation.max_new_tokens - request.usage.completion_tokens;
            let steps = self.drafts.min(remaining.saturating_sub(1));
            let tokens = match request.last_token {
                Some(anchor) if steps > 0 => {
                    let tokens =
                        speculate(self.model, &mut self.workspace, request, anchor, steps)?;
                    tick.verification.push(EngineVerificationProgress {
                        request_id: id,
                        cycles: 1,
                        accepted_drafts: tokens.len().saturating_sub(1),
                    });
                    tokens
                }
                last => {
                    let seq = request.sequence.as_mut().expect("decoding sequence");
                    if let Some(token) = last {
                        self.model.decode(&mut self.workspace, seq, token)?;
                        request.committed_tokens.push(token);
                    }
                    let token = if request.sampler.config().uses_fast_argmax() {
                        self.model.argmax_with_logit(seq)?.0
                    } else {
                        request
                            .sampler
                            .sample(&self.model.logits_to_host(seq)?, &request.history)?
                            .id
                    };
                    request.history.push(token);
                    vec![token]
                }
            };
            request.last_token = tokens.last().copied();
            for token in tokens {
                tick.generated.push(id);
                request.usage.completion_tokens += 1;
                request.usage.reasoning_tokens += usize::from(request.output.is_reasoning());
                let events = request.output.push_token(token)?;
                let reason = emit(
                    id,
                    &mut request.stop,
                    events,
                    &mut tick.output,
                    &mut request.called_tools,
                )
                .or_else(|| {
                    request
                        .generation
                        .eos_token_ids
                        .contains(&token)
                        .then_some(ChatFinishReason::Eos)
                })
                .or_else(|| {
                    (request.usage.completion_tokens >= request.generation.max_new_tokens)
                        .then_some(ChatFinishReason::Length)
                });
                if let Some(reason) = reason {
                    done.push((id, reason));
                    break;
                }
            }
        }

        // 3) Chunked prefill stopping at prefix-retention boundaries.
        let mut token_budget = self.config.prefill_token_capacity;
        let mut sequence_budget = self.config.prefill_sequence_capacity;
        for (&id, request) in &mut self.requests {
            if request.sequence.is_none() {
                continue;
            }
            if token_budget == 0 || sequence_budget == 0 {
                break;
            }
            if request.position == request.prompt.len() || request.generation.max_new_tokens == 0 {
                continue;
            }
            lifecycle(EngineLifecycleEvent::PrefillStarted(id));
            let rows = request.prefill_chunk_len(token_budget.min(self.workspace.capacity()));
            let end = request.position + rows;
            let retain_now = request.next_retain_target() == Some(end);
            let slice = &request.prompt[request.position..end];
            let sequence = request.sequence.as_mut().expect("prefilling sequence");
            if end == request.prompt.len() {
                if slice.len() == 1 {
                    self.model.decode(&mut self.workspace, sequence, slice[0])?;
                } else {
                    self.model.prefill(&mut self.workspace, sequence, slice)?;
                }
            } else {
                self.model
                    .prefill_hidden(&mut self.workspace, sequence, slice)?;
            }
            if retain_now {
                if let Err(error) =
                    self.prefixes
                        .retain(self.model, sequence, &request.prompt[..end])
                {
                    tracing::warn!(%error, "could not retain Dory 2.0 prompt prefix");
                }
                request.next_retain += 1;
            }
            token_budget -= rows;
            sequence_budget -= 1;
            request.position = end;
            tick.prefilled.push(EnginePrefillProgress {
                request_id: id,
                prompt_position: end,
            });
        }

        self.model.synchronize()?;

        // 4) Finalize completed requests, optionally retaining final conversation state.
        for (id, mut reason) in done {
            let mut request = self.requests.remove(&id).expect("finished request");
            let events = if matches!(reason, ChatFinishReason::Length | ChatFinishReason::Stop(_)) {
                request.output.finish_truncated()?
            } else {
                request.output.finish()?
            };
            if !matches!(reason, ChatFinishReason::Stop(_)) {
                if let Some(stop) = emit(
                    id,
                    &mut request.stop,
                    events,
                    &mut tick.output,
                    &mut request.called_tools,
                ) {
                    reason = stop;
                }
                let tail = request.stop.finish();
                if !tail.is_empty() {
                    tick.output.push(EngineDelta {
                        request_id: id,
                        event: ChatOutputEvent::Text(tail),
                    });
                }
            }
            if reason == ChatFinishReason::Eos && request.called_tools {
                reason = ChatFinishReason::ToolCalls;
            }
            if self.prefixes.enabled()
                && let Some(seq) = request.sequence.as_ref()
                && seq.position() == request.committed_tokens.len()
                && seq.position() > request.prompt.len()
            {
                let _ = self
                    .prefixes
                    .retain(self.model, seq, &request.committed_tokens);
            }
            let released = request
                .sequence
                .as_ref()
                .map_or(0, Dory2Sequence::device_bytes);
            if self.config.max_active_sequences == 1 {
                self.idle_sequence = request.sequence.take();
            }
            tick.finished.push(EngineFinished {
                request_id: id,
                finish_reason: reason,
                usage: request.usage,
                released_sequence_device_bytes: released,
            });
        }
        Ok(tick)
    }
}

impl EngineService for Dory2ChatService<'_, '_> {
    fn add_request(&mut self, request: ChatRequest) -> EngineResult<EngineAdmission> {
        self.add(request).map_err(EngineError::new)
    }

    fn tick(
        &mut self,
        lifecycle: &mut dyn FnMut(EngineLifecycleEvent),
    ) -> EngineResult<EngineTick> {
        self.run_tick(lifecycle).map_err(EngineError::new)
    }

    fn cancel_request(&mut self, id: EngineRequestId) -> EngineCancelOutcome {
        let Some(mut request) = self.requests.remove(&id) else {
            return EngineCancelOutcome::NotFound;
        };
        self.waiting.retain(|&waiting| waiting != id);
        let _ = self.model.synchronize();
        let released = request
            .sequence
            .as_ref()
            .map_or(0, Dory2Sequence::device_bytes);
        if self.config.max_active_sequences == 1 && self.idle_sequence.is_none() {
            self.idle_sequence = request.sequence.take();
        }
        EngineCancelOutcome::Cancelled {
            released_sequence_device_bytes: released,
        }
    }

    fn active_sequence_count(&self) -> usize {
        self.requests
            .values()
            .filter(|request| request.sequence.is_some())
            .count()
    }
}

/// Self-speculative `loop_draft` cycle: drafts `steps` tokens at `draft_loops = 1`,
/// verifies `[anchor, d_1, ..., d_steps]` in one target pass at `n_recurrent_loops`,
/// applies exact greedy or stochastic rejection sampling, and commits/rolls back
/// both target and draft states to exact position `start + kept`.
fn speculate(
    model: &Dory2Model,
    workspace: &mut Dory2PrefillWorkspace,
    request: &mut Request<'_>,
    anchor: u32,
    steps: usize,
) -> Result<Vec<u32>> {
    let sequence = request.sequence.as_mut().expect("decoding sequence");
    let greedy = request.sampler.config().uses_fast_argmax();
    let vocab = model.config().vocab_size;

    let mut proposals: Vec<DenseProposal> = Vec::with_capacity(if greedy { 0 } else { steps });
    let mut draft_history = if greedy {
        TokenHistory::default()
    } else {
        request.history.clone()
    };

    let drafted =
        model.draft_self_speculative(workspace, sequence, anchor, steps, |draft_logits| {
            if greedy {
                let (id, _) = draft_logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .ok_or_else(|| error("empty draft logits"))?;
                Ok(id as u32)
            } else {
                let proposal = request
                    .sampler
                    .draw_dense_proposal(draft_logits, &draft_history)?;
                let token = proposal.token();
                draft_history.push(token);
                proposals.push(proposal);
                Ok(token)
            }
        })?;

    let mut block = Vec::with_capacity(steps + 1);
    block.push(anchor);
    block.extend_from_slice(&drafted);
    model.verify_self_speculative(workspace, sequence, &block)?;
    let vlogits = model.verified_logits_to_host(workspace, sequence)?;

    let mut tokens = Vec::with_capacity(steps + 1);
    let mut accepted_all = true;
    if greedy {
        for (row, &draft) in drafted.iter().enumerate() {
            let row_slice = &vlogits[row * vocab..(row + 1) * vocab];
            let target_tok = row_slice
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .ok_or_else(|| error("empty verified logits"))?
                .0 as u32;
            request.history.push(target_tok);
            tokens.push(target_tok);
            if target_tok != draft {
                accepted_all = false;
                break;
            }
        }
    } else {
        for (row, proposal) in proposals.iter().enumerate() {
            let row_slice = &vlogits[row * vocab..(row + 1) * vocab];
            let (sampled, accepted) =
                request
                    .sampler
                    .verify_dense_draft(row_slice, &request.history, proposal)?;
            request.history.push(sampled.id);
            tokens.push(sampled.id);
            if !accepted {
                accepted_all = false;
                break;
            }
        }
    }

    let kept = if accepted_all {
        let row_slice = &vlogits[steps * vocab..(steps + 1) * vocab];
        let bonus = if greedy {
            row_slice
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .ok_or_else(|| error("empty bonus logits"))?
                .0 as u32
        } else {
            request.sampler.sample(row_slice, &request.history)?.id
        };
        request.history.push(bonus);
        tokens.push(bonus);
        steps + 1
    } else {
        tokens.len()
    };

    model.accept_verified(workspace, sequence, &block, kept)?;
    request.committed_tokens.extend_from_slice(&block[..kept]);
    Ok(tokens)
}

fn emit(
    id: EngineRequestId,
    stop: &mut StopBuffer,
    events: Vec<ChatOutputEvent>,
    output: &mut Vec<EngineDelta>,
    called_tools: &mut bool,
) -> Option<ChatFinishReason> {
    for event in events {
        match event {
            ChatOutputEvent::Text(text) => {
                let chunk = stop.push(&text);
                if !chunk.text.is_empty() {
                    output.push(EngineDelta {
                        request_id: id,
                        event: ChatOutputEvent::Text(chunk.text),
                    });
                }
                if let Some(matched) = chunk.matched {
                    return Some(ChatFinishReason::Stop(matched));
                }
            }
            event @ ChatOutputEvent::ToolCall(_) => {
                let tail = stop.finish();
                if !tail.is_empty() {
                    output.push(EngineDelta {
                        request_id: id,
                        event: ChatOutputEvent::Text(tail),
                    });
                }
                output.push(EngineDelta {
                    request_id: id,
                    event,
                });
                *called_tools = true;
            }
            event @ ChatOutputEvent::Reasoning(_) => output.push(EngineDelta {
                request_id: id,
                event,
            }),
        }
    }
    None
}

fn error(detail: impl Into<String>) -> Error {
    Error::Format {
        label: "Dory 2.0 serving",
        detail: detail.into(),
    }
}
