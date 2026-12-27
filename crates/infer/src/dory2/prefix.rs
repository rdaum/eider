//! Bounded LRU hybrid prefix cache for Dory 2.0 (attention KV + GDP recurrent
//! and convolution states, for both target and optional 1-loop draft cache sets).

use super::config::invalid;
use super::{Dory2KvCacheMode, Dory2Model, Dory2Sequence, Dory2StateSet};
use eider_cuda::{DeviceBuffer, Result};

/// Packed device snapshot of one Dory 2.0 state set (`kv`, `conv`, `ssm` in 3
/// contiguous allocations instead of ~150 per-layer buffers).
struct StateSetSnapshot {
    num_loops: usize,
    kv_mode: Dory2KvCacheMode,
    kv_count: usize,
    gdp_count: usize,
    conv_elems: usize,
    ssm_elems: usize,
    kv_packed: DeviceBuffer<u16>,
    conv_packed: DeviceBuffer<u16>,
    ssm_packed: DeviceBuffer<f32>,
}

impl StateSetSnapshot {
    fn snapshot(model: &Dory2Model, src: &Dory2StateSet, tokens_len: usize) -> Result<Self> {
        let kv_width = model.config().num_key_value_heads * model.config().head_dim;
        let kv_elems = tokens_len * kv_width;
        let kv_count = src.kv_caches.len();
        let gdp_count = src.gdp_states.len();
        let conv_elems = src.gdp_states.first().map_or(0, |g| g.conv.len());
        let ssm_elems = src.gdp_states.first().map_or(0, |g| g.ssm.len());

        let mut kv_packed =
            DeviceBuffer::<u16>::zeroed_on_stream((2 * kv_count * kv_elems).max(1), &model.stream)?;
        for (i, kv) in src.kv_caches.iter().enumerate() {
            let base = 2 * i * kv_elems;
            kv_packed.copy_range_from_device_on_stream(
                base,
                &kv.key,
                0,
                kv_elems,
                &model.stream,
            )?;
            kv_packed.copy_range_from_device_on_stream(
                base + kv_elems,
                &kv.value,
                0,
                kv_elems,
                &model.stream,
            )?;
        }

        let mut conv_packed =
            DeviceBuffer::<u16>::zeroed_on_stream((gdp_count * conv_elems).max(1), &model.stream)?;
        let mut ssm_packed =
            DeviceBuffer::<f32>::zeroed_on_stream((gdp_count * ssm_elems).max(1), &model.stream)?;
        for (i, gdp) in src.gdp_states.iter().enumerate() {
            conv_packed.copy_range_from_device_on_stream(
                i * conv_elems,
                &gdp.conv,
                0,
                conv_elems,
                &model.stream,
            )?;
            ssm_packed.copy_range_from_device_on_stream(
                i * ssm_elems,
                &gdp.ssm,
                0,
                ssm_elems,
                &model.stream,
            )?;
        }
        Ok(Self {
            num_loops: src.num_loops,
            kv_mode: src.kv_mode,
            kv_count,
            gdp_count,
            conv_elems,
            ssm_elems,
            kv_packed,
            conv_packed,
            ssm_packed,
        })
    }

    fn restore_into(
        &self,
        model: &Dory2Model,
        dst: &mut Dory2StateSet,
        tokens_len: usize,
    ) -> Result<()> {
        if self.num_loops != dst.num_loops
            || self.kv_mode != dst.kv_mode
            || self.kv_count != dst.kv_caches.len()
            || self.gdp_count != dst.gdp_states.len()
            || tokens_len >= dst.capacity
        {
            return Err(invalid("incompatible Dory 2.0 prefix snapshot destination"));
        }
        let kv_width = model.config().num_key_value_heads * model.config().head_dim;
        let kv_elems = tokens_len * kv_width;
        for (i, dst_kv) in dst.kv_caches.iter_mut().enumerate() {
            let base = 2 * i * kv_elems;
            dst_kv.key.copy_range_from_device_on_stream(
                0,
                &self.kv_packed,
                base,
                kv_elems,
                &model.stream,
            )?;
            dst_kv.value.copy_range_from_device_on_stream(
                0,
                &self.kv_packed,
                base + kv_elems,
                kv_elems,
                &model.stream,
            )?;
        }
        for (i, dst_gdp) in dst.gdp_states.iter_mut().enumerate() {
            dst_gdp.conv.copy_range_from_device_on_stream(
                0,
                &self.conv_packed,
                i * self.conv_elems,
                self.conv_elems,
                &model.stream,
            )?;
            dst_gdp.ssm.copy_range_from_device_on_stream(
                0,
                &self.ssm_packed,
                i * self.ssm_elems,
                self.ssm_elems,
                &model.stream,
            )?;
        }
        Ok(())
    }

    fn byte_size(model: &Dory2Model, src: &Dory2StateSet, tokens_len: usize) -> usize {
        let kv_width = model.config().num_key_value_heads * model.config().head_dim;
        // K and V are BF16 (2 bytes each) -> 4 bytes per element per layer.
        let kv_bytes = src.kv_caches.len() * tokens_len * kv_width * 4;
        let gdp_bytes: usize = src
            .gdp_states
            .iter()
            .map(|g| g.conv.device_bytes() + g.ssm.device_bytes())
            .sum();
        kv_bytes + gdp_bytes
    }
}

struct Entry {
    tokens: Box<[u32]>,
    target: StateSetSnapshot,
    draft: Option<StateSetSnapshot>,
    bytes: usize,
    used: u64,
}

/// Device-memory-bounded LRU cache of Dory 2.0 hybrid prompt checkpoints, bound
/// to a single loaded [`Dory2Model`] instance.
///
/// Because Gated DeltaProduct layers hold nonlinear recurrent state, entries are
/// restored only when `entry.tokens` is a strict prefix of the requested prompt
/// (`entry.tokens.len() < prompt.len()`) so the final prompt token always runs
/// to produce logits. Entries are matched only when loop count, KV cache mode,
/// and draft-cache presence match the target sequence.
pub struct Dory2PrefixCache {
    model_id: u64,
    budget: usize,
    bytes: usize,
    clock: u64,
    entries: Vec<Entry>,
}

impl Dory2PrefixCache {
    /// Creates a bounded prefix cache bound to `model` (`budget == 0` disables retention).
    pub fn new(model: &Dory2Model, budget: usize) -> Self {
        Self {
            model_id: model.model_id(),
            budget,
            bytes: 0,
            clock: 0,
            entries: Vec::new(),
        }
    }

    /// Returns whether prefix retention is enabled.
    pub fn enabled(&self) -> bool {
        self.budget != 0
    }

    /// Returns the number of retained prefix checkpoints.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns true when no prefix checkpoints are retained.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns currently retained device bytes.
    pub fn retained_bytes(&self) -> usize {
        self.bytes
    }

    fn check_binding(&self, model: &Dory2Model, seq: &Dory2Sequence) -> Result<()> {
        if self.model_id != model.model_id() {
            return Err(invalid(
                "Dory2PrefixCache belongs to a different Dory2Model instance",
            ));
        }
        model.check_sequence(seq)
    }

    /// Restores the longest retained checkpoint whose token sequence is a strict
    /// prefix of `prompt`, returning the restored prefix length (`0` on miss).
    pub fn restore(
        &mut self,
        model: &Dory2Model,
        seq: &mut Dory2Sequence,
        prompt: &[u32],
    ) -> Result<usize> {
        self.check_binding(model, seq)?;
        if prompt.len() <= 1 || !self.enabled() {
            return Ok(0);
        }
        if seq.target.position != 0 {
            return Err(invalid(
                "prefix restore requires a fresh sequence at position 0",
            ));
        }
        let need_draft = seq.draft.is_some();
        let target_loops = seq.target.num_loops;
        let kv_mode = seq.target.kv_mode;

        let Some(index) = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.tokens.len() < prompt.len()
                    && e.tokens.len() < seq.target.capacity
                    && e.target.num_loops == target_loops
                    && e.target.kv_mode == kv_mode
                    && (!need_draft || e.draft.is_some())
                    && prompt.starts_with(&e.tokens)
            })
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(idx, _)| idx)
        else {
            return Ok(0);
        };

        let matched = self.entries[index].tokens.len();
        seq.valid = false;
        let outcome = (|| -> Result<()> {
            self.entries[index]
                .target
                .restore_into(model, &mut seq.target, matched)?;
            if let (Some(src_draft), Some(dst_draft)) =
                (self.entries[index].draft.as_ref(), seq.draft.as_mut())
            {
                src_draft.restore_into(model, dst_draft, matched)?;
            }
            model.synchronize()
        })();
        if let Err(err) = outcome {
            let _ = model.synchronize();
            return Err(err);
        }
        seq.target.position = matched;
        if let Some(dst_draft) = seq.draft.as_mut() {
            dst_draft.position = matched;
        }
        seq.valid = true;
        self.clock = self.clock.saturating_add(1);
        self.entries[index].used = self.clock;
        Ok(matched)
    }

    /// Snapshots `seq`'s current state at `seq.position()` under `tokens`
    /// (`tokens.len() == seq.position()`).
    pub fn retain(
        &mut self,
        model: &Dory2Model,
        seq: &Dory2Sequence,
        tokens: &[u32],
    ) -> Result<()> {
        self.check_binding(model, seq)?;
        if !seq.valid {
            return Err(invalid("cannot retain invalid Dory 2.0 sequence state"));
        }
        if seq.has_pending_speculation() {
            return Err(invalid(
                "cannot retain prefix while speculative verification or draft is pending",
            ));
        }
        let pos = seq.target.position;
        if seq.draft.as_ref().is_some_and(|d| d.position != pos) {
            return Err(invalid(
                "cannot retain prefix while draft and target positions differ",
            ));
        }
        if !self.enabled() || pos == 0 || tokens.len() != pos {
            return Ok(());
        }
        let has_draft = seq.draft.is_some();
        if self.entries.iter().any(|e| {
            e.tokens.as_ref() == tokens
                && e.target.num_loops == seq.target.num_loops
                && e.target.kv_mode == seq.target.kv_mode
                && (e.draft.is_some() || !has_draft)
        }) {
            return Ok(());
        }

        let bytes = StateSetSnapshot::byte_size(model, &seq.target, pos)
            + seq
                .draft
                .as_ref()
                .map_or(0, |d| StateSetSnapshot::byte_size(model, d, pos));
        if bytes > self.budget {
            return Ok(());
        }

        model.synchronize()?;
        while self.bytes.saturating_add(bytes) > self.budget {
            let victim = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.used)
                .expect("non-empty cache exceeds budget")
                .0;
            let removed = self.entries.swap_remove(victim);
            self.bytes -= removed.bytes;
        }

        let target = StateSetSnapshot::snapshot(model, &seq.target, pos)?;
        let draft = match &seq.draft {
            Some(d) => Some(StateSetSnapshot::snapshot(model, d, pos)?),
            None => None,
        };
        model.synchronize()?;
        self.clock = self.clock.saturating_add(1);
        self.entries.push(Entry {
            tokens: tokens.into(),
            target,
            draft,
            bytes,
            used: self.clock,
        });
        self.bytes += bytes;
        Ok(())
    }
}
