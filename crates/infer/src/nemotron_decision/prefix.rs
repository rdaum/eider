//! Bounded exact-state LRU prefix cache for `state_sees_no_questions`.
//!
//! Bidirectional attention makes partial prefix matches invalid because every
//! state token attends to every other state token. Retaining complete states by
//! exact token sequence lets interleaved decision requests reuse state KV pages
//! without recomputing the shared state.

use super::config::invalid;
use super::{LayerKv, NemotronDecisionModel, NemotronDecisionWorkspace};
use eider_cuda::{DeviceBuffer, Result};

struct Entry {
    tokens: Box<[u32]>,
    layers: Vec<LayerKv>,
    bytes: usize,
    used: u64,
}

/// Device-memory-bounded LRU cache of bidirectional shared-state KV tables,
/// bound to a single loaded [`NemotronDecisionModel`] instance.
pub struct NemotronDecisionPrefixCache {
    model_id: u64,
    budget: usize,
    bytes: usize,
    clock: u64,
    entries: Vec<Entry>,
}

impl NemotronDecisionPrefixCache {
    /// Creates a cache bound to `model` and bounded by `budget` device bytes
    /// (0 disables retention).
    pub fn new(model: &NemotronDecisionModel, budget: usize) -> Self {
        Self {
            model_id: model.model_id(),
            budget,
            bytes: 0,
            clock: 0,
            entries: Vec::new(),
        }
    }

    fn check_binding(
        &self,
        model: &NemotronDecisionModel,
        ws: &NemotronDecisionWorkspace,
    ) -> Result<()> {
        if self.model_id != model.model_id() {
            return Err(invalid(
                "NemotronDecisionPrefixCache belongs to a different NemotronDecisionModel instance",
            ));
        }
        model.check_workspace(ws)
    }

    /// Returns true when prefix retention is enabled.
    pub fn enabled(&self) -> bool {
        self.budget != 0
    }

    /// Returns currently retained device bytes across all cached states.
    pub fn retained_bytes(&self) -> usize {
        self.bytes
    }

    /// Returns the number of cached shared states.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns true when no states are retained.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Marks `tokens` as most recently used if already present in the LRU cache.
    pub fn touch(&mut self, tokens: &[u32]) {
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|entry| entry.tokens.as_ref() == tokens)
        {
            self.clock = self.clock.saturating_add(1);
            entry.used = self.clock;
        }
    }

    /// Restores an exact cached shared state into `ws` if present.
    ///
    /// Returns `Ok(true)` if `ws` already holds `tokens` or if `tokens` was
    /// restored from the LRU cache.
    pub fn restore_exact(
        &mut self,
        model: &NemotronDecisionModel,
        ws: &mut NemotronDecisionWorkspace,
        tokens: &[u32],
    ) -> Result<bool> {
        self.check_binding(model, ws)?;
        if tokens.is_empty() {
            return Ok(false);
        }
        if ws.has_cached_prefix(tokens) {
            self.touch(tokens);
            return Ok(true);
        }
        if !self.enabled() {
            return Ok(false);
        }
        let Some(index) = self
            .entries
            .iter()
            .position(|entry| entry.tokens.as_ref() == tokens)
        else {
            return Ok(false);
        };

        ws.prepare_for_prefix_restore(tokens.len(), &model.stream)?;
        let kv_width = ws.kv_width;
        let elems = tokens.len() * kv_width;
        let entry = &mut self.entries[index];
        let copy = (|| -> Result<()> {
            for (src, dst) in entry.layers.iter().zip(&mut ws.kv_layers) {
                dst.key
                    .copy_range_from_device_on_stream(0, &src.key, 0, elems, &model.stream)?;
                dst.value.copy_range_from_device_on_stream(
                    0,
                    &src.value,
                    0,
                    elems,
                    &model.stream,
                )?;
            }
            model.synchronize()
        })();
        if let Err(err) = copy {
            let _ = model.synchronize();
            return Err(err);
        }
        ws.set_cached_prefix(tokens);
        self.clock = self.clock.saturating_add(1);
        entry.used = self.clock;
        Ok(true)
    }

    /// Snapshots `ws`'s current shared-state KV pages into the LRU cache.
    pub fn retain(
        &mut self,
        model: &NemotronDecisionModel,
        ws: &NemotronDecisionWorkspace,
        tokens: &[u32],
    ) -> Result<()> {
        self.check_binding(model, ws)?;
        if !self.enabled()
            || tokens.is_empty()
            || !ws.has_cached_prefix(tokens)
            || self
                .entries
                .iter()
                .any(|entry| entry.tokens.as_ref() == tokens)
        {
            return Ok(());
        }
        let kv_width = ws.kv_width;
        let elems = tokens.len() * kv_width;
        // Two BF16 tensors (K and V) per layer = 4 bytes per KV element.
        let bytes = ws.num_layers * elems * 4;
        if bytes > self.budget {
            return Ok(());
        }
        model.synchronize()?;
        let mut recycled = None;
        while self.bytes.saturating_add(bytes) > self.budget {
            let victim = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.used)
                .expect("non-empty cache exceeds budget")
                .0;
            let removed = self.entries.swap_remove(victim);
            self.bytes -= removed.bytes;
            recycled = Some(removed.layers);
        }
        let mut layers = Vec::with_capacity(ws.num_layers);
        let mut recycled_iter = recycled.into_iter().flatten();
        for src in &ws.kv_layers {
            let layer = if let Some(mut old) = recycled_iter
                .next()
                .filter(|kv| kv.key.len() == elems && kv.value.len() == elems)
            {
                old.key
                    .copy_range_from_device_on_stream(0, &src.key, 0, elems, &model.stream)?;
                old.value.copy_range_from_device_on_stream(
                    0,
                    &src.value,
                    0,
                    elems,
                    &model.stream,
                )?;
                old
            } else {
                LayerKv {
                    key: DeviceBuffer::from_device_range_on_stream(
                        &src.key,
                        0,
                        elems,
                        &model.stream,
                    )?,
                    value: DeviceBuffer::from_device_range_on_stream(
                        &src.value,
                        0,
                        elems,
                        &model.stream,
                    )?,
                }
            };
            layers.push(layer);
        }
        model.synchronize()?;
        self.clock = self.clock.saturating_add(1);
        self.entries.push(Entry {
            tokens: tokens.into(),
            layers,
            bytes,
            used: self.clock,
        });
        self.bytes += bytes;
        Ok(())
    }
}
