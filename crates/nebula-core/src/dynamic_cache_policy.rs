use std::collections::{BTreeSet, HashMap};

pub fn cache_shares(
    fixed_p: Option<&str>,
    adaptive_initial_p: Option<&str>,
) -> Result<(Option<f64>, f64), String> {
    let fixed_p = fixed_p
        .map(str::parse::<f64>)
        .transpose()
        .map_err(|_| "PIC_DYNAMIC_CACHE_FIXED_P must be a number in [0, 1]".to_owned())?;
    if !fixed_p.is_none_or(|p| p.is_finite() && (0.0..=1.0).contains(&p)) {
        return Err("PIC_DYNAMIC_CACHE_FIXED_P must be a finite number in [0, 1]".to_owned());
    }
    let adaptive_initial_p = adaptive_initial_p
        .unwrap_or("0.5")
        .parse::<f64>()
        .map_err(|_| "PIC_DYNAMIC_CACHE_INITIAL_P must be a number in [0, 1]".to_owned())?;
    if !(adaptive_initial_p.is_finite() && (0.0..=1.0).contains(&adaptive_initial_p)) {
        return Err("PIC_DYNAMIC_CACHE_INITIAL_P must be a finite number in [0, 1]".to_owned());
    }
    Ok((fixed_p, fixed_p.unwrap_or(adaptive_initial_p)))
}

// Four bounded histories contain only identities and order. The directories
// remain responsible for holders, expiration and optimistic/event reconciliation.
struct Queue {
    order: BTreeSet<(u64, u64)>,
    positions: HashMap<u64, u64>,
    clock: u64,
    capacity: usize,
}

impl Queue {
    fn new(capacity: usize) -> Self {
        Self {
            order: BTreeSet::new(),
            positions: HashMap::new(),
            clock: 0,
            capacity: capacity.max(1),
        }
    }

    fn remove(&mut self, key: u64) -> bool {
        if let Some(time) = self.positions.remove(&key) {
            self.order.remove(&(time, key));
            true
        } else {
            false
        }
    }

    fn touch(&mut self, key: u64) {
        self.remove(key);
        self.clock += 1;
        self.positions.insert(key, self.clock);
        self.order.insert((self.clock, key));
        if self.positions.len() > self.capacity {
            let (_, oldest) = self.order.pop_first().expect("nonempty history");
            self.positions.remove(&oldest);
        }
    }
}

struct History {
    resident: Queue,
    ghost: Queue,
}

impl History {
    fn new(capacity: usize) -> Self {
        Self {
            resident: Queue::new(capacity),
            ghost: Queue::new(capacity),
        }
    }

    fn observe(&mut self, key: u64, resident: bool) -> bool {
        if resident {
            self.ghost.remove(key);
            self.resident.touch(key);
            false
        } else {
            // ponytail: reconcile on demand; intermediate view transitions and
            // forgotten identities supply no feedback. No second holder mirror.
            if self.resident.remove(key) {
                self.ghost.touch(key);
            }
            self.ghost.positions.contains_key(&key)
        }
    }
}

pub struct DynamicCachePolicy {
    pc: History,
    pic: History,
    // H_PC, H_PIC, G_PC, G_PIC in tokens. PIC excludes actual PC hits;
    // G_PC may overlap either H_PIC or G_PIC.
    counts: [u64; 4],
    requests: usize,
    update_requests: usize,
    fixed_p: Option<f64>,
    pub p: f64,
}

impl DynamicCachePolicy {
    pub fn new(
        capacity: usize,
        update_requests: usize,
        fixed_p: Option<f64>,
        initial_p: f64,
    ) -> Self {
        Self {
            pc: History::new(capacity),
            pic: History::new(capacity),
            counts: [0; 4],
            requests: 0,
            update_requests,
            fixed_p,
            p: fixed_p.unwrap_or(initial_p),
        }
    }

    pub fn remember_prefix(&mut self, hashes: &[u64]) {
        for &hash in hashes {
            self.pc.observe(hash, true);
        }
    }

    pub fn knows_checkpoint(&self, hash: u64) -> bool {
        self.pc.resident.positions.contains_key(&hash)
            || self.pc.ghost.positions.contains_key(&hash)
    }

    pub fn knows_pic(&self, hash: u64) -> bool {
        self.pic.resident.positions.contains_key(&hash)
            || self.pic.ghost.positions.contains_key(&hash)
    }

    pub fn remember_pic(&mut self, hashes: &[u64]) {
        for &hash in hashes {
            self.pic.observe(hash, true);
        }
    }

    /// Observe real, home-namespaced checkpoint identities at complete segment ends.
    ///
    /// Only the checkpoint ending at `resident_end` is known resident; shorter
    /// boundaries are unknown because a long Mamba checkpoint need not retain
    /// ancestor checkpoints. Longer boundaries are actual misses. Only actual
    /// hit/store facts seed history; no placement is predicted here.
    pub fn observe_checkpoints(
        &mut self,
        prefixes: &[(u64, usize)],
        resident_end: usize,
        segments: &[(usize, usize)],
        segment_hashes: &[u64],
        segment_resident: &[bool],
    ) -> Option<f64> {
        debug_assert!(prefixes.windows(2).all(|pair| pair[0].1 < pair[1].1));
        let mut prefix_end = resident_end;
        for &(hash, end) in prefixes {
            if end == resident_end {
                self.pc.observe(hash, true);
            } else if end > resident_end && self.pc.observe(hash, false) {
                prefix_end = prefix_end.max(end);
            }
        }
        self.counts[0] += resident_end as u64;
        self.counts[2] += (prefix_end - resident_end) as u64;
        self.observe_pic_and_update(resident_end, segments, segment_hashes, segment_resident)
    }

    fn observe_pic_and_update(
        &mut self,
        resident_end: usize,
        segments: &[(usize, usize)],
        segment_hashes: &[u64],
        segment_resident: &[bool],
    ) -> Option<f64> {
        debug_assert_eq!(segments.len(), segment_hashes.len());
        debug_assert_eq!(segments.len(), segment_resident.len());
        // Reconcile before counting so repeated content at distinct positions
        // contributes its coverage; reads retain ghost history until real recovery.
        let ghosts: Vec<_> = segment_hashes
            .iter()
            .zip(segment_resident)
            .map(|(&hash, &resident)| self.pic.observe(hash, resident))
            .collect();
        for (i, &(start, end)) in segments.iter().enumerate() {
            let tokens = end.saturating_sub(start.max(resident_end));
            if segment_resident[i] {
                self.counts[1] += tokens as u64;
            } else if ghosts[i] && tokens > 0 {
                self.counts[3] += tokens as u64;
            }
        }
        self.requests += 1;
        if self.requests < self.update_requests {
            return None;
        }
        let ghosts = self.counts[2] + self.counts[3];
        let ghost_signal = if ghosts > 0 {
            (self.counts[2] as f64 - self.counts[3] as f64) / ghosts as f64
        } else {
            0.0
        };
        self.p = self
            .fixed_p
            .unwrap_or_else(|| (self.p + 0.01 * ghost_signal).clamp(0.0, 1.0));
        tracing::info!(
            p = self.p,
            requests = self.requests,
            h_pc = self.counts[0],
            h_pic = self.counts[1],
            g_pc = self.counts[2],
            g_pic = self.counts[3],
            "dynamic-cache partition updated"
        );
        self.counts = [0; 4];
        self.requests = 0;
        Some(self.p)
    }
}

#[cfg(test)]
mod tests {
    use super::{DynamicCachePolicy, cache_shares};

    #[test]
    fn pic_counts_exclude_actual_pc_only_for_all_history_combinations() {
        for pc_history in [false, true] {
            for pic_history in [false, true] {
                for pic_hit in [false, true] {
                    let mut policy = DynamicCachePolicy::new(8, 16, None, 0.5);
                    if pc_history {
                        policy.remember_prefix(&[11]);
                    }
                    if pic_history {
                        policy.remember_pic(&[21]);
                    }
                    policy.observe_checkpoints(&[(11, 8)], 0, &[(0, 8)], &[21], &[pic_hit]);
                    assert_eq!(
                        policy.counts,
                        [
                            0,
                            if pic_hit { 8 } else { 0 },
                            if pc_history { 8 } else { 0 },
                            if pic_history && !pic_hit { 8 } else { 0 }
                        ],
                        "PC history={pc_history}, PIC history={pic_history}, PIC hit={pic_hit}"
                    );
                }
            }
        }
        for pic_hit in [false, true] {
            let mut policy = DynamicCachePolicy::new(8, 16, None, 0.5);
            policy.remember_pic(&[21]);
            policy.observe_checkpoints(&[(11, 8)], 8, &[(0, 8)], &[21], &[pic_hit]);
            assert_eq!(policy.counts, [8, 0, 0, 0]);
        }
    }

    #[test]
    fn partial_actual_pc_preserves_overlapping_ghost_tokens_on_revisits() {
        let mut policy = DynamicCachePolicy::new(8, 16, None, 0.5);
        policy.remember_prefix(&[12]);
        policy.remember_pic(&[21]);
        for visit in 1..=2 {
            policy.observe_checkpoints(
                &[(11, 3), (12, 8)],
                3,
                &[(0, 5), (5, 8)],
                &[21, 21],
                &[false, false],
            );
            // Repeated content counts at its distinct positions; [0,3) is excluded.
            assert_eq!(policy.counts, [3 * visit, 0, 5 * visit, 5 * visit]);
        }
        policy.observe_checkpoints(
            &[(11, 3), (12, 8)],
            8,
            &[(0, 5), (5, 8)],
            &[21, 21],
            &[true, true],
        );
        assert!(policy.pc.ghost.positions.is_empty());
        assert!(policy.pic.ghost.positions.is_empty());
    }

    #[test]
    fn pc_ghost_revisits_count_until_restore() {
        let mut policy = DynamicCachePolicy::new(2, 128, None, 0.5);
        policy.remember_prefix(&[11]);
        policy.observe_checkpoints(&[(11, 4)], 0, &[], &[], &[]);
        assert_eq!(policy.counts, [0, 0, 4, 0]);
        let generation = policy.pc.ghost.positions.get(&11).copied();
        policy.observe_checkpoints(&[(11, 4)], 0, &[], &[], &[]);
        assert_eq!(policy.counts, [0, 0, 8, 0]);
        assert!(generation.is_some());
        assert_eq!(policy.pc.ghost.positions.get(&11).copied(), generation);
        policy.remember_prefix(&[11]);
        assert!(!policy.pc.ghost.positions.contains_key(&11));
        policy.observe_checkpoints(&[(11, 4)], 4, &[], &[], &[]);
        assert_eq!(policy.counts, [4, 0, 8, 0]);
    }

    #[test]
    fn pic_ghost_revisits_count_until_restore() {
        let mut policy = DynamicCachePolicy::new(2, 128, None, 0.5);
        policy.remember_pic(&[21]);
        policy.observe_checkpoints(&[], 0, &[(0, 4)], &[21], &[false]);
        assert_eq!(policy.counts, [0, 0, 0, 4]);
        let generation = policy.pic.ghost.positions.get(&21).copied();
        policy.observe_checkpoints(&[], 0, &[(0, 4)], &[21], &[false]);
        assert_eq!(policy.counts, [0, 0, 0, 8]);
        assert!(generation.is_some());
        assert_eq!(policy.pic.ghost.positions.get(&21).copied(), generation);
        policy.observe_checkpoints(&[], 0, &[(0, 4)], &[21], &[true]);
        assert!(!policy.pic.ghost.positions.contains_key(&21));
        assert_eq!(policy.counts, [0, 4, 0, 8]);
    }

    #[test]
    fn ghost_revisits_do_not_refresh_bounded_history() {
        for pc in [true, false] {
            let mut policy = DynamicCachePolicy::new(2, 128, None, 0.5);
            for hash in [11, 12, 11, 13] {
                if pc {
                    if hash != 11 || !policy.knows_checkpoint(hash) {
                        policy.remember_prefix(&[hash]);
                    }
                    policy.observe_checkpoints(&[(hash, 4)], 0, &[], &[], &[]);
                } else {
                    if hash != 11 || !policy.knows_pic(hash) {
                        policy.remember_pic(&[hash]);
                    }
                    policy.observe_checkpoints(&[], 0, &[(0, 4)], &[hash], &[false]);
                }
            }
            let history = if pc { &policy.pc } else { &policy.pic };
            assert!(!history.ghost.positions.contains_key(&11));
            assert!(history.ghost.positions.contains_key(&12));
            assert!(history.ghost.positions.contains_key(&13));
        }
    }

    #[test]
    fn actual_prefix_excludes_pic_but_prefix_ghost_can_overlap_hits() {
        let mut policy = DynamicCachePolicy::new(8, 128, None, 0.5);
        let segments = [(0, 4), (4, 8)];
        policy.observe_checkpoints(&[(11, 4), (12, 8)], 8, &segments, &[21, 22], &[true, true]);
        assert_eq!(policy.counts, [8, 0, 0, 0]);

        // A visible prefix loss is one ghost reuse, even with a PIC fallback.
        policy.observe_checkpoints(&[(11, 4), (12, 8)], 4, &segments, &[21, 22], &[true, true]);
        assert_eq!(policy.counts, [12, 4, 4, 0]);
        policy.observe_checkpoints(&[(11, 4), (12, 8)], 4, &segments, &[21, 22], &[true, true]);
        assert_eq!(policy.counts, [16, 8, 8, 0]);

        // A known checkpoint store supplies history before its next miss.
        policy.remember_prefix(&[11, 12]);
        policy.observe_checkpoints(&[(11, 4), (12, 8)], 0, &segments, &[21, 22], &[true, true]);
        assert_eq!(policy.counts, [16, 16, 16, 0]);
    }

    #[test]
    fn pic_ghost_revisits_keep_partial_prefix_exclusion() {
        let mut policy = DynamicCachePolicy::new(8, 128, None, 0.5);
        let segments = [(0, 6), (6, 10)];
        policy.observe_checkpoints(&[(11, 4), (12, 8)], 4, &segments, &[21, 22], &[true, true]);
        assert_eq!(policy.counts, [4, 6, 0, 0]);
        policy.observe_checkpoints(&[(11, 4), (12, 8)], 4, &segments, &[21, 22], &[false, true]);
        assert_eq!(policy.counts, [8, 10, 0, 2]);
        policy.observe_checkpoints(&[(11, 4), (12, 8)], 4, &segments, &[21, 22], &[false, true]);
        assert_eq!(policy.counts, [12, 14, 0, 4]);
        policy.remember_pic(&[21]);
        policy.observe_checkpoints(&[(11, 4), (12, 8)], 4, &segments, &[21, 22], &[false, true]);
        assert_eq!(policy.counts, [16, 18, 0, 6]);
    }

    #[test]
    fn share_uses_only_ghost_feedback_with_bounded_steps() {
        let mut pc = DynamicCachePolicy::new(8, 128, None, 0.5);
        let mut pic = DynamicCachePolicy::new(8, 128, None, 0.5);
        for i in 0..128 {
            let update_pc = pc.observe_checkpoints(&[(11, 4)], 4, &[], &[], &[]);
            let update_pic = pic.observe_checkpoints(&[], 0, &[(0, 4)], &[21], &[true]);
            assert_eq!(update_pc.is_some(), i == 127);
            assert_eq!(update_pic.is_some(), i == 127);
        }
        assert_eq!(pc.p, 0.5);
        assert_eq!(pic.p, 0.5);
        assert_eq!(pc.counts, [0; 4]);

        let mut ghost = DynamicCachePolicy::new(8, 128, None, 0.5);
        ghost.p = 0.999;
        ghost.remember_prefix(&[11]);
        for _ in 0..128 {
            ghost.observe_checkpoints(&[(11, 4)], 0, &[], &[], &[]);
        }
        assert_eq!(ghost.p, 1.0);
        for _ in 0..128 {
            ghost.observe_checkpoints(&[], 0, &[], &[], &[]);
        }
        assert_eq!(ghost.p, 1.0); // Empty windows retain the bounded share.

        ghost.p = 0.001;
        ghost.remember_pic(&[21]);
        for _ in 0..128 {
            ghost.observe_checkpoints(&[], 0, &[(0, 4)], &[21], &[false]);
        }
        assert_eq!(ghost.p, 0.0);
        for _ in 0..128 {
            ghost.observe_checkpoints(&[], 0, &[], &[], &[]);
        }
        assert_eq!(ghost.p, 0.0);
    }

    #[test]
    fn request_window_updates_at_its_boundary_and_resets() {
        for interval in [4, 8, 16, 32, 64, 128] {
            let mut policy = DynamicCachePolicy::new(8, interval, None, 0.5);
            for request in 1..=2 * interval {
                let update = policy.observe_checkpoints(&[(11, 4)], 4, &[], &[], &[]);
                assert_eq!(update.is_some(), request % interval == 0);
            }
            assert_eq!(policy.p, 0.5);
            assert_eq!(policy.counts, [0; 4]);
        }
    }

    #[test]
    fn adaptive_share_can_use_the_full_cache_budget() {
        let mut pic = DynamicCachePolicy::new(8, 1, None, 0.001);
        pic.remember_pic(&[21]);
        assert_eq!(
            pic.observe_checkpoints(&[], 0, &[(0, 4)], &[21], &[false]),
            Some(0.0)
        );
        let mut pc = DynamicCachePolicy::new(8, 1, None, 0.999);
        pc.remember_prefix(&[11]);
        assert_eq!(pc.observe_checkpoints(&[(11, 4)], 0, &[], &[], &[]), Some(1.0));
    }

    #[test]
    fn fixed_share_survives_opposing_hit_windows() {
        for fixed_p in [0.0, 0.25, 1.0] {
            let mut policy = DynamicCachePolicy::new(8, 8, Some(fixed_p), 0.5);
            assert_eq!(policy.p, fixed_p);
            for request in 1..=16 {
                let update = if request <= 8 {
                    policy.observe_checkpoints(&[(11, 4)], 4, &[], &[], &[])
                } else {
                    policy.observe_checkpoints(&[], 0, &[(0, 4)], &[21], &[true])
                };
                assert_eq!(update.is_some(), request % 8 == 0);
                assert_eq!(policy.p, fixed_p);
            }
            assert_eq!(policy.counts, [0; 4]);
        }
    }

    #[test]
    fn adaptive_share_starts_configured_and_updates_after_a_window() {
        let mut policy = DynamicCachePolicy::new(8, 1, None, 0.3);
        policy.remember_prefix(&[11]);
        assert_eq!(policy.observe_checkpoints(&[(11, 4)], 0, &[], &[], &[]), Some(0.31));
    }

    #[test]
    fn bounded_history_forgets_without_fabricating_eviction_feedback() {
        let mut policy = DynamicCachePolicy::new(1, 128, None, 0.5);
        policy.remember_prefix(&[11, 12]);
        policy.observe_checkpoints(&[(11, 4)], 0, &[], &[], &[]);
        assert_eq!(policy.counts, [0; 4]);
        policy.observe_checkpoints(&[(12, 4)], 0, &[], &[], &[]);
        assert_eq!(policy.counts, [0, 0, 4, 0]);
    }

    #[test]
    fn checkpoint_keys_are_isolated_by_home_without_synthetic_ghosts() {
        let mut policy = DynamicCachePolicy::new(8, 128, None, 0.5);
        policy.observe_checkpoints(&[(11, 6)], 6, &[], &[], &[]);
        // The same token prefix has a different namespaced identity at home B.
        policy.observe_checkpoints(&[(111, 6)], 0, &[], &[], &[]);
        assert_eq!(policy.counts, [6, 0, 0, 0]);
        policy.observe_checkpoints(&[(11, 6)], 0, &[], &[], &[]);
        assert_eq!(policy.counts, [6, 0, 6, 0]);
    }

    #[test]
    fn long_checkpoint_does_not_invent_ancestor_checkpoint_residency() {
        let mut policy = DynamicCachePolicy::new(8, 128, None, 0.5);
        policy.observe_checkpoints(&[(11, 4), (12, 9)], 9, &[], &[], &[]);
        assert!(!policy.pc.resident.positions.contains_key(&11));
        // A later request ending at the shorter boundary has no lost checkpoint.
        policy.observe_checkpoints(&[(11, 4)], 0, &[(0, 4)], &[21], &[true]);
        assert_eq!(policy.counts, [9, 4, 0, 0]);
    }

    #[test]
    fn shorter_checkpoint_is_unknown_under_a_longer_resident_checkpoint() {
        let mut policy = DynamicCachePolicy::new(8, 128, None, 0.5);
        policy.observe_checkpoints(&[(11, 4)], 4, &[], &[], &[]);
        policy.observe_checkpoints(&[(11, 4), (12, 9)], 9, &[], &[], &[]);
        assert!(policy.pc.resident.positions.contains_key(&11));
        assert!(!policy.pc.ghost.positions.contains_key(&11));
        // Only an explicit miss at this boundary supplies its loss observation.
        policy.observe_checkpoints(&[(11, 4)], 0, &[], &[], &[]);
        assert_eq!(policy.counts, [13, 0, 4, 0]);
    }

    #[test]
    fn checkpoint_ghost_coverage_overlaps_pic_hits_on_revisits() {
        let mut policy = DynamicCachePolicy::new(8, 128, None, 0.5);
        policy.observe_checkpoints(&[(11, 3)], 3, &[], &[], &[]);
        policy.observe_checkpoints(&[(12, 8)], 8, &[], &[], &[]);
        policy.observe_checkpoints(&[(13, 11)], 11, &[], &[], &[]);
        policy.remember_pic(&[21]);
        let prefixes = [(11, 3), (12, 8), (13, 11)];
        let segments = [(0, 3), (3, 8), (8, 11), (11, 15), (15, 19)];
        let hashes = [24, 25, 26, 21, 22];
        let resident = [true, true, true, false, true];
        policy.observe_checkpoints(&prefixes, 3, &segments, &hashes, &resident);
        // [0,3) PC hit; [3,11) PC ghost and PIC hit; [11,15) PIC ghost; [15,19) PIC hit.
        assert_eq!(policy.counts, [25, 12, 8, 4]);
        policy.observe_checkpoints(&prefixes, 3, &segments, &hashes, &resident);
        assert_eq!(policy.counts, [28, 24, 16, 8]);
        assert!(policy.pc.ghost.positions.contains_key(&12));
        assert!(policy.pc.ghost.positions.contains_key(&13));
        assert!(policy.pic.ghost.positions.contains_key(&21));
    }

    #[test]
    fn checkpoint_observations_share_existing_window_clamp_and_fixed_share() {
        let mut policy = DynamicCachePolicy::new(8, 2, None, 0.999);
        assert_eq!(
            policy.observe_checkpoints(&[(11, 7)], 7, &[], &[], &[]),
            None
        );
        assert_eq!(
            policy.observe_checkpoints(&[(11, 7)], 0, &[], &[], &[]),
            Some(1.0)
        );
        assert_eq!(policy.counts, [0; 4]);
        assert_eq!(policy.requests, 0);
        let mut fixed = DynamicCachePolicy::new(8, 1, Some(0.5), 0.1);
        fixed.observe_checkpoints(&[(11, 7)], 7, &[], &[], &[]);
        assert_eq!(
            fixed.observe_checkpoints(&[(11, 7)], 0, &[], &[], &[]),
            Some(0.5)
        );
    }

    #[test]
    fn cache_shares_default_and_configured_adaptive_initial_value() {
        assert_eq!(cache_shares(None, None).unwrap(), (None, 0.5));
        assert_eq!(cache_shares(None, Some("0.3")).unwrap(), (None, 0.3));
        assert_eq!(cache_shares(None, Some("0")).unwrap(), (None, 0.0));
        assert_eq!(cache_shares(None, Some("1")).unwrap(), (None, 1.0));
    }

    #[test]
    fn fixed_share_takes_precedence_over_adaptive_initial_value() {
        assert_eq!(
            cache_shares(Some("0.7"), Some("0.3")).unwrap(),
            (Some(0.7), 0.7)
        );
    }

    #[test]
    fn cache_share_configuration_rejects_malformed_and_out_of_range_values() {
        for initial_p in ["bad", "NaN", "-0.01", "1.01"] {
            assert!(cache_shares(None, Some(initial_p)).is_err(), "{initial_p}");
        }
        for fixed_p in ["bad", "NaN", "-0.1", "1.1"] {
            assert!(cache_shares(Some(fixed_p), None).is_err(), "{fixed_p}");
        }
    }
}
