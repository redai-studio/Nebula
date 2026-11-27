//! Request-time cache history and completion feedback, independent of the router host.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use crate::dynamic_cache_policy::DynamicCachePolicy;

/// Echoed only by a successful home combine; no request-level pending map.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CacheFeedback {
    pub prefixes: Vec<(u64, usize)>,
    #[serde(default)]
    pub known_prefixes: Vec<u64>,
    #[serde(default)]
    pub known_pic: Vec<u64>,
    pub segments: Vec<(usize, usize)>,
    pub hashes: Vec<u64>,
    pub resident: Vec<bool>,
    pub remember_pic: bool,
    #[serde(default)]
    pub pc_end: usize,
}

impl CacheFeedback {
    pub fn valid(&self) -> bool {
        let total = self
            .segments
            .last()
            .map_or(0, |&(_, end)| end)
            .max(self.prefixes.last().map_or(0, |&(_, end)| end));
        self.hashes.len() == self.segments.len()
            && self.resident.len() == self.segments.len()
            && self.pc_end <= total
            && self.segments.iter().all(|&(start, end)| start <= end)
            && self.segments.windows(2).all(|pair| pair[0].1 <= pair[1].0)
            && self
                .prefixes
                .iter()
                .all(|&(_, end)| end > 0 && end <= total)
            && self.prefixes.windows(2).all(|pair| pair[0].1 < pair[1].1)
    }

    /// Return the new share, if any. The caller must validate before taking its policy lock.
    pub fn observe_validated(&self, policy: &mut DynamicCachePolicy) -> Option<f64> {
        debug_assert!(self.valid());
        // Current-request stores can overtake completion; only earlier history can be lost.
        let prefixes: Vec<_> = self
            .prefixes
            .iter()
            .copied()
            .filter(|(hash, end)| *end == self.pc_end || self.known_prefixes.contains(hash))
            .collect();
        // A later completion must not turn an earlier cold miss into a revisit.
        let mut segments = Vec::new();
        let mut hashes = Vec::new();
        let mut resident = Vec::new();
        for ((&segment, &hash), &hit) in self.segments.iter().zip(&self.hashes).zip(&self.resident)
        {
            if hit || self.known_pic.contains(&hash) {
                segments.push(segment);
                hashes.push(hash);
                resident.push(hit);
            }
        }
        policy.observe_checkpoints(&prefixes, self.pc_end, &segments, &hashes, &resident)
    }
}

pub fn checkpoint_prefixes(
    hashes: &[u64],
    segments: &[(usize, usize)],
    cacheable: &[bool],
    roles: Option<&[String]>,
    home: u64,
) -> Vec<(u64, usize)> {
    segments
        .iter()
        .map(|&(_, end)| end)
        .chain((hashes.len() > segments.last().map_or(0, |&(_, end)| end)).then_some(hashes.len()))
        .filter_map(|end| {
            let hash = hashes.get(end.checked_sub(1)?)?;
            let mut identity = DefaultHasher::new();
            (home, hash).hash(&mut identity);
            // Keep global prefixes unchanged; only scopes already entered affect identity.
            let mut scoped = false;
            for (i, &(start, stop)) in segments.iter().enumerate() {
                if cacheable[i] && start < end {
                    if !scoped {
                        b"pic-local-prefix-v1".hash(&mut identity);
                        scoped = true;
                    }
                    let role = roles.map_or("chunk", |roles| roles[i].as_str());
                    (start, stop, stop == hashes.len(), role).hash(&mut identity);
                }
            }
            Some((identity.finish(), end))
        })
        .collect()
}

/// Capture history under the host's policy lock, before current-request placement.
pub fn known_history(
    policy: &DynamicCachePolicy,
    prefixes: &[(u64, usize)],
    hashes: &[u64],
) -> (Vec<u64>, Vec<u64>) {
    (
        prefixes
            .iter()
            .filter_map(|&(hash, _)| policy.knows_checkpoint(hash).then_some(hash))
            .collect(),
        hashes
            .iter()
            .copied()
            .filter(|&hash| policy.knows_pic(hash))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_history_excludes_overlapping_cold_stores() {
        let mut policy = DynamicCachePolicy::new(16, 1, None, 0.5);
        let (known_prefixes, known_pic) = known_history(&policy, &[], &[21]);
        let mut feedback = CacheFeedback {
            prefixes: vec![],
            known_prefixes,
            known_pic,
            segments: vec![(0, 2)],
            hashes: vec![21],
            resident: vec![false],
            remember_pic: true,
            pc_end: 0,
        };
        policy.remember_pic(&[21]);
        assert!(feedback.valid());
        assert_eq!(feedback.observe_validated(&mut policy), Some(0.5));
        assert_eq!(policy.p, 0.5);
        feedback.known_pic = known_history(&policy, &[], &[21]).1;
        feedback.observe_validated(&mut policy);
        assert!(policy.p < 0.5);
    }

    #[test]
    fn current_checkpoint_store_is_not_prior_history() {
        let mut policy = DynamicCachePolicy::new(16, 1, None, 0.5);
        let mut feedback = CacheFeedback {
            prefixes: vec![(11, 2)],
            known_prefixes: vec![],
            known_pic: vec![],
            segments: vec![(0, 2)],
            hashes: vec![21],
            resident: vec![true],
            remember_pic: false,
            pc_end: 0,
        };
        policy.remember_prefix(&[11]);
        assert_eq!(feedback.observe_validated(&mut policy), Some(0.5));
        assert_eq!(policy.p, 0.5);
        feedback.known_prefixes = known_history(&policy, &feedback.prefixes, &[21]).0;
        feedback.observe_validated(&mut policy);
        assert!(policy.p > 0.5);
    }

    #[test]
    fn checkpoint_identity_keeps_home_and_segment_boundaries() {
        let segments = [(0, 2)];
        let a = checkpoint_prefixes(&[11, 12, 13, 14], &segments, &[true], None, 1);
        let b = checkpoint_prefixes(&[11, 12, 13, 14], &segments, &[true], None, 2);
        assert_eq!(a.iter().map(|x| x.1).collect::<Vec<_>>(), vec![2, 4]);
        assert_ne!(a, b);
        assert_eq!(a, checkpoint_prefixes(&[11, 12, 13, 14], &segments, &[true], None, 1));
    }

    #[test]
    fn checkpoint_identity_shares_global_prefix_before_local_scopes() {
        let hashes = [11, 12, 13, 14, 15, 16];
        let segments = [(0, 2), (2, 4), (4, 6)];
        let global = checkpoint_prefixes(&hashes, &segments, &[false; 3], None, 1);
        for (actual, (_, end)) in global.iter().zip(&segments) {
            let mut native = DefaultHasher::new();
            (1_u64, &hashes[end - 1]).hash(&mut native);
            assert_eq!(*actual, (native.finish(), *end));
        }
        let local = checkpoint_prefixes(&hashes, &segments, &[false, true, false], None, 1);
        assert_eq!(local[0], global[0]);
        assert_ne!(local[1].0, global[1].0);
        assert_ne!(local[2].0, global[2].0);
        let future = checkpoint_prefixes(
            &hashes, &[(0, 2), (2, 5), (5, 6)], &[false, true, false], None, 1,
        );
        assert_eq!(local[0], future[0]);
        let roles = ["system".to_owned(), "chunk".to_owned(), "query".to_owned()];
        assert_eq!(local, checkpoint_prefixes(
            &hashes, &segments, &[false, true, false], Some(&roles), 1,
        ));
    }

    #[test]
    fn checkpoint_identity_distinguishes_local_extent_terminal_and_role() {
        let hashes = [11, 12, 13, 14, 15, 16];
        let shorter = checkpoint_prefixes(&hashes, &[(0, 2), (2, 6)], &[true, false], None, 1);
        let longer = checkpoint_prefixes(&hashes, &[(0, 3), (3, 6)], &[true, false], None, 1);
        assert_ne!(shorter.last(), longer.last());

        let terminal = checkpoint_prefixes(&hashes[..4], &[(0, 4)], &[true], None, 1);
        let followed = checkpoint_prefixes(&hashes, &[(0, 4), (4, 6)], &[true, false], None, 1);
        assert_ne!(terminal[0].0, followed[0].0);
        assert_eq!(
            checkpoint_prefixes(&hashes, &[(0, 4)], &[true], None, 1), followed,
            "an implicit global tail must not make the local object terminal"
        );
        let roles = ["system".to_owned()];
        let system = checkpoint_prefixes(&hashes[..4], &[(0, 4)], &[true], Some(&roles), 1);
        assert_ne!(terminal[0].0, system[0].0);
    }
}
