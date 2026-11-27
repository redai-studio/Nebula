//! FIFO decision only: home-aware cache sources, outstanding compute, and remote d = 0.01.

use std::collections::{BTreeSet, HashMap};
use std::sync::LazyLock;

use fastrand::Rng;

// Read once per frontend process; zero disables the cold-compute floor.
static MIN_COMPUTE_TOKENS: LazyLock<u64> = LazyLock::new(|| {
    std::env::var_os("PIC_DYNAMIC_SCHED_MIN_COMPUTE_TOKENS").map_or(1024, |value| {
        value
            .to_str()
            .and_then(|value| value.parse().ok())
            .expect("PIC_DYNAMIC_SCHED_MIN_COMPUTE_TOKENS must be a non-negative u64")
    })
});

/// All inputs are the immutable view captured before this request reserves work.
pub(super) fn plan(
    lengths: &[usize],
    workers: &[(u64, u64)],
    sources_for_home: impl FnMut(u64) -> Option<Vec<Option<u64>>>,
) -> Option<(u64, Vec<u64>, Vec<Option<u64>>)> {
    plan_with_rng(lengths, workers, sources_for_home, &mut Rng::new())
}

fn plan_with_rng(
    lengths: &[usize],
    workers: &[(u64, u64)],
    mut sources_for_home: impl FnMut(u64) -> Option<Vec<Option<u64>>>,
    rng: &mut Rng,
) -> Option<(u64, Vec<u64>, Vec<Option<u64>>)> {
    let mut best = None;
    let mut ties = 0;
    for &(home, _) in workers {
        // An unavailable home can still supply cached or cold scatter work.
        let Some(sources) = sources_for_home(home) else {
            continue;
        };
        assert_eq!(lengths.len(), sources.len());
        let mut cold: Vec<_> = (0..lengths.len())
            .filter(|&i| sources[i].is_none())
            .collect();
        cold.sort_by_key(|&i| (std::cmp::Reverse(lengths[i]), i));
        let (placement, score) = for_home(home, lengths, &sources, workers, &cold);
        match best
            .as_ref()
            .map(|(best_score, _, _, _)| score.cmp(best_score))
        {
            None | Some(std::cmp::Ordering::Less) => {
                best = Some((score, home, placement, sources));
                ties = 1;
            }
            Some(std::cmp::Ordering::Equal) => {
                ties += 1;
                if rng.usize(0..ties) == 0 {
                    best = Some((score, home, placement, sources));
                }
            }
            Some(std::cmp::Ordering::Greater) => {}
        }
    }
    best.map(|(_, home, placement, sources)| (home, placement, sources))
}

#[derive(Clone, Copy, Default)]
struct WorkerWork {
    cold_count: usize,
    compute: u128,
    transfer: u128,
}

impl WorkerWork {
    fn score(self, queued: u64) -> u128 {
        100 * if self.cold_count > 0 {
            u128::from(queued) + self.compute.max(u128::from(*MIN_COMPUTE_TOKENS))
        } else {
            0
        } + self.transfer
    }
}

fn for_home(
    home: u64,
    lengths: &[usize],
    sources: &[Option<u64>],
    workers: &[(u64, u64)],
    cold: &[usize],
) -> (Vec<u64>, u128) {
    let mut placement: Vec<_> = sources
        .iter()
        .map(|source| source.unwrap_or(home))
        .collect();
    let mut totals: HashMap<u64, WorkerWork> = HashMap::new();
    for (i, &worker) in placement.iter().enumerate() {
        let work = totals.entry(worker).or_default();
        if sources[i].is_none() {
            work.cold_count += 1;
            work.compute += lengths[i] as u128;
        }
        if worker != home {
            work.transfer += lengths[i] as u128;
        }
    }
    let mut work: Vec<_> = workers
        .iter()
        .map(|(w, _)| totals.get(w).copied().unwrap_or_default())
        .collect();
    let home_index = workers.iter().position(|&(w, _)| w == home).unwrap();
    let mut scores: BTreeSet<_> = workers
        .iter()
        .enumerate()
        .map(|(j, &(_, q))| (work[j].score(q), j))
        .collect();
    let mut score = scores.last().unwrap().0;
    let mut targets: BTreeSet<_> = workers
        .iter()
        .enumerate()
        .filter(|&(_, &(w, _))| w != home)
        .map(|(j, &(w, q))| (u128::from(q), w, j))
        .collect();
    for &i in cold {
        let Some(&(target_load, target, target_index)) = targets.first() else {
            break;
        };
        let target_queue = workers[target_index].1;
        #[cfg(test)]
        assert_eq!(
            (target_load, target),
            workers
                .iter()
                .enumerate()
                .filter(|&(_, &(w, _))| w != home)
                .map(|(j, &(w, q))| (u128::from(q) + work[j].compute, w))
                .min()
                .unwrap()
        );
        placement[i] = target;
        let mut from = work[home_index];
        let mut to = work[target_index];
        from.cold_count -= 1;
        from.compute -= lengths[i] as u128;
        to.cold_count += 1;
        to.compute += lengths[i] as u128;
        to.transfer += lengths[i] as u128;
        let from_score = from.score(workers[home_index].1);
        let to_score = to.score(target_queue);
        // Only these two workers change; at most three largest entries need inspection.
        let unchanged_max = scores
            .iter()
            .rev()
            .find(|&&(_, j)| j != home_index && j != target_index)
            .map_or(0, |&(value, _)| value);
        let trial = from_score.max(to_score).max(unchanged_max);
        #[cfg(test)]
        assert_eq!(
            trial,
            self::score(home, lengths, sources, workers, &placement)
        );
        if trial < score {
            scores.remove(&(work[home_index].score(workers[home_index].1), home_index));
            scores.remove(&(work[target_index].score(target_queue), target_index));
            scores.insert((from_score, home_index));
            scores.insert((to_score, target_index));
            work[home_index] = from;
            work[target_index] = to;
            score = trial;
            targets.remove(&(target_load, target, target_index));
            targets.insert((target_load + lengths[i] as u128, target, target_index));
        } else {
            placement[i] = home;
        }
    }
    (placement, score)
}

/// Scores are in hundredths of a token, so strict improvement needs no float epsilon.
#[cfg(test)]
fn score(
    home: u64,
    lengths: &[usize],
    sources: &[Option<u64>],
    workers: &[(u64, u64)],
    placement: &[u64],
) -> u128 {
    let mut totals: HashMap<u64, (bool, u128, u128)> = HashMap::new();
    for (i, &worker) in placement.iter().enumerate() {
        let (cold, compute, transfer) = totals.entry(worker).or_default();
        if sources[i].is_none() {
            *cold = true;
            *compute += lengths[i] as u128;
        }
        if worker != home {
            *transfer += lengths[i] as u128;
        }
    }
    workers
        .iter()
        .map(|&(w, q)| {
            let (cold, compute, transfer) = totals.get(&w).copied().unwrap_or_default();
            // ponytail: one compute floor per request/worker; batch-aware cost only if needed.
            100 * if cold {
                u128::from(q) + compute.max(u128::from(*MIN_COMPUTE_TOKENS))
            } else {
                0
            } + transfer
        })
        .max()
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Keep the original full-scan planner as an independent equivalence oracle.
    fn full_scan_for_home(
        home: u64,
        lengths: &[usize],
        sources: &[Option<u64>],
        workers: &[(u64, u64)],
        cold: &[usize],
    ) -> (Vec<u64>, u128) {
        let mut placement: Vec<_> = sources.iter().map(|s| s.unwrap_or(home)).collect();
        let mut best = score(home, lengths, sources, workers, &placement);
        let mut accepted: HashMap<u64, u128> = HashMap::new();
        for &i in cold {
            let Some(&(target, _)) = workers
                .iter()
                .filter(|&&(w, _)| w != home)
                .min_by_key(|&&(w, q)| (u128::from(q) + accepted.get(&w).copied().unwrap_or(0), w))
            else {
                break;
            };
            placement[i] = target;
            let trial = score(home, lengths, sources, workers, &placement);
            if trial < best {
                best = trial;
                *accepted.entry(target).or_default() += lengths[i] as u128;
            } else {
                placement[i] = home;
            }
        }
        (placement, best)
    }

    #[test]
    fn target_load_updates_preserve_worker_id_ties() {
        assert_eq!(
            for_home(
                0,
                &[4096, 4096, 4096],
                &[None, None, None],
                &[(0, 0), (9, 0), (3, 0)],
                &[0, 1, 2],
            ),
            (vec![3, 9, 0], 413696)
        );
    }

    #[test]
    fn incremental_matches_full_scan() {
        let mut rng = Rng::with_seed(20261102);
        let sizes = [0, 1, 2, 8, 32, 128];
        let boundary_lengths = [0, 1, 1023, 1024, 1025, 2048, usize::MAX];
        for case in 0..512 {
            let mut workers: Vec<_> = (0..rng.usize(1..=16))
                .map(|w| {
                    (
                        w as u64 * 7 + 3,
                        if case % 7 == 0 { 0 } else { rng.u64(0..=8192) },
                    )
                })
                .collect();
            rng.shuffle(&mut workers);
            let lengths: Vec<_> = (0..sizes[case % sizes.len()])
                .map(|_| boundary_lengths[rng.usize(0..boundary_lengths.len())])
                .collect();
            let sources: Vec<_> = lengths
                .iter()
                .map(|_| match case % 4 {
                    0 => None,
                    1 => Some(workers[rng.usize(0..workers.len())].0),
                    _ => rng.bool().then(|| workers[rng.usize(0..workers.len())].0),
                })
                .collect();
            let mut cold: Vec<_> = (0..lengths.len())
                .filter(|&i| sources[i].is_none())
                .collect();
            cold.sort_by_key(|&i| (std::cmp::Reverse(lengths[i]), i));
            for &(home, _) in &workers {
                assert_eq!(
                    for_home(home, &lengths, &sources, &workers, &cold),
                    full_scan_for_home(home, &lengths, &sources, &workers, &cold),
                    "case={case}, home={home}"
                );
            }
        }
    }

    #[test]
    fn min_compute_tokens_env_controls_scatter() {
        const PARAM: &str = "PIC_DYNAMIC_SCHED_MIN_COMPUTE_TOKENS";
        const EXPECTED: &str = "PIC_DYNAMIC_SCHED_FLOOR_TEST_SCORE";
        if let Ok(expected) = std::env::var(EXPECTED) {
            let result = for_home(0, &[700, 700], &[None, None], &[(0, 0), (1, 0)], &[0, 1]);
            assert_eq!(result.1, expected.parse::<u128>().unwrap());
            assert_eq!(
                result.0,
                if expected == "204800" {
                    vec![0, 0]
                } else {
                    vec![1, 0]
                }
            );
            assert_eq!(
                score(
                    0,
                    &[700, 700],
                    &[Some(1), Some(1)],
                    &[(0, 50), (1, 50)],
                    &[1, 1]
                ),
                1400
            );
            return;
        }
        // Separate processes keep environment changes out of parallel tests.
        for (value, expected) in [
            (None, Some("103100")),
            (Some("0"), Some("70700")),
            (Some("1024"), Some("103100")),
            (Some("2048"), Some("204800")),
            (Some("-1"), None),
            (Some("invalid"), None),
            (Some("18446744073709551616"), None),
        ] {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command
                .arg("min_compute_tokens_env_controls_scatter")
                .arg("--nocapture")
                .env_remove(PARAM)
                .env(EXPECTED, expected.unwrap_or("0"));
            if let Some(value) = value {
                command.env(PARAM, value);
            }
            let output = command.output().unwrap();
            assert_eq!(
                output.status.success(),
                expected.is_some(),
                "{PARAM}={value:?}: {}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            if expected.is_none() {
                assert!(
                    String::from_utf8_lossy(&output.stderr)
                        .contains("PIC_DYNAMIC_SCHED_MIN_COMPUTE_TOKENS must")
                );
            }
        }
    }

    #[test]
    fn cold_compute_floor_is_per_worker_and_suppresses_small_scatter() {
        let workers = [(0, 20), (1, 10)];
        for (lengths, sources, placement, expected) in [
            ([400, 400], [None, None], [1, 1], 104200),
            ([700, 700], [None, None], [1, 1], 142400),
            ([400, 400], [None, None], [0, 0], 104400),
            ([400, 400], [Some(1), Some(1)], [1, 1], 800),
        ] {
            assert_eq!(score(0, &lengths, &sources, &workers, &placement), expected);
        }
        assert_eq!(
            for_home(0, &[400, 400], &[None, None], &[(0, 0), (1, 0)], &[0, 1]),
            (vec![0, 0], 102400)
        );
    }

    #[test]
    fn worker_ready_sum_aggregates_cached_and_new_remote_segments() {
        // Q1=3000 + P1=6000 + .01*(4000+6000) = 9100, not max(Q+P, D).
        assert_eq!(
            score(
                0,
                &[4000, 6000],
                &[Some(1), None],
                &[(0, 20000), (1, 3000)],
                &[1, 1]
            ),
            910000
        );
    }

    #[test]
    fn cached_only_worker_omits_queue_and_local_transfer_is_zero() {
        assert_eq!(
            score(
                0,
                &[4, 4],
                &[Some(1), Some(0)],
                &[(0, 100), (1, 100)],
                &[1, 0]
            ),
            4
        );
    }

    #[test]
    fn cached_segments_sum_remote_tokens_without_prefill_compute() {
        let lengths = [6000, 3000];
        let sources = [Some(1), Some(1)];
        let workers = [(0, 9000), (1, 9000)];
        let placement = [1, 1];

        assert_eq!(score(0, &lengths, &sources, &workers, &placement), 9000);
        assert_eq!(score(1, &lengths, &sources, &workers, &placement), 0);
    }

    #[test]
    fn migrations_require_strict_improvement() {
        assert_eq!(
            for_home(0, &[10000], &[None], &[(0, 100), (1, 0)], &[0]),
            (vec![0], 1010000)
        );
    }

    #[test]
    fn rejected_trial_is_rolled_back_before_the_next_segment() {
        assert_eq!(
            for_home(
                0,
                &[2000000, 200000, 2000],
                &[Some(1), None, None],
                &[(0, 20000), (1, 0)],
                &[1, 2]
            ),
            (vec![1, 0, 1], 22000000)
        );
    }

    #[test]
    fn home_candidates_share_loads() {
        let workers = [(1, 0), (2, 0)];
        let lengths = [1000, 4000, 2000];
        let sources = [Some(1), None, None];
        assert_eq!(for_home(1, &lengths, &sources, &workers, &[1, 2]).1, 404000);
        assert_eq!(for_home(2, &lengths, &sources, &workers, &[1, 2]).1, 405000);
        assert_eq!(
            plan(&lengths, &workers, |_| Some(sources.to_vec())),
            Some((1, vec![1, 2, 1], sources.to_vec()))
        );
        assert_eq!(workers, [(1, 0), (2, 0)]);
    }

    #[test]
    fn tied_minimums_are_sampled_without_selecting_a_worse_home() {
        let workers = [(1, 0), (2, 0), (3, 0)];
        let mut rng = Rng::with_seed(7);
        let mut counts = [0; 3];
        for _ in 0..6000 {
            let (home, placement, _) = plan_with_rng(
                &[3],
                &workers,
                |home| Some(vec![Some(if home == 3 { 1 } else { home })]),
                &mut rng,
            )
            .unwrap();
            assert_eq!(placement, vec![home]);
            counts[(home - 1) as usize] += 1;
        }
        assert!((2500..3500).contains(&counts[0]));
        assert!((2500..3500).contains(&counts[1]));
        assert_eq!(counts[2], 0);
    }

    #[test]
    fn empty_and_single_worker_inputs() {
        assert_eq!(plan(&[], &[], |_| Some(Vec::new())), None);
        let (home, placement, _) = plan(&[], &[(9, 1), (0, 99)], |_| Some(Vec::new())).unwrap();
        assert!(matches!(home, 0 | 9));
        assert!(placement.is_empty());
        assert_eq!(
            plan(&[3, 2], &[(7, 5)], |_| Some(vec![Some(7), None])),
            Some((7, vec![7, 7], vec![Some(7), None]))
        );
    }
}
