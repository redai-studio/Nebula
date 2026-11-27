// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PIC wire metadata and fan-out construction, independent of the host pipeline.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::{directory::PicDirectoryMode, policy::Assignment};

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct PicLoadMeta {
    pub router_connection_id: u64,
    pub generation: u64,
    pub reservation_id: u64,
    pub closed_frontier: u64,
}

pub fn pic_scatter_handle_leaf(namespace: &str) -> String {
    format!("pic_scatter_handle_{namespace}")
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PicComputeDone {
    pub version: u64,
    pub op: String,
    pub model: String,
    pub namespace: String,
    pub router_connection_id: u64,
    pub generation: u64,
    pub reservation_id: u64,
    pub worker_instance_id: u64,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct PicWorkCloseAck {
    pub success: bool,
    pub status: String,
    pub completion: Option<serde_json::Value>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PicLoadAck {
    pub success: bool,
    pub status: String,
    pub closed_frontier: u64,
}

/// Fan out local PIC spans, preserving their original indices in the full prompt.
/// Global spans stay at the combine home; reservations use the compact local order.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn plan_fanout(
    full_token_ids: &[u32],
    segments: &[(usize, usize)],
    seg_token_hashes: &[u64],
    segment_indices: &[usize],
    segment_roles: Option<&[String]>,
    assignment: &Assignment,
    router_connection_id: u64,
    mut next_room: impl FnMut() -> u64,
) -> (Vec<(Vec<u32>, serde_json::Value)>, Vec<serde_json::Value>) {
    // This shared origin bounds only home-takeover fences. Workers apply their
    // existing scatter timeout; normal scatter/DMA deadlines are unchanged.
    let home_takeover_issued_unix_ms = u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis(),
    )
    .unwrap_or(u64::MAX);
    let home = assignment.home;
    let k = assignment.per_seg_holder.len();
    let mut subs = Vec::with_capacity(k);
    let mut pic_combine = Vec::new();
    for i in 0..k {
        let segment_index = segment_indices[i];
        let (start, end) = segments[i];
        let seg_tokens = full_token_ids[start..end].to_vec();
        let holder = assignment.per_seg_holder[i];
        let is_local = holder == home;
        let room = next_room();
        let mut extra_args = serde_json::json!({
            "pic_scatter_single_seg": true,
            "pic_scatter_meta": {
                "scatter_room": room,
                "seg_index": segment_index,
                "is_local": is_local,
                "seg_token_hash": seg_token_hashes[i],
                "home_takeover_issued_unix_ms": home_takeover_issued_unix_ms,
                "combine_instance_id": home,
            },
        });
        if let Some(roles) = segment_roles {
            extra_args["pic_scatter_meta"]["segment_role"] = serde_json::json!(roles[segment_index]);
        }
        if let Some(reservation_id) = assignment.source_reservation_ids[i] {
            extra_args["pic_load_meta"] = serde_json::to_value(PicLoadMeta {
                router_connection_id,
                generation: assignment.generation,
                reservation_id,
                closed_frontier: assignment.closed_frontier,
            })
            .expect("PIC load metadata is serializable");
        }
        let source_load_meta = extra_args.get("pic_load_meta").cloned();
        subs.push((seg_tokens, extra_args));
        let mut combine_item = serde_json::json!({
            "seg_index": segment_index,
            "seg_token_hash": seg_token_hashes[i],
            "home_takeover_issued_unix_ms": home_takeover_issued_unix_ms,
            "worker_instance_id": holder,
            "combine_instance_id": home,
            "room": room,
            "is_local": is_local,
        });
        if let Some(meta) = source_load_meta {
            combine_item["source_load_meta"] = meta;
        }
        pic_combine.push(combine_item);
    }
    (subs, pic_combine)
}

#[allow(clippy::too_many_arguments)]
pub fn directory_trace_payload(
    router_connection_id: u64,
    mode: PicDirectoryMode,
    assignment: &Assignment,
    seg_hashes: &[u64],
    seg_lens: &[usize],
    workers: &[u64],
    directory_holders: &[Vec<u64>],
    worker_reserved_tokens: &[(u64, u64)],
    pic_combine: &[serde_json::Value],
    decision_unix_ms: u64,
) -> serde_json::Value {
    let segments: Vec<_> = seg_hashes
        .iter()
        .enumerate()
        .map(|(i, &seg_token_hash)| {
            let room = pic_combine[i]["room"]
                .as_u64()
                .expect("plan_fanout room is a u64");
            serde_json::json!({
                "seg_index": pic_combine[i]["seg_index"],
                "seg_token_hash": seg_token_hash,
                "token_len": seg_lens[i],
                "holder": assignment.per_seg_holder[i],
                "source_reservation_id": assignment.source_reservation_ids[i],
                "directory_holders": directory_holders[i],
                "room": room,
            })
        })
        .collect();
    let worker_reserved_tokens: Vec<_> = worker_reserved_tokens
        .iter()
        .map(|&(worker, reserved_tokens)| {
            serde_json::json!({"worker": worker, "reserved_tokens": reserved_tokens})
        })
        .collect();
    serde_json::json!({
        "router_connection_id": router_connection_id,
        "mode": mode.to_string(),
        "generation": assignment.generation,
        "home_reservation_id": assignment.home_reservation_id,
        "home": assignment.home,
        "decision_unix_ms": decision_unix_ms,
        "eligible_workers": workers,
        "worker_reserved_tokens": worker_reserved_tokens,
        "segments": segments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        directory::PicResidencyDirectory,
        policy::{PicPolicy, PicRouteState, assign_with_reservations},
    };

    #[test]
    fn transfer_locality_fanout_reuses_remote_hit() {
        let dir = PicResidencyDirectory::new();
        let now = tokio::time::Instant::now();
        dir.apply_optimistic(0xAA, 7, now);
        dir.apply_optimistic(0xBB, 8, now);
        let mut state = PicRouteState::new();
        let assignment = assign_with_reservations(
            PicPolicy::TransferLocality,
            &[0xAA, 0xBB],
            &[100, 10],
            &[7, 8],
            &dir,
            &mut state,
            5,
        );
        assert_eq!(assignment.home, 7);
        assert_eq!(assignment.per_seg_holder, [7, 8]);
        assert_eq!(assignment.source_reservation_ids, [None, None]);
        assert_eq!(state.load(7), 5);
        assert_eq!(state.load(8), 0);
        let (subs, combine) = plan_fanout(
            &[1; 115],
            &[(0, 100), (100, 110)],
            &[0xAA, 0xBB],
            &[0, 1],
            None,
            &assignment,
            41,
            || 1000,
        );
        assert_eq!(subs[1].1["pic_scatter_meta"]["is_local"], false);
        assert_eq!(subs[1].1["pic_scatter_meta"]["combine_instance_id"], 7);
        assert_eq!(combine[1]["worker_instance_id"], 8);
        assert_eq!(combine[1]["combine_instance_id"], 7);
        assert_eq!(combine[1]["is_local"], false);
        assert!(subs[1].1.get("pic_load_meta").is_none());
    }

    #[test]
    fn fanout_plan_produces_subs_and_pic_combine() {
        // token_ids [10,11,12,13,14,15]; segs: [0,2)=seg0, [2,4)=seg1, [4,6)=Q.
        let full = vec![10u32, 11, 12, 13, 14, 15];
        let segments = vec![(0usize, 2usize), (2, 4), (4, 6)];
        let seg_hashes = vec![0xAAu64, 0xBB, 0xCC];
        // Scatter the first k = 2. holder[0]=home (local), holder[1]=7 (remote).
        let assignment = Assignment {
            per_seg_holder: vec![5, 7],
            home: 5,
            source_reservation_ids: vec![None, None],
            home_reservation_id: None,
            generation: 0,
            closed_frontier: 0,
        };
        // Deterministic rooms: 1000, 1001, ...
        let mut counter = 1000u64;
        let (subs, pic_combine) = plan_fanout(
            &full,
            &segments[..2],
            &seg_hashes[..2],
            &[0, 1],
            None,
            &assignment,
            41,
            || {
                let r = counter;
                counter += 1;
                r
            },
        );

        // Exactly 2 scatter sub-requests (the query seg is NOT scattered).
        assert_eq!(subs.len(), 2, "3 segs -> scatter exactly 2");

        // Seg 0: local, tokens [10,11], room 1000.
        let (t0, e0) = &subs[0];
        assert_eq!(t0, &vec![10, 11]);
        assert_eq!(e0["pic_scatter_single_seg"], serde_json::json!(true));
        let m0 = &e0["pic_scatter_meta"];
        assert_eq!(m0["scatter_room"], serde_json::json!(1000));
        assert_eq!(m0["seg_index"], serde_json::json!(0));
        assert_eq!(m0["is_local"], serde_json::json!(true));
        assert_eq!(m0["seg_token_hash"], serde_json::json!(0xAAu64));
        assert!(m0.get("segment_role").is_none());

        // Seg 1: remote, tokens [12,13], room 1001.
        let (t1, e1) = &subs[1];
        assert_eq!(t1, &vec![12, 13]);
        let m1 = &e1["pic_scatter_meta"];
        assert_eq!(m1["scatter_room"], serde_json::json!(1001));
        assert_eq!(m1["seg_index"], serde_json::json!(1));
        assert_eq!(m1["is_local"], serde_json::json!(false));
        assert_eq!(m1["seg_token_hash"], serde_json::json!(0xBBu64));

        assert_eq!(m0["combine_instance_id"], serde_json::json!(5u64));
        assert_eq!(m1["combine_instance_id"], serde_json::json!(5u64));

        // Both legs are candidates until admission. The local entry lets
        // SGLang own its exact (room, seg) cache claim without a NIXL handle.
        assert_eq!(pic_combine.len(), 2);
        let issued = m0["home_takeover_issued_unix_ms"].as_u64().unwrap();
        assert!(issued > 0);
        for (sub, item) in subs.iter().zip(&pic_combine) {
            assert_eq!(sub.1["pic_scatter_meta"]["home_takeover_issued_unix_ms"], issued);
            assert_eq!(item["home_takeover_issued_unix_ms"], issued);
            assert_eq!(item["seg_token_hash"], sub.1["pic_scatter_meta"]["seg_token_hash"]);
        }
        let c0 = &pic_combine[0];
        assert_eq!(c0["seg_index"], serde_json::json!(0));
        assert_eq!(c0["worker_instance_id"], serde_json::json!(5u64));
        assert_eq!(c0["combine_instance_id"], serde_json::json!(5u64));
        assert_eq!(c0["room"], serde_json::json!(1000));
        assert_eq!(c0["is_local"], serde_json::json!(true));
        let c1 = &pic_combine[1];
        assert_eq!(c1["seg_index"], serde_json::json!(1));
        assert_eq!(c1["worker_instance_id"], serde_json::json!(7u64));
        assert_eq!(c1["combine_instance_id"], serde_json::json!(5u64));
        assert_eq!(c1["room"], serde_json::json!(1001));
        assert_eq!(c1["is_local"], serde_json::json!(false));
    }

    #[test]
    fn local_fanout_preserves_indices_around_global_spans() {
        let assignment = Assignment { per_seg_holder: vec![5,7], home: 5,
            source_reservation_ids: vec![None,None], home_reservation_id: None,
            generation: 0, closed_frontier: 0 };
        let roles = ["system", "global", "global", "chunk", "query"].map(String::from);
        let (subs, combine) = plan_fanout(
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], &[(0, 2), (6, 8)], &[11, 22],
            &[0, 3], Some(&roles), &assignment, 41, || 1000,
        );
        assert_eq!(subs[0].0, [0, 1]);
        assert_eq!(subs[1].0, [6, 7]);
        assert_eq!(subs[0].1["pic_scatter_meta"]["seg_index"], 0);
        assert_eq!(subs[1].1["pic_scatter_meta"]["seg_index"], 3);
        assert_eq!(subs[0].1["pic_scatter_meta"]["segment_role"], "system");
        assert_eq!(subs[1].1["pic_scatter_meta"]["segment_role"], "chunk");
        assert_eq!(combine[0]["seg_index"], 0);
        assert_eq!(combine[1]["seg_index"], 3);
    }

    #[test]
    fn fanout_metadata_only_on_reserved_miss() {
        let assignment = Assignment {
            per_seg_holder: vec![5, 7],
            home: 5,
            source_reservation_ids: vec![None, Some(77)],
            home_reservation_id: Some(78),
            generation: 9,
            closed_frontier: 4,
        };
        let (subs, combine) = plan_fanout(
            &[10, 11, 12, 13],
            &[(0, 2), (2, 4)],
            &[0xAA, 0xBB],
            &[0, 1],
            None,
            &assignment,
            41,
            || 1000,
        );

        assert!(subs[0].1.get("pic_load_meta").is_none());
        assert!(combine[0].get("source_load_meta").is_none());
        assert_eq!(combine[1]["source_load_meta"], subs[1].1["pic_load_meta"]);
        assert_eq!(
            subs[1].1["pic_load_meta"],
            serde_json::json!({
                "router_connection_id": 41,
                "generation": 9,
                "reservation_id": 77,
                "closed_frontier": 4,
            })
        );
    }

    #[test]
    fn directory_trace_preserves_assignment_observations_and_rooms() {
        let max = u64::MAX;
        let assignment = Assignment {
            per_seg_holder: vec![5, 7],
            home: 5,
            source_reservation_ids: vec![None, Some(max - 2)],
            home_reservation_id: Some(max - 1),
            generation: max - 3,
            closed_frontier: 4,
        };
        let pic_combine = vec![
            serde_json::json!({"seg_index": 0, "room": max, "worker_instance_id": 5}),
            serde_json::json!({"seg_index": 1, "room": 1001, "worker_instance_id": 7}),
        ];

        let payload = directory_trace_payload(
            max - 4,
            PicDirectoryMode::Hybrid,
            &assignment,
            &[0xAA, 0xBB],
            &[2, 3],
            &[5, 7],
            &[vec![5, 9], vec![]],
            &[(5, 11), (7, 3)],
            &pic_combine,
            1_999_999_999_999,
        );

        assert_eq!(
            payload,
            serde_json::json!({
                "router_connection_id": max - 4,
                "mode": "hybrid",
                "generation": max - 3,
                "home_reservation_id": max - 1,
                "home": 5,
                "decision_unix_ms": 1_999_999_999_999u64,
                "eligible_workers": [5, 7],
                "worker_reserved_tokens": [
                    {"worker": 5, "reserved_tokens": 11},
                    {"worker": 7, "reserved_tokens": 3},
                ],
                "segments": [
                    {
                        "seg_index": 0,
                        "seg_token_hash": 0xAA,
                        "token_len": 2,
                        "holder": 5,
                        "source_reservation_id": null,
                        "directory_holders": [5, 9],
                        "room": max,
                    },
                    {
                        "seg_index": 1,
                        "seg_token_hash": 0xBB,
                        "token_len": 3,
                        "holder": 7,
                        "source_reservation_id": max - 2,
                        "directory_holders": [],
                        "room": 1001,
                    },
                ],
            })
        );
        assert_eq!(payload["segments"][0]["room"].as_u64(), Some(max));
        assert_eq!(
            payload["segments"][1]["source_reservation_id"].as_u64(),
            Some(max - 2)
        );
    }
}
