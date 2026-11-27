// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Position-independent token segmentation shared by frontend adapters.

pub const PIC_OPEN: &str = "<pic>";
pub const PIC_CLOSE: &str = "</pic>";

/// xxh3-64 hash of a segment's TOKEN IDS (little-endian bytes of each u32).
/// Feeds the scatter router's directory key (`seg_token_hash` in the engine's
/// PICache scatter metadata). Same hasher Dynamo uses for its per-block content
/// hash (`LocalBlockHash`, kv-router `protocols.rs`), so PIC routes by tokens
/// exactly as Dynamo does — position-independent (hash of the segment's own
/// tokens only).
pub fn pic_seg_token_hash(ids: &[u32]) -> u64 {
    let mut bytes = Vec::with_capacity(ids.len() * 4);
    for &t in ids {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    xxhash_rust::xxh3::xxh3_64(&bytes)
}

/// Flat application markup; the tags themselves are never tokenized.
pub fn prompt_segments(mut prompt: &str) -> Result<Vec<(&str, bool)>, &'static str> {
    let mut parts = Vec::new();
    while !prompt.is_empty() {
        let (regular, rest) = match prompt.split_once(PIC_OPEN) {
            Some((regular, rest)) => (regular, Some(rest)),
            None => (prompt, None),
        };
        if regular.contains(PIC_CLOSE) {
            return Err("PIC closing tag has no opening tag");
        }
        if !regular.is_empty() {
            parts.push((regular, false));
        }
        let Some(rest) = rest else { break };
        let Some((local, tail)) = rest.split_once(PIC_CLOSE) else {
            return Err("PIC tags must be balanced");
        };
        if local.contains(PIC_OPEN) {
            return Err("PIC tags cannot nest");
        }
        if !local.is_empty() {
            parts.push((local, true));
        }
        prompt = tail;
    }
    Ok(parts)
}

pub fn assemble_segments<'a>(
    encodings: impl IntoIterator<Item = (&'a [u32], bool)>,
) -> (Vec<u32>, serde_json::Value) {
    let mut ids = Vec::new();
    let mut segments = Vec::new();
    let mut hashes = Vec::new();
    let mut cacheable = Vec::new();
    for (seg_ids, local) in encodings {
        if seg_ids.is_empty() {
            continue;
        }
        let start = ids.len();
        ids.extend_from_slice(seg_ids);
        segments.push((start, ids.len()));
        hashes.push(pic_seg_token_hash(seg_ids));
        cacheable.push(local);
    }
    let mut roles: Vec<_> = cacheable.iter().map(|&local| if local { "chunk" } else { "global" }).collect();
    if cacheable.first() == Some(&false) { roles[0] = "system"; }
    if cacheable.last() == Some(&false) { *roles.last_mut().unwrap() = "query"; }
    (
        ids,
        serde_json::json!({
            "pic_segments": segments,
            "pic_segment_cacheable": cacheable,
            "pic_segment_roles": roles,
            "seg_token_hashes": hashes,
        }),
    )
}

#[cfg(test)]
mod pic_tests {
    use super::*;
    use xxhash_rust::xxh3::xxh3_64;
    #[test]
    fn seg_token_hash_is_xxh3_over_le_token_bytes() {
        // Self-consistent: the emitted seg_token_hash must equal xxh3_64 over the
        // little-endian bytes of the segment's u32 token ids (no hand-coded hex).
        let ids: [u32; 4] = [1, 2, 65_535, 100_000];
        let mut bytes = Vec::new();
        for &t in &ids {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        assert_eq!(pic_seg_token_hash(&ids), xxh3_64(&bytes));
        // Empty segment hashes the empty byte string (position-independent).
        assert_eq!(pic_seg_token_hash(&[]), xxh3_64(&[]));
        // Distinct token slices produce distinct keys.
        assert_ne!(
            pic_seg_token_hash(&[1, 2, 3]),
            pic_seg_token_hash(&[3, 2, 1])
        );
    }

    #[test]
    fn application_marks_only_local_text_for_pic() {
        assert_eq!(prompt_segments("sys<pic>own</pic>padding<pic>other</pic>query").unwrap(),
            [("sys", false), ("own", true), ("padding", false), ("other", true), ("query", false)]);
        assert_eq!(prompt_segments("<pic>a</pic><pic>b</pic>").unwrap(), [("a", true), ("b", true)]);
        assert!(prompt_segments("<pic></pic>").unwrap().is_empty());
        for malformed in ["<pic>missing close", "stray</pic>", "<pic>a<pic>b</pic></pic>"] {
            assert!(prompt_segments(malformed).is_err());
        }
        let (ids, meta) = assemble_segments([(&[1,2][..], false), (&[3][..], true),
            (&[][..], true), (&[4,5][..], false), (&[6][..], true)]);
        assert_eq!(ids, [1,2,3,4,5,6]);
        assert_eq!(meta["pic_segments"], serde_json::json!([[0,2],[2,3],[3,5],[5,6]]));
        assert_eq!(meta["pic_segment_cacheable"], serde_json::json!([false,true,false,true]));
        assert_eq!(meta["pic_segment_roles"], serde_json::json!(["system","chunk","global","chunk"]));
        assert_eq!(meta["seg_token_hashes"][1], serde_json::json!(pic_seg_token_hash(&[3])));
        let (_, meta) = assemble_segments([(&[1][..], false)]);
        assert_eq!(meta["pic_segment_roles"], serde_json::json!(["query"]));
    }
}
