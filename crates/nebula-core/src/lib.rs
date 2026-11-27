//! Nebula routing decisions and residency state, independent of the LLM pipeline.

pub mod directory;
pub mod dynamic_cache_policy;
mod dynamic_sched;
pub mod feedback;
pub mod policy;
pub mod protocol;
pub mod segments;
mod pruning;

impl policy::PicDir for directory::PicResidencyDirectory {
    fn holders_with_flags(&self, seg_token_hash: u64) -> std::collections::HashMap<u64, bool> {
        Self::holders_with_flags(self, seg_token_hash)
    }
}
