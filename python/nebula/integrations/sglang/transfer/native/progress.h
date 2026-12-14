#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

void* nb_hit_create(const char* sdk_lib, const char* socket_path, const char* recipe_json);
void nb_hit_destroy(void* runtime);
const char* nb_hit_error(void* runtime);
int nb_hit_register_memory(void* runtime, int memory_type, const uint64_t* ptrs,
    const uint64_t* lengths, const uint64_t* devices, uint32_t count);
// kind: device KV=0, device state=1, host KV=2, host state=3.
// stride is bytes between token/state slots; span is bytes copied per slot.
int nb_hit_geometry(void* runtime, int kind, const uint64_t* bases,
    const uint64_t* strides, const uint64_t* spans, const uint64_t* devices, uint32_t count);
// Existing server pic_scatter_timeout_s converted to ns, configured before start.
int nb_hit_set_timeout(void* runtime, uint64_t timeout_ns);
int nb_hit_start(void* runtime);
int nb_hit_peer_scratch(void* runtime, uint64_t dst, uint32_t gpu, uint32_t count, uint32_t width);
int nb_hit_prime_peer(void* runtime, const char* metadata, uint32_t gpu,
    const uint64_t* guards, uint32_t count);
// Seven cumulative/read-only counters: accepted PREPARE, committed hit, remote
// write job, local claim, terminal success, terminal failure, active lease.
int nb_hit_stats(void* runtime, uint64_t* counters7);
uint64_t nb_hit_publish(void* runtime, const uint8_t* key16, uint64_t entry_identity,
    const int32_t* tokens, uint32_t token_count, const int64_t* kv_indices,
    uint32_t index_count, int64_t state_index, int tier, uint64_t cuda_event);
// Scheduler-owned WRITE. Nonzero means the queue accepted the job; keep
// source slots pinned until poll returns 1 (done) or -1 (failed).
uint64_t nb_hit_post_kv(void*, const uint8_t*, const int32_t*, uint32_t, const uint8_t*, uint32_t);
int nb_hit_poll_kv(void*, uint64_t);
uint64_t nb_hit_pin_count(void* runtime, const uint8_t* key16, uint64_t generation);
// Export only effective pin counts > 0 as (identity, generation, count).
// On insufficient capacity: -1, *count=required, triples untouched.
int nb_hit_pin_snapshot(void* runtime, uint64_t* triples, uint32_t capacity, uint32_t* count);
int nb_hit_retire(void* runtime, const uint8_t* key16, uint64_t generation);
uint64_t nb_hit_clock_next(void* runtime);
int nb_hit_clock_seed(void* runtime, uint64_t next_sequence);
// Aliases for the SGLang global access-clock hook.
uint64_t nb_hit_clock(void* runtime);
int nb_hit_initialize_clock(void* runtime, double next_sequence);
int nb_hit_has_events(void* runtime);
uint32_t nb_hit_drain_touches(void* runtime, uint64_t* triples, uint32_t maximum);
int nb_hit_ack_touches(void* runtime, uint64_t through_sequence);
uint32_t nb_hit_drain_released(void* runtime, uint64_t* identities, uint32_t maximum);
int nb_hit_clear(void* runtime);
uint32_t nb_hit_drain_local(void* runtime, uint64_t* triples, uint32_t maximum);
// Atomically transfer a live committed local claim to the sole pool owner.
// Returns entry identity once; zero means cancelled/expired/already consumed.
uint64_t nb_hit_take_local(void* runtime, uint64_t lease);

#ifdef __cplusplus
}
#endif
