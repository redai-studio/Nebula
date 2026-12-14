#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace nebula::pic {

enum class MemoryType { DRAM = 0, VRAM = 1 };
struct Buffer {
    uintptr_t addr;
    size_t length;
    uint64_t device;
};
struct SubmitResult {
    uint64_t ticket;
    int post_status;
};

// Thread-confined after startup. All methods are C++ only: no Python objects,
// callbacks or GIL. Buffer owners must outlive this object and its transfers.
class NixlTransport {
public:
    NixlTransport(const std::string& library, const std::string& name,
                  const std::vector<std::pair<std::string, std::string>>& backend_params =
                      {{"split_batch_size", "1"}, {"num_threads", "8"}});
    ~NixlTransport();
    NixlTransport(const NixlTransport&) = delete;
    NixlTransport& operator=(const NixlTransport&) = delete;

    void register_memory(MemoryType type, const std::vector<Buffer>& buffers);
    std::string metadata();
    std::string load_remote_metadata(const std::string& metadata, bool connect = false);
    SubmitResult submit(const std::string& remote_agent,
                        MemoryType source_type, const std::vector<Buffer>& source,
                        MemoryType target_type, const std::vector<Buffer>& target,
                        const std::string& notification, bool read = false);
    // 0 = complete, 1 = in progress, negative = terminal SDK failure.
    int poll(uint64_t ticket);
    // Returns false until poll has observed terminal and SDK releases safely.
    bool release(uint64_t ticket);
    std::vector<std::pair<std::string, std::string>> notifications();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace nebula::pic
