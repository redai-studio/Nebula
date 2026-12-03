#include "nixl_transport.h"
#include <cassert>
#include <chrono>
#include <iostream>
#include <thread>
#include <stdexcept>
#include <string>
#include <vector>
using namespace nebula::pic;
int main(int argc, char** argv) {
    assert(argc == 2);
    char src[] = "native-transfer";
    char dst[sizeof(src)] = {};
    NixlTransport source(argv[1], "pic-source");
    NixlTransport target(argv[1], "existing-target");
    source.register_memory(MemoryType::DRAM, {{reinterpret_cast<uintptr_t>(src), sizeof(src), 0}});
    target.register_memory(MemoryType::DRAM, {{reinterpret_cast<uintptr_t>(dst), sizeof(dst), 0}});
    auto peer = source.load_remote_metadata(target.metadata());
    auto sent = source.submit(peer, MemoryType::DRAM,
        {{reinterpret_cast<uintptr_t>(src), sizeof(src), 0}}, MemoryType::DRAM,
        {{reinterpret_cast<uintptr_t>(dst), sizeof(dst), 0}}, "7|2|kv");
    assert(sent.ticket != 0 && sent.post_status >= 0);
    // Pending DMA must retain its source registration and cannot be released.
    assert(!source.release(sent.ticket));
    int state = 1;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (state == 1 && std::chrono::steady_clock::now() < deadline) {
        state = source.poll(sent.ticket);
        std::this_thread::yield();
    }
    if (state != 0) std::cerr << "transfer terminal state=" << state << " post=" << sent.post_status << "\n";
    assert(state == 0);
    assert(std::string(dst) == "native-transfer");
    assert(source.release(sent.ticket));
    bool seen = false;
    deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!seen && std::chrono::steady_clock::now() < deadline) {
        for (const auto& item : target.notifications())
            if (item.first == "pic-source" && item.second == "7|2|kv") seen = true;
        std::this_thread::yield();
    }
    assert(seen);
    bool rejected = false;
    try { source.submit(peer, MemoryType::DRAM, {{1,2,0}}, MemoryType::DRAM, {{3,1,0}}, ""); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    // Test DSO injects a negative post status followed by IN_PROG, then DONE.
    if (std::string(argv[1]).find("fake") != std::string::npos) {
        auto failed = source.submit(peer, MemoryType::DRAM,
            {{reinterpret_cast<uintptr_t>(src), sizeof(src), 0}}, MemoryType::DRAM,
            {{reinterpret_cast<uintptr_t>(dst), sizeof(dst), 0}}, "post-error");
        assert(failed.post_status < 0);
        assert(!source.release(failed.ticket));
        assert(source.poll(failed.ticket) == 1);
        assert(source.poll(failed.ticket) == 0);
        assert(source.release(failed.ticket));
    }
    dst[0] = 0;
    {
        NixlTransport draining(argv[1], "draining-source");
        draining.register_memory(MemoryType::DRAM, {{reinterpret_cast<uintptr_t>(src), sizeof(src), 0}});
        auto dest = draining.load_remote_metadata(target.metadata());
        draining.submit(dest, MemoryType::DRAM,
            {{reinterpret_cast<uintptr_t>(src), sizeof(src), 0}}, MemoryType::DRAM,
            {{reinterpret_cast<uintptr_t>(dst), sizeof(dst), 0}}, "");
    }
    assert(std::string(dst) == "native-transfer");
}
