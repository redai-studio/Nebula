#include "nixl_transport.h"
#include "vendor/nixl_capi.h"

#include <cstdlib>
#include <dlfcn.h>
#include <limits>
#include <map>
#include <stdexcept>
#include <thread>

namespace nebula::pic {
namespace {
void check(int status, const char* operation) {
    if (status != NIXL_CAPI_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": NIXL status " + std::to_string(status));
}
void validate(const std::vector<Buffer>& buffers) {
    if (buffers.empty()) throw std::invalid_argument("empty transfer buffer list");
    for (const auto& b : buffers)
        if (!b.addr || !b.length || b.length > std::numeric_limits<uintptr_t>::max() - b.addr)
            throw std::invalid_argument("invalid buffer range");
}
size_t total(const std::vector<Buffer>& buffers) {
    size_t result = 0;
    for (const auto& b : buffers) {
        if (b.length > std::numeric_limits<size_t>::max() - result)
            throw std::invalid_argument("transfer byte count overflow");
        result += b.length;
    }
    return result;
}
#define NIXL_FUNCTIONS(X) \
 X(create_configured_agent) X(destroy_agent) X(create_params) X(params_add) \
 X(destroy_params) X(create_backend) X(destroy_backend) X(create_reg_dlist) \
 X(reg_dlist_add_desc) X(register_mem) X(deregister_mem) X(destroy_reg_dlist) \
 X(get_local_md) X(load_remote_md) X(create_xfer_dlist) X(xfer_dlist_add_desc) \
 X(destroy_xfer_dlist) X(create_opt_args) X(opt_args_set_notif_msg) \
 X(opt_args_set_has_notif) X(destroy_opt_args) X(create_xfer_req) X(post_xfer_req) \
 X(get_xfer_status) X(release_xfer_req) X(destroy_xfer_req) X(create_notif_map) \
 X(get_notifs) X(notif_map_size) X(notif_map_get_agent_at) \
 X(notif_map_get_notifs_size) X(notif_map_get_notif) X(destroy_notif_map)
struct Api {
    void* library;
#define FIELD(name) decltype(&nixl_capi_##name) name = nullptr;
    NIXL_FUNCTIONS(FIELD)
#undef FIELD
    explicit Api(const std::string& path) : library(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {
        if (!library) throw std::runtime_error(std::string("load NIXL C API: ") + dlerror());
        try {
#define LOAD(name) name = reinterpret_cast<decltype(name)>(dlsym(library, "nixl_capi_" #name)); \
            if (!name) throw std::runtime_error("missing NIXL C API symbol: " #name);
            NIXL_FUNCTIONS(LOAD)
#undef LOAD
        } catch (...) { dlclose(library); throw; }
    }
    ~Api() { dlclose(library); }
};
}

struct NixlTransport::Impl {
    Api api;
    nixl_capi_agent_t agent = nullptr;
    nixl_capi_backend_t backend = nullptr;
    std::vector<nixl_capi_reg_dlist_t> registrations;
    struct Request { nixl_capi_xfer_req_t handle; int state = NIXL_CAPI_IN_PROG; };
    std::map<uint64_t, Request> requests;
    uint64_t next_ticket = 1;

    Impl(const std::string& library, const std::string& name,
         const std::vector<std::pair<std::string, std::string>>& params) : api(library) {
        nixl_capi_params_t config = nullptr;
        try {
            nixl_capi_agent_config_t options{};
            options.enable_prog_thread = true;
            options.thread_sync = NIXL_CAPI_THREAD_SYNC_STRICT;
            options.pthr_delay_us = 0;
            options.lthr_delay_us = 100000;
            check(api.create_configured_agent(name.c_str(), &options, &agent), "create agent");
            check(api.create_params(&config), "create backend parameters");
            for (const auto& param : params)
                check(api.params_add(config, param.first.c_str(), param.second.c_str()), "set backend parameter");
            check(api.create_backend(agent, "UCX", config, &backend), "create UCX backend");
            api.destroy_params(config);
        } catch (...) {
            if (config) api.destroy_params(config);
            if (backend) api.destroy_backend(backend);
            if (agent) api.destroy_agent(agent);
            throw;
        }
    }
    ~Impl() {
        // A timeout does not establish DMA quiescence. Preserve registration
        // and agent ownership until all requests have actually released.
        while (!requests.empty()) {
            for (auto it = requests.begin(); it != requests.end();) {
                auto& req = it->second;
                req.state = api.get_xfer_status(agent, req.handle);
                if (req.state != NIXL_CAPI_IN_PROG &&
                    api.release_xfer_req(agent, req.handle) == NIXL_CAPI_SUCCESS) {
                    api.destroy_xfer_req(req.handle);
                    it = requests.erase(it);
                } else ++it;
            }
            if (!requests.empty()) std::this_thread::yield();
        }
        for (auto reg : registrations) {
            api.deregister_mem(agent, reg, nullptr);
            api.destroy_reg_dlist(reg);
        }
        if (backend) api.destroy_backend(backend);
        if (agent) api.destroy_agent(agent);
    }
    nixl_capi_xfer_dlist_t dlist(MemoryType type, const std::vector<Buffer>& buffers) {
        nixl_capi_xfer_dlist_t result = nullptr;
        check(api.create_xfer_dlist(static_cast<nixl_capi_mem_type_t>(type), &result), "create transfer descriptors");
        try {
            for (const auto& b : buffers)
                check(api.xfer_dlist_add_desc(result, b.addr, b.length, b.device), "add transfer descriptor");
        } catch (...) { api.destroy_xfer_dlist(result); throw; }
        return result;
    }
};

NixlTransport::NixlTransport(const std::string& library, const std::string& name,
    const std::vector<std::pair<std::string, std::string>>& params)
    : impl_(new Impl(library, name, params)) {}
NixlTransport::~NixlTransport() = default;

void NixlTransport::register_memory(MemoryType type, const std::vector<Buffer>& buffers) {
    validate(buffers);
    auto& p = *impl_;
    nixl_capi_reg_dlist_t reg = nullptr;
    check(p.api.create_reg_dlist(static_cast<nixl_capi_mem_type_t>(type), &reg), "create registration descriptors");
    try {
        for (const auto& b : buffers)
            check(p.api.reg_dlist_add_desc(reg, b.addr, b.length, b.device, nullptr, 0), "add registration descriptor");
        // Record ownership before registration can produce a live SDK resource.
        p.registrations.push_back(reg);
        auto status = p.api.register_mem(p.agent, reg, nullptr);
        if (status != NIXL_CAPI_SUCCESS) {
            p.api.deregister_mem(p.agent, reg, nullptr);
            p.registrations.pop_back();
            check(status, "register memory");
        }
    } catch (...) { p.api.destroy_reg_dlist(reg); throw; }
}

std::string NixlTransport::metadata() {
    void* data = nullptr;
    size_t length = 0;
    check(impl_->api.get_local_md(impl_->agent, &data, &length), "get metadata");
    std::unique_ptr<void, decltype(&std::free)> owner(data, std::free);
    return length ? std::string(static_cast<const char*>(data), length) : std::string();
}
std::string NixlTransport::load_remote_metadata(const std::string& metadata, bool connect) {
    char* name = nullptr;
    check(impl_->api.load_remote_md(impl_->agent, metadata.data(), metadata.size(), &name), "load remote metadata");
    std::unique_ptr<void, decltype(&std::free)> owner(name, std::free);
    if (connect && name && *name) {
        using Fn = decltype(&nixl_capi_agent_make_connection);
        auto fn = reinterpret_cast<Fn>(dlsym(impl_->api.library, "nixl_capi_agent_make_connection"));
        if (fn) {
            auto status = fn(impl_->agent, name, nullptr);
            if (status != NIXL_CAPI_IN_PROG) check(status, "connect peer");
        }
    }
    return name ? std::string(name) : std::string();
}

SubmitResult NixlTransport::submit(const std::string& remote_agent,
    MemoryType source_type, const std::vector<Buffer>& source,
    MemoryType target_type, const std::vector<Buffer>& target, const std::string& notification, bool read) {
    validate(source);
    validate(target);
    if (remote_agent.empty() || total(source) != total(target))
        throw std::invalid_argument("remote agent required and source/target byte counts must match");
    auto& p = *impl_;
    nixl_capi_xfer_dlist_t local = nullptr, remote = nullptr;
    nixl_capi_opt_args_t args = nullptr;
    // Allocate the request-map node before an SDK request can become live.
    const auto ticket = p.next_ticket++;
    auto record = p.requests.emplace(ticket, Impl::Request{nullptr}).first;
    try {
        local = p.dlist(source_type, source);
        remote = p.dlist(target_type, target);
        check(p.api.create_opt_args(&args), "create transfer options");
        check(p.api.opt_args_set_notif_msg(args, notification.data(), notification.size()), "set transfer notification");
        check(p.api.opt_args_set_has_notif(args, !notification.empty()), "enable transfer notification");
        check(p.api.create_xfer_req(p.agent, read ? NIXL_CAPI_XFER_OP_READ : NIXL_CAPI_XFER_OP_WRITE, local, remote,
            remote_agent.c_str(), &record->second.handle, args), "create transfer request");
    } catch (...) {
        if (args) p.api.destroy_opt_args(args);
        if (remote) p.api.destroy_xfer_dlist(remote);
        if (local) p.api.destroy_xfer_dlist(local);
        p.requests.erase(record);
        throw;
    }
    const auto status = p.api.post_xfer_req(p.agent, record->second.handle, args);
    p.api.destroy_opt_args(args);
    p.api.destroy_xfer_dlist(remote);
    p.api.destroy_xfer_dlist(local);
    return {ticket, status};
}
int NixlTransport::poll(uint64_t ticket) {
    auto& req = impl_->requests.at(ticket);
    req.state = impl_->api.get_xfer_status(impl_->agent, req.handle);
    return req.state;
}
bool NixlTransport::release(uint64_t ticket) {
    auto& p = *impl_;
    auto it = p.requests.find(ticket);
    if (it == p.requests.end()) throw std::out_of_range("unknown transfer ticket");
    if (it->second.state == NIXL_CAPI_IN_PROG) return false;
    if (p.api.release_xfer_req(p.agent, it->second.handle) != NIXL_CAPI_SUCCESS) return false;
    check(p.api.destroy_xfer_req(it->second.handle), "destroy released transfer request");
    p.requests.erase(it);
    return true;
}
std::vector<std::pair<std::string, std::string>> NixlTransport::notifications() {
    auto& p = *impl_;
    nixl_capi_notif_map_t map = nullptr;
    check(p.api.create_notif_map(&map), "create notification map");
    std::vector<std::pair<std::string, std::string>> result;
    try {
        check(p.api.get_notifs(p.agent, map, nullptr), "get notifications");
        size_t agents = 0;
        check(p.api.notif_map_size(map, &agents), "get notification agent count");
        for (size_t i = 0; i < agents; ++i) {
            const char* name = nullptr;
            size_t count = 0;
            check(p.api.notif_map_get_agent_at(map, i, &name), "get notification agent");
            check(p.api.notif_map_get_notifs_size(map, name, &count), "get notification count");
            for (size_t j = 0; j < count; ++j) {
                const void* data = nullptr;
                size_t length = 0;
                check(p.api.notif_map_get_notif(map, name, j, &data, &length), "get notification");
                result.emplace_back(name, std::string(static_cast<const char*>(data), length));
            }
        }
    } catch (...) { p.api.destroy_notif_map(map); throw; }
    p.api.destroy_notif_map(map);
    return result;
}
}  // namespace nebula::pic
