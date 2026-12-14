#include "progress.h"
#include "nixl_transport.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <poll.h>
#include <queue>
#include <tuple>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>
#ifdef __APPLE__
#include <mach/mach_time.h>
#endif

namespace {
using nebula::pic::Buffer;
using nebula::pic::MemoryType;
using nebula::pic::NixlTransport;
using Bytes = std::vector<uint8_t>;
using Key = std::array<uint8_t,16>;
using Room = std::pair<uint64_t,uint32_t>;
constexpr size_t max_frame = 64u * 1024u * 1024u;
uint64_t now_ns() {
#ifdef __APPLE__
    static const auto scale=[] {mach_timebase_info_data_t info{};mach_timebase_info(&info);return info;}();
    return static_cast<uint64_t>((static_cast<__uint128_t>(mach_absolute_time())*scale.numer)/scale.denom);
#else
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}
template<class T> void put(Bytes& out, T value) {
    const uint64_t raw = static_cast<uint64_t>(value);
    for (size_t i=0; i<sizeof(T); ++i) out.push_back(static_cast<uint8_t>(raw >> (8*i)));
}
void put_string(Bytes& out, const std::string& value) {
    put<uint32_t>(out, static_cast<uint32_t>(value.size()));
    out.insert(out.end(),value.begin(),value.end());
}
struct Reader {
    const Bytes& data;
    size_t at=0;
    template<class T> T get() {
        if (sizeof(T)>data.size()-at) throw std::invalid_argument("truncated native hit frame");
        uint64_t value=0;
        for (size_t i=0;i<sizeof(T);++i) value |= uint64_t(data[at++]) << (8*i);
        return static_cast<T>(value);
    }
    std::string string() {
        auto count=get<uint32_t>();
        if (count>data.size()-at) throw std::invalid_argument("truncated native hit string");
        std::string result(reinterpret_cast<const char*>(data.data()+at),count);
        at+=count;
        return result;
    }
    std::vector<uint64_t> vector() {
        auto count=get<uint32_t>();
        if (count>(data.size()-at)/8) throw std::invalid_argument("truncated native hit vector");
        std::vector<uint64_t> result;
        result.reserve(count);
        while(count--) result.push_back(get<uint64_t>());
        return result;
    }
    Key key() {
        Key result;
        for(auto& item:result) item=get<uint8_t>();
        return result;
    }
    void finish() {
        if(at!=data.size()) throw std::invalid_argument("trailing native hit payload");
    }
};
Key read_key(const uint8_t* value) {
    if(!value) throw std::invalid_argument("cache key is required");
    Key key;
    std::copy(value,value+16,key.begin());
    return key;
}
std::string key_hex(const Key& key) {
    constexpr char digits[]="0123456789abcdef";
    std::string result;
    for(auto c:key) {result+=digits[c>>4];result+=digits[c&15];}
    return result;
}
std::string decode64(const std::string& input) {
    const std::string alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string result;
    uint32_t value=0;
    int bits=0;
    bool padding=false;
    for(unsigned char c:input) {
        if(c=='=') {padding=true;continue;}
        auto index=alphabet.find(c);
        if(padding || index==std::string::npos) throw std::invalid_argument("invalid NIXL metadata base64");
        value=(value<<6)|static_cast<uint32_t>(index);
        bits+=6;
        if(bits>=8) {bits-=8;result+=static_cast<char>((value>>bits)&255);}
    }
    if(input.empty() || input.size()%4 || bits>=6) throw std::invalid_argument("invalid NIXL metadata base64 length");
    return result;
}
struct Entry {
    Key key;
    uint64_t identity=0,generation=0,pins=0,dirty=0,event=0;
    std::vector<int32_t> tokens;
    const int64_t* pending=nullptr;
    uint32_t index_count=0;
    std::vector<int64_t> indices;
    int64_t state=-1;
    int tier=0;
    bool ready=false;

    // Unapplied access feedback protects eviction order after the DMA pin is released.
    uint64_t eviction_holds() const { return pins + (dirty != 0 || !ready); }
};
struct Geometry {uint64_t base,stride,span,device;MemoryType type=MemoryType::DRAM;};
struct RegisteredRange {uint64_t begin,end;MemoryType type;};
struct Handle {
    Room room;
    int32_t home_rank=-1,gpu=0;
    uint64_t combine=0;
    bool skip=false;
    std::string error,key,metadata,kv_notif,state_notif;
    std::vector<uint64_t> kv_ptrs,kv_lens,state_ptrs,state_lens,state_dims,kv_indices,state_indices;
};
Handle parse_handle(const Bytes& bytes) {
    Reader r{bytes};
    Handle h;
    h.room.first=r.get<uint64_t>();h.room.second=r.get<uint32_t>();
    h.home_rank=r.get<int32_t>();h.gpu=r.get<int32_t>();h.combine=r.get<uint64_t>();
    h.skip=r.get<uint8_t>()!=0;
    h.error=r.string();h.key=r.string();h.metadata=r.string();h.kv_notif=r.string();h.state_notif=r.string();
    h.kv_ptrs=r.vector();h.kv_lens=r.vector();h.state_ptrs=r.vector();h.state_lens=r.vector();
    h.state_dims=r.vector();h.kv_indices=r.vector();h.state_indices=r.vector();
    r.finish();
    return h;
}
struct StoredHandle {Handle handle;Bytes raw;uint64_t client=0;};
struct RoomState {
    bool fallback=false,finished=false;
    uint64_t epoch=0,active=0,unacked_results=0;
    std::vector<StoredHandle> handles;
};
struct Lease {
    uint64_t id=0,client=0,deadline=0;
    Room room;
    std::shared_ptr<Entry> entry;
    bool committed=false,local=false,local_ack=false,submitted=false,cancelled=false,dma_done=false;
    std::string error;
    std::vector<uint64_t> tickets;
};
struct Transfer {Lease lease;std::vector<Handle> handles;bool started=false;uint64_t write=0;};
struct Result {uint64_t client;uint8_t stage;std::string error;bool committed;Room room;};
struct Prepare {
    uint64_t client,sequence,deadline;
    Room room;
    Key key;
    std::vector<int32_t> tokens;
    bool local;
};
struct Client {int fd=-1;Bytes input,output;size_t sent=0;};
struct Touch {std::shared_ptr<Entry> entry;uint64_t sequence;};
struct Runtime {
    NixlTransport transport;
    std::string path,recipe,error;
    std::mutex mutex;
    std::map<Key,std::vector<std::shared_ptr<Entry>>> entries;
    // publish retains one generation per key; preserve snapshot key ordering.
    std::map<Key,std::shared_ptr<Entry>> held_entries;
    std::vector<std::shared_ptr<Entry>> publications;
    std::array<std::vector<Geometry>,4> geometry;
    std::vector<RegisteredRange> registered;
    std::map<uint64_t,Lease> leases;
    std::map<uint64_t,Result> results;
    std::map<Room,RoomState> rooms;
    using Expiry=std::tuple<uint64_t,Room,uint64_t>;
    std::priority_queue<Expiry,std::vector<Expiry>,std::greater<Expiry>> room_expiry;
    uint64_t timeout_ns=0;
    std::deque<Touch> touches;
    std::map<uint64_t,std::shared_ptr<Entry>> delivered;
    std::deque<uint64_t> released;
    std::deque<std::array<uint64_t,3>> local_claims;
    std::atomic<uint64_t> clock{1};
    std::array<std::atomic<uint64_t>,7> stats{};
    uint64_t next_generation=1,next_lease=1,next_client=1;
    std::atomic<bool> stopping{false};
    std::thread worker,sdk_worker;
    std::mutex sdk_mutex;
    std::condition_variable sdk_ready;
    std::deque<Transfer> pending_transfers;
    // These transfers borrow the scheduler's existing source hold. They are
    // never hit leases, so they neither touch a cache entry nor emit a hit.
    uint64_t next_write=1;
    std::map<uint64_t,int> writes; // sdk_mutex
    struct Peer {std::string metadata;std::vector<Buffer> guards;};
    std::deque<Peer> pending_peers;
    std::vector<Buffer> scratch;
    std::deque<Lease> completed_transfers;
    bool sdk_stopping=false;
    int listener=-1;
    std::map<uint64_t,Client> clients; // worker owned
    std::vector<Prepare> prepares; // worker owned
    std::map<std::string,std::string> peers; // SDK worker owned
    void* cuda_library=nullptr;
    int (*event_query)(void*)=nullptr;
    int (*set_device)(int)=nullptr;
    std::once_flag cuda_once;
    bool cuda_device_set=false;
    bool started=false,bound=false;

    Runtime(const char* sdk,const char* socket_path,const char* json)
      :transport(sdk?sdk:"", "nebula-pic-"+std::to_string(getpid())+"-"+std::to_string(now_ns())),
       path(socket_path?socket_path:""),recipe(json?json:"{}") {
        if(path.empty() || path.size()>=sizeof(sockaddr_un::sun_path))
            throw std::invalid_argument("invalid native hit socket path");
    }
    ~Runtime() {
        stopping=true;
        if(worker.joinable()) worker.join();
        {std::lock_guard<std::mutex> lock(sdk_mutex);sdk_stopping=true;}
        sdk_ready.notify_one();
        if(sdk_worker.joinable())sdk_worker.join();
        if(listener>=0) close(listener);
        if(bound)unlink(path.c_str());
        if(cuda_library) dlclose(cuda_library);
        // NixlTransport drains remaining requests before deleting its agent.
    }
    void cuda() {
        std::call_once(cuda_once,[this] {
            for(const char* name:{"libcudart.so.13","libcudart.so.12","libcudart.so"}) {
                cuda_library=dlopen(name,RTLD_NOW|RTLD_LOCAL);
                if(cuda_library) break;
            }
            if(!cuda_library) throw std::runtime_error("CUDA runtime is unavailable");
            event_query=reinterpret_cast<decltype(event_query)>(dlsym(cuda_library,"cudaEventQuery"));
            set_device=reinterpret_cast<decltype(set_device)>(dlsym(cuda_library,"cudaSetDevice"));
            if(!event_query || !set_device) {
                dlclose(cuda_library);cuda_library=nullptr;event_query=nullptr;set_device=nullptr;
                throw std::runtime_error("CUDA event/device symbols are unavailable");
            }
        });
    }
    void ensure_cuda_device(bool* thread_device=nullptr) { // never hold the index mutex
        auto& initialized=thread_device?*thread_device:cuda_device_set;
        if(initialized)return;
        const Geometry* source=nullptr;
        for(const auto& kind:geometry) {
            for(const auto& g:kind)if(g.span && g.type==MemoryType::VRAM) {source=&g;break;}
            if(source)break;
        }
        if(!source)return;
        cuda();
        const auto device=source->device;
        if(device>static_cast<uint64_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("invalid source CUDA device");
        const int status=set_device(static_cast<int>(device));
        if(status!=0) throw std::runtime_error("set source CUDA device failed: "+std::to_string(status));
        initialized=true;
    }
    bool ready(const std::shared_ptr<Entry>& e) {return e->ready;}
    void update_holds(const std::shared_ptr<Entry>& entry) { // mutex held
        if(entry->eviction_holds())held_entries[entry->key]=entry;
        else held_entries.erase(entry->key);
    }
    void progress_publications() {
        std::vector<std::shared_ptr<Entry>> pending;
        {std::lock_guard<std::mutex> lock(mutex);pending=publications;}
        if(pending.empty())return;
        ensure_cuda_device();
        for(const auto& entry:pending) {
            // !ready is an internal lifetime hold: retire/replace cannot free
            // either the event or pinned D2H buffer during this short query.
            const int status=event_query(reinterpret_cast<void*>(entry->event));
            if(status==34)continue;
            if(status!=0) {
                std::lock_guard<std::mutex> lock(mutex);
                error="source CUDA event failed: "+std::to_string(status);
                continue; // An error is not evidence that GPU writes stopped.
            }
            std::vector<int64_t> indices(entry->pending,entry->pending+entry->index_count);
            std::lock_guard<std::mutex> lock(mutex);
            released.push_back(entry->identity);
            entry->indices=std::move(indices);entry->pending=nullptr;
            publications.erase(std::remove(publications.begin(),publications.end(),entry),publications.end());
            entry->ready=true;
            update_holds(entry);
        }
    }
    void queue(uint64_t client,uint8_t opcode,uint64_t sequence,const Bytes& payload={}) {
        auto it=clients.find(client);
        if(it==clients.end()) return;
        Bytes frame;
        put<uint32_t>(frame,static_cast<uint32_t>(9+payload.size()));
        put<uint8_t>(frame,opcode);put<uint64_t>(frame,sequence);
        frame.insert(frame.end(),payload.begin(),payload.end());
        auto& c=it->second;
        if(c.output.size()-c.sent+frame.size()>2*max_frame) throw std::runtime_error("native hit client is not draining responses");
        c.output.insert(c.output.end(),frame.begin(),frame.end());
    }
    void event(uint64_t client,uint64_t lease,uint8_t stage,const std::string& text={}) {
        Bytes payload;put<uint64_t>(payload,lease);put<uint8_t>(payload,stage);put_string(payload,text);
        queue(client,0x40,0,payload);
    }
    void forward(StoredHandle& h,uint64_t preferred=0) {
        uint64_t target=preferred;
        if(!target && clients.count(h.client))target=h.client;
        if(!target && !clients.empty())target=clients.begin()->first;
        if(target)event(target,0,4,std::string(reinterpret_cast<const char*>(h.raw.data()),h.raw.size()));
    }
    void replay_fallback(uint64_t client=0) { // worker, mutex held
        for(auto& room:rooms)if(room.second.fallback)
            for(auto& handle:room.second.handles)forward(handle,client);
    }
    void arm_room(const Room& key,RoomState& room) { // mutex held
        if(!timeout_ns)return;
        const auto now=now_ns();
        const auto end=timeout_ns>std::numeric_limits<uint64_t>::max()-now?
            std::numeric_limits<uint64_t>::max():now+timeout_ns;
        room_expiry.emplace(end,key,++room.epoch);
    }
    RoomState& room_for(const Room& key) { // mutex held
        auto found=rooms.try_emplace(key);
        if(found.second)arm_room(key,found.first->second);
        return found.first->second;
    }
    bool save_result(const Lease& lease,uint8_t stage,const std::string& text,bool committed) {
        const auto saved=results.try_emplace(lease.id,Result{lease.client,stage,text,committed,lease.room});
        saved.first->second.client=lease.client;
        if(saved.second)++room_for(lease.room).unacked_results;
        return saved.second;
    }
    void expire_rooms() { // only the due-deadline queue, never all history
        std::lock_guard<std::mutex> lock(mutex);
        const auto now=now_ns();
        while(!room_expiry.empty() && std::get<0>(room_expiry.top())<=now) {
            auto due=room_expiry.top();room_expiry.pop();
            auto found=rooms.find(std::get<1>(due));
            if(found==rooms.end() || found->second.epoch!=std::get<2>(due))continue;
            auto& room=found->second;
            if(room.active || room.unacked_results) {arm_room(found->first,room);continue;}
            if(!room.handles.empty()) {
                // An orphan H must return to Scheduler, and is retained until
                // ACK10 even if its original sender connection disappeared.
                room.fallback=true;
                for(auto& handle:room.handles)forward(handle);
                arm_room(found->first,room);
            } else rooms.erase(found);
        }
    }
    void release_lease(std::map<uint64_t,Lease>::iterator it) { // mutex held; no live DMA
        auto entry=it->second.entry;
        if(entry->pins) --entry->pins;
        update_holds(entry);
        released.push_back(entry->identity);
        stats[6].fetch_sub(1,std::memory_order_relaxed);
        auto room=rooms.find(it->second.room);
        if(room!=rooms.end() && room->second.active)--room->second.active;
        leases.erase(it);
    }
    void fallback(Room room) { // worker, mutex held
        auto& state=room_for(room);
        // A committed ownership decision must never be converted into fallback.
        for(const auto& item:leases)
            if(item.second.room==room && item.second.committed) return;
        state.fallback=true;
        for(auto& h:state.handles) forward(h);
        // Keep raw H until Scheduler delivery is explicitly acknowledged.

        for(auto it=leases.begin();it!=leases.end();)
            if(it->second.room==room) {auto old=it++;release_lease(old);} else ++it;
    }
    bool prepare(Prepare& p) {
        ensure_cuda_device();
        uint64_t id=0;
        bool pending=false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto& room=room_for(p.room);
            if(!room.fallback && !room.finished && p.deadline>now_ns()) {
                auto found=entries.find(p.key);
                if(found!=entries.end()) {
                    for(auto it=found->second.rbegin();it!=found->second.rend();++it) {
                        auto entry=*it;
                        if(entry->tokens!=p.tokens) continue;
                        try {if(!ready(entry)) {pending=true;break;}}
                        catch(const std::exception& ex) {error=ex.what();break;}
                        Lease lease;
                        lease.id=next_lease++;lease.client=p.client;lease.deadline=p.deadline;
                        lease.room=p.room;lease.entry=entry;lease.local=p.local;
                        id=lease.id;
                        leases.emplace(id,std::move(lease));
                        ++entry->pins;++room.active;
                        update_holds(entry);
                        stats[0].fetch_add(1,std::memory_order_relaxed);
                        stats[6].fetch_add(1,std::memory_order_relaxed);
                        break;
                    }
                }
            }
            if(!id && !pending) fallback(p.room);
        }
        if(pending) return false;
        Bytes reply;put<uint64_t>(reply,id);queue(p.client,0x82,p.sequence,reply);
        return true;
    }
    void disconnect(uint64_t client) {
        auto c=clients.find(client);
        if(c!=clients.end()) {close(c->second.fd);clients.erase(c);}
        prepares.erase(std::remove_if(prepares.begin(),prepares.end(),
            [client](const Prepare& p){return p.client==client;}),prepares.end());
        // Prepared and committed reservations remain recoverable until their
        // original deadline. ROLLBACK is the explicit pre-commit release.
        std::lock_guard<std::mutex> lock(mutex);replay_fallback();
    }
    void dispatch(uint64_t client,uint8_t opcode,uint64_t sequence,const Bytes& bytes) {
        Reader r{bytes};
        if(opcode==1) {
            r.finish();Bytes reply(recipe.begin(),recipe.end());queue(client,0x81,sequence,reply);
            std::lock_guard<std::mutex> lock(mutex);replay_fallback(client);
        } else if(opcode==2) {
            Prepare p{};p.client=client;p.sequence=sequence;p.key=r.key();
            p.room.first=r.get<uint64_t>();p.room.second=r.get<uint32_t>();p.deadline=r.get<uint64_t>();
            auto count=r.get<uint32_t>();
            if(count>(bytes.size()-r.at)/4) throw std::invalid_argument("truncated hit tokens");
            while(count--) p.tokens.push_back(r.get<int32_t>());
            r.string();p.local=r.get<uint8_t>()!=0;r.finish();
            if(!prepare(p)) prepares.push_back(std::move(p));
        } else if(opcode==3) {
            auto id=r.get<uint64_t>();r.finish();
            std::lock_guard<std::mutex> lock(mutex);
            auto it=leases.find(id);
            if(it==leases.end()) {
                auto saved=results.find(id);
                if(saved==results.end() || saved->second.client!=client)
                    throw std::invalid_argument("unknown native hit lease");
                if(saved->second.committed) {event(client,id,1);}
                event(client,id,saved->second.stage,saved->second.error);
                Bytes reply{1};queue(client,0x83,sequence,reply);return;
            }
            if(it->second.client!=client) throw std::invalid_argument("unowned native hit lease");
            auto& lease=it->second;
            if(!lease.committed) {
                auto stamp=clock.fetch_add(1,std::memory_order_relaxed);
                touches.push_back({lease.entry,stamp});++lease.entry->dirty;
                lease.committed=true;
                stats[1].fetch_add(1,std::memory_order_relaxed);
                if(lease.local) {local_claims.push_back({id,lease.room.first,lease.room.second});stats[3].fetch_add(1,std::memory_order_relaxed);}
            }
            event(client,id,1);
            Bytes reply{1};queue(client,0x83,sequence,reply);
        } else if(opcode==4) {
            auto id=r.get<uint64_t>();r.finish();
            std::lock_guard<std::mutex> lock(mutex);
            auto it=leases.find(id);
            if(it!=leases.end() && it->second.client==client && !it->second.committed) release_lease(it);
            queue(client,0x84,sequence);
        } else if(opcode==5) {
            auto handle=parse_handle(bytes);
            std::lock_guard<std::mutex> lock(mutex);
            auto& room=room_for(handle.room);
            StoredHandle stored{std::move(handle),bytes,client};
            if(!room.finished) {
                auto duplicate=std::find_if(room.handles.begin(),room.handles.end(),
                    [&](const StoredHandle& old){return old.raw==bytes;});
                if(duplicate==room.handles.end()) {
                    room.handles.push_back(std::move(stored));
                    if(room.fallback)forward(room.handles.back());
                } else if(room.fallback)forward(stored);
            }
            queue(client,0x85,sequence);
        } else if(opcode==6) {
            Room room;room.first=r.get<uint64_t>();room.second=r.get<uint32_t>();r.finish();
            std::lock_guard<std::mutex> lock(mutex);
            fallback(room);
            auto& state=room_for(room);
            // DECLINE abandons only reservations that never submitted DMA. Their
            // lost PREPARE replies cannot be ACKed by a client lacking the lease ID.
            for(auto it=results.begin();it!=results.end();) {
                if(it->second.room==room && !it->second.committed) {
                    if(state.unacked_results)--state.unacked_results;
                    it=results.erase(it);
                } else ++it;
            }
            arm_room(room,state);
            queue(client,0x86,sequence);
        } else if(opcode==7) {
            auto id=r.get<uint64_t>();r.finish();
            std::lock_guard<std::mutex> lock(mutex);
            auto it=leases.find(id);
            if(it!=leases.end() && it->second.client==client) it->second.cancelled=true;
            queue(client,0x87,sequence);
        } else if(opcode==8) {
            auto id=r.get<uint64_t>();r.finish();
            std::lock_guard<std::mutex> lock(mutex);
            auto active=leases.find(id);
            auto saved=results.find(id);
            if(active!=leases.end()) {
                active->second.client=client;
                Bytes reply{1};queue(client,0x88,sequence,reply);
                if(active->second.committed)event(client,id,1);
            } else if(saved!=results.end()) {
                saved->second.client=client;
                Bytes reply{1};queue(client,0x88,sequence,reply);
                if(saved->second.committed) {event(client,id,1);}
                event(client,id,saved->second.stage,saved->second.error);
            } else {Bytes reply{0};queue(client,0x88,sequence,reply);}
        } else if(opcode==9) {
            auto id=r.get<uint64_t>();r.finish();
            std::lock_guard<std::mutex> lock(mutex);
            auto saved=results.find(id);
            if(saved!=results.end() && saved->second.client==client) {
                auto room=rooms.find(saved->second.room);
                if(room!=rooms.end()) {
                    if(room->second.unacked_results)--room->second.unacked_results;
                    arm_room(room->first,room->second);
                }
                results.erase(saved);
            }
            queue(client,0x89,sequence);
        } else if(opcode==10) {
            Room room;room.first=r.get<uint64_t>();room.second=r.get<uint32_t>();r.finish();
            std::lock_guard<std::mutex> lock(mutex);
            auto found=rooms.find(room);
            if(found!=rooms.end() && found->second.fallback) {
                found->second.handles.clear();arm_room(found->first,found->second);
            }
            queue(client,0x8a,sequence);
        } else throw std::invalid_argument("unknown native hit opcode");
    }
    void read_client(uint64_t id) {
        auto it=clients.find(id);
        if(it==clients.end()) return;
        auto& c=it->second;
        uint8_t chunk[65536];
        while(true) {
            auto n=recv(c.fd,chunk,sizeof(chunk),0);
            if(n==0) {disconnect(id);return;}
            if(n<0) {if(errno==EINTR)continue;if(errno==EAGAIN||errno==EWOULDBLOCK)break;disconnect(id);return;}
            c.input.insert(c.input.end(),chunk,chunk+n);
            if(c.input.size()>max_frame+4+sizeof(chunk)) {disconnect(id);return;}
            // Parse after each bounded recv so coalesced legal frames do not
            // get mistaken for a single oversized frame.
            while(c.input.size()>=4) {
                uint32_t length=0;
                for(unsigned i=0;i<4;++i) length|=uint32_t(c.input[i])<<(8*i);
                if(length<9 || length>max_frame) {disconnect(id);return;}
                if(c.input.size()<size_t(length)+4) break;
                Bytes frame(c.input.begin()+4,c.input.begin()+4+length);
                c.input.erase(c.input.begin(),c.input.begin()+4+length);
                Reader reader{frame};auto op=reader.get<uint8_t>();auto seq=reader.get<uint64_t>();
                Bytes payload(frame.begin()+9,frame.end());
                try {dispatch(id,op,seq,payload);}
                catch(const std::exception& ex) {
                    {std::lock_guard<std::mutex> lock(mutex);error=ex.what();}
                    disconnect(id);return;
                }
            }
        }
    }
    void write_client(uint64_t id) {
        auto it=clients.find(id);if(it==clients.end())return;
        auto& c=it->second;
        while(c.sent<c.output.size()) {
#ifdef MSG_NOSIGNAL
            const int flags=MSG_NOSIGNAL;
#else
            const int flags=0;
#endif
            auto count=::send(c.fd,c.output.data()+c.sent,c.output.size()-c.sent,flags);
            if(count<0) {if(errno==EINTR)continue;if(errno==EAGAIN||errno==EWOULDBLOCK)return;disconnect(id);return;}
            if(count==0)return;
            c.sent+=static_cast<size_t>(count);
        }
        c.output.clear();c.sent=0;
    }
    uint64_t address(const Geometry& g,uint64_t index) {
        if(g.stride && index>(std::numeric_limits<uint64_t>::max()-g.base)/g.stride)
            throw std::invalid_argument("source buffer address overflow");
        return g.base+index*g.stride;
    }
    uint64_t dst_address(uint64_t base,uint64_t stride,uint64_t index) {
        return address({base,stride,stride,0},index);
    }
    void send(Lease& lease,const Handle& h,bool cold) {
        if(!h.error.empty()) throw std::runtime_error(h.error);
        if(!h.key.empty() && h.key!=key_hex(lease.entry->key)) throw std::runtime_error("native hit handle key mismatch");
        if(h.skip) return;
        auto peer=peers.find(h.metadata);
        if(peer==peers.end()) peer=peers.emplace(h.metadata,transport.load_remote_metadata(decode64(h.metadata))).first;
        auto& e=*lease.entry;
        auto& kv=geometry[e.tier?2:0];
        if(kv.empty() || kv.size()!=h.kv_ptrs.size() || e.indices.size()!=h.kv_indices.size())
            throw std::runtime_error("native hit KV geometry mismatch");
        const auto source_type=kv.front().type;
        const auto target_type=h.gpu<0?MemoryType::DRAM:MemoryType::VRAM;
        const auto target_device=h.gpu<0?0:static_cast<uint64_t>(h.gpu);
        std::vector<Buffer> src,dst;
        for(size_t i=0;i<kv.size();++i) {
            const auto& g=kv[i];
            if(!g.span) continue;
            if(h.kv_lens.empty() || (h.kv_lens.size()!=kv.size() && h.kv_lens.size()*2!=kv.size()) ||
               h.kv_lens[i%h.kv_lens.size()]!=g.span)
                throw std::runtime_error("native hit equal-TP KV item length mismatch");
            for(size_t j=0;j<e.indices.size();) {
                if(e.indices[j]<0) throw std::runtime_error("negative source KV slot");
                size_t end=j+1;
                if(g.stride==g.span) {
                    while(end<e.indices.size() && e.indices[end-1]<std::numeric_limits<int64_t>::max() &&
                          e.indices[end]==e.indices[end-1]+1 &&
                          h.kv_indices[end-1]<std::numeric_limits<uint64_t>::max() &&
                          h.kv_indices[end]==h.kv_indices[end-1]+1) ++end;
                }
                const auto count=end-j;
                if(g.span>std::numeric_limits<size_t>::max()/count)
                    throw std::runtime_error("native hit KV block length overflow");
                const auto length=static_cast<size_t>(g.span*count);
                const auto index=static_cast<uint64_t>(e.indices[j]);
                src.push_back({address(g,index),length,g.device});
                dst.push_back({dst_address(h.kv_ptrs[i],g.span,h.kv_indices[j]),length,target_device});
                j=end;
            }
        }
        auto kv_sent=transport.submit(peer->second,source_type,src,target_type,dst,
            h.kv_notif+(cold?"|r1":e.state<0?"|r0":""));
        lease.tickets.push_back(kv_sent.ticket);
        if(!cold)stats[2].fetch_add(1,std::memory_order_relaxed);
        if(kv_sent.post_status<0) {lease.error="NIXL KV post failed: "+std::to_string(kv_sent.post_status);return;}
        if(e.state>=0) {
            auto& state=geometry[e.tier?3:1];
            if(state.empty() || state.size()!=h.state_ptrs.size() || h.state_indices.size()!=1 ||
               (!h.state_lens.empty() && h.state_lens.size()!=state.size()))
                throw std::runtime_error("native hit state geometry mismatch");
            src.clear();dst.clear();
            for(size_t i=0;i<state.size();++i) {
                const auto& g=state[i];
                if(!g.span || !g.base || !h.state_ptrs[i]) continue;
                // Equal TP follows NixlKVManager._send_mamba_state: each
                // component/layer copies its whole slot, not a TP slice.
                if(!h.state_lens.empty() && h.state_lens[i]!=g.span)
                    throw std::runtime_error("native hit equal-TP Mamba item length mismatch");
                src.push_back({address(g,static_cast<uint64_t>(e.state)),static_cast<size_t>(g.span),g.device});
                dst.push_back({dst_address(h.state_ptrs[i],g.span,h.state_indices[0]),static_cast<size_t>(g.span),target_device});
            }
            auto sent=transport.submit(peer->second,state.front().type,src,target_type,dst,h.state_notif+"|r0_0");
            lease.tickets.push_back(sent.ticket);
            if(sent.post_status<0) lease.error="NIXL state post failed: "+std::to_string(sent.post_status);
        }
    }
    void run_sdk() {
        // The SDK may block while importing peer metadata or posting its first
        // CUDA IPC transfer. It never owns the ingress/index mutex while doing so.
        std::vector<Transfer> active;
        bool device_set=false;
        uint64_t reading=0;
        while(true) {
            {
                std::unique_lock<std::mutex> lock(sdk_mutex);
                if(!reading && active.empty())sdk_ready.wait(lock,[&]{
                    return sdk_stopping || !pending_transfers.empty() || !pending_peers.empty();
                });
                if(sdk_stopping && active.empty() && pending_transfers.empty())break;
                if(!pending_transfers.empty()) {
                    active.push_back(std::move(pending_transfers.front()));
                    pending_transfers.pop_front();
                } else if(!reading && active.empty() && !pending_peers.empty()) {
                    auto peer=std::move(pending_peers.front());
                    pending_peers.pop_front();
                    lock.unlock();
                    if(!stopping && !peers.count(peer.metadata)) try {
                        ensure_cuda_device(&device_set);
                        auto name=transport.load_remote_metadata(decode64(peer.metadata), true);
                        if(name.empty())continue;
                        peers.emplace(std::move(peer.metadata),name);
                        if(!peer.guards.empty())
                            reading=transport.submit(name,MemoryType::VRAM,scratch,
                                MemoryType::VRAM,peer.guards,"",true).ticket;
                    } catch(const std::exception&) {
                        // Keep the normal first-hit load path on failed setup.
                    }
                }
            }
            for(auto it=active.begin();it!=active.end();) {
                auto& job=*it;
                auto& snapshot=job.lease;
                if(!job.started) {
                    job.started=true;
                    bool cancel=false;
                    if(!job.write) {std::lock_guard<std::mutex> lock(mutex);
                        const auto lease=leases.find(snapshot.id);
                        cancel=stopping || lease==leases.end() || lease->second.cancelled || lease->second.deadline<=now_ns();}
                    if(!cancel)try {
                        ensure_cuda_device(&device_set);
                        size_t count=0;
                        for(const auto& h:job.handles)count+=h.skip?0:(snapshot.entry->state>=0?2:1);
                        snapshot.tickets.reserve(count);
                        for(const auto& h:job.handles)send(snapshot,h,job.write!=0);
                    } catch(const std::exception& ex) {snapshot.error=ex.what();}
                }
                bool terminal=true;
                for(auto ticket=snapshot.tickets.begin();ticket!=snapshot.tickets.end();) {
                    try {
                        const auto state=transport.poll(*ticket);
                        if(state==1) {terminal=false;++ticket;continue;}
                        if(state<0 && snapshot.error.empty())snapshot.error="NIXL transfer failed: "+std::to_string(state);
                        if(!transport.release(*ticket)) {terminal=false;++ticket;continue;}
                        ticket=snapshot.tickets.erase(ticket);
                    } catch(const std::exception& ex) {snapshot.error=ex.what();terminal=false;++ticket;}
                }
                if(terminal) {
                    std::lock_guard<std::mutex> lock(sdk_mutex);
                    if(job.write) writes.at(job.write)=snapshot.error.empty()?1:-1;
                    else completed_transfers.push_back(std::move(snapshot));
                    it=active.erase(it);
                } else ++it;
            }
            // Only one READ owns the scratch. Never reuse it on an uncertain
            // completion. The transport also drains its tickets at teardown.
            if(reading) try {
                if(transport.poll(reading)!=1 && transport.release(reading))reading=0;
            } catch(const std::exception&) {}
            if(reading || !active.empty())std::this_thread::yield();
        }
    }
    void progress() {
        progress_publications();
        expire_rooms();
        for(auto it=prepares.begin();it!=prepares.end();) {
            bool done=false;
            try {done=prepare(*it);} catch(const std::exception& ex) {
                std::lock_guard<std::mutex> lock(mutex);
                error=ex.what();fallback(it->room);
                Bytes reply;put<uint64_t>(reply,0);queue(it->client,0x82,it->sequence,reply);done=true;
            }
            if(done)it=prepares.erase(it);else ++it;
        }
        std::deque<Lease> completed;
        {std::lock_guard<std::mutex> lock(sdk_mutex);completed.swap(completed_transfers);}
        {std::lock_guard<std::mutex> lock(mutex);
            for(auto& done:completed) {
                auto found=leases.find(done.id);
                if(found==leases.end())continue;
                found->second.dma_done=true;
                found->second.error=std::move(done.error);
            }}
        std::vector<uint64_t> ids;
        {std::lock_guard<std::mutex> lock(mutex);for(const auto& item:leases)ids.push_back(item.first);}
        for(auto id:ids) {
            std::lock_guard<std::mutex> lock(mutex);
            auto it=leases.find(id);if(it==leases.end())continue;
            auto& lease=it->second;
            bool expire=stopping || lease.cancelled || lease.deadline<=now_ns();
            if(!lease.committed) {
                if(expire) {if(save_result(lease,3,"prepare expired before DMA",false))stats[5].fetch_add(1,std::memory_order_relaxed);event(lease.client,id,3,"prepare expired before DMA");release_lease(it);}
                continue;
            }
            const bool finish_local=lease.local && lease.local_ack;
            if(finish_local)expire=false; // take_local already transferred ownership.
            if(lease.local && !finish_local && !expire)continue;
            if(!lease.submitted && !lease.local && !expire) {
                auto& room=room_for(lease.room);
                if(room.handles.empty())continue;
                Transfer job;job.lease=lease;
                for(const auto& h:room.handles)job.handles.push_back(h.handle);
                // Set ownership only after queue allocation succeeds. The pin
                // stays with the actor until the SDK returns its terminal proof.
                {std::lock_guard<std::mutex> sdk_lock(sdk_mutex);pending_transfers.push_back(std::move(job));}
                lease.submitted=true;
                sdk_ready.notify_one();
            }
            if(expire && lease.error.empty())lease.error=lease.cancelled?"native hit cancelled; DMA terminal":"native hit deadline; DMA terminal";
            const bool terminal=!lease.submitted || lease.dma_done;
            if(terminal && (lease.submitted || finish_local || expire)) {
                auto& room=room_for(lease.room);room.finished=true;room.handles.clear();
                const uint8_t stage=lease.error.empty()?2:3;
                if(save_result(lease,stage,lease.error,true))stats[stage==2?4:5].fetch_add(1,std::memory_order_relaxed);
                arm_room(lease.room,room);
                event(lease.client,id,stage,lease.error);
                release_lease(it);
            }
        }
    }
    void run() {
        while(true) {
            try {
                bool active=false;
                {std::lock_guard<std::mutex> lock(mutex);
                    if(stopping && leases.empty() && publications.empty()) break;
                    for(const auto& item:leases) if(item.second.submitted && !item.second.dma_done) {active=true;break;}}
                std::vector<pollfd> fds;
                std::vector<uint64_t> ids;
                if(!stopping) {fds.push_back({listener,POLLIN,0});ids.push_back(0);}
                for(const auto& item:clients) {
                    short flags=POLLIN;
                    if(item.second.sent<item.second.output.size())flags|=POLLOUT;
                    fds.push_back({item.second.fd,flags,0});ids.push_back(item.first);
                }
                const int status=::poll(fds.data(),fds.size(),active?0:1);
                if(status<0 && errno!=EINTR) throw std::runtime_error("native hit socket poll failed");
                for(size_t i=0;i<fds.size();++i) {
                    if(!fds[i].revents)continue;
                    if(ids[i]==0) {
                        while(true) {
                            auto fd=accept(listener,nullptr,nullptr);
                            if(fd<0) {if(errno==EINTR)continue;break;}
                            fcntl(fd,F_SETFL,fcntl(fd,F_GETFL,0)|O_NONBLOCK);
#ifdef SO_NOSIGPIPE
                            int no_sigpipe=1;setsockopt(fd,SOL_SOCKET,SO_NOSIGPIPE,&no_sigpipe,sizeof(no_sigpipe));
#endif
                            clients.emplace(next_client++,Client{fd,{},{},0});
                        }
                    } else {
                        if(fds[i].revents&POLLIN)read_client(ids[i]);
                        if(fds[i].revents&POLLOUT)write_client(ids[i]);
                        if(fds[i].revents&(POLLERR|POLLNVAL|POLLHUP))disconnect(ids[i]);
                    }
                }
                progress();
            } catch(const std::exception& ex) {
                std::lock_guard<std::mutex> lock(mutex);error=ex.what();
            }
        }
        for(auto& item:clients) close(item.second.fd);
        clients.clear();
    }
};
thread_local std::string create_error;
Runtime& runtime(void* pointer) {
    if(!pointer) throw std::invalid_argument("native hit runtime is null");
    return *static_cast<Runtime*>(pointer);
}
template<class Fn> int call(void* pointer,Fn fn) {
    try {auto& p=runtime(pointer);fn(p);return 0;}
    catch(const std::exception& ex) {
        if(pointer) {auto& p=runtime(pointer);std::lock_guard<std::mutex> lock(p.mutex);p.error=ex.what();}
        else create_error=ex.what();
        return -1;
    }
}
}

extern "C" {
void* nb_hit_create(const char* sdk,const char* path,const char* recipe) {
    try {return new Runtime(sdk,path,recipe);}catch(const std::exception& ex){create_error=ex.what();return nullptr;}
}
void nb_hit_destroy(void* p) {delete static_cast<Runtime*>(p);}
const char* nb_hit_error(void* p) {
    if(!p)return create_error.c_str();
    thread_local std::string copy;
    auto& r=runtime(p);std::lock_guard<std::mutex> lock(r.mutex);copy=r.error;return copy.c_str();
}
int nb_hit_register_memory(void* p,int type,const uint64_t* ptrs,const uint64_t* lengths,const uint64_t* devices,uint32_t count) {
    return call(p,[&](Runtime& r){
        if((type!=0&&type!=1)||!ptrs||!lengths||!devices||!count)throw std::invalid_argument("invalid memory registration");
        std::lock_guard<std::mutex> lock(r.mutex);
        if(r.started)throw std::runtime_error("memory registration must precede start");
        std::vector<Buffer> buffers;
        for(uint32_t i=0;i<count;++i)buffers.push_back({ptrs[i],static_cast<size_t>(lengths[i]),devices[i]});
        r.registered.reserve(r.registered.size()+count);
        r.transport.register_memory(static_cast<MemoryType>(type),buffers);
        for(uint32_t i=0;i<count;++i)
            r.registered.push_back({ptrs[i],ptrs[i]+lengths[i],static_cast<MemoryType>(type)});
    });
}
int nb_hit_geometry(void* p,int kind,const uint64_t* bases,const uint64_t* strides,const uint64_t* spans,const uint64_t* devices,uint32_t count) {
    return call(p,[&](Runtime& r){
        if(kind<0||kind>3||(count&&(!bases||!strides||!spans||!devices)))throw std::invalid_argument("invalid buffer geometry");
        std::vector<Geometry> values;
        for(uint32_t i=0;i<count;++i) {
            if(spans[i] && (!bases[i]||strides[i]<spans[i]))throw std::invalid_argument("invalid source slot stride");
            values.push_back({bases[i],strides[i],spans[i],devices[i]});
        }
        std::lock_guard<std::mutex> lock(r.mutex);
        if(r.started)throw std::runtime_error("buffer geometry must precede start");
        const Geometry* first=nullptr;
        for(auto& g:values)if(g.span) {
            const RegisteredRange* match=nullptr;
            for(const auto& range:r.registered)
                if(g.base>=range.begin && g.base<range.end && g.span<=range.end-g.base) {
                    if(match && match->type!=range.type)
                        throw std::invalid_argument("source geometry has ambiguous memory registrations");
                    match=&range;
                }
            if(!match)throw std::invalid_argument("source geometry is outside registered memory");
            g.type=match->type;
            if(first && first->type!=g.type)
                throw std::invalid_argument("source geometry memory kind must be homogeneous");
            first=&g;
        }
        if(first)for(auto& g:values)g.type=first->type;
        r.geometry[kind]=std::move(values);
    });
}
int nb_hit_stats(void* p,uint64_t* out) {
    if(!p||!out)return -1;
    auto& r=runtime(p);
    for(size_t i=0;i<r.stats.size();++i)out[i]=r.stats[i].load(std::memory_order_relaxed);
    return 0;
}
int nb_hit_set_timeout(void* p,uint64_t value) {
    return call(p,[&](Runtime& r){std::lock_guard<std::mutex> lock(r.mutex);
        if(!value||r.started)throw std::invalid_argument("positive room timeout must be configured before start");
        r.timeout_ns=value;
    });
}
int nb_hit_peer_scratch(void* p,uint64_t dst,uint32_t gpu,uint32_t count,uint32_t width) {
    return call(p,[&](Runtime& r){
        std::lock_guard<std::mutex> lock(r.mutex);
        const size_t bytes=static_cast<size_t>(count)*width;
        if(r.started || !r.scratch.empty() || !dst || !bytes || dst>UINTPTR_MAX-bytes)
            throw std::invalid_argument("invalid peer scratch");
        for(const auto& range:r.registered)
            if(dst<range.end && dst+bytes>range.begin)
                throw std::invalid_argument("peer scratch overlaps registered pool");
        std::vector<Buffer> rows;
        for(size_t i=0;i<count;++i)rows.push_back({dst+i*width,width,gpu});
        r.transport.register_memory(MemoryType::VRAM,{{dst,bytes,gpu}});
        r.scratch=std::move(rows);
    });
}
int nb_hit_prime_peer(void* p,const char* metadata,uint32_t gpu,const uint64_t* guards,uint32_t count) {
    return call(p,[&](Runtime& r){
        if(!metadata || !*metadata)throw std::invalid_argument("empty peer metadata");
        Runtime::Peer peer{metadata,{}};
        if(count && (!guards || count!=r.scratch.size()))throw std::invalid_argument("invalid peer guards");
        for(size_t i=0;i<count;++i)peer.guards.push_back({guards[i],r.scratch[i].length,gpu});
        {
            std::lock_guard<std::mutex> lock(r.sdk_mutex);
            if(!r.started || r.stopping)throw std::runtime_error("inactive hit runtime");
            r.pending_peers.push_back(std::move(peer));
        }
        r.sdk_ready.notify_one();
    });
}
int nb_hit_start(void* p) {
    return call(p,[](Runtime& r){
        std::lock_guard<std::mutex> lock(r.mutex);
        if(r.started)throw std::runtime_error("native hit runtime already started");
        const int fd=socket(AF_UNIX,SOCK_STREAM,0);
        if(fd<0)throw std::runtime_error("create native hit socket failed");
        sockaddr_un addr{};addr.sun_family=AF_UNIX;std::memcpy(addr.sun_path,r.path.c_str(),r.path.size()+1);
        // Never unlink a live endpoint owned by another runtime.
        if(bind(fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))<0) {
            auto message=std::string(std::strerror(errno));close(fd);
            throw std::runtime_error("bind native hit socket failed: "+message);
        }
        r.bound=true;
        if(listen(fd,64)<0) {
            auto message=std::string(std::strerror(errno));close(fd);unlink(r.path.c_str());r.bound=false;
            throw std::runtime_error("listen native hit socket failed: "+message);
        }
        fcntl(fd,F_SETFL,fcntl(fd,F_GETFL,0)|O_NONBLOCK);r.listener=fd;
        try {
            r.sdk_worker=std::thread([&r]{r.run_sdk();});
            r.worker=std::thread([&r]{r.run();});r.started=true;
        } catch(...) {
            {std::lock_guard<std::mutex> sdk_lock(r.sdk_mutex);r.sdk_stopping=true;}
            r.sdk_ready.notify_one();
            if(r.sdk_worker.joinable())r.sdk_worker.join();
            close(fd);r.listener=-1;unlink(r.path.c_str());r.bound=false;throw;
        }
    });
}
uint64_t nb_hit_publish(void* p,const uint8_t* key,uint64_t identity,const int32_t* tokens,uint32_t token_count,const int64_t* indices,uint32_t index_count,int64_t state,int tier,uint64_t event) {
    uint64_t result=0;
    call(p,[&](Runtime& r){
        if(!identity||!tokens||!token_count||!indices||index_count!=token_count||(tier!=0&&tier!=1))
            throw std::invalid_argument("invalid ready source descriptor");
        auto entry=std::make_shared<Entry>();entry->key=read_key(key);entry->identity=identity;
        entry->tokens.assign(tokens,tokens+token_count);entry->pending=indices;entry->index_count=index_count;
        entry->state=state;entry->tier=tier;entry->event=event;
        if(event)r.cuda();else {entry->indices.assign(indices,indices+index_count);entry->pending=nullptr;entry->ready=true;}
        std::vector<std::shared_ptr<Entry>> replacement{entry};
        std::lock_guard<std::mutex> lock(r.mutex);
        auto found=r.entries.find(entry->key);
        if(found!=r.entries.end())
            for(const auto& previous:found->second)
                if(previous->eviction_holds())return;
        auto& current=r.entries[entry->key];
        if(!entry->ready)r.publications.push_back(entry);
        entry->generation=r.next_generation++;
        current.swap(replacement);result=entry->generation;
        r.update_holds(entry);
    });
    return result;
}
uint64_t nb_hit_post_kv(void* p,const uint8_t* key,const int32_t* slots,uint32_t n,
                        const uint8_t* data,uint32_t size) {
    uint64_t result=0;
    call(p,[&](Runtime& r){
        if(!key||!slots||!n||!data||!size||size>max_frame)return;
        auto h=parse_handle(Bytes(data,data+size));
        if(h.skip||!h.error.empty()||h.key!=key_hex(read_key(key))||h.kv_indices.size()!=n||
           h.kv_ptrs.size()!=r.geometry[0].size()||!h.state_indices.empty())return;
        Transfer job;
        job.lease.entry=std::make_shared<Entry>();
        job.lease.entry->key=read_key(key);
        job.lease.entry->indices.assign(slots,slots+n);
        job.handles.push_back(std::move(h));
        std::lock_guard<std::mutex> lock(r.sdk_mutex);
        if(!r.started||r.sdk_stopping||r.stopping||!r.next_write)return;
        const auto id=r.next_write++;
        job.write=id;
        r.writes.emplace(id,0);
        try {r.pending_transfers.push_back(std::move(job));}
        catch(...) {r.writes.erase(id);throw;}
        result=id;
        r.sdk_ready.notify_one();
    });
    return result;
}
int nb_hit_poll_kv(void* p,uint64_t id) {
    if(!p)return -2;
    auto& r=runtime(p);
    std::lock_guard<std::mutex> lock(r.sdk_mutex);
    auto it=r.writes.find(id);
    if(it==r.writes.end())return -2;
    const auto result=it->second;
    if(result)r.writes.erase(it);
    return result;
}
uint64_t nb_hit_pin_count(void* p,const uint8_t* key,uint64_t generation) {
    uint64_t result=0;
    call(p,[&](Runtime& r){auto value=read_key(key);std::lock_guard<std::mutex> lock(r.mutex);
        auto found=r.entries.find(value);if(found!=r.entries.end())for(auto& e:found->second)if(e->generation==generation)result=e->pins+(e->ready?0:1);});
    return result;
}
int nb_hit_pin_snapshot(void* p,uint64_t* triples,uint32_t capacity,uint32_t* count) {
    int result=0;
    const auto status=call(p,[&](Runtime& r){
        if(!count)throw std::invalid_argument("pin snapshot count is null");
        std::lock_guard<std::mutex> lock(r.mutex);
        const auto required=r.held_entries.size();
        *count=required;
        // Capacity discovery is an expected API result, not a worker failure.
        if(required>capacity) {result=-1;return;}
        if(required && !triples)throw std::invalid_argument("pin snapshot output is null");
        size_t offset=0;
        for(const auto& held:r.held_entries) {
            const auto& entry=held.second;
            const auto effective=entry->eviction_holds();
            triples[offset++]=entry->identity;
            triples[offset++]=entry->generation;
            triples[offset++]=effective;
        }
    });
    return status<0?status:result;
}
int nb_hit_retire(void* p,const uint8_t* key,uint64_t generation) {
    int result=1;
    if(call(p,[&](Runtime& r){auto value=read_key(key);std::lock_guard<std::mutex> lock(r.mutex);
        auto found=r.entries.find(value);if(found==r.entries.end())return;
        auto& values=found->second;
        for(auto it=values.begin();it!=values.end();++it)if((*it)->generation==generation){
            if((*it)->eviction_holds()){result=0;return;}values.erase(it);break;}
        if(values.empty())r.entries.erase(found);
    })<0)return -1;
    return result;
}
uint64_t nb_hit_clock_next(void* p) {return p?runtime(p).clock.fetch_add(1,std::memory_order_relaxed):0;}
uint64_t nb_hit_clock(void* p) {return nb_hit_clock_next(p);}
int nb_hit_clock_seed(void* p,uint64_t value) {
    return call(p,[&](Runtime& r){std::lock_guard<std::mutex> lock(r.mutex);if(r.started)throw std::runtime_error("clock must be seeded before start");r.clock.store(value,std::memory_order_relaxed);});
}
int nb_hit_initialize_clock(void* p,double value) {
    if(!std::isfinite(value)||value<0||value>=double(std::numeric_limits<uint64_t>::max()))return -1;
    return nb_hit_clock_seed(p,static_cast<uint64_t>(std::ceil(value)));
}
int nb_hit_has_events(void* p) {
    if(!p)return 0;
    auto& r=runtime(p);
    std::lock_guard<std::mutex> lock(r.mutex);
    return !r.touches.empty() || !r.released.empty();
}
uint32_t nb_hit_drain_touches(void* p,uint64_t* triples,uint32_t maximum) {
    uint32_t count=0;
    call(p,[&](Runtime& r){if(maximum&&!triples)throw std::invalid_argument("touch output is null");std::lock_guard<std::mutex> lock(r.mutex);
        while(count<maximum&&!r.touches.empty()) {auto t=r.touches.front();r.delivered.emplace(t.sequence,t.entry);r.touches.pop_front();triples[3*count]=t.entry->identity;triples[3*count+1]=t.entry->generation;triples[3*count+2]=t.sequence;++count;}});
    return count;
}
int nb_hit_ack_touches(void* p,uint64_t sequence) {
    return call(p,[&](Runtime& r){std::lock_guard<std::mutex> lock(r.mutex);for(auto it=r.delivered.begin();it!=r.delivered.end()&&it->first<=sequence;){if(it->second->dirty)--it->second->dirty;r.update_holds(it->second);it=r.delivered.erase(it);}});
}
uint32_t nb_hit_drain_released(void* p,uint64_t* identities,uint32_t maximum) {
    uint32_t count=0;
    call(p,[&](Runtime& r){if(maximum&&!identities)throw std::invalid_argument("release output is null");std::lock_guard<std::mutex> lock(r.mutex);
        while(count<maximum&&!r.released.empty()){identities[count++]=r.released.front();r.released.pop_front();}});
    return count;
}
int nb_hit_clear(void* p) {
    return call(p,[](Runtime& r){
        std::scoped_lock lock(r.mutex, r.sdk_mutex);
        if(!r.writes.empty())throw std::runtime_error("native scheduler writes are pending");
        for(auto& item:r.entries)for(auto& e:item.second)
            if(e->eviction_holds())throw std::runtime_error("native hit source is pinned, pending, or has unacknowledged touches");
        r.entries.clear();r.held_entries.clear();r.touches.clear();r.delivered.clear();r.released.clear();r.local_claims.clear();
    });
}
uint32_t nb_hit_drain_local(void* p,uint64_t* triples,uint32_t maximum) {
    uint32_t count=0;
    call(p,[&](Runtime& r){if(maximum&&!triples)throw std::invalid_argument("local claim output is null");std::lock_guard<std::mutex> lock(r.mutex);
        while(count<maximum&&!r.local_claims.empty()){auto claim=r.local_claims.front();r.local_claims.pop_front();for(size_t i=0;i<3;++i)triples[3*count+i]=claim[i];++count;}});
    return count;
}
uint64_t nb_hit_take_local(void* p,uint64_t lease) {
    uint64_t result=0;
    call(p,[&](Runtime& r){
        std::lock_guard<std::mutex> lock(r.mutex);
        auto it=r.leases.find(lease);
        if(it==r.leases.end())return;
        auto& claim=it->second;
        if(!claim.local || !claim.committed || claim.cancelled || claim.local_ack ||
           claim.deadline<=now_ns() || r.stopping)return;
        claim.local_ack=true;result=claim.entry->identity;
    });
    return result;
}
}
