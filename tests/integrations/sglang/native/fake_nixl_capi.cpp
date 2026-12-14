// CPU test double for the external NIXL C API. Copies only after progress;
// rejects premature release/deregistration and simulates a partial post error.
#include "vendor/nixl_capi.h"
#include <cassert>
#include <chrono>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <utility>
#include <vector>
struct Desc { uintptr_t addr; size_t len; };
struct nixl_capi_agent_s { std::string name; std::atomic<int> live{0}; std::vector<std::pair<std::string,std::string>> notifs; };
struct nixl_capi_params_s { std::map<std::string,std::string> values; };
struct nixl_capi_backend_s {};
struct nixl_capi_reg_dlist_s { std::vector<Desc> descs; };
struct nixl_capi_xfer_dlist_s { std::vector<Desc> descs; nixl_capi_mem_type_t type; };
struct nixl_capi_opt_args_s { std::string notif; bool enabled=false; };
struct nixl_capi_xfer_req_s { nixl_capi_agent_t source,target; std::vector<Desc> src,dst; std::string notif; int polls=0; bool released=false; std::chrono::steady_clock::time_point ready{}; };
struct nixl_capi_notif_map_s { std::map<std::string,std::vector<std::string>> items; };
static std::map<std::string,nixl_capi_agent_t> agents;
static std::map<std::string,int> source_types;
static std::atomic<int> loads{0}, connections{0}, fail_connect{0};
static std::atomic<int> blocked_stage{0}, entered_stage{0};
static void wait_stage(int stage) {
    if(blocked_stage.load()!=stage)return;
    entered_stage.store(stage);
    while(blocked_stage.load()==stage)std::this_thread::sleep_for(std::chrono::milliseconds(1));
}
extern "C" {
int fake_loads() {return loads.load();}
int fake_connections() {return connections.load();}
void fake_fail_connect(int value) {fail_connect.store(value);}
nixl_capi_status_t nixl_capi_agent_make_connection(nixl_capi_agent_t,const char*,nixl_capi_opt_args_t) {
    const auto status = fail_connect.load() ? NIXL_CAPI_ERROR_BACKEND : NIXL_CAPI_SUCCESS;
    ++connections;
    return status;
}
void fake_block_stage(int stage) {entered_stage.store(0);blocked_stage.store(stage);}
int fake_entered_stage() {return entered_stage.load();}
void fake_unblock_stage() {blocked_stage.store(0);}
int fake_notification_source_type(const char* notification) {return source_types.at(notification);}
int fake_live_transfers() {int total=0;for(auto& a:agents)total+=a.second->live.load();return total;}
const char* fake_last_notification(const char* name) {auto& items=agents.at(name)->notifs;return items.empty()?"":items.back().second.c_str();}
nixl_capi_status_t nixl_capi_create_configured_agent(const char* n,const nixl_capi_agent_config_t* c,nixl_capi_agent_t* a) { assert(c->thread_sync==NIXL_CAPI_THREAD_SYNC_STRICT && c->enable_prog_thread && c->pthr_delay_us==0); *a=new nixl_capi_agent_s{n}; agents[n]=*a; return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_destroy_agent(nixl_capi_agent_t a) { assert(a->live==0); agents.erase(a->name); delete a; return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_create_params(nixl_capi_params_t* p) { *p=new nixl_capi_params_s; return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_params_add(nixl_capi_params_t p,const char* k,const char* v) { p->values[k]=v; return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_destroy_params(nixl_capi_params_t p) { delete p; return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_create_backend(nixl_capi_agent_t,const char* n,nixl_capi_params_t p,nixl_capi_backend_t* b) { assert(std::string(n)=="UCX" && p->values.at("split_batch_size")=="1"); if(!p->values.count("num_threads") || p->values.at("num_threads")!="8")return NIXL_CAPI_ERROR_INVALID_PARAM; *b=new nixl_capi_backend_s; return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_destroy_backend(nixl_capi_backend_t b) { delete b; return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_create_reg_dlist(nixl_capi_mem_type_t,nixl_capi_reg_dlist_t* p) { *p=new nixl_capi_reg_dlist_s; return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_reg_dlist_add_desc(nixl_capi_reg_dlist_t p,uintptr_t a,size_t l,uint64_t,const void*,size_t) { p->descs.push_back({a,l}); return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_register_mem(nixl_capi_agent_t,nixl_capi_reg_dlist_t,nixl_capi_opt_args_t) { return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_deregister_mem(nixl_capi_agent_t a,nixl_capi_reg_dlist_t,nixl_capi_opt_args_t) { assert(a->live==0); return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_destroy_reg_dlist(nixl_capi_reg_dlist_t p) { delete p; return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_get_local_md(nixl_capi_agent_t a,void** p,size_t* l) { *l=a->name.size(); *p=malloc(*l); memcpy(*p,a->name.data(),*l); return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_load_remote_md(nixl_capi_agent_t,const void* p,size_t l,char** n) { ++loads;wait_stage(1);auto name=std::string(static_cast<const char*>(p),l); assert(agents.count(name)); *n=strdup(name.c_str()); return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_create_xfer_dlist(nixl_capi_mem_type_t type,nixl_capi_xfer_dlist_t* p) { *p=new nixl_capi_xfer_dlist_s{{},type}; return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_xfer_dlist_add_desc(nixl_capi_xfer_dlist_t p,uintptr_t a,size_t l,uint64_t) { p->descs.push_back({a,l}); return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_destroy_xfer_dlist(nixl_capi_xfer_dlist_t p) { delete p; return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_create_opt_args(nixl_capi_opt_args_t* p) { *p=new nixl_capi_opt_args_s; return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_opt_args_set_notif_msg(nixl_capi_opt_args_t p,const void* d,size_t l) { p->notif.assign(static_cast<const char*>(d),l); return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_opt_args_set_has_notif(nixl_capi_opt_args_t p,bool b) { p->enabled=b; return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_destroy_opt_args(nixl_capi_opt_args_t p) { delete p; return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_create_xfer_req(nixl_capi_agent_t a,nixl_capi_xfer_op_t op,nixl_capi_xfer_dlist_t s,nixl_capi_xfer_dlist_t t,const char* name,nixl_capi_xfer_req_t* r,nixl_capi_opt_args_t p) {
    if(op==NIXL_CAPI_XFER_OP_READ) {
        assert(!p->enabled && p->notif.empty());
        std::swap(s,t);
    } else {
        assert(op==NIXL_CAPI_XFER_OP_WRITE);
        source_types[p->notif]=s->type;
    }
    *r=new nixl_capi_xfer_req_s{a,agents.at(name),s->descs,t->descs,p->enabled?p->notif:""}; ++a->live; return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_post_xfer_req(nixl_capi_agent_t,nixl_capi_xfer_req_t r,nixl_capi_opt_args_t) { wait_stage(2);if(r->notif.rfind("slow",0)==0)r->ready=std::chrono::steady_clock::now()+std::chrono::milliseconds(80);return r->notif.rfind("post-error",0)==0?NIXL_CAPI_ERROR_BACKEND:NIXL_CAPI_IN_PROG; }
nixl_capi_status_t nixl_capi_get_xfer_status(nixl_capi_agent_t,nixl_capi_xfer_req_t r) {
    if(std::chrono::steady_clock::now()<r->ready)return NIXL_CAPI_IN_PROG;
    if (++r->polls==1) return NIXL_CAPI_IN_PROG;
    if (r->polls==2) {
        size_t si=0,di=0,so=0,dof=0;
        while(si<r->src.size() && di<r->dst.size()) {
            auto n=std::min(r->src[si].len-so,r->dst[di].len-dof);
            memcpy(reinterpret_cast<void*>(r->dst[di].addr+dof),reinterpret_cast<void*>(r->src[si].addr+so),n);
            so+=n; dof+=n;
            if(so==r->src[si].len) {++si; so=0;}
            if(dof==r->dst[di].len) {++di; dof=0;}
        }
        if (!r->notif.empty()) r->target->notifs.emplace_back(r->source->name,r->notif);
    }
    return NIXL_CAPI_SUCCESS;
}
nixl_capi_status_t nixl_capi_release_xfer_req(nixl_capi_agent_t a,nixl_capi_xfer_req_t r) { if(r->polls<2)return NIXL_CAPI_IN_PROG; assert(!r->released);r->released=true;--a->live;return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_destroy_xfer_req(nixl_capi_xfer_req_t r) { assert(r->released); delete r; return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_create_notif_map(nixl_capi_notif_map_t* p) { *p=new nixl_capi_notif_map_s; return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_get_notifs(nixl_capi_agent_t a,nixl_capi_notif_map_t p,nixl_capi_opt_args_t) { for(auto& n:a->notifs)p->items[n.first].push_back(n.second);a->notifs.clear();return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_notif_map_size(nixl_capi_notif_map_t p,size_t* n) { *n=p->items.size(); return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_notif_map_get_agent_at(nixl_capi_notif_map_t p,size_t i,const char** n) { auto it=p->items.begin();std::advance(it,i);*n=it->first.c_str();return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_notif_map_get_notifs_size(nixl_capi_notif_map_t p,const char* a,size_t* n) { *n=p->items.at(a).size();return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_notif_map_get_notif(nixl_capi_notif_map_t p,const char* a,size_t i,const void** d,size_t* n) { auto& s=p->items.at(a).at(i);*d=s.data();*n=s.size();return NIXL_CAPI_SUCCESS; }
nixl_capi_status_t nixl_capi_destroy_notif_map(nixl_capi_notif_map_t p) { delete p; return NIXL_CAPI_SUCCESS; }
}
