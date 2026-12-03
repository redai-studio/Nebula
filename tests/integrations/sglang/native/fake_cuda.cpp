// CUDA event boundary double: readiness and current device are independent.
static thread_local int current_device=0;
extern "C" int cudaSetDevice(int device) {current_device=device;return 0;}
extern "C" int cudaEventQuery(void* event) {
    auto* words=static_cast<int*>(event);
    if(current_device!=words[1])return 201;
    return __atomic_load_n(words,__ATOMIC_ACQUIRE);
}
extern "C" void fake_cuda_complete(void* event) {
    __atomic_store_n(static_cast<int*>(event),0,__ATOMIC_RELEASE);
}
