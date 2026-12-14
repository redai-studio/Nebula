"""The native service admits and completes hits without Python callbacks."""
import ctypes as C
import json
import os
import pathlib
import socket
import sys
import struct
import subprocess
import base64
import pytest
import time


def _monotonic_ns():
    # Python 3.9 on macOS has a process-relative monotonic epoch. The service
    # uses the system epoch used by supported Python >= 3.10.
    if sys.platform == "darwin" and sys.version_info < (3, 10):
        class Scale(C.Structure):
            _fields_ = [("numer", C.c_uint32), ("denom", C.c_uint32)]
        libc = C.CDLL(None)
        libc.mach_absolute_time.restype = C.c_uint64
        scale = Scale()
        libc.mach_timebase_info(C.byref(scale))
        return libc.mach_absolute_time() * scale.numer // scale.denom
    return time.monotonic_ns()


def _string(value):
    return struct.pack("<I", len(value)) + value


def _vector(values):
    return struct.pack("<I", len(values)) + struct.pack("<" + "Q" * len(values), *values)


def _frame(op, seq, payload=b""):
    body = struct.pack("<BQ", op, seq) + payload
    return struct.pack("<I", len(body)) + body


def _recv(sock):
    def exact(n):
        result = b""
        while len(result) < n:
            part = sock.recv(n - len(result))
            assert part
            result += part
        return result
    size = struct.unpack("<I", exact(4))[0]
    body = exact(size)
    return body[0], struct.unpack_from("<Q", body, 1)[0], body[9:]


@pytest.fixture(scope="module")
def native_binaries(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("native-hit-build")
    root = pathlib.Path(__file__).resolve().parents[3]
    native = root / "python/nebula/integrations/sglang/transfer/native"
    fake = pathlib.Path(__file__).parent / "native/fake_nixl_capi.cpp"
    library, sdk = tmp_path / "progress.so", tmp_path / "fake.so"
    subprocess.run(["c++", "-std=c++17", "-shared", "-fPIC", f"-I{native}",
                    str(fake), "-o", str(sdk)], check=True, capture_output=True)
    built = subprocess.run(["c++", "-std=c++17", "-shared", "-fPIC", "-pthread", f"-I{native}",
                    str(native / "progress.cpp"), str(native / "nixl_transport.cpp"),
                    "-o", str(library)], capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    subprocess.run(["c++", "-std=c++17", "-shared", "-fPIC",
        str(fake.parent / "fake_cuda.cpp"), "-o", str(tmp_path / "libcudart.so")],
        check=True, capture_output=True)
    for name in ("libcudart.so.13", "libcudart.so.12"):
        (tmp_path / name).symlink_to("libcudart.so")
    return library, sdk


def _runtime(tmp_path, native_binaries):
    library, sdk = native_binaries
    lib = C.CDLL(str(library))
    lib.nb_hit_create.argtypes = [C.c_char_p] * 3
    lib.nb_hit_create.restype = C.c_void_p
    socket_path = "/tmp/nbhit-%s-%s.sock" % (os.getpid(), id(tmp_path))
    lib.nb_hit_error.argtypes = [C.c_void_p]
    lib.nb_hit_error.restype = C.c_char_p
    p = lib.nb_hit_create(str(sdk).encode(), socket_path.encode(),
                          json.dumps({"ready": True}).encode())
    assert p, lib.nb_hit_error(None)
    for name in ("start", "clear"):
        getattr(lib, "nb_hit_" + name).argtypes = [C.c_void_p]
    lib.nb_hit_publish.argtypes = [C.c_void_p,C.c_void_p,C.c_uint64,C.c_void_p,C.c_uint32,
                                   C.c_void_p,C.c_uint32,C.c_int64,C.c_int,C.c_uint64]
    lib.nb_hit_publish.restype = C.c_uint64
    lib.nb_hit_pin_count.argtypes = [C.c_void_p,C.c_void_p,C.c_uint64]
    lib.nb_hit_pin_count.restype = C.c_uint64
    lib.nb_hit_retire.argtypes = [C.c_void_p,C.c_void_p,C.c_uint64]
    lib.nb_hit_has_events.argtypes = [C.c_void_p]
    lib.nb_hit_drain_released.argtypes = [C.c_void_p,C.c_void_p,C.c_uint32]
    lib.nb_hit_drain_touches.argtypes = [C.c_void_p,C.c_void_p,C.c_uint32]
    lib.nb_hit_ack_touches.argtypes = [C.c_void_p,C.c_uint64]
    lib.nb_hit_take_local.argtypes = [C.c_void_p,C.c_uint64]
    lib.nb_hit_take_local.restype = C.c_uint64
    lib.nb_hit_destroy.argtypes = [C.c_void_p]
    for name in ("register_memory", "geometry"):
        getattr(lib, "nb_hit_" + name).argtypes = [C.c_void_p,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p,C.c_uint32] if name=="register_memory" else [C.c_void_p,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_uint32]
    lib.nb_hit_set_timeout.argtypes = [C.c_void_p,C.c_uint64]
    assert lib.nb_hit_set_timeout(p,1_000_000_000)==0
    lib.nb_hit_stats.argtypes = [C.c_void_p,C.c_void_p]
    lib.nb_hit_clock_seed.argtypes = [C.c_void_p,C.c_uint64]
    lib.nb_hit_clock_next.argtypes = [C.c_void_p]
    lib.nb_hit_clock_next.restype = C.c_uint64
    return lib, p, socket_path, sdk


def test_native_socket_hit_collision_touch_and_retirement(tmp_path, native_binaries):
    lib, p, socket_path, sdk = _runtime(tmp_path, native_binaries)
    key = C.create_string_buffer(b"0123456789abcdef",16)
    tokens = (C.c_int32*2)(11,22)
    indices = (C.c_int64*2)(0,1)
    generation = lib.nb_hit_publish(p,key,123,tokens,2,indices,2,-1,0,0)
    assert lib.nb_hit_clock_seed(p,100)==0
    assert lib.nb_hit_clock_next(p)==100
    assert generation and lib.nb_hit_start(p) == 0
    sock = socket.socket(socket.AF_UNIX)
    sock.settimeout(3)
    sock.connect(socket_path)
    def prepare(seq, room, ids):
        payload = key.raw + struct.pack("<QIQI", room, 3, _monotonic_ns()+2_000_000_000, 2)
        payload += struct.pack("<ii", *ids) + _string(b"rid") + b"\1"
        sock.sendall(_frame(2,seq,payload))
        op,rseq,data = _recv(sock)
        assert (op,rseq)==(0x82,seq)
        return struct.unpack("<Q",data)[0]
    try:
        assert prepare(1,100,(11,23)) == 0  # key collision must compare actual tokens.
        lease = prepare(2,101,(11,22))
        assert lease and lib.nb_hit_pin_count(p,key,generation)==1
        snapshot=lib.nb_hit_pin_snapshot
        snapshot.argtypes=[C.c_void_p,C.c_void_p,C.c_uint32,C.POINTER(C.c_uint32)]
        values=(C.c_uint64*3)(91,92,93);count=C.c_uint32()
        assert snapshot(p,values,0,C.byref(count))==-1 and count.value==1
        assert list(values)==[91,92,93]  # Never publish a truncated snapshot.
        assert snapshot(p,values,1,C.byref(count))==0 and count.value==1
        assert list(values)==[123,generation,1]
        assert lib.nb_hit_publish(p,key,123,tokens,2,indices,2,-1,1,0)==0
        assert lib.nb_hit_retire(p,key,generation)==0
        assert not lib.nb_hit_has_events(p)
        sock.sendall(_frame(3,3,struct.pack("<Q",lease)))
        events=[]
        while True:
            op,seq,data=_recv(sock)
            if seq==3: break
            events.append(data)
        assert any(event[8]==1 for event in events)
        assert lib.nb_hit_has_events(p)  # Touch only; the local lease is still pinned.
        assert lib.nb_hit_take_local(p,lease)==123
        assert lib.nb_hit_take_local(p,lease)==0
        while not any(event[8]==2 for event in events):
            events.append(_recv(sock)[2])
        assert lib.nb_hit_pin_count(p,key,generation)==0
        assert lib.nb_hit_retire(p,key,generation)==0  # delivered touch still protects recency.
        assert snapshot(p,values,1,C.byref(count))==0 and count.value==1
        assert list(values)==[123,generation,1]
        touches=(C.c_uint64*3)()
        assert lib.nb_hit_drain_touches(p,touches,1)==1
        assert lib.nb_hit_has_events(p)  # Release only.
        released=C.c_uint64()
        assert lib.nb_hit_drain_released(p,C.byref(released),1)==1 and released.value==123
        assert not lib.nb_hit_has_events(p)
        assert touches[0]==123 and touches[1]==generation and touches[2]==101
        assert lib.nb_hit_clock_next(p)==102
        assert lib.nb_hit_publish(p,key,123,tokens,2,indices,2,-1,1,0)==0
        assert lib.nb_hit_retire(p,key,generation)==0
        other_lease = prepare(24,1001,(11,22))
        assert other_lease
        assert snapshot(p,values,1,C.byref(count))==0 and count.value==1
        assert list(values)==[123,generation,2]
        assert lib.nb_hit_ack_touches(p,touches[2])==0
        assert snapshot(p,values,1,C.byref(count))==0 and count.value==1
        assert list(values)==[123,generation,1]  # ACK cannot drop the other lease's pin.
        sock.sendall(_frame(4,25,struct.pack("<Q",other_lease)))
        assert _recv(sock)==(0x84,25,b"")
        assert snapshot(p,None,0,C.byref(count))==0 and count.value==0
        newer = lib.nb_hit_publish(p,key,123,tokens,2,indices,2,-1,1,0)
        assert newer > generation
        assert lib.nb_hit_retire(p,key,newer)==1
        counters=(C.c_uint64*7)()
        assert lib.nb_hit_stats(p,counters)==0
        assert list(counters)==[2,1,0,1,1,0,0]

        # A prepared rank may expire after another TP rank has committed.
        # Recovery must replay its explicit no-DMA failure, not lose the proof.
        prepared_generation=lib.nb_hit_publish(p,key,123,tokens,2,indices,2,-1,0,0)
        assert prepared_generation
        expired=_prepare(sock,20,102,key,local=True,timeout_ns=10_000_000)
        assert expired
        sock.close();time.sleep(.03)
        sock=socket.socket(socket.AF_UNIX);sock.settimeout(3);sock.connect(socket_path)
        sock.sendall(_frame(8,21,struct.pack("<Q",expired)))
        assert _recv(sock)==(0x88,21,b"\1")
        replay=[]
        terminal=_until_terminal(sock,replay)
        assert [item[8] for item in replay]==[3] and b"before DMA" in terminal
        assert lib.nb_hit_take_local(p,expired)==0
        sock.sendall(_frame(6,22,struct.pack("<QI",102,3)))
        assert _recv(sock)==(0x86,22,b"")
        sock.sendall(_frame(8,23,struct.pack("<Q",expired)))
        assert _recv(sock)==(0x88,23,b"\0")
        assert lib.nb_hit_clear(p)==0
    finally:
        sock.close()
        lib.nb_hit_destroy(p)


class _Config(C.Structure):
    _fields_ = [("progress",C.c_bool),("listen",C.c_bool),("port",C.c_int),
                ("sync",C.c_int),("workers",C.c_uint),("progress_delay",C.c_uint64),
                ("listen_delay",C.c_uint64),("telemetry",C.c_bool)]


def _handle(room, key, destination, state, notification=b"kv", *, state_indices=(0,)):
    payload=struct.pack("<QIiiQB",room,3,-1,-1,1,0)
    for item in (b"",key.raw.hex().encode(),base64.b64encode(b"existing-target"),notification,b"mamba"):
        payload+=_string(item)
    for values in ([C.addressof(destination)],[8],[C.addressof(state)],[16],[2],[0,1],state_indices):
        payload+=_vector(values)
    return payload


def _prepare(sock,seq,room,key,local=False,timeout_ns=2_000_000_000):
    payload=key.raw+struct.pack("<QIQI",room,3,_monotonic_ns()+timeout_ns,2)
    payload+=struct.pack("<ii",11,22)+_string(b"rid")+bytes([local])
    sock.sendall(_frame(2,seq,payload))
    op,rseq,data=_recv(sock)
    assert (op,rseq)==(0x82,seq)
    return struct.unpack("<Q",data)[0]


def _until_reply(sock, sequence):
    events=[]
    while True:
        op,seq,payload=_recv(sock)
        if seq==sequence:return events
        assert op==0x40
        events.append(payload)


def _until_terminal(sock,events):
    while not any(item[8] in (2,3) for item in events):
        op,seq,payload=_recv(sock)
        assert (op,seq)==(0x40,0)
        events.append(payload)
    return [item for item in events if item[8] in (2,3)][0]


@pytest.mark.parametrize("connect_error", [False, True])
def test_native_remote_dma_cancel_and_early_handle_fallback(tmp_path,native_binaries,connect_error):
    lib,p,path,sdk_path=_runtime(tmp_path,native_binaries)
    sdk=C.CDLL(str(sdk_path))
    sdk.nixl_capi_create_configured_agent.argtypes=[C.c_char_p,C.POINTER(_Config),C.POINTER(C.c_void_p)]
    sdk.nixl_capi_destroy_agent.argtypes=[C.c_void_p]
    sdk.fake_last_notification.argtypes=[C.c_char_p]
    sdk.fake_last_notification.restype=C.c_char_p
    sdk.fake_notification_source_type.argtypes=[C.c_char_p]
    target=C.c_void_p()
    assert sdk.nixl_capi_create_configured_agent(b"existing-target",C.byref(_Config(True,False,0,1,0,0,0,False)),C.byref(target))==0
    source=(C.c_int64*4)(10,999,30,999)
    state=(C.c_int64*4)(1,2,3,4)
    dst=(C.c_int64*2)()
    dst_state=(C.c_int64*2)()
    key=C.create_string_buffer(b"0123456789abcdef",16)
    tokens=(C.c_int32*2)(11,22)
    indices=(C.c_int64*2)(0,1)
    def u64(*items):return (C.c_uint64*len(items))(*items)
    for buffer in (source,state):
        assert lib.nb_hit_register_memory(p,0,u64(C.addressof(buffer)),u64(C.sizeof(buffer)),u64(0),1)==0
    for kind in (0,2):
        assert lib.nb_hit_geometry(p,kind,u64(C.addressof(source)),u64(16),u64(8),u64(0),1)==0
    for kind in (1,3):
        assert lib.nb_hit_geometry(p,kind,u64(C.addressof(state)),u64(16),u64(16),u64(0),1)==0
    generation=lib.nb_hit_publish(p,key,123,tokens,2,indices,2,1,1,0)
    scratch = u64(0, 0)
    guard = u64(1234, 31, 5678, 32)
    tails = u64(C.addressof(guard) + 8, C.addressof(guard) + 24)
    lib.nb_hit_peer_scratch.argtypes = [C.c_void_p, C.c_uint64, C.c_uint32, C.c_uint32, C.c_uint32]
    assert lib.nb_hit_peer_scratch(p, C.addressof(source), 0, 2, 8) < 0
    assert lib.nb_hit_peer_scratch(p, C.addressof(scratch), 0, 2, 8) == 0
    assert generation and lib.nb_hit_start(p)==0
    admission=socket.socket(socket.AF_UNIX)
    control=socket.socket(socket.AF_UNIX)
    for sock in (admission,control):sock.settimeout(3);sock.connect(path)
    try:
        lib.nb_hit_prime_peer.argtypes = [C.c_void_p, C.c_char_p, C.c_uint32, C.c_void_p, C.c_uint32]
        loads, connects = sdk.fake_loads(), sdk.fake_connections()
        sdk.fake_fail_connect(int(connect_error))
        try:
            peer = base64.b64encode(b"existing-target")
            assert lib.nb_hit_prime_peer(p, peer, 0, tails, 1) < 0
            assert lib.nb_hit_prime_peer(p, peer, 0, tails, 2) == 0
            deadline = time.monotonic() + 2
            while sdk.fake_connections() == connects and time.monotonic() < deadline:
                time.sleep(.001)
            assert sdk.fake_connections() == connects + 1
            assert sdk.fake_loads() == loads + 1
            expected = [0, 0] if connect_error else [31, 32]
            while (list(scratch) != expected or sdk.fake_live_transfers()) and time.monotonic() < deadline:
                time.sleep(.001)
            assert list(scratch) == expected and list(guard) == [1234, 31, 5678, 32]
            assert not sdk.fake_live_transfers() and not sdk.fake_last_notification(b"existing-target")
            assert lib.nb_hit_pin_count(p, key, generation) == 0
        finally:
            sdk.fake_fail_connect(0)
        # An H on a separate connection can arrive before PREPARE/COMMIT.
        raw=_handle(200,key,dst,dst_state)
        control.sendall(_frame(5,10,raw))
        assert _recv(control)[:2]==(0x85,10)
        assert list(dst)==[0,0]
        lease=_prepare(admission,1,200,key)
        assert lease
        admission.sendall(_frame(3,2,struct.pack("<Q",lease)))
        events=_until_reply(admission,2)
        terminal=_until_terminal(admission,events)
        assert terminal[8]==2
        assert sdk.fake_loads() == loads + 1 + int(connect_error)
        assert list(dst)==[10,30]  # interleaved host gaps are never transmitted.
        assert list(dst_state)==[3,4]
        assert sdk.fake_last_notification(b"existing-target")==b"mamba|r0_0"
        assert lib.nb_hit_pin_count(p,key,generation)==0

        # Miss/DECLINE must forward early and future H only to its original connection.
        missed=C.create_string_buffer(b"fedcba9876543210",16)
        raw_miss=_handle(201,missed,dst,dst_state)
        control.sendall(_frame(5,11,raw_miss))
        assert _recv(control)[:2]==(0x85,11)
        assert _prepare(admission,3,201,missed)==0
        op,seq,payload=_recv(control)
        assert (op,seq,payload[8],payload[13:])==(0x40,0,4,raw_miss)
        control.sendall(_frame(5,12,raw_miss))
        forwarded=_until_reply(control,12)
        assert len(forwarded)==1 and forwarded[0][13:]==raw_miss
        control.sendall(_frame(10,14,struct.pack("<QI",201,3)))
        assert _recv(control)==(0x8a,14,b"")

        # CANCEL after submit acknowledges immediately but retains all source pins
        # until the deliberately slow external DMA has really terminated.
        control.sendall(_frame(5,13,_handle(202,key,dst,dst_state,b"slow-kv")))
        assert _recv(control)[:2]==(0x85,13)
        cancelled=_prepare(admission,4,202,key)
        admission.sendall(_frame(3,5,struct.pack("<Q",cancelled)))
        events=_until_reply(admission,5)
        deadline=time.time()+1
        while sdk.fake_live_transfers()==0 and time.time()<deadline:time.sleep(.001)
        assert sdk.fake_live_transfers()>0
        admission.sendall(_frame(7,6,struct.pack("<Q",cancelled)))
        events+=_until_reply(admission,6)
        assert lib.nb_hit_pin_count(p,key,generation)==1
        terminal=_until_terminal(admission,events)
        assert terminal[8]==3 and b"cancelled" in terminal
        assert sdk.fake_live_transfers()==0 and lib.nb_hit_pin_count(p,key,generation)==0
        admission.sendall(_frame(7,7,struct.pack("<Q",cancelled)))
        assert _recv(admission)==(0x87,7,b"")  # terminal CANCEL is idempotent.

        # A separate process completes H/PREPARE/COMMIT and receives actual DMA
        # terminal while this interpreter holds the GIL inside PyDLL.usleep.
        child_code = """
import base64, ctypes, importlib.util, socket, struct, sys, time
spec=importlib.util.spec_from_file_location("wire_fixture",sys.argv[1])
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
s=socket.socket(socket.AF_UNIX);s.settimeout(3);s.connect(sys.argv[2])
print("ready",flush=True);sys.stdin.readline();time.sleep(.03)
s.sendall(m._frame(5,1,base64.b64decode(sys.argv[3])))
assert m._recv(s)[:2]==(0x85,1)
key=ctypes.create_string_buffer(bytes.fromhex(sys.argv[4]),16)
lease=m._prepare(s,2,203,key)
assert lease
s.sendall(m._frame(3,3,struct.pack("<Q",lease)))
events=m._until_reply(s,3)
assert m._until_terminal(s,events)[8]==2
print(m._monotonic_ns(),flush=True)
"""
        child=subprocess.Popen([sys.executable,"-c",child_code,str(pathlib.Path(__file__).resolve()),
            path,base64.b64encode(_handle(203,key,dst,dst_state)).decode(),key.raw.hex()],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        assert child.stdout.readline().strip()=="ready"
        child.stdin.write("go\n");child.stdin.flush()
        libc=C.PyDLL(None)
        libc.usleep.argtypes=[C.c_uint]
        before=_monotonic_ns()
        assert libc.usleep(400000)==0
        after=_monotonic_ns()
        output,error=child.communicate(timeout=3)
        assert child.returncode==0,error
        completed=int(output.strip())
        assert before < completed < after
        counters=(C.c_uint64*7)()
        assert lib.nb_hit_stats(p,counters)==0
        assert list(counters)==[3,3,3,0,2,1,0]

        # The source deadline may expire before the external DMA terminates.
        # Its terminal proof must survive disconnect past that deadline until ACK.
        control.sendall(_frame(5,15,_handle(204,key,dst,dst_state,b"slow-kv")))
        assert _recv(control)[:2]==(0x85,15)
        late=_prepare(admission,8,204,key,timeout_ns=35_000_000)
        assert late
        admission.sendall(_frame(3,9,struct.pack("<Q",late)))
        _until_reply(admission,9)
        deadline=time.monotonic()+1
        while sdk.fake_live_transfers()==0 and time.monotonic()<deadline:time.sleep(.001)
        assert sdk.fake_live_transfers()>0
        admission.close()
        time.sleep(.12)
        assert sdk.fake_live_transfers()==0
        admission=socket.socket(socket.AF_UNIX);admission.settimeout(3);admission.connect(path)
        admission.sendall(_frame(8,1,struct.pack("<Q",late)))
        assert _recv(admission)==(0x88,1,b"\1")
        replay=[]
        terminal=_until_terminal(admission,replay)
        assert terminal[8]==3 and b"deadline" in terminal
        assert any(item[8]==1 for item in replay)
        assert lib.nb_hit_pin_count(p,key,generation)==0
        admission.sendall(_frame(6,17,struct.pack("<QI",204,3)))
        assert _recv(admission)==(0x86,17,b"")
        admission.sendall(_frame(8,18,struct.pack("<Q",late)))
        assert _recv(admission)==(0x88,18,b"\1")
        assert _until_terminal(admission,[])[8]==3  # DECLINE cannot erase a committed proof.
        # Repeating COMMIT after terminal replays but never submits/touches again.
        admission.sendall(_frame(3,2,struct.pack("<Q",late)))
        repeated=_until_reply(admission,2)
        assert [item[8] for item in repeated]==[1,3]
        assert lib.nb_hit_stats(p,counters)==0
        assert list(counters)==[4,4,4,0,2,2,0]
        admission.sendall(_frame(9,3,struct.pack("<Q",late)))
        assert _recv(admission)==(0x89,3,b"")
        admission.sendall(_frame(8,4,struct.pack("<Q",late)))
        assert _recv(admission)==(0x88,4,b"\0")

        # Ordinary tier0 entries may use a DRAM-backed main KV pool too.
        dram_key=C.create_string_buffer(b"fedcba9876543210",16)
        assert lib.nb_hit_publish(p,dram_key,124,tokens,2,indices,2,1,0,0)
        control.sendall(_frame(5,16,_handle(205,dram_key,dst,dst_state)))
        assert _recv(control)==(0x85,16,b"")
        dram_lease=_prepare(admission,5,205,dram_key)
        assert dram_lease
        admission.sendall(_frame(3,6,struct.pack("<Q",dram_lease)))
        events=_until_reply(admission,6)
        assert _until_terminal(admission,events)[8]==2
        assert sdk.fake_notification_source_type(b"kv")==0
        assert sdk.fake_notification_source_type(b"mamba|r0_0")==0
        assert list(dst)==[10,30] and list(dst_state)==[3,4]
    finally:
        admission.close();control.close()
        lib.nb_hit_destroy(p)
        sdk.nixl_capi_destroy_agent(target)


def test_pending_gpu_indices_wait_for_event_on_source_device(tmp_path,native_binaries):
    library,sdk=native_binaries
    # CUDA is isolated in a child so a test double cannot shadow a real CUDA
    # runtime imported by other tests in the same pytest process.
    code = """
import ctypes as C, importlib.util, pathlib, socket, struct, sys, time
spec=importlib.util.spec_from_file_location("wire_fixture",sys.argv[1])
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
lib,p,path,sdkpath=m._runtime(pathlib.Path(sys.argv[2]),(pathlib.Path(sys.argv[3]),pathlib.Path(sys.argv[4])))
sdk=C.CDLL(str(sdkpath));sdk.nixl_capi_create_configured_agent.argtypes=[C.c_char_p,C.POINTER(m._Config),C.POINTER(C.c_void_p)]
sdk.nixl_capi_destroy_agent.argtypes=[C.c_void_p]
target=C.c_void_p();assert sdk.nixl_capi_create_configured_agent(b"existing-target",C.byref(m._Config(True,False,0,1,0,0,0,False)),C.byref(target))==0
src=(C.c_int64*10)(*range(0,100,10));dst=(C.c_int64*2)();state=(C.c_int64*2)()
def u64(*items):return (C.c_uint64*len(items))(*items)
assert lib.nb_hit_register_memory(p,0,u64(C.addressof(src)),u64(C.sizeof(src)),u64(0),1)==0
gpu=(C.c_int64*2)()
assert lib.nb_hit_register_memory(p,1,u64(C.addressof(gpu)),u64(C.sizeof(gpu)),u64(3),1)==0
assert lib.nb_hit_geometry(p,0,u64(C.addressof(gpu)),u64(8),u64(8),u64(3),1)==0
assert lib.nb_hit_geometry(p,2,u64(C.addressof(src)),u64(8),u64(8),u64(0),1)==0
key=C.create_string_buffer(b"0123456789abcdef",16);tokens=(C.c_int32*2)(11,22);indices=(C.c_int64*2)(0,0)
event=(C.c_int*2)(34,3)
generation=lib.nb_hit_publish(p,key,123,tokens,2,indices,2,-1,1,C.addressof(event));assert generation
assert lib.nb_hit_pin_count(p,key,generation)==1
assert lib.nb_hit_retire(p,key,generation)==0 and lib.nb_hit_clear(p)<0
other_key=C.create_string_buffer(b"fedcba9876543210",16);other_event=(C.c_int*2)(34,3)
other=lib.nb_hit_publish(p,other_key,124,tokens,2,indices,2,-1,1,C.addressof(other_event));assert other
assert lib.nb_hit_retire(p,other_key,other)==0
snapshot=lib.nb_hit_pin_snapshot
snapshot.argtypes=[C.c_void_p,C.c_void_p,C.c_uint32,C.POINTER(C.c_uint32)]
values=(C.c_uint64*6)(91,92,93,94,95,96);count=C.c_uint32()
assert snapshot(p,values,1,C.byref(count))==-1 and count.value==2
assert list(values)==[91,92,93,94,95,96]
assert snapshot(p,values,2,C.byref(count))==0 and count.value==2
assert list(values)==[123,generation,1,124,other,1]
assert lib.nb_hit_start(p)==0
cuda=C.CDLL(str(pathlib.Path(sdkpath).parent/"libcudart.so"));cuda.fake_cuda_complete.argtypes=[C.c_void_p]
cuda.fake_cuda_complete(C.addressof(other_event))
deadline=time.time()+1
while lib.nb_hit_pin_count(p,other_key,other) and time.time()<deadline:time.sleep(.001)
assert snapshot(p,values,2,C.byref(count))==0 and count.value==1
assert list(values[:3])==[123,generation,1]
assert lib.nb_hit_retire(p,other_key,other)==1
assert lib.nb_hit_clear(p)<0
s=socket.socket(socket.AF_UNIX);s.settimeout(.05);s.connect(path)
payload=key.raw+struct.pack("<QIQI",300,3,m._monotonic_ns()+2_000_000_000,2)+struct.pack("<ii",11,22)+m._string(b"rid")+bytes([0])
s.sendall(m._frame(2,1,payload))
try:s.recv(1);raise AssertionError("PREPARE replied before its producer event")
except socket.timeout:pass
assert lib.nb_hit_pin_count(p,key,generation)==1
indices[0]=7;indices[1]=8
cuda=C.CDLL(str(pathlib.Path(sdkpath).parent/"libcudart.so"));cuda.fake_cuda_complete.argtypes=[C.c_void_p];cuda.fake_cuda_complete(C.addressof(event))
s.settimeout(3);op,seq,data=m._recv(s);assert (op,seq)==(0x82,1)
lease=struct.unpack("<Q",data)[0];assert lease
s.sendall(m._frame(5,2,m._handle(300,key,dst,state)));assert m._recv(s)[:2]==(0x85,2)
s.sendall(m._frame(3,3,struct.pack("<Q",lease)));events=m._until_reply(s,3)
assert m._until_terminal(s,events)[8]==2
assert list(dst)==[70,80],list(dst)
s.close();lib.nb_hit_destroy(p);sdk.nixl_capi_destroy_agent(target)
"""
    environment=dict(os.environ)
    environment["DYLD_LIBRARY_PATH" if sys.platform=="darwin" else "LD_LIBRARY_PATH"]=str(sdk.parent)
    result=subprocess.run([sys.executable,"-c",code,str(pathlib.Path(__file__).resolve()),
        str(tmp_path),str(library),str(sdk)],env=environment,capture_output=True,text=True,timeout=10)
    assert result.returncode==0,result.stdout+result.stderr


def test_orphan_handle_expiry_forwards_until_ack_then_reclaims_room(tmp_path,native_binaries):
    lib,p,path,sdk=_runtime(tmp_path,native_binaries)
    assert lib.nb_hit_set_timeout(p,20_000_000)==0
    assert lib.nb_hit_start(p)==0
    key=C.create_string_buffer(b"0123456789abcdef",16)
    dst=(C.c_int64*2)();state=(C.c_int64*2)()
    raw=_handle(400,key,dst,state)
    sock=socket.socket(socket.AF_UNIX);sock.settimeout(3);sock.connect(path)
    try:
        sock.sendall(_frame(5,1,raw));assert _recv(sock)[:2]==(0x85,1)
        op,seq,data=_recv(sock)
        assert (op,seq,data[8],data[13:])==(0x40,0,4,raw)
        sock.close()
        sock=socket.socket(socket.AF_UNIX);sock.settimeout(3);sock.connect(path)
        sock.sendall(_frame(1,2))
        assert _recv(sock)[:2]==(0x81,2)
        op,seq,data=_recv(sock)
        assert (op,seq,data[8],data[13:])==(0x40,0,4,raw)
        sock.sendall(_frame(10,3,struct.pack("<QI",400,3)))
        # Expiry/reconnect can repeat delivery until Scheduler's ACK10.
        _until_reply(sock,3)
        time.sleep(.04)
        tokens=(C.c_int32*2)(11,22);indices=(C.c_int64*2)(0,1)
        assert lib.nb_hit_publish(p,key,123,tokens,2,indices,2,-1,0,0)
        lease=_prepare(sock,4,400,key,local=True)
        assert lease  # Expired+ACKed fallback tombstone no longer rejects the room.
        sock.sendall(_frame(3,5,struct.pack("<Q",lease)))
        events=_until_reply(sock,5)
        assert lib.nb_hit_take_local(p,lease)==123
        assert _until_terminal(sock,events)[8]==2
    finally:
        sock.close();lib.nb_hit_destroy(p)


@pytest.mark.parametrize("blocked_stage", [1, 2])
def test_blocked_sdk_does_not_block_hit_ingress(tmp_path, native_binaries, blocked_stage):
    lib,p,path,sdk_path=_runtime(tmp_path,native_binaries)
    sdk=C.CDLL(str(sdk_path))
    sdk.nixl_capi_create_configured_agent.argtypes=[C.c_char_p,C.POINTER(_Config),C.POINTER(C.c_void_p)]
    sdk.nixl_capi_destroy_agent.argtypes=[C.c_void_p]
    sdk.fake_block_stage.argtypes=[C.c_int]
    target=C.c_void_p()
    assert sdk.nixl_capi_create_configured_agent(b"existing-target",C.byref(_Config(True,False,0,1,0,0,0,False)),C.byref(target))==0
    source=(C.c_int64*2)(10,30);dst=(C.c_int64*2)();state=(C.c_int64*2)()
    u64=lambda *items:(C.c_uint64*len(items))(*items)
    assert lib.nb_hit_register_memory(p,0,u64(C.addressof(source)),u64(C.sizeof(source)),u64(0),1)==0
    assert lib.nb_hit_geometry(p,0,u64(C.addressof(source)),u64(8),u64(8),u64(0),1)==0
    key=C.create_string_buffer(b"0123456789abcdef",16)
    tokens=(C.c_int32*2)(11,22);indices=(C.c_int64*2)(0,1)
    generation=lib.nb_hit_publish(p,key,123,tokens,2,indices,2,-1,0,0)
    assert generation and lib.nb_hit_start(p)==0
    first=socket.socket(socket.AF_UNIX);second=socket.socket(socket.AF_UNIX)
    for sock in (first,second):sock.settimeout(2);sock.connect(path)
    try:
        sdk.fake_block_stage(blocked_stage)
        first.sendall(_frame(5,1,_handle(500,key,dst,state)))
        assert _recv(first)[:2]==(0x85,1)
        lease=_prepare(first,2,500,key)
        first.sendall(_frame(3,3,struct.pack("<Q",lease)))
        events=_until_reply(first,3)
        deadline=time.monotonic()+1
        while sdk.fake_entered_stage()!=blocked_stage and time.monotonic()<deadline:time.sleep(.001)
        assert sdk.fake_entered_stage()==blocked_stage
        # The SDK call cannot return until explicitly unblocked. PREPARE must
        # nevertheless acquire another source pin and reply on its own thread.
        second.settimeout(.25)
        other=_prepare(second,4,501,key,local=True)
        assert other and lib.nb_hit_pin_count(p,key,generation)==2
        second.sendall(_frame(4,5,struct.pack("<Q",other)))
        assert _recv(second)==(0x84,5,b"")
        assert lib.nb_hit_retire(p,key,generation)==0
        if blocked_stage==1:
            first.sendall(_frame(7,6,struct.pack("<Q",lease)))
            events+=_until_reply(first,6)
            assert lib.nb_hit_pin_count(p,key,generation)==1
            sdk.fake_unblock_stage()
            assert _until_terminal(first,events)[8]==3
            assert lib.nb_hit_pin_count(p,key,generation)==0
        else:
            # Shutdown must also retain registration/pins until the blocked
            # post returns and its real external DMA completes and releases.
            import threading
            release=threading.Timer(.03,sdk.fake_unblock_stage)
            release.start()
            before=time.monotonic()
            lib.nb_hit_destroy(p);p=None
            release.join()
            assert time.monotonic()-before>=.02
        assert sdk.fake_live_transfers()==0 and list(dst)==[10,30]
    finally:
        sdk.fake_unblock_stage()
        first.close();second.close()
        if p:lib.nb_hit_destroy(p)
        sdk.nixl_capi_destroy_agent(target)


@pytest.mark.parametrize("notif,expected", [(b"kv", 1), (b"post-error", -1)])
def test_recomputed_device_kv_post_once(tmp_path, native_binaries, notif, expected):
    # Bind the fake CUDA device only in the isolated SDK test process.
    library, sdk = native_binaries
    env = dict(os.environ)
    env["DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"] = str(sdk.parent)
    subprocess.run([sys.executable, "-c",
        "import runpy, sys, pathlib; runpy.run_path(sys.argv[1])['_check_post']("
        "pathlib.Path(sys.argv[2]),tuple(map(pathlib.Path,sys.argv[3:5])),"
        "sys.argv[5].encode(),int(sys.argv[6]))",
        __file__, str(tmp_path), str(library), str(sdk), notif.decode(), str(expected)],
        env=env, check=True, timeout=10)


def _check_post(tmp_path, native_binaries, notif, expected):
    import threading

    lib, p, _, sdk_path = _runtime(tmp_path, native_binaries)
    sdk = C.CDLL(str(sdk_path))
    sdk.fake_last_notification.restype = C.c_char_p
    target = C.c_void_p()
    config = _Config(True, False, 0, 1, 0, 0, 0, False)
    assert sdk.nixl_capi_create_configured_agent(
        b"existing-target", C.byref(config), C.byref(target)
    ) == 0
    lib.nb_hit_post_kv.argtypes = [
        C.c_void_p, C.c_void_p, C.POINTER(C.c_int32), C.c_uint32, C.c_void_p, C.c_uint32,
    ]
    lib.nb_hit_post_kv.restype = C.c_uint64
    lib.nb_hit_poll_kv.argtypes = [C.c_void_p, C.c_uint64]
    key = C.create_string_buffer(b"0123456789abcdef", 16)
    src = (C.c_int64 * 4)(11, 22, 33, 44)
    dst, state = (C.c_int64 * 2)(), (C.c_int64 * 2)()
    slots = (C.c_int32 * 2)(3, 1)
    handle = _handle(500, key, dst, state, notif, state_indices=())
    base = C.byref(C.c_uint64(C.addressof(src)))
    zero, size = C.byref(C.c_uint64(0)), C.byref(C.c_uint64(8))
    watchdog = threading.Timer(3, sdk.fake_unblock_stage)
    try:
        assert lib.nb_hit_register_memory(p, 1, base, C.byref(C.c_uint64(C.sizeof(src))), zero, 1) == 0
        assert lib.nb_hit_geometry(p, 0, base, size, size, zero, 1) == 0
        assert lib.nb_hit_start(p) == 0
        sdk.fake_block_stage(2)
        watchdog.start()
        ticket = lib.nb_hit_post_kv(p, key, slots, len(slots), handle, len(handle))
        assert ticket
        deadline = time.monotonic() + 1
        while sdk.fake_entered_stage() != 2 and time.monotonic() < deadline:
            time.sleep(.001)
        assert sdk.fake_entered_stage() == 2
        assert lib.nb_hit_poll_kv(p, ticket) == 0
        assert lib.nb_hit_clear(p) < 0
        assert list(dst) == [0, 0]
        sdk.fake_unblock_stage()
        deadline = time.monotonic() + 2
        while (result := lib.nb_hit_poll_kv(p, ticket)) == 0 and time.monotonic() < deadline:
            time.sleep(.001)
        assert result == expected
        assert lib.nb_hit_poll_kv(p, ticket) == -2
        assert lib.nb_hit_clear(p) == 0
        assert not sdk.fake_live_transfers()
        lib.nb_hit_destroy(p)
        p = None
        assert list(dst) == [44, 22]
        assert sdk.fake_last_notification(b"existing-target") == notif + b"|r1"
        assert sdk.fake_notification_source_type(notif + b"|r1") == 1

        # The fake SDK finishes DMA even after a negative post. Never retry it.
        inbox, agent, count = C.c_void_p(), C.c_char_p(), C.c_size_t()
        assert sdk.nixl_capi_create_notif_map(C.byref(inbox)) == 0
        try:
            assert sdk.nixl_capi_get_notifs(target, inbox, None) == 0
            assert sdk.nixl_capi_notif_map_get_agent_at(inbox, 0, C.byref(agent)) == 0
            assert sdk.nixl_capi_notif_map_get_notifs_size(inbox, agent, C.byref(count)) == 0
            assert count.value == 1
        finally:
            sdk.nixl_capi_destroy_notif_map(inbox)
    finally:
        watchdog.cancel()
        sdk.fake_unblock_stage()
        if p:
            lib.nb_hit_destroy(p)
        sdk.nixl_capi_destroy_agent(target)
