// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Test the SM70 pair protocol on four V100s. Two GPUs exercise the untuned path.
// No model, no clock control. Use a separate process for each device order.
#include "comm/nvlink_comm_common.cuh"
#include <algorithm>
#include <barrier>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {
namespace c = onecat::comm;
#ifndef DCP_TEST_RANKS
#define DCP_TEST_RANKS 4
#endif
constexpr int R = DCP_TEST_RANKS;
static_assert(R == 2 || R == 4);
bool expect_wide = false;
constexpr size_t M = 1u << 20, Q = 16*M, O = Q + M/8, LL = c::kPairLlMaxPayload;
static_assert(c::kPairChunkBytes == M &&
              c::kPairBulkBlocks == 32 && c::kPairLlBlocks == 9);
std::barrier<> rendezvous(R);
OnecatSession sessions[R]{};
OnecatComm comms[R]{};

thread_local int rank_id = -1;

[[noreturn]] void die(int line, const char* what, const char* why = "") {
    std::fprintf(stderr, "FAIL rank=%d line=%d %s %s\n", rank_id, line, what, why);
    std::fflush(stderr);
    std::_Exit(1);
}
#define CHECK(x) do { if (!(x)) die(__LINE__, #x); } while (0)
#define OK(x) do { if ((x) != ONECAT_OK) die(__LINE__, #x, onecat_last_error()); } while (0)
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) die(__LINE__, #x, cudaGetErrorString(e_)); } while (0)
void meet() { rendezvous.arrive_and_wait(); }

enum Mode { Copy, None, Alias };
struct Op {
    size_t n;
    Mode mode;
    size_t span() const { return ((n + 255) & ~size_t(255)) + 512; }
};
using Ops = std::vector<Op>;
using Bytes = std::vector<uint8_t>;

// Independent host model of both pairs of flags, including LL's first bulk handshake.
struct Counters {
    uint32_t gen = 0, ll = 0, flags[2][c::kMaxBarrierBlocks]{};
    void step(Op op) {
        if (!op.n) return;
        bool small = op.n <= LL && !(op.n & 7);
        if (small) {
            ++ll;
            std::fill_n(flags[0]+64, c::kPairLlBlocks, ll);
            if (ll > 1) return;
        }
        const size_t chunk = expect_wide && op.n >= 8*M && op.n%16 == 0 ? 4*M : M;
        for (size_t off = 0; off < op.n; off += chunk) {
            ++gen;
            std::fill_n(flags[gen&1], small ? c::kPairLlBlocks : c::kPairBulkBlocks, gen);
        }
    }
    void audit(int r) const {
        auto& group = *comms[r]->p2p_group;
        uint32_t got = 0, done = 0, seen[2][c::kMaxBarrierBlocks];
        CU(cudaMemcpy(&got, group.pair_gen[r], sizeof got, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(&done, group.pair_done_counter[r], sizeof done, cudaMemcpyDeviceToHost));
        CHECK(got == gen && done == 0);
        for (int s = 0; s < 2; ++s) {
            CU(cudaMemcpy(seen[s], group.pair_flags[s][r], sizeof seen[s], cudaMemcpyDeviceToHost));
            for (int b = 0; b < c::kMaxBarrierBlocks; ++b) {
                if (seen[s][b] != flags[s][b]) {
                    std::fprintf(stderr, "slot=%d flag=%d got=%u expected=%u\n",
                                 s,b,seen[s][b],flags[s][b]);
                    die(__LINE__, "pair_flags");
                }
            }
        }
    }
};

void pattern(uint8_t* dst, size_t n, int source, unsigned tag) {
    uint32_t x = 0x912ec3adu ^ (unsigned(source)<<28) ^ tag;
    for (size_t i = 0; i < n; i += 4) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        std::memcpy(dst+i, &x, std::min<size_t>(4, n-i));
    }
}
void compare(const Bytes& got, const Bytes& ref, const char* what) {
    auto bad = std::mismatch(ref.begin(), ref.end(), got.begin());
    if (bad.first != ref.end()) {
        std::fprintf(stderr, "%s offset=%zu got=%u expected=%u\n", what,
                     size_t(bad.first-ref.begin()), unsigned(*bad.second), unsigned(*bad.first));
        die(__LINE__, what);
    }
}

struct Worker {
    int r;
    OnecatSession session;
    OnecatStream stream;
    OnecatGraphCache graph{};
    Counters counts{};
    static constexpr size_t Cap = 42*M;
    uint8_t *src{}, *dst{};
    unsigned epoch = 0;
    explicit Worker(int id) : r(id), session(sessions[id]), stream(onecat_session_compute_stream(session)) {
        CU(cudaSetDevice(onecat_session_device_id(session)));
        OK(onecat_graph_cache_create(session, &graph));
        CU(cudaMalloc(&src, Cap));
        CU(cudaMalloc(&dst, 2*Cap));
    }
    ~Worker() {
        onecat_graph_cache_destroy(graph);
        CU(cudaFree(dst));
        CU(cudaFree(src));
    }
    // DCP Q uses adjacent halves, with the peer at peer_sub * n.
    void issue(const Ops& ops) {
        size_t off = 256;
        for (auto op : ops) {
            CHECK(off-256+op.span() <= Cap);
            auto* tx = src+off;
            auto* out = dst+2*off-256;
            auto* rx = op.mode == Copy ? out+((r^1)&1)*op.n : out;
            auto* local = op.mode == Copy ? out+(r&1)*op.n : (op.mode == Alias ? tx : nullptr);
            OK(onecat_comm_pair_exchange(comms[r], tx, rx, local, op.n, r^1, stream));
            off += op.span();
        }
    }
    void capture(const Ops& ops, uint64_t key) {
        meet();
        OK(onecat_graph_begin_capture(graph, stream));
        issue(ops);
        OK(onecat_graph_end_capture(graph, key, stream));
        CHECK(onecat_graph_has(graph, key));
        meet();
    }
    void run(const Ops& ops, uint64_t key) {
        if (key) OK(onecat_graph_launch(graph, key, stream));
        else issue(ops);
    }
    void complete(const Ops& ops, int reps) {
        OK(onecat_stream_sync(stream));
        meet(); // the peer must be done writing both slots before reading back flags
        for (int i = 0; i < reps; ++i) for (auto op : ops) counts.step(op);
        counts.audit(r);
        meet();
    }
    void check(const Ops& ops, uint64_t key) {
        size_t bytes = 0;
        for (auto op : ops) bytes += op.span();
        CHECK(bytes <= Cap);
        Bytes input(bytes, 0x59), ref(2*bytes, 0xa7), got(2*bytes);
        size_t off = 256;
        for (auto op : ops) {
            ++epoch;
            pattern(input.data()+off, op.n, r, epoch);
            uint8_t* out = ref.data()+2*off-256;
            pattern(out+(op.mode == Copy ? ((r^1)&1)*op.n : 0), op.n, r^1, epoch);
            if (op.mode == Copy) std::memcpy(out+(r&1)*op.n, input.data()+off, op.n);
            off += op.span();
        }
        OK(onecat_memcpy_h2d_async(src, input.data(), bytes, stream));
        OK(onecat_memset_async(dst, 0xa7, got.size(), stream));
        OK(onecat_stream_sync(stream));
        meet();
        run(ops,key);
        complete(ops,1);
        CU(cudaMemcpy(got.data(), dst, got.size(), cudaMemcpyDeviceToHost));
        compare(got,ref,"output/guards");
        got.resize(bytes);
        CU(cudaMemcpy(got.data(), src, bytes, cudaMemcpyDeviceToHost));
        compare(got,input,"source/guards");
        meet();
    }
    void test() {
        check({{0,None},{8,Copy},{LL,Copy},{LL+1,None},{LL+8,Alias},
               {M-1,None},{M,Copy},{M+1,None},{M+16,Copy},{16384,None}},0);
        check({{8*M-16,Copy},{8*M,None},{8*M+16,Copy},{8*M+7,None},{8,Alias}},0);
        const Ops mix{{8192,Copy},{Q,Copy},{M-16,None},{LL,None},{O,None},
                      {M+16,Copy},{M,None},{8,Alias}};
        capture(mix,1);
        for (int i = 0; i < 5; ++i) check(mix,1);
        check({{8191*2048,Copy},{8191*2064,None},{8*M,Alias}},0);
        if (!r) std::puts("mixed eager/replay OK");
        const Ops pair{{Q,Copy},{O,None}};
        check(pair,0);
        capture(pair,2);
        for (int i = 0; i < 3; ++i) check(pair,2);
        if (!r) std::printf("checked gen=%u ll=%u\n",counts.gen,counts.ll);
        meet();
    }
};
} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout,nullptr,_IONBF,0);
    CHECK(argc == 3 && std::strlen(argv[1]) == R);
    CHECK(std::strcmp(argv[2],"1") == 0 || std::strcmp(argv[2],"4") == 0);
    expect_wide = argv[2][0] == '4';
    CHECK(onecat_abi_version() == ONECAT_ABI_VERSION);
    int32_t n = 0;
    OK(onecat_device_count(&n));
    CHECK(n == R);
    bool used[R]{};
    for (int r = 0; r < R; ++r) {
        int id = argv[1][r]-'0';
        CHECK(id >= 0 && id < R && !used[id]);
        used[id] = true;
        OnecatDeviceInfo info{};
        OK(onecat_device_query(id,&info));
        CHECK(info.sm_major == 7 && info.sm_minor == 0 && std::strstr(info.name,"V100"));
        OK(onecat_session_create(id,&sessions[r]));
    }
    OK(onecat_comm_create_local_p2p(sessions,R,comms));
    for (int r = 0; r < R; ++r) {
        CHECK(onecat_comm_rank(comms[r]) == r && onecat_comm_has_nvlink_p2p(comms[r]));
    }
    std::thread workers[R];
    for (int r = 0; r < R; ++r) workers[r] = std::thread([r] {rank_id = r; Worker(r).test();});
    for (auto& t : workers) t.join();
    for (auto comm : comms) onecat_comm_destroy(comm);
    for (auto session : sessions) onecat_session_destroy(session);
    std::puts("PASS");
}
