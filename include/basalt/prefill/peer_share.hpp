// include/basalt/prefill/peer_share.hpp - multi-GPU: a second card's share of a prompt chunk's routed experts.
//
// Once a layer the main card writes the layer's activations in the products' format into mapped host memory (one small
// kernel; the rest of its part is copies). The second card stages each group of experts (copies of their blobs from its
// own slots or from pinned host memory over its own link, or the caller's own staging), runs each launch's products and
// sends the result rows back, which the main card lays into one contiguous block of the caller's rows. Every call is
// asynchronous: the main card's own experts run while the second card works, and only `join` makes a main stream wait.
// Model-agnostic: the formats, the blobs, the staging and the step between the two products come from the caller.
#pragma once

#include <cstddef>
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::prefill {

class PeerShare {
public:
    static constexpr int kMaxBufs = 3;       ///< the most buffer sets

    struct Dims {
        int64_t n_embd = 0, n_ff = 0;   ///< a routed expert's [2 n_ff, n_embd] gate/up and [n_embd, n_ff] down
        size_t group_bytes = 0;        ///< a staged group's buffer
        size_t act_bytes = 0;          ///< a layer's activations in q8_1, for max_tokens tokens
        int max_tokens = 0;            ///< tokens of the longest chunk
        int64_t max_rows = 0;          ///< rows a layer may send: the chunk's tokens times the routed experts per token
        int n_expert = 0;              ///< experts per layer
        int launch_experts = 6;        ///< experts staged together, the most one launch covers
        int64_t launch_rows = 1024;    ///< rows of one launch; a group with more takes several
        int stage_bufs = kMaxBufs;     ///< groups staged at once (1 to 3)
        int bufs = kMaxBufs;           ///< launches in flight (2 or 3)
        /// The second card sends, per layer, one row per token - the sum of its rows of that token, each
        /// times its Expert::w, in a fixed order - into `dst` (n_tokens rows) instead of its rows
        bool combine = false;
        /// With `combine`, the sums cross as FP16 rows with a power of two per row (half the bytes)
        bool sums16 = false;
        /// With `combine`, a launch's rows summed in one kernel (CSR by token) instead of one per expert
        bool acc_fused = false;
    };
    /// Device bytes on the second card, and pinned host bytes, `open` takes.
    static uint64_t peer_bytes(const Dims& d);
    static uint64_t host_bytes(const Dims& d);

    PeerShare();
    ~PeerShare();
    PeerShare(const PeerShare&) = delete;
    PeerShare& operator=(const PeerShare&) = delete;

    bool open(int main_device, int peer_device, const Dims& d, std::string& err);

    /// One launch as the caller's steps see it (second card).
    struct Launch {
        const uint8_t* stage = nullptr;           ///< the group's staged buffer
        int q0 = 0, n = 0;                        ///< the launch's first expert in the group, and how many
        const int32_t* tok = nullptr;             ///< device: the token of each of the launch's rows
        const int32_t* bounds = nullptr;          ///< device: n + 1 row bounds, relative to the launch's first row
        const int32_t* bounds_host = nullptr;     ///< (Lapilli) the same bounds on the host, for Dims::combine's sums
        int64_t rows = 0, max_rows = 0;           ///< its rows, and the most one expert has
        const void* act = nullptr;                ///< the layer's activations (mapped host memory)
        int n_tokens = 0;
        float* out = nullptr;                     ///< rows x n_embd results
    };
    /// One layer's formats and steps. The MMQ products read expert q of a launch's group at stage + q gu_stride (gate/up)
    /// and stage + down_off + q d_stride (down).  A layer whose up rows have their own type (`up_type` >= 0, not
    /// gu_type) runs a gate product and an up product, the up rows at `up_at` in each gate/up slot.
    struct Layer {
        int gu_type = -1, d_type = -1;
        int up_type = -1;
        size_t up_at = 0;
        size_t blob_bytes = 0, stride = 0;        ///< staging by copies: blob i of a group at stage + i stride
        size_t gu_stride = 0, down_off = 0, d_stride = 0;
        /// Second card: a group's blobs into its staged buffer; empty: copies of blob_bytes each.
        std::function<void(const std::vector<std::pair<const uint8_t*, bool>>& blobs, uint8_t* stage, void* stream)> stage;
        /// The step between the MMQ products: gu [rows][2 n_ff] -> h [rows][n_ff].
        std::function<void(const float* gu, float* h, const Launch& l, void* stream)> act;
    };
    /// An expert (or a piece of one) the second card computes: its blob on the second card, or in pinned portable host
    /// memory; its row i reads row tok[i] of x (it may have none). `group`: it starts a new group, and so a new launch.
    struct Expert {
        const uint8_t* blob = nullptr;
        bool on_peer = false;
        const int32_t* tok = nullptr;
        const float* w = nullptr;   ///< with Dims::combine, each row's weight (as tok)
        int n = 0;
        bool group = false;
    };
    /// Starts staging the first groups of the next `run`, whose experts (in that order) are known before its routing:
    /// their copies go on while the main card reads the layer's attention. `run` then takes the same experts, in order.
    void prepare(const Layer& L, const std::vector<Expert>& experts);
    /// Starts one layer: x [n_tokens][n_embd] (main card) is ready on `main_stream`; the experts' rows, in order, land in
    /// the consecutive rows of `dst` (main card, n_embd floats a row). False only on a bad argument.
    bool run(const Layer& L, const float* x, int n_tokens, const std::vector<Expert>& experts, float* dst, void* main_stream,
             std::string& err);
    /// `stream` (main card) waits for the rows of the last `run`. The host waits only until the second card's calls are
    /// issued (a thread of its own issues them). False when one of them failed.
    bool join(void* stream, std::string& err);
    /// The share was opened with Dims::combine
    bool combines() const;
    /// `stream` (main card) waits until the last `run`'s activations have left for the host (its copies
    /// first in the copy engine)
    void wait_activations(void* stream) const;
    /// The next `run`'s activations x [n_tokens][n_embd] (main card, ready on `main_stream`), sent now, before
    /// the routing: quantized for `gu_type` into the mapped host buffer and copied to the second card as soon as they are.
    /// `run` then takes them as they are (the same bytes) when its x, n_tokens and type match. False: not sent.
    bool send_activations(int gu_type, const float* x, int n_tokens, void* main_stream);

private:
    struct Impl;
    std::unique_ptr<Impl> m_;
};

/// Multiply-adds an SM retires per cycle in the MMQ expert products (measured on the architecture Basalt targets): with
/// a card's SM count and clock it prices that card's rows.
constexpr double kMmqMacsPerSmCycle = 128;

/// The split of one layer's experts between the cards that the bus and the products price lowest, counted from the
/// layer's routing: each card's time is the longer of its link's bytes and its products' rows, at the given rates. The
/// main card's link reads ahead across layers, so `lead` seconds of its bytes (the layer's work before its routing) are
/// already in when the routing is known; the second card's start then.
struct ShareRates {
    double link0 = 0, link1 = 0;   ///< host-to-device bytes per second of the main card's and the second card's links
    double rows0 = 0, rows1 = 0;   ///< (token, slot) rows per second each card's products run for this layer's formats
    double sm_hz0 = 0;             ///< the main card's SMs x clock, which prices its work before the routing
};
/// `ram_rows[i]`: the rows of the i-th expert from pinned host memory that the second card may take, in the order it
/// takes them; `main_rows`, `main_bytes`: the rows and bus bytes the main card has anyway; `peer_rows`: the rows of the
/// second card's own experts. `blob`: an expert's bytes; `in_row`, `out_row`: the bytes of one row crossing to the second
/// card and back (the second card's link carries both, the main card's the way back); `lead`: the main card's head start. Returns how many of `ram_rows` (from the front) the second card takes.
inline int peer_take(const ShareRates& r, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes,
                     int64_t peer_rows, double blob, double in_row, double out_row, double lead = 0) {
    if (r.link0 <= 0 || r.link1 <= 0 || r.rows0 <= 0 || r.rows1 <= 0) return 0;
    int64_t all = 0;
    for (int64_t n : ram_rows) all += n;
    const size_t N = ram_rows.size();
    int best = 0;
    double best_t = 0;
    int64_t taken = 0;
    for (size_t k = 0; k <= N; ++k) {
        if (k > 0) taken += ram_rows[k - 1];
        const int64_t p_rows = peer_rows + taken, m_rows = main_rows + (all - taken);
        const double m_bytes = main_bytes + (double) (N - k) * blob + (double) p_rows * out_row;
        const double p_bytes = (double) k * blob + (double) p_rows * (in_row + out_row);
        const double t = std::max(std::max(m_bytes / r.link0 - lead, (double) m_rows / r.rows0),
                                  std::max(p_bytes / r.link1, (double) p_rows / r.rows1));
        if (k == 0 || t < best_t) {
            best_t = t;
            best = (int) k;
        }
    }
    return best;
}

/// Multi-peer generalization of `peer_take`: assigns each RAM expert i (with `ram_rows[i]` rows) to -1 (main card) or
/// peer card c in [0, peer_links.size()) to minimize the makespan across the main card and all peer cards.
inline std::vector<int> peer_take_multi(double link0, double rows0, const std::vector<double>& peer_links,
                                        const std::vector<double>& peer_rows_rate, const std::vector<int64_t>& ram_rows,
                                        int64_t main_rows, double main_bytes, const std::vector<int64_t>& peer_rows_init,
                                        double blob, double in_row, double out_row, double lead = 0) {
    const size_t N = ram_rows.size();
    const size_t P = peer_links.size();
    std::vector<int> assign(N, -1);
    if (P == 0 || link0 <= 0 || rows0 <= 0) return assign;
    int64_t m_rows = main_rows;
    double m_bytes = main_bytes;
    int64_t all_peer_rows = 0;
    std::vector<int64_t> p_rows = peer_rows_init;
    p_rows.resize(P, 0);
    std::vector<double> p_bytes(P, 0.0);
    for (size_t c = 0; c < P; ++c) all_peer_rows += p_rows[c];

    auto time_main = [&](int64_t mr, double mb, int64_t pr_tot) {
        const double tb = (mb + (double) pr_tot * out_row) / link0 - lead;
        const double tc = (double) mr / rows0;
        return std::max(tb, tc);
    };
    auto time_peer = [&](size_t c, int64_t pr, double pb) {
        if (peer_links[c] <= 0 || peer_rows_rate[c] <= 0) return 1e30;
        const double tb = (pb + (double) pr * (in_row + out_row)) / peer_links[c];
        const double tc = (double) pr / peer_rows_rate[c];
        return std::max(tb, tc);
    };

    for (size_t i = 0; i < N; ++i) {
        const int64_t r = ram_rows[i];
        // Current max peer time excluding a candidate peer
        double best_ms = 1e30;
        int best_c = -1;

        // Option -1: assign to main
        {
            double ms = time_main(m_rows + r, m_bytes + blob, all_peer_rows);
            for (size_t c = 0; c < P; ++c) ms = std::max(ms, time_peer(c, p_rows[c], p_bytes[c]));
            best_ms = ms;
            best_c = -1;
        }
        // Option c: assign to peer c
        for (size_t c = 0; c < P; ++c) {
            if (peer_links[c] <= 0 || peer_rows_rate[c] <= 0) continue;
            double ms = time_main(m_rows, m_bytes, all_peer_rows + r);
            for (size_t j = 0; j < P; ++j) {
                const int64_t pr = p_rows[j] + (j == c ? r : 0);
                const double pb = p_bytes[j] + (j == c ? blob : 0.0);
                ms = std::max(ms, time_peer(j, pr, pb));
            }
            if (ms < best_ms) {
                best_ms = ms;
                best_c = (int) c;
            }
        }
        assign[i] = best_c;
        if (best_c < 0) {
            m_rows += r;
            m_bytes += blob;
        } else {
            p_rows[(size_t) best_c] += r;
            p_bytes[(size_t) best_c] += blob;
            all_peer_rows += r;
        }
    }
    return assign;
}

}  // namespace basalt::prefill
