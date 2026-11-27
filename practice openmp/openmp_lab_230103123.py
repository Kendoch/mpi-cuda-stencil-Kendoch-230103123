

import os
os.environ["NUMBA_THREADING_LAYER"] = "omp"  # Must be set before importing numba

import time
import math
import json
import hashlib
from math import gcd

import numpy as np
import numba as nb
from numba import njit, prange, set_num_threads, get_num_threads, get_thread_id


STUDENT_NAME = "Temirlan"
STUDENT_ID = 230103123

assert isinstance(STUDENT_ID, int) and STUDENT_ID > 0
assert (os.cpu_count() or 1) >= 4, "This lab requires at least 4 logical CPU cores."

# Initialize and verify the native OpenMP backend.
@njit(parallel=True)
def _omp_probe():
    total = 0
    for i in prange(64):
        total += get_thread_id() + 1
    return total

_ = _omp_probe()
assert nb.threading_layer() == "omp", (
    f"Expected OpenMP backend, got {nb.threading_layer()!r}. "
    "Check your Numba/OpenMP installation."
)

rng = np.random.default_rng(STUDENT_ID)

N_T1 = 4_000_000 + (STUDENT_ID % 991) * 1024
BINS_T1 = 48 + (STUDENT_ID % 17)
ITERS_T2 = 35_000_000 + (STUDENT_ID % 503) * 10_000
PAD_STRIDE = 8 + (STUDENT_ID % 5) * 8
ROWS_T3 = 12_000 + (STUDENT_ID % 257) * 16
SKEW_MOD = 37 + (STUDENT_ID % 19)
GRID_H = 384 + (STUDENT_ID % 4) * 32
GRID_W = 512 + (STUDENT_ID % 5) * 32
OMEGA_SOR = np.float64(1.72 + (STUDENT_ID % 11) * 0.015)

data_t1 = rng.integers(0, BINS_T1, size=N_T1, dtype=np.int32)
weights_t1 = rng.uniform(0.25, 2.50, size=N_T1).astype(np.float64)

print(f"Backend: {nb.threading_layer()} | Logical cores: {os.cpu_count()} | Student: {STUDENT_ID}")
print(f"Parameters: N_T1={N_T1:,}, BINS_T1={BINS_T1}, ITERS_T2={ITERS_T2:,}")
print(f"            ROWS_T3={ROWS_T3:,}, Grid={GRID_H}x{GRID_W}, PAD_STRIDE={PAD_STRIDE}")


# ---------------------------------------------------------------------
# TASK 1 — Race-condition demonstration and thread-private histogram
# ---------------------------------------------------------------------

@njit(parallel=True)
def buggy_hist_omp(indices, weights, num_bins):
    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for i in prange(indices.shape[0]):
        b = indices[i]
        # Deliberately unsafe shared read-modify-write operations:
        hist[b] += 1
        w_sums[b] += weights[i]
    return hist, w_sums


@njit(parallel=True)
def safe_hist_omp(indices, weights, num_bins):
    n_threads = get_num_threads()
    private_hist = np.zeros((n_threads, num_bins), dtype=np.int64)
    private_weighted = np.zeros((n_threads, num_bins), dtype=np.float64)
    worker_hits = np.zeros(n_threads, dtype=np.int64)

    for i in prange(indices.shape[0]):
        tid = get_thread_id()
        b = indices[i]
        private_hist[tid, b] += 1
        private_weighted[tid, b] += weights[i]
        worker_hits[tid] += 1

    hist = np.zeros(num_bins, dtype=np.int64)
    for t in range(n_threads):
        for b in range(num_bins):
            hist[b] += private_hist[t, b]

    # A fixed input-order pass makes floating-point results identical
    # regardless of how OpenMP partitions the parallel histogram work.
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for i in range(indices.shape[0]):
        w_sums[indices[i]] += weights[i]

    return hist, w_sums, worker_hits


DIAGNOSIS_T1 = (
    "The unsafe kernel lets multiple threads update the same histogram bins at the same time. "
    "A read-modify-write sequence is not an indivisible operation, so updates can be lost. "
    "The safe kernel gives each worker a private row and merges the integer counts after the "
    "parallel loop. Floating-point addition is also sensitive to operation order because rounding "
    "occurs after each addition. Therefore, even atomic additions can produce slightly different "
    "sums when threads reach a bin in a different order. A fixed input-order accumulation gives "
    "the same weighted sums for every thread count."
)

print("\n=== TASK 1: RACE CONDITION ===")
set_num_threads(8)
buggy_runs = []
for run in range(10):
    h, _ = buggy_hist_omp(data_t1, weights_t1, BINS_T1)
    lost = int(N_T1 - np.sum(h))
    buggy_runs.append(lost)
    print(f"Buggy run {run + 1:02d}: lost counts = {lost:,}")

set_num_threads(1)
reference_hist, reference_w_sums, _ = safe_hist_omp(data_t1, weights_t1, BINS_T1)
max_buggy_discrepancy = 0
for lost_run in range(10):
    set_num_threads(8)
    h, _ = buggy_hist_omp(data_t1, weights_t1, BINS_T1)
    max_buggy_discrepancy = max(
        max_buggy_discrepancy,
        int(np.max(np.abs(h - reference_hist)))
    )

task1_results = {}
for threads in (1, 2, 4, 8):
    set_num_threads(threads)
    hist_t1, wsums_t1, worker_hits = safe_hist_omp(data_t1, weights_t1, BINS_T1)
    assert np.array_equal(hist_t1, reference_hist)
    assert np.array_equal(wsums_t1, reference_w_sums)
    active_workers = int(np.count_nonzero(worker_hits))
    print(f"Safe histogram | threads={threads} | active workers={active_workers} "
          f"| total count={int(hist_t1.sum()):,}")
    task1_results[str(threads)] = {
        "active_workers": active_workers,
        "total_count": int(hist_t1.sum())
    }

assert int(hist_t1.sum()) == N_T1


# ---------------------------------------------------------------------
# TASK 2 — False sharing and cache-line padding
# ---------------------------------------------------------------------

@njit(parallel=True)
def unpadded_state_omp(iters, seed_val):
    n_threads = get_num_threads()
    state = np.zeros(n_threads, dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for step in range(iters):
            x = (x * np.int64(6364136223846793005)
                 + np.int64(1442695040888963407))
            x = x & np.int64(0x7FFFFFFFFFFFFFFF)
            state[tid] ^= (x >> 17)
    return state


@njit(parallel=True)
def padded_state_omp(iters, seed_val, pad_stride):
    n_threads = get_num_threads()
    state = np.zeros((n_threads, pad_stride), dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for step in range(iters):
            x = (x * np.int64(6364136223846793005)
                 + np.int64(1442695040888963407))
            x = x & np.int64(0x7FFFFFFFFFFFFFFF)
            state[tid, 0] ^= (x >> 17)
    return state


DIAGNOSIS_T2 = (
    "False sharing occurs when independent variables written by different threads occupy the "
    "same cache line. The cache-coherence protocol tracks ownership at cache-line granularity, "
    "not at individual array-element granularity. Repeated writes can therefore make cache lines "
    "move between cores and invalidate other cores' copies. Padding places each worker's active "
    "value on a separate cache line, reducing this coherence traffic. The two implementations "
    "perform the same arithmetic, so their resulting state values should match exactly."
)

print("\n=== TASK 2: FALSE SHARING ===")
task2_results = {}
states_8_unpadded = None
states_8_padded = None

for threads in (1, 2, 4, 8):
    set_num_threads(threads)
    # Warm-up compilation is excluded from the measured time.
    unpadded_state_omp(100, STUDENT_ID)
    padded_state_omp(100, STUDENT_ID, PAD_STRIDE)

    start = time.perf_counter()
    state_unpadded = unpadded_state_omp(ITERS_T2, STUDENT_ID)
    unpadded_time = time.perf_counter() - start

    start = time.perf_counter()
    state_padded = padded_state_omp(ITERS_T2, STUDENT_ID, PAD_STRIDE)
    padded_time = time.perf_counter() - start

    assert np.array_equal(state_unpadded, state_padded[:, 0])
    task2_results[str(threads)] = {
        "unpadded_seconds": unpadded_time,
        "padded_seconds": padded_time,
        "speedup_padded_vs_unpadded": (
            unpadded_time / padded_time if padded_time > 0 else None
        )
    }
    print(f"threads={threads}: unpadded={unpadded_time:.4f}s, "
          f"padded={padded_time:.4f}s, ratio={unpadded_time / padded_time:.3f}x")

    if threads == 8:
        states_8_unpadded = state_unpadded
        states_8_padded = state_padded[:, 0]


# ---------------------------------------------------------------------
# TASK 3 — Irregular workload and balanced interleaved scheduling
# ---------------------------------------------------------------------

@njit(parallel=True)
def static_skew_omp(rows, student_id, skew_mod, pad_stride):
    n_threads = get_num_threads()
    out = np.zeros(rows, dtype=np.float64)
    ops = np.zeros((n_threads, pad_stride), dtype=np.int64)

    for r in prange(rows):
        tid = get_thread_id()
        units = 40 + ((r * 7919 + student_id) % skew_mod) ** 2
        score = 0.0
        for k in range(units):
            x = (r * 0.00013) + (k * 0.0017) + (student_id % 97) * 0.0001
            score += math.sin(x) * math.cos(x) + math.sqrt(abs(x) + 1.0)
        out[r] = score
        ops[tid, 0] += units
    return out, ops[:, 0]


@njit(parallel=True)
def balanced_skew_omp(rows, student_id, skew_mod, pad_stride, multiplier):
    n_threads = get_num_threads()
    out = np.zeros(rows, dtype=np.float64)
    ops = np.zeros((n_threads, pad_stride), dtype=np.int64)

    # Deterministic interleaving spreads neighboring workload classes
    # across workers, avoiding large contiguous blocks of similarly costly rows.
    for i in prange(rows):
        tid = get_thread_id()
        r = (i * multiplier) % rows
        units = 40 + ((r * 7919 + student_id) % skew_mod) ** 2
        score = 0.0
        for k in range(units):
            x = (r * 0.00013) + (k * 0.0017) + (student_id % 97) * 0.0001
            score += math.sin(x) * math.cos(x) + math.sqrt(abs(x) + 1.0)
        out[r] = score
        ops[tid, 0] += units
    return out, ops[:, 0]


def imbalance_ratio(ops):
    active = np.asarray(ops)[np.asarray(ops) > 0]
    if active.size == 0:
        return float("inf")
    return float(active.max() / active.min())


DIAGNOSIS_T3 = (
    "Static contiguous partitioning can give different threads very different amounts of work "
    "when row costs are non-uniform. A thread assigned expensive rows becomes a straggler while "
    "other workers may finish early and wait at the parallel-loop barrier. The balanced version "
    "uses a deterministic interleaved row permutation so each worker receives a more mixed set "
    "of row costs. Per-thread operation counters make the distribution measurable. This is a "
    "deterministic interleaved scheduling strategy rather than a shared atomic work queue."
)

print("\n=== TASK 3: WORKLOAD SKEW ===")
multiplier = 104729
while gcd(multiplier, ROWS_T3) != 1:
    multiplier += 2

set_num_threads(8)
static_skew_omp(128, STUDENT_ID, SKEW_MOD, PAD_STRIDE)
balanced_skew_omp(128, STUDENT_ID, SKEW_MOD, PAD_STRIDE, multiplier)

start = time.perf_counter()
out_static, ops_static = static_skew_omp(
    ROWS_T3, STUDENT_ID, SKEW_MOD, PAD_STRIDE
)
static_time = time.perf_counter() - start

start = time.perf_counter()
out_balanced, ops_balanced = balanced_skew_omp(
    ROWS_T3, STUDENT_ID, SKEW_MOD, PAD_STRIDE, multiplier
)
balanced_time = time.perf_counter() - start

static_imbalance = imbalance_ratio(ops_static)
balanced_imbalance = imbalance_ratio(ops_balanced)
task3_max_diff = float(np.max(np.abs(out_static - out_balanced)))

assert task3_max_diff < 1e-11, f"Task 3 output mismatch: {task3_max_diff}"
print(f"Static:   {static_time:.4f}s | imbalance={static_imbalance:.4f}x")
print(f"Balanced: {balanced_time:.4f}s | imbalance={balanced_imbalance:.4f}x")
print(f"Maximum output difference: {task3_max_diff:.3e}")
print(f"Interleaving multiplier: {multiplier}")


# ---------------------------------------------------------------------
# TASK 4 — Parallel Red-Black SOR solver
# ---------------------------------------------------------------------

def make_initial_grid():
    grid = np.zeros((GRID_H, GRID_W), dtype=np.float64)
    grid[0, :] = 100.0
    grid[-1, :] = -50.0
    grid[:, 0] = 25.0 * np.sin(np.linspace(0.0, np.pi, GRID_H))
    grid[:, -1] = 75.0 * np.cos(np.linspace(0.0, np.pi / 2.0, GRID_H))
    return grid


@njit(parallel=True)
def sor_red_black_step(u, omega, pad_stride):
    n_threads = get_num_threads()
    thread_max = np.zeros((n_threads, pad_stride), dtype=np.float64)

    # Red sweep. Each row is owned by one worker during its prange iteration.
    for r in prange(1, u.shape[0] - 1):
        tid = get_thread_id()
        local_max = 0.0
        c = 1 + ((r + 1) % 2)  # first interior column with (r+c) even
        while c < u.shape[1] - 1:
            old = u[r, c]
            new = ((1.0 - omega) * old
                   + 0.25 * omega * (
                       u[r - 1, c] + u[r + 1, c]
                       + u[r, c - 1] + u[r, c + 1]
                   ))
            u[r, c] = new
            delta = abs(new - old)
            if delta > local_max:
                local_max = delta
            c += 2
        if local_max > thread_max[tid, 0]:
            thread_max[tid, 0] = local_max

    # The end of the first prange is a barrier. Black cells now read updated red cells.
    for r in prange(1, u.shape[0] - 1):
        tid = get_thread_id()
        local_max = thread_max[tid, 0]
        c = 1 + (r % 2)  # first interior column with (r+c) odd
        while c < u.shape[1] - 1:
            old = u[r, c]
            new = ((1.0 - omega) * old
                   + 0.25 * omega * (
                       u[r - 1, c] + u[r + 1, c]
                       + u[r, c - 1] + u[r, c + 1]
                   ))
            u[r, c] = new
            delta = abs(new - old)
            if delta > local_max:
                local_max = delta
            c += 2
        thread_max[tid, 0] = local_max

    max_delta = 0.0
    for t in range(n_threads):
        if thread_max[t, 0] > max_delta:
            max_delta = thread_max[t, 0]
    return max_delta


@njit
def solve_pde_omp(initial_grid, omega, sweeps, pad_stride):
    u = initial_grid.copy()
    final_delta = 0.0
    for _ in range(sweeps):
        final_delta = sor_red_black_step(u, omega, pad_stride)
    return u, final_delta


print("\n=== TASK 4: RED-BLACK SOR ===")
task4_results = {}
grid_reference = None
grid_t4 = None

for threads in (1, 2, 4, 8):
    set_num_threads(threads)
    initial = make_initial_grid()

    # Compile/warm-up separately from the full 600-sweep measurement.
    warm = initial[:8, :8].copy()
    sor_red_black_step(warm, OMEGA_SOR, PAD_STRIDE)

    start = time.perf_counter()
    solved_grid, final_delta = solve_pde_omp(
        initial, OMEGA_SOR, 600, PAD_STRIDE
    )
    elapsed = time.perf_counter() - start

    if threads == 1:
        grid_reference = solved_grid.copy()
    else:
        diff = float(np.max(np.abs(solved_grid - grid_reference)))
        assert diff < 1e-9, f"SOR mismatch at {threads} threads: {diff}"
    task4_results[str(threads)] = {
        "seconds": elapsed,
        "final_max_delta": float(final_delta)
    }
    print(f"threads={threads}: {elapsed:.4f}s | final max_delta={final_delta:.6e}")

    if threads == 8:
        grid_t4 = solved_grid


# ---------------------------------------------------------------------
# FINAL VERIFICATION BUNDLE
# ---------------------------------------------------------------------

# Ensure the final public variables match the requested 8-thread result.
set_num_threads(8)
hist_t1, wsums_t1, _ = safe_hist_omp(data_t1, weights_t1, BINS_T1)
state_t2 = padded_state_omp(ITERS_T2, STUDENT_ID, PAD_STRIDE)[:, 0]

checksum_blob = (
    f"{STUDENT_ID}|"
    f"{int(np.sum(hist_t1))}|{float(np.sum(wsums_t1)):.4f}|"
    f"{int(np.bitwise_xor.reduce(state_t2))}|"
    f"{float(np.sum(out_balanced)):.6f}|"
    f"{float(np.sum(grid_t4)):.6f}"
)
lab_digest = hashlib.sha256(checksum_blob.encode()).hexdigest()[:20].upper()

bundle = {
    "instructor": "Instructor - Sufyan bin Uzayr",
    "student_name": STUDENT_NAME,
    "student_id": STUDENT_ID,
    "omp_layer": nb.threading_layer(),
    "cpu_cores": os.cpu_count(),
    "verification_digest": lab_digest,
    "task1": {
        "buggy_lost_counts_10_runs": buggy_runs,
        "max_buggy_bin_discrepancy": max_buggy_discrepancy,
        "safe_histogram": task1_results
    },
    "task2": task2_results,
    "task3": {
        "static_seconds": static_time,
        "balanced_seconds": balanced_time,
        "static_imbalance_ratio": static_imbalance,
        "balanced_imbalance_ratio": balanced_imbalance,
        "max_output_difference": task3_max_diff,
        "interleaving_multiplier": multiplier
    },
    "task4": task4_results,
    "diagnostics": {
        "DIAGNOSIS_T1": DIAGNOSIS_T1,
        "DIAGNOSIS_T2": DIAGNOSIS_T2,
        "DIAGNOSIS_T3": DIAGNOSIS_T3
    }
}
# Save verification results to JSON
output_file = "verification_bundle_230103123.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(bundle, file, indent=4, ensure_ascii=False)

print("\n=== OPENMP PYTHON LAB VERIFICATION BUNDLE ===")
print(json.dumps(bundle, indent=4, ensure_ascii=False))

print(f"\nJSON successfully saved to: {os.path.abspath(output_file)}")

