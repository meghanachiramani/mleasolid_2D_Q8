"""

2D version of the 3D script:
- 8-node serendipity Q8 element
- Fast Numba FE kernel for dataset build
- Memmap dataset for large-scale training
- Slow pure-Python FE kernel for benchmark validation
- TF model training + benchmark speedup

Author: adapted from your 3D pipeline
"""

import os
import time
import numpy as np
from numpy import linalg as LA
import matplotlib.pyplot as plt

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from numba import njit, prange, set_num_threads

# ============================================================
# CONFIG
# ============================================================
DATA_DIR = "./fe2d_dataset_memmap"
PREFIX = "q8"

# Dataset size for training/build
N_ELEMENTS = 1_000_000
PERTURBATION_RANGE = 0.15
CHUNK_SIZE = 4096

TEST_FRACTION = 0.20
VAL_FRACTION_OF_TRAIN = 0.10

EPOCHS = 50
BATCH_SIZE = 128

E = 1.0
NU = 0.3
PLANE_STRESS = True

VALIDATE_ELEMENTS = True
MAX_RESAMPLE_ROUNDS = 8

RANDOM_SEED = 42
PLOT_MAX_POINTS = 300_000
ENFORCE_PSD_FOR_PRED_SAMPLE = True

# Benchmark controls
BENCH_N = 10_000
BENCH_PERTURB = 0.15
BENCH_PRED_BATCH = 4096


# Plane stress matrix
def compute_elasticity_matrix(E, nu):
    factor = E / ((1 - nu**2)) 
    D = factor * np.array([
        [1,    nu,    0,          1,          0,         0],
        [nu,    1,    0,          0,          1,         0],
        [0,     0,    (1 - nu)/2, 0,          0,         (1 - nu)/2],
        [1,     0,    0,          1,         nu,         0],
        [0,     1,    0,         nu,          1,         0],
        [0,     0,    (1 - nu)/2, 0,          0,         (1 - nu)/2]
    ], dtype=np.float64)
    return D 
    


# ============================================================
# 2D Q8 SHAPE FUNCTIONS
# ============================================================
CORNER_COORDS_2D = np.array([
    [-1.0, -1.0],
    [ 1.0, -1.0],
    [ 1.0,  1.0],
    [-1.0,  1.0],
], dtype=np.float64)

GP = np.array([-0.7745966692, 0.0, 0.7745966692], dtype=np.float64)
GW = np.array([5.0/9.0, 8.0/9.0, 5.0/9.0], dtype=np.float64)


@njit(cache=True)
def shape_function_q8(xi, eta):
    """
    Returns:
        N (8,), dN_dxi (8,), dN_deta (8,)

    Node order:
      0: (-1,-1)  1: (1,-1)  2: (1,1)  3: (-1,1)
      4: (0,-1)   5: (1,0)   6: (0,1)  7: (-1,0)
    """
    N = np.zeros(8, dtype=np.float64)
    dN_dxi = np.zeros(8, dtype=np.float64)
    dN_deta = np.zeros(8, dtype=np.float64)

    # corners 0..3
    for i in range(4):
        xi_i = CORNER_COORDS_2D[i, 0]
        eta_i = CORNER_COORDS_2D[i, 1]
        A = 1.0 + xi * xi_i
        B = 1.0 + eta * eta_i
        G = xi * xi_i + eta * eta_i - 1.0

        N[i] = 0.25 * A * B * G
        dN_dxi[i] = 0.25 * (xi_i * B * G + A * B * xi_i)
        dN_deta[i] = 0.25 * (eta_i * A * G + A * B * eta_i)

    # mid-edge nodes 4..7
    # 4: (0,-1)
    N[4] = 0.5 * (1.0 - xi * xi) * (1.0 - eta)
    dN_dxi[4] = -xi * (1.0 - eta)
    dN_deta[4] = -0.5 * (1.0 - xi * xi)

    # 5: (1,0)
    N[5] = 0.5 * (1.0 + xi) * (1.0 - eta * eta)
    dN_dxi[5] = 0.5 * (1.0 - eta * eta)
    dN_deta[5] = -(1.0 + xi) * eta

    # 6: (0,1)
    N[6] = 0.5 * (1.0 - xi * xi) * (1.0 + eta)
    dN_dxi[6] = -xi * (1.0 + eta)
    dN_deta[6] = 0.5 * (1.0 - xi * xi)

    # 7: (-1,0)
    N[7] = 0.5 * (1.0 - xi) * (1.0 - eta * eta)
    dN_dxi[7] = -0.5 * (1.0 - eta * eta)
    dN_deta[7] = -(1.0 - xi) * eta

    return N, dN_dxi, dN_deta


@njit(cache=True)
def precompute_gauss_q8():
    dN_dxi_gp = np.empty((9, 8), dtype=np.float64)
    dN_deta_gp = np.empty((9, 8), dtype=np.float64)
    w_gp = np.empty(9, dtype=np.float64)

    idx = 0
    for i in range(3):
        for j in range(3):
            xi, eta = GP[i], GP[j]
            _, dxi, deta = shape_function_q8(xi, eta)
            dN_dxi_gp[idx] = dxi
            dN_deta_gp[idx] = deta
            w_gp[idx] = GW[i] * GW[j]
            idx += 1

    return dN_dxi_gp, dN_deta_gp, w_gp


@njit(cache=True)
def compute_elasticity_matrix_2d(E, nu, plane_stress=True):
    if plane_stress:
        c = E / (1.0 - nu * nu)
        D = c * np.array([
            [1.0, nu, 0.0],
            [nu, 1.0, 0.0],
            [0.0, 0.0, (1.0 - nu) / 2.0]
        ], dtype=np.float64)
    else:
        c = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
        D = c * np.array([
            [1.0 - nu, nu, 0.0],
            [nu, 1.0 - nu, 0.0],
            [0.0, 0.0, (1.0 - 2.0 * nu) / 2.0]
        ], dtype=np.float64)
    return D


# ============================================================
# FAST NUMBA FE KERNEL (Q8)
# ============================================================
@njit(cache=True)
def compute_element_stiffness_packed_q8(coords, D,
                                        dN_dxi_gp, dN_deta_gp, w_gp,
                                        out):
    """
    coords: (8, 2)
    out: packed upper triangle of 16x16 => 136 entries
    """
    for t in range(136):
        out[t] = 0.0

    B = np.empty((3, 16), dtype=np.float64)
    DB = np.empty((3, 16), dtype=np.float64)

    for gp_id in range(9):
        dNxi = dN_dxi_gp[gp_id]
        dNeta = dN_deta_gp[gp_id]

        # Jacobian
        J00 = 0.0; J01 = 0.0
        J10 = 0.0; J11 = 0.0

        for a in range(8):
            x = coords[a, 0]
            y = coords[a, 1]
            J00 += dNxi[a] * x
            J01 += dNeta[a] * x
            J10 += dNxi[a] * y
            J11 += dNeta[a] * y

        detJ = J00 * J11 - J01 * J10
        if detJ <= 0.0:
            raise ValueError("Jacobian determinant is non-positive.")

        invJ00 =  J11 / detJ
        invJ01 = -J01 / detJ
        invJ10 = -J10 / detJ
        invJ11 =  J00 / detJ

        # Build B
        for r in range(3):
            for c in range(16):
                B[r, c] = 0.0

        for a in range(8):
            col = 2 * a
            dN_dx = invJ00 * dNxi[a] + invJ01 * dNeta[a]
            dN_dy = invJ10 * dNxi[a] + invJ11 * dNeta[a]

            B[0, col]     = dN_dx
            B[1, col + 1] = dN_dy
            B[2, col]     = dN_dy
            B[2, col + 1] = dN_dx

        # DB = D @ B
        for r in range(3):
            for c in range(16):
                s = 0.0
                for k in range(3):
                    s += D[r, k] * B[k, c]
                DB[r, c] = s

        scale = detJ * w_gp[gp_id]

        # Accumulate packed upper triangle of B^T DB
        idx = 0
        for i in range(16):
            for j in range(i, 16):
                s = 0.0
                for k in range(3):
                    s += B[k, i] * DB[k, j]
                out[idx] += s * scale
                idx += 1


@njit(cache=True, parallel=True)
def build_dataset_q8(elements, D, dN_dxi_gp, dN_deta_gp, w_gp):
    """
    Build X and Y for a batch
    X: pairwise products of (x,y) coords => 16 dof -> 136 features
    Y: packed upper triangle of stiffness => 136
    """
    m = elements.shape[0]
    X = np.empty((m, 136), dtype=np.float32)
    Y = np.empty((m, 136), dtype=np.float32)

    for e in prange(m):
        coords = elements[e]
        c = coords.ravel()  # length 16
        idx = 0
        for i in range(16):
            ci = c[i]
            for j in range(i, 16):
                X[e, idx] = np.float32(ci * c[j])
                idx += 1

        compute_element_stiffness_packed_q8(coords, D, dN_dxi_gp, dN_deta_gp, w_gp, Y[e])

    return X, Y


@njit(cache=True, parallel=True)
def build_X_only_q8(elements):
    m = elements.shape[0]
    X = np.empty((m, 136), dtype=np.float32)
    for e in prange(m):
        c = elements[e].ravel()
        idx = 0
        for i in range(16):
            ci = c[i]
            for j in range(i, 16):
                X[e, idx] = np.float32(ci * c[j])
                idx += 1
    return X


@njit(cache=True, parallel=True)
def invalid_mask_q8(elements, dN_dxi_gp, dN_deta_gp):
    m = elements.shape[0]
    mask = np.zeros(m, dtype=np.bool_)

    for e in prange(m):
        coords = elements[e]
        bad = False
        for gp_id in range(9):
            dNxi = dN_dxi_gp[gp_id]
            dNeta = dN_deta_gp[gp_id]

            J00 = 0.0; J01 = 0.0
            J10 = 0.0; J11 = 0.0

            for a in range(8):
                x = coords[a, 0]
                y = coords[a, 1]
                J00 += dNxi[a] * x
                J01 += dNeta[a] * x
                J10 += dNxi[a] * y
                J11 += dNeta[a] * y

            detJ = J00 * J11 - J01 * J10
            if detJ <= 0.0:
                bad = True
                break

        mask[e] = bad
    return mask


# ============================================================
# MEMMAP UTILITIES
# ============================================================
def mm_paths(data_dir, prefix):
    x_path = os.path.join(data_dir, f"{prefix}_X.dat")
    y_path = os.path.join(data_dir, f"{prefix}_Y.dat")
    meta_path = os.path.join(data_dir, f"{prefix}_meta.npz")
    return x_path, y_path, meta_path


def create_memmaps(data_dir, prefix, n, p=136, dtype=np.float32):
    os.makedirs(data_dir, exist_ok=True)
    x_path, y_path, meta_path = mm_paths(data_dir, prefix)
    X_mm = np.memmap(x_path, mode="w+", dtype=dtype, shape=(n, p))
    Y_mm = np.memmap(y_path, mode="w+", dtype=dtype, shape=(n, p))
    np.savez(meta_path, n=n, p=p, dtype=str(np.dtype(dtype)))
    return X_mm, Y_mm


def open_memmaps(data_dir, prefix):
    x_path, y_path, meta_path = mm_paths(data_dir, prefix)
    meta = np.load(meta_path, allow_pickle=False)
    n = int(meta["n"]); p = int(meta["p"]); dtype = np.dtype(str(meta["dtype"]))
    X_mm = np.memmap(x_path, mode="r", dtype=dtype, shape=(n, p))
    Y_mm = np.memmap(y_path, mode="r", dtype=dtype, shape=(n, p))
    return X_mm, Y_mm, n, p, dtype


def dataset_exists(data_dir, prefix):
    x_path, y_path, meta_path = mm_paths(data_dir, prefix)
    return os.path.exists(x_path) and os.path.exists(y_path) and os.path.exists(meta_path)


# ============================================================
# tf.data streaming from memmap
# ============================================================
def memmap_pair_batch_generator(X_mm, Y_mm, indices, batch_size):
    n = len(indices)
    for k in range(0, n, batch_size):
        ids = indices[k:k + batch_size]
        Xb = np.array(X_mm[ids], copy=False)
        Yb = np.array(Y_mm[ids], copy=False)
        yield Xb, Yb


def make_memmap_pair_dataset(X_mm, Y_mm, indices, batch_size):
    output_signature = (
        tf.TensorSpec(shape=(None, 136), dtype=tf.float32),
        tf.TensorSpec(shape=(None, 136), dtype=tf.float32),
    )
    ds = tf.data.Dataset.from_generator(
        lambda: memmap_pair_batch_generator(X_mm, Y_mm, indices, batch_size),
        output_signature=output_signature
    )
    return ds.prefetch(tf.data.AUTOTUNE)


def memmap_x_batch_generator(X_mm, indices, batch_size):
    n = len(indices)
    for k in range(0, n, batch_size):
        ids = indices[k:k + batch_size]
        Xb = np.array(X_mm[ids], copy=False)
        yield Xb


def make_memmap_x_dataset(X_mm, indices, batch_size):
    output_signature = tf.TensorSpec(shape=(None, 136), dtype=tf.float32)
    ds = tf.data.Dataset.from_generator(
        lambda: memmap_x_batch_generator(X_mm, indices, batch_size),
        output_signature=output_signature
    )
    return ds.prefetch(tf.data.AUTOTUNE)


# ============================================================
# Helpers for evaluation
# ============================================================
IU16 = np.triu_indices(16)

def unpack_upper_to_full(vec136):
    K = np.zeros((16, 16), dtype=np.float64)
    K[IU16] = vec136.astype(np.float64, copy=False)
    return K + np.triu(K, 1).T


def project_to_psd(K, eps=1e-12):
    Ks = 0.5 * (K + K.T)
    w, V = np.linalg.eigh(Ks)
    w[w < eps] = eps
    return (V * w) @ V.T


# ============================================================
# SLOW (pure Python) FE kernel for benchmark only
# ============================================================
def shape_function_q8_py(xi, eta):
    N = np.zeros(8, dtype=np.float64)
    dN_dxi = np.zeros(8, dtype=np.float64)
    dN_deta = np.zeros(8, dtype=np.float64)

    for i in range(4):
        xi_i = CORNER_COORDS_2D[i, 0]
        eta_i = CORNER_COORDS_2D[i, 1]
        A = 1.0 + xi * xi_i
        B = 1.0 + eta * eta_i
        G = xi * xi_i + eta * eta_i - 1.0

        N[i] = 0.25 * A * B * G
        dN_dxi[i] = 0.25 * (xi_i * B * G + A * B * xi_i)
        dN_deta[i] = 0.25 * (eta_i * A * G + A * B * eta_i)

    N[4] = 0.5 * (1.0 - xi * xi) * (1.0 - eta)
    dN_dxi[4] = -xi * (1.0 - eta)
    dN_deta[4] = -0.5 * (1.0 - xi * xi)

    N[5] = 0.5 * (1.0 + xi) * (1.0 - eta * eta)
    dN_dxi[5] = 0.5 * (1.0 - eta * eta)
    dN_deta[5] = -(1.0 + xi) * eta

    N[6] = 0.5 * (1.0 - xi * xi) * (1.0 + eta)
    dN_dxi[6] = -xi * (1.0 + eta)
    dN_deta[6] = 0.5 * (1.0 - xi * xi)

    N[7] = 0.5 * (1.0 - xi) * (1.0 - eta * eta)
    dN_dxi[7] = -0.5 * (1.0 - eta * eta)
    dN_deta[7] = -(1.0 - xi) * eta

    return N, dN_dxi, dN_deta


def precompute_gauss_q8_py():
    dN_dxi_gp = np.empty((9, 8), dtype=np.float64)
    dN_deta_gp = np.empty((9, 8), dtype=np.float64)
    w_gp = np.empty(9, dtype=np.float64)

    idx = 0
    for i in range(3):
        for j in range(3):
            xi, eta = GP[i], GP[j]
            _, dxi, deta = shape_function_q8_py(xi, eta)
            dN_dxi_gp[idx] = dxi
            dN_deta_gp[idx] = deta
            w_gp[idx] = GW[i] * GW[j]
            idx += 1

    return dN_dxi_gp, dN_deta_gp, w_gp


def invalid_mask_q8_py(elements, dN_dxi_gp, dN_deta_gp):
    m = elements.shape[0]
    mask = np.zeros(m, dtype=bool)

    for e in range(m):
        coords = elements[e]
        bad = False
        for gp_id in range(9):
            dNxi = dN_dxi_gp[gp_id]
            dNeta = dN_deta_gp[gp_id]

            J00 = 0.0; J01 = 0.0
            J10 = 0.0; J11 = 0.0

            for a in range(8):
                x = coords[a, 0]
                y = coords[a, 1]
                J00 += dNxi[a] * x
                J01 += dNeta[a] * x
                J10 += dNxi[a] * y
                J11 += dNeta[a] * y

            detJ = J00 * J11 - J01 * J10
            if detJ <= 0.0:
                bad = True
                break

        mask[e] = bad
    return mask


def compute_element_stiffness_packed_q8_py(coords, D,
                                           dN_dxi_gp, dN_deta_gp, w_gp,
                                           out):
    out[:] = 0.0

    J = np.zeros((2, 2), dtype=np.float64)
    B = np.zeros((3, 16), dtype=np.float64)
    DB = np.zeros((3, 16), dtype=np.float64)

    for gp_id in range(9):
        dNxi = dN_dxi_gp[gp_id]
        dNeta = dN_deta_gp[gp_id]

        J.fill(0.0)
        for a in range(8):
            x, y = coords[a, 0], coords[a, 1]
            J[0, 0] += dNxi[a] * x
            J[0, 1] += dNeta[a] * x
            J[1, 0] += dNxi[a] * y
            J[1, 1] += dNeta[a] * y

        detJ = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
        if detJ <= 0.0:
            raise ValueError("Jacobian determinant is non-positive (benchmark).")

        invJ00 =  J[1, 1] / detJ
        invJ01 = -J[0, 1] / detJ
        invJ10 = -J[1, 0] / detJ
        invJ11 =  J[0, 0] / detJ

        B.fill(0.0)
        for a in range(8):
            col = 2 * a
            dN_dx = invJ00 * dNxi[a] + invJ01 * dNeta[a]
            dN_dy = invJ10 * dNxi[a] + invJ11 * dNeta[a]

            B[0, col]     = dN_dx
            B[1, col + 1] = dN_dy
            B[2, col]     = dN_dy
            B[2, col + 1] = dN_dx

        DB.fill(0.0)
        for r in range(3):
            for c in range(16):
                s = 0.0
                for k in range(3):
                    s += D[r, k] * B[k, c]
                DB[r, c] = s

        scale = detJ * w_gp[gp_id]

        idx = 0
        for i in range(16):
            for j in range(i, 16):
                s = 0.0
                for k in range(3):
                    s += B[k, i] * DB[k, j]
                out[idx] += s * scale
                idx += 1


def fe_batch_slow_q8(elements, D, dN_dxi_gp, dN_deta_gp, w_gp):
    m = elements.shape[0]
    Y = np.empty((m, 136), dtype=np.float32)
    tmp = np.empty(136, dtype=np.float64)

    for e in range(m):
        compute_element_stiffness_packed_q8_py(
            elements[e], D, dN_dxi_gp, dN_deta_gp, w_gp, tmp
        )
        Y[e, :] = tmp.astype(np.float32, copy=False)
    return Y


# ============================================================
# Benchmark: FE slow Python vs ML fast buildX (Numba) + TF predict
# ============================================================
def benchmark_speedup_q8_slowFE(model):
    n_bench = BENCH_N
    rng = np.random.default_rng(123)

    base = generate_valid_q8().astype(np.float64)
    D = np.ascontiguousarray(compute_elasticity_matrix_2d(E, NU, PLANE_STRESS), dtype=np.float64)

    dN_dxi_gp_py, dN_deta_gp_py, w_gp_py = precompute_gauss_q8_py()

    noise = rng.uniform(-BENCH_PERTURB, BENCH_PERTURB, size=(n_bench, 8, 2))
    elems = np.ascontiguousarray(base[None, :, :] + noise, dtype=np.float64)

    if VALIDATE_ELEMENTS:
        invalid = invalid_mask_q8_py(elems, dN_dxi_gp_py, dN_deta_gp_py)
        bad = np.where(invalid)[0]
        rounds = 0
        while bad.size > 0 and rounds < MAX_RESAMPLE_ROUNDS:
            rounds += 1
            new_noise = rng.uniform(-BENCH_PERTURB, BENCH_PERTURB, size=(bad.size, 8, 2))
            elems[bad] = base[None, :, :] + new_noise
            invalid2 = invalid_mask_q8_py(elems[bad], dN_dxi_gp_py, dN_deta_gp_py)
            bad = bad[np.where(invalid2)[0]]
        if bad.size > 0:
            raise RuntimeError(
                f"[Bench] Still {bad.size} invalid elements after {MAX_RESAMPLE_ROUNDS} resamples. "
                f"Reduce BENCH_PERTURB."
            )

    X_warm = build_X_only_q8(elems[:512])
    _ = model.predict(X_warm, batch_size=BENCH_PRED_BATCH, verbose=0)

    t0 = time.perf_counter()
    Y_fe = fe_batch_slow_q8(elems, D, dN_dxi_gp_py, dN_deta_gp_py, w_gp_py)
    t1 = time.perf_counter()
    fe_sec = t1 - t0

    t2 = time.perf_counter()
    X_ml = build_X_only_q8(elems)
    t3 = time.perf_counter()
    Y_ml = model.predict(X_ml, batch_size=BENCH_PRED_BATCH, verbose=0)
    t4 = time.perf_counter()

    x_build_sec = t3 - t2
    pred_sec = t4 - t3
    ml_total_sec = t4 - t2

    speedup_total = fe_sec / ml_total_sec
    speedup_pred_only = fe_sec / pred_sec

    device_note = f"TF logical devices: {tf.config.list_logical_devices()}"

    print("\n================ SPEED BENCHMARK (10,000 elements) ================")
    print(device_note)
    print("FE path: SLOW pure-Python element stiffness kernel (benchmark only)")
    print("ML path: FAST Numba X-build + TF predict on CPU")
    print(f"FE from scratch (slow loops)        : {fe_sec:.4f} s  ({n_bench/fe_sec:.1f} elem/s)")
    print(f"ML build X only (Numba)             : {x_build_sec:.4f} s  ({n_bench/x_build_sec:.1f} elem/s)")
    print(f"ML predict only (TF CPU)            : {pred_sec:.4f} s  ({n_bench/pred_sec:.1f} elem/s)")
    print(f"ML total (build X + predict)        : {ml_total_sec:.4f} s  ({n_bench/ml_total_sec:.1f} elem/s)")
    print("-------------------------------------------------------------------")
    print(f"Speedup FE vs ML-total              : {speedup_total:.2f}×")
    print(f"Speedup FE vs predict-only          : {speedup_pred_only:.2f}×")
    print("===================================================================\n")

    diff = (Y_ml.astype(np.float64) - Y_fe.astype(np.float64))
    mse = float(np.mean(diff * diff))
    print(f"[Bench] MSE(ML vs slow-FE) on 10k batch: {mse:.6e}")


# ============================================================
# ELEMENT GENERATION
# ============================================================
def generate_valid_q8():
    """
    Standard square Q8 in [0,1]x[0,1]
    Node order:
      0: (0,0) 1: (1,0) 2: (1,1) 3: (0,1)
      4: (0.5,0) 5: (1,0.5) 6: (0.5,1) 7: (0,0.5)
    """
    coords = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [0.5, 0.0],
        [1.0, 0.5],
        [0.5, 1.0],
        [0.0, 0.5],
    ], dtype=np.float64)
    return coords


# ============================================================
# BUILD MEMMAP DATASET (FAST)
# ============================================================
def build_memmap_dataset():
    rng = np.random.default_rng(RANDOM_SEED)
    base = generate_valid_q8().astype(np.float64)
    D = np.ascontiguousarray(compute_elasticity_matrix_2d(E, NU, PLANE_STRESS), dtype=np.float64)
    dN_dxi_gp, dN_deta_gp, w_gp = precompute_gauss_q8()

    X_mm, Y_mm = create_memmaps(DATA_DIR, PREFIX, N_ELEMENTS, p=136, dtype=np.float32)

    # Warm-up compile for fast kernel
    _warm = np.zeros(136, dtype=np.float32)
    compute_element_stiffness_packed_q8(base, D, dN_dxi_gp, dN_deta_gp, w_gp, _warm)

    t0 = time.perf_counter()
    written = 0

    while written < N_ELEMENTS:
        end = min(written + CHUNK_SIZE, N_ELEMENTS)
        m = end - written

        noise = rng.uniform(-PERTURBATION_RANGE, PERTURBATION_RANGE, size=(m, 8, 2))
        elems = np.ascontiguousarray(base[None, :, :] + noise, dtype=np.float64)

        if VALIDATE_ELEMENTS:
            invalid = invalid_mask_q8(elems, dN_dxi_gp, dN_deta_gp)
            bad = np.where(invalid)[0]
            rounds = 0
            while bad.size > 0 and rounds < MAX_RESAMPLE_ROUNDS:
                rounds += 1
                new_noise = rng.uniform(-PERTURBATION_RANGE, PERTURBATION_RANGE, size=(bad.size, 8, 2))
                elems[bad] = base[None, :, :] + new_noise
                invalid2 = invalid_mask_q8(np.ascontiguousarray(elems[bad], dtype=np.float64),
                                           dN_dxi_gp, dN_deta_gp)
                bad = bad[np.where(invalid2)[0]]
            if bad.size > 0:
                raise RuntimeError(
                    f"Chunk still has {bad.size} invalid elements after {MAX_RESAMPLE_ROUNDS} resamples.\n"
                    f"Reduce PERTURBATION_RANGE."
                )

        X_chunk, Y_chunk = build_dataset_q8(elems, D, dN_dxi_gp, dN_deta_gp, w_gp)
        X_mm[written:end, :] = X_chunk
        Y_mm[written:end, :] = Y_chunk

        written = end
        if written % (10 * CHUNK_SIZE) == 0 or written == N_ELEMENTS:
            X_mm.flush(); Y_mm.flush()
            print(f"[Build] wrote {written:,}/{N_ELEMENTS:,}")

    X_mm.flush(); Y_mm.flush()
    t1 = time.perf_counter()
    print(f"[Build] done in {t1 - t0:.2f} sec")
    print(f"[Build] files in: {os.path.abspath(DATA_DIR)}")


# ============================================================
# TRAIN FROM MEMMAP (FAST)
# ============================================================
def train_from_memmap():
    X_mm, Y_mm, n, p, dtype = open_memmaps(DATA_DIR, PREFIX)
    assert p == 136, "Expected p=136"
    print(f"[Train] opened memmaps: n={n:,}, X dtype={dtype}, Y dtype={dtype}")

    rng = np.random.default_rng(RANDOM_SEED)
    idx = np.arange(n, dtype=np.int64)
    rng.shuffle(idx)

    n_test = int(TEST_FRACTION * n)
    n_train_total = n - n_test
    train_full = idx[:n_train_total]
    test_idx = idx[n_train_total:]

    n_val = int(VAL_FRACTION_OF_TRAIN * n_train_total)
    train_idx = train_full[:-n_val]
    val_idx = train_full[-n_val:]

    print(f"[Train] Train={len(train_idx):,}, Val={len(val_idx):,}, Test={len(test_idx):,}")

    ds_train = make_memmap_pair_dataset(X_mm, Y_mm, train_idx, BATCH_SIZE)
    ds_val   = make_memmap_pair_dataset(X_mm, Y_mm, val_idx, BATCH_SIZE)
    ds_testX = make_memmap_x_dataset(X_mm, test_idx, BATCH_SIZE)

    model = keras.Sequential([
        layers.Input(shape=(136,), dtype=tf.float32),
        layers.Dense(256, activation="relu"),
        layers.Dense(256, activation="relu"),
        layers.Dense(136, activation="linear"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
    ]

    model.fit(ds_train, validation_data=ds_val, epochs=EPOCHS, verbose=2, callbacks=callbacks)

    # Benchmark: slow FE vs ML
    benchmark_speedup_q8_slowFE(model)

    # Normal evaluation
    Y_test_pred = model.predict(ds_testX, verbose=0)

    mse_sum = 0.0
    count = 0
    for k in range(0, len(test_idx), BATCH_SIZE):
        ids = test_idx[k:k+BATCH_SIZE]
        Y_true = np.array(Y_mm[ids], copy=False)
        Y_pred = Y_test_pred[count:count + len(ids)]
        diff = Y_pred - Y_true
        mse_sum += float(np.sum(diff * diff))
        count += len(ids)

    overall_mse = mse_sum / (count * 136.0)
    print(f"\n[Test] Overall test MSE: {overall_mse:.6e}")

    # quick diagnostics on one sample
    sample_id = int(test_idx[0])
    y_true0 = np.array(Y_mm[sample_id], copy=False)
    y_pred0 = Y_test_pred[0]

    K_true = unpack_upper_to_full(y_true0)
    K_pred = unpack_upper_to_full(y_pred0)

    if ENFORCE_PSD_FOR_PRED_SAMPLE:
        K_pred = project_to_psd(K_pred, eps=1e-12)

    eig_true = np.linalg.eigvalsh(K_true)
    eig_pred = np.linalg.eigvalsh(K_pred)

    plt.figure(figsize=(8, 6))
    plt.plot(eig_true, "o-", label="True Eigenvalues")
    plt.plot(eig_pred, "s--", label="Pred Eigenvalues")
    plt.xlabel("Eigenvalue Index")
    plt.ylabel("Eigenvalue")
    plt.title("Eigenvalues Comparison (One Test Sample)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    n_rows_scatter = min(2000, len(test_idx))
    Yp = Y_test_pred[:n_rows_scatter].ravel()
    Yt = np.array(Y_mm[test_idx[:n_rows_scatter]].reshape(-1), copy=False)

    n_points = min(PLOT_MAX_POINTS, Yt.size)
    sidx = rng.integers(0, Yt.size, size=n_points)

    plt.figure(figsize=(7, 7))
    plt.plot(Yt[sidx], Yp[sidx], ".", markersize=2)
    plt.xlabel("Y_test (sampled)")
    plt.ylabel("Y_test_pred (sampled)")
    plt.title(f"Y_test vs Y_pred (random {n_points} pts)")
    mn = float(min(Yt[sidx].min(), Yp[sidx].min()))
    mx = float(max(Yt[sidx].max(), Yp[sidx].max()))
    plt.plot([mn, mx], [mn, mx], "--", label="Ideal")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


# ============================================================
# MAIN
# ============================================================
def main():
    try:
        set_num_threads(os.cpu_count() or 1)
    except Exception:
        pass

    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)

    print("============================================================")
    print("2D Q8: memmap dataset + fast training + slow-FE benchmark")
    print(f"Data dir: {os.path.abspath(DATA_DIR)}")
    print(f"N_ELEMENTS={N_ELEMENTS:,}, CHUNK_SIZE={CHUNK_SIZE:,}, batch={BATCH_SIZE}")
    print(f"Benchmark: BENCH_N={BENCH_N:,}, BENCH_PERTURB={BENCH_PERTURB}")
    print("============================================================")

    if not dataset_exists(DATA_DIR, PREFIX):
        print("\n[Main] Dataset not found -> building memmap dataset (FAST)...")
        build_memmap_dataset()
    else:
        print("\n[Main] Found existing dataset -> skipping build.")

    print("\n[Main] Training from memmap (FAST)...")
    train_from_memmap()


if __name__ == "__main__":
    main()