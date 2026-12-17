"""Supplementary Fig. 3 operation-count formulas for torch and NumPy."""


def _linalg_formulas():
    import torch

    a = torch.ops.aten

    def chol(a_shape, *args, out_shape=None, **kw):
        N = a_shape[-1]
        return int(N) ** 3 // 3

    def solve(b_shape, a_shape, *args, out_shape=None, **kw):
        N = a_shape[-1]
        K = b_shape[-1] if len(b_shape) > 1 else 1
        return 2 * int(N) * int(N) * int(K)

    def solve_tri(a_shape, b_shape, *args, out_shape=None, **kw):
        N = a_shape[-1]
        K = b_shape[-1] if len(b_shape) > 1 else 1
        return 2 * int(N) * int(N) * int(K)

    m = {}
    for name, fn in [
        ("linalg_cholesky_ex", chol),
        ("cholesky", chol),
        ("cholesky_solve", solve),
        ("triangular_solve", solve),
        ("linalg_solve_triangular", solve_tri),
        ("linalg_solve", solve_tri),
    ]:
        op = getattr(a, name, None)
        if op is not None:
            m[op.default] = fn
    return m


def blr_fit_flops(N, D, grid=5):
    return (
        2 * N * D * D
        + 2 * N * D
        + grid * (8 * D**3 + 2 * D * D + 2 * N * D * D + 2 * N * N * D + 3 * N)
        + 8 * D**3
        + 2 * D * D
    )


def blr_predict_flops(N, D):
    return 2 * N * D + 2 * N * D * D + 2 * N * D + 2 * N
