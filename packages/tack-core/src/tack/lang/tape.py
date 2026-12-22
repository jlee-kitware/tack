# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A tape of kernel launches, run backward with the launches' generated adjoints (a prototype).

    tape = Tape()
    with tape:
        solver.step(1)                       # any Python driving kernels
    tape.backward({solver.f: lam_f})        # lambda on arrays as they are after the launches
    tape.adjoint(solver.f)                  # J^T lambda, on the same arrays as they were before

Recording keeps each launch's arguments. An array a launch reads is not copied unless a later
launch writes it: just before a launch that writes an array, its contents are copied for the
launches recorded so far that hold it, so each launch keeps the inputs it saw; when recording ends
the arrays still held are copied once, so the solver may go on (or be put back) without touching
the tape.

``backward`` runs each launch's adjoint (``tack.lang.vjp``, every non-empty float array active)
from the last launch to the first, at the inputs it saw. Adjoints belong to the arrays as the
program names them: an array's adjoint holds lambda for its value after the launches, flows back
through each launch that wrote it, and on the way out holds the adjoint of its value before them.
Arrays the launches only read (a geometry's) end with their sensitivities.

Integer and other scalar arguments are fixed at recording: an adjoint is made for each launch's
values of them (``consts``), as are the lattice's ``Q`` and ``DIM``.
"""

import ast
import copy

import numpy as np

import tack

from .kernel import Kernel
from .vjp import _def, _Inliner, vjp

_scan_cache = {}


def _is_array(x):
    return hasattr(x, "shape") and hasattr(x, "numpy") and hasattr(x, "dtype")


def _kind(x):
    # 'f' for a float array (one the adjoint differentiates); vector elements (points) count as 'v'
    nd = getattr(x.dtype, "numpy_dtype", None)
    return np.dtype(nd).kind if nd is not None else "v"


def _nbytes(x):
    nd = getattr(x.dtype, "numpy_dtype", None)
    if nd is not None:
        return int(np.prod(x.shape)) * np.dtype(nd).itemsize
    return int(np.asarray(x.numpy()).nbytes)


def scan(k):
    """The names of ``k``'s array arguments it reads and those it may write (device functions it
    calls included), as two sorted lists."""
    if k.func in _scan_cache:
        return _scan_cache[k.func]
    fdef = _def(k.func, "kernel")
    params = [a.arg for a in fdef.args.args]
    body = _Inliner(dict(k.func.__globals__)).stmts(copy.deepcopy(fdef.body))
    reads, writes = set(), set()
    for n in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name):
            (writes if isinstance(n.ctx, ast.Store) else reads).add(n.value.id)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr.startswith("atomic") \
                and n.args and isinstance(n.args[0], ast.Name):
            reads.add(n.args[0].id)
            writes.add(n.args[0].id)
    _scan_cache[k.func] = (sorted(reads & set(params)), sorted(writes & set(params)))
    return _scan_cache[k.func]


def stores(k):
    """The names of ``k``'s array arguments it may write."""
    return scan(k)[1]


def _copy(a):
    try:
        out = tack.zeros(a.shape, a.dtype)
        tack.copyto(out, a)
        return out
    except Exception:
        return tack.array(np.asarray(a.numpy()).copy())


class Tape:
    def __init__(self):
        self.launches = []          # (kernel, names, args, live)
        self._holders = {}          # id(live array) -> [(launch, position)] holding it uncopied
        self._live = {}             # id -> the live array
        self._adj = {}              # id(live array) -> its adjoint
        self.copies = 0
        self.copied_bytes = 0
        self.copy_log = []          # (why: the launch's kernel or "end", the argument, bytes)
        self._call = None
        self._busy = False

    # ------------------------------------------------------------------ recording

    def __enter__(self):
        if self._call is not None:
            raise RuntimeError("the tape is already recording")
        self._call = Kernel.__call__
        tape = self

        def call(k, *args, **kw):
            if tape._busy:                       # the tape's own copies
                return tape._call(k, *args, **kw)
            if kw:
                raise NotImplementedError("tape: keyword arguments to a kernel")
            tape._record(k, args)
            return tape._call(k, *args)
        Kernel.__call__ = call
        return self

    def __exit__(self, *exc):
        for i in list(self._holders):
            self._detach(i)
        Kernel.__call__ = self._call
        self._call = None
        return False

    def _detach(self, i):
        # The launches holding live array i get a copy of its present contents.
        held = self._holders.pop(i, [])
        if held:
            c = self._copy(self._live[i])
            for li, pos in held:
                self.launches[li][2][pos] = c

    def _record(self, k, args):
        names = k.func.__code__.co_varnames[:k.func.__code__.co_argcount]
        reads, writes = map(set, scan(k))
        li = len(self.launches)
        held = list(args)
        for pos, a in enumerate(args):
            if not _is_array(a):
                continue
            n = names[pos]
            self._live[id(a)] = a
            if n in writes:
                # This launch changes it: the launches before that read it, and this one if it
                # reads it, keep a copy of what it holds now. One that only writes it needs no copy:
                # its adjoint reads only what the kernel reads.
                before = self._holders.pop(id(a), [])
                if before or n in reads:
                    c = self._copy(a, (k.func.__name__, n))
                    for lj, p in before:
                        self.launches[lj][2][p] = c
                    if n in reads:
                        held[pos] = c
            elif n in reads:
                self._holders.setdefault(id(a), []).append((li, pos))
        self.launches.append((k, names, held, list(args)))

    def _copy(self, a, why=("end", "")):
        self.copies += 1
        size = _nbytes(a)
        self.copied_bytes += size
        self.copy_log.append((*why, size))
        self._busy = True
        try:
            return _copy(a)
        finally:
            self._busy = False

    # ------------------------------------------------------------------ backward

    def adjoint(self, a):
        """The adjoint of live array ``a`` (zero until something flows into it)."""
        i = id(a)
        if i not in self._adj:
            self._live[i] = a
            self._adj[i] = tack.zeros(a.shape, a.dtype)
        return self._adj[i]

    def zero(self):
        """Every adjoint back to zero (on the device)."""
        for v in self._adj.values():
            v.fill(0.0)

    def backward(self, seeds=None, stop=0):
        """Add each seed into its array's adjoint (``{live array: lambda}``, host or device arrays)
        and run the launches' adjoints from the last back to launch ``stop`` (the first by default:
        a later ``stop`` runs only the part recorded after it, a program's last stage)."""
        for a, lam in (seeds or {}).items():
            adj = self.adjoint(a)
            host = np.asarray(adj.numpy()) + np.asarray(lam.numpy() if hasattr(lam, "numpy") else lam)
            tack.copyto(adj, host.astype(np.dtype(adj.dtype.numpy_dtype)))
        for k, names, held, live in reversed(self.launches[stop:]):
            active = [n for n, a in zip(names, held) if _is_array(a) and _kind(a) == "f" and int(np.prod(a.shape))]
            if not active:
                continue
            ids = [id(live[names.index(n)]) for n in active]
            if len(set(ids)) != len(ids):
                raise NotImplementedError(f"tape: {k.func.__name__} takes one array as two arguments")
            consts = {n: int(v) for n, v in zip(names, held)
                      if isinstance(v, (int, np.integer)) and not isinstance(v, bool)}
            for v in held:
                if hasattr(v, "Q") and hasattr(v, "DIM"):
                    consts["lat.Q"], consts["lat.DIM"] = int(v.Q), int(v.DIM)
            bk, adjoints = vjp(k, active, **consts)
            bk(*held, *[self.adjoint(live[names.index(n)]) for n in adjoints])
