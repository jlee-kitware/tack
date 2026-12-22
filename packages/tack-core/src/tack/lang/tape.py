# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A tape of kernel launches, run backward with the launches' generated adjoints (a prototype).

    tape = Tape()
    with tape:
        solver.step(1)                       # any Python driving kernels
    tape.backward({solver.f: lam_f})        # lambda on arrays as they are after the launches
    tape.adjoint(solver.f)                  # J^T lambda, on the same arrays as they were before

Recording keeps each launch's arguments and an undo log: before a launch that writes an array, its
contents go to a scratch buffer, and after it only the blocks of elements it changed are kept, with
their values before. When recording ends the arrays the launches changed are copied as they are;
the others are held, so they must not be changed in place while the tape is in use (replacing one
with a new array is fine). Running backward, each launch's changes are undone on working copies
just before its adjoint runs, so it reads the inputs it saw.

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
from tack.algorithms.scan import exclusive_scan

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
    body = _Inliner(dict(k.func.__globals__), scan_only=True).stmts(copy.deepcopy(fdef.body))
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


_BLOCK = 32       # elements logged together: a launch changes runs (a cell's populations)


@tack.kernel
def _changed(a, pre, block, n, flags):
    # a block is logged if any of its elements changed
    for b in range(flags.shape[0]):
        hit = 0
        for j in range(block):
            i = b * block + j
            if i < n:
                if a[i] != pre[i]:
                    hit = 1
        flags[b] = hit


@tack.kernel
def _gather_changed(pre, flags, offsets, block, n, ids, old):
    for b in range(flags.shape[0]):
        if flags[b] == 1:
            at = offsets[b]
            ids[at] = tack.i32(b)
            for j in range(block):
                i = b * block + j
                v = pre[0] * 0
                if i < n:
                    v = pre[i]
                old[at * block + j] = v


@tack.kernel
def _undo(ids, old, block, n, work):
    for t in range(ids.shape[0] * block):
        i = ids[t // block] * block + t % block
        if i < n:
            work[i] = old[t]


def _copy(a):
    try:
        out = tack.zeros(a.shape, a.dtype)
        tack.copyto(out, a)
        return out
    except Exception:
        return tack.array(np.asarray(a.numpy()).copy())


class Tape:
    def __init__(self):
        self.launches = []          # (kernel, names, args, live): args as given (the live arrays)
        self._live = {}             # id -> the live array
        self._undo = []             # per launch: [(id, changed indices, their values before) or (id, None, copy)]
        self._final = {}            # id -> the array as recording ended
        self._work = {}             # id -> a working copy of an array the launches change
        self._scratch = {}          # id -> a buffer for an array's contents before a launch
        self._pending = []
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
            out = tape._call(k, *args)
            tape._log_changes()
            return out
        Kernel.__call__ = call
        return self

    def __exit__(self, *exc):
        # The arrays the launches changed are copied as they end; the others are held as they are,
        # so they must not be changed in place while the tape is in use (replacing them is fine).
        changed = {i for log in self._undo for i, _, _ in log}
        self._busy = True
        try:
            for i, a in self._live.items():
                self._final[i] = self._keep(a, ("end", "")) if i in changed else a
        finally:
            self._busy = False
        self._scratch.clear()
        Kernel.__call__ = self._call
        self._call = None
        return False

    def _keep(self, a, why):
        size = _nbytes(a)
        self.copies += 1
        self.copied_bytes += size
        self.copy_log.append((*why, size))
        return _copy(a)

    def _record(self, k, args):
        # Before a launch that writes an array, its contents go to a scratch buffer; after it
        # (_log_changes) only the elements it changed are kept, with their values before.
        names = k.func.__code__.co_varnames[:k.func.__code__.co_argcount]
        writes = set(scan(k)[1])
        self._undo.append([])
        self._busy = True
        try:
            for pos, a in enumerate(args):
                if not _is_array(a):
                    continue
                self._live[id(a)] = a
                if names[pos] in writes:
                    i = id(a)
                    buf = self._scratch.get(i)
                    if buf is None or buf.shape != a.shape:
                        buf = self._scratch[i] = tack.zeros(a.shape, a.dtype)
                    tack.copyto(buf, a)
                    self._pending.append((i, buf, k.func.__name__, names[pos]))
        finally:
            self._busy = False
        self.launches.append((k, names, list(args), list(args)))

    def _log_changes(self):
        self._busy = True
        try:
            for i, pre, kname, arg in self._pending:
                a = self._live[i]
                if _kind(a) == "v":        # vector elements: kept whole
                    self._undo[-1].append((i, None, self._keep(pre, (kname, arg))))
                    continue
                n = int(np.prod(a.shape))
                nb = -(-n // _BLOCK)
                flags = tack.zeros((nb,), tack.i32)
                _changed(a, pre, _BLOCK, n, flags)
                offsets = tack.zeros((nb,), tack.i64)
                count = int(exclusive_scan(flags, offsets, nb))
                if not count:
                    continue
                idx = tack.zeros((count,), tack.i32)
                old = tack.zeros((count * _BLOCK,), a.dtype)
                _gather_changed(pre, flags, offsets, _BLOCK, n, idx, old)
                size = count * (4 + _BLOCK * np.dtype(a.dtype.numpy_dtype).itemsize)
                self.copies += 1
                self.copied_bytes += size
                self.copy_log.append((kname, arg, size))
                self._undo[-1].append((i, idx, old))
        finally:
            self._busy = False
            self._pending = []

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
        # The arrays as recording ended; each launch's changes undone just before its adjoint runs,
        # so it reads what it saw.
        changed = {i for log in self._undo for i, _, _ in log}
        for i in changed:
            if i not in self._work:
                self._work[i] = tack.zeros(self._final[i].shape, self._final[i].dtype)
            tack.copyto(self._work[i], self._final[i])
        for n_ in range(len(self.launches) - 1, stop - 1, -1):
            k, names, _, live = self.launches[n_]
            for i, idx, old in self._undo[n_]:
                if idx is None:
                    tack.copyto(self._work[i], old)
                else:
                    _undo(idx, old, _BLOCK, int(np.prod(self._work[i].shape)), self._work[i])
            held = [self._work.get(id(a), self._final.get(id(a), a)) if _is_array(a) else a for a in live]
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
