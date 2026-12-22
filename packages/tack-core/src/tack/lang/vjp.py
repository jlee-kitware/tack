# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Reverse-mode derivatives of kernels (a prototype).

``vjp(kernel, active, **consts)`` gives the kernel's adjoint: for each array named in ``active`` and
each array the kernel writes from them it takes an adjoint array (``name__b``, after the kernel's own
arguments, in the order returned). On entry the written arrays' adjoints hold lambda; the adjoint
kernel adds ``J^T lambda`` into the active inputs' adjoints and consumes the written ones (a written
element's adjoint is moved into what it was computed from and cleared, so an array updated in place,
``a[i] = a[i] + e``, keeps its own share). The primal arrays it is given are the kernel's inputs as
they were at the launch being differentiated; it writes none of them.

Each thread recomputes its forward pass and then sweeps it backward. To do so the body is made
straight-line: device functions are inlined, loops with a trip count known at transform time are
unrolled (``consts`` gives values to names the kernel takes from its arguments, such as ``q`` and
``dim``; module-level ints and tuples count as known), conditions known at transform time pick their
branch, and every assignment gets a name of its own, so the backward sweep can re-read any value.
Branches that stay are swept backward under the same condition. At a tie, ``max`` and ``min``
pass the derivative to their second argument (``max(x, 0.0)`` at x = 0 is the clip's, zero), as
``jvp`` does. A read of an active array becomes an
``atomic_add`` into its adjoint, since other threads may read the same element.

Not handled: loops whose trip count is not known (with active values in them), ``break`` and
``continue`` in loops to unroll, early returns in device functions, a thread reading an array element
after writing one of the same array, atomics in the kernel.
"""

import ast
import copy
import hashlib
import importlib.util
import os
import tempfile
import textwrap
from pathlib import Path

from .func import Func, read_source
from .kernel import Kernel

_MATH = {"sqrt", "exp", "log"}
_NODIFF = {"i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "floor", "ceil"}
_cache = {}


class _Unsupported(NotImplementedError):
    pass


def _name(n, ctx=ast.Load):
    return ast.Name(id=n, ctx=ctx())


def _num(v):
    return ast.Constant(value=v)


def _bin(a, op, b):
    return ast.BinOp(left=a, op=op, right=b)


def _src(node):
    """Source text of a node, statements made here (no line numbers) included."""
    if isinstance(node, ast.stmt):
        node = ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(node)], type_ignores=[]))
    return ast.unparse(node)


def _mem_key(sub):
    # by the index's normal form, so f[i * 3 + 0] written is f[i * 3] read
    terms, const = _linear(sub.slice)
    return "@" + sub.value.id + "[" + " ".join(terms) + " " + str(const) + "]"


def _def(fn, kind):
    fdef = ast.parse(textwrap.dedent(read_source(fn, kind))).body[0]
    fdef.decorator_list = []
    return fdef


def _assigned(stmts):
    out = set()
    for s in stmts:
        for n in ast.walk(s):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                out.add(n.id)
    return out


class _Rename(ast.NodeTransformer):
    def __init__(self, table, memory=False):
        self.table = table
        self.memory = memory

    def visit_Subscript(self, node):
        # With ``memory``, an element this thread wrote (same array, same index after renaming)
        # reads the value written.
        self.generic_visit(node)
        if self.memory and isinstance(node.ctx, ast.Load) and isinstance(node.value, ast.Name):
            key = _mem_key(node)
            if key in self.table:
                return ast.Name(id=self.table[key], ctx=ast.Load())
        return node

    def visit_Name(self, node):
        if node.id in self.table:
            new = self.table[node.id]
            if isinstance(new, ast.AST):
                return copy.deepcopy(new)
            return ast.Name(id=new, ctx=node.ctx)
        return node


# ------------------------------------------------------------------------------------------- inlining

class _Inliner:
    """Device functions inlined into a statement list, calls hoisted out of expressions. A function
    from another module brings its module's names: calls resolve there, and its other globals are
    renamed apart (into ``extra``), so a name two modules use differently cannot be confused."""

    def __init__(self, env, scan_only=False):
        self.env = env
        self.scan_only = scan_only     # for which arrays a kernel touches: loops of any kind walked
        self.n = 0
        self.extra = {}
        self.scope = env

    def _func(self, call):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
            f = self.scope.get(call.func.id)
            if isinstance(f, Func):
                return f
        return None

    def _fresh(self, base):
        self.n += 1
        return f"{base}__i{self.n}"

    def _hoist(self, e, pre):
        class H(ast.NodeTransformer):
            def visit_Call(h, node):
                h.generic_visit(node)
                if self._func(node) is not None:
                    t = self._fresh("call")
                    pre.extend(self._inline(node, [_name(t, ast.Store)]))
                    return _name(t)
                return node
        return H().visit(e)

    def _inline(self, call, targets):
        f = self._func(call)
        fdef = _def(f.func, "device function")
        params = [a.arg for a in fdef.args.args]
        if len(params) != len(call.args) or call.keywords:
            raise _Unsupported(f"vjp: the call {_src(call)} (keywords or a count mismatch)")
        body = fdef.body
        rets = [n for n in ast.walk(fdef) if isinstance(n, ast.Return)]
        if len(rets) != 1 or not isinstance(body[-1], ast.Return):
            raise _Unsupported(f"vjp: {f.name} returns other than once at its end")
        written = _assigned(body)
        table = {}
        pre = []
        for p, a in zip(params, call.args):
            a = self._hoist(a, pre)
            if p not in written and isinstance(a, (ast.Name, ast.Constant)):
                table[p] = a if isinstance(a, ast.Constant) else a.id
            else:
                table[p] = self._fresh(p)
                pre.append(ast.Assign(targets=[_name(table[p], ast.Store)], value=a))
        for v in written - set(params):
            table[v] = self._fresh(v)
        glob = f.func.__globals__
        for n in ast.walk(fdef):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in table \
                    and n.id not in params and n.id in glob:
                v = glob[n.id]
                if isinstance(v, Func) or type(v).__name__ == "module":
                    continue
                if glob is self.env and self.env.get(n.id) is v:
                    continue
                new = f"{n.id}__g{len(self.extra)}"
                for k_, v_ in self.extra.items():
                    if v_ is v and k_.startswith(n.id + "__g"):
                        new = k_
                self.extra[new] = v
                table[n.id] = new
        body = [_Rename(table).visit(copy.deepcopy(s)) for s in body]
        ret = body.pop()
        outer, self.scope = self.scope, glob
        try:
            body = self.stmts(body)
            value = self._hoist(ret.value, body)      # a call in the returned expression
        finally:
            self.scope = outer
        if len(targets) == 1 and isinstance(targets[0], ast.Tuple) and isinstance(value, ast.Tuple):
            outs = targets[0].elts
            vals = value.elts
        else:
            outs, vals = targets, [value]
        if len(outs) != len(vals):
            raise _Unsupported(f"vjp: unpacking {f.name}'s result")
        return pre + body + [ast.Assign(targets=[t], value=v) for t, v in zip(outs, vals)]

    def stmts(self, stmts):
        out = []
        for s in stmts:
            pre = []
            if isinstance(s, ast.Assign) and len(s.targets) == 1 and self._func(s.value) is not None:
                out += self._inline(s.value, s.targets)
                continue
            if isinstance(s, (ast.Assign, ast.AugAssign, ast.Expr)):
                s.value = self._hoist(s.value, pre)
                if isinstance(s, (ast.Assign, ast.AugAssign)):
                    for t in (s.targets if isinstance(s, ast.Assign) else [s.target]):
                        for n in ast.walk(t):
                            if isinstance(n, ast.Subscript):
                                n.slice = self._hoist(n.slice, pre)
            elif isinstance(s, ast.If):
                s.test = self._hoist(s.test, pre)
                s.body = self.stmts(s.body)
                s.orelse = self.stmts(s.orelse)
            elif isinstance(s, ast.For):
                s.iter = self._hoist(s.iter, pre)
                s.body = self.stmts(s.body)
            elif isinstance(s, ast.While):
                if not self.scan_only:
                    raise _Unsupported("vjp: while")
                s.test = self._hoist(s.test, pre)
                s.body = self.stmts(s.body)
            out += pre + [s]
        return out


# ----------------------------------------------------------------------------- constants and unrolling

class _Fold:
    """Known values substituted, loops of known trip count unrolled, branches of known conditions
    picked; ``x += e`` written ``x = x + e``."""

    def __init__(self, consts, written=()):
        self.consts = consts
        self.written = set(written)

    def value(self, e, env):
        try:
            v = self._eval(e, env)
        except _NotConst:
            return None
        return v

    def _eval(self, e, env):
        if isinstance(e, ast.Constant) and isinstance(e.value, (int, float, bool)):
            return e.value
        if isinstance(e, ast.Name) and e.id in env:
            return env[e.id]
        if isinstance(e, ast.Attribute):
            key = _src(e)
            if key in self.consts:
                return self.consts[key]
            raise _NotConst
        if isinstance(e, ast.Subscript):
            base = self._eval(e.value, env)
            if isinstance(base, tuple):
                return base[self._eval(e.slice, env)]
            raise _NotConst
        if isinstance(e, ast.BinOp):
            a, b = self._eval(e.left, env), self._eval(e.right, env)
            ops = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b,
                   ast.FloorDiv: lambda: a // b, ast.Mod: lambda: a % b, ast.LShift: lambda: a << b,
                   ast.RShift: lambda: a >> b, ast.BitAnd: lambda: a & b, ast.BitOr: lambda: a | b,
                   ast.Div: lambda: a / b, ast.Pow: lambda: a ** b}
            if type(e.op) in ops:
                return ops[type(e.op)]()
            raise _NotConst
        if isinstance(e, ast.UnaryOp):
            v = self._eval(e.operand, env)
            if isinstance(e.op, ast.USub):
                return -v
            if isinstance(e.op, ast.Not):
                return not v
            if isinstance(e.op, ast.UAdd):
                return v
            raise _NotConst
        if isinstance(e, ast.Compare) and len(e.ops) == 1:
            a, b = self._eval(e.left, env), self._eval(e.comparators[0], env)
            ops = {ast.Eq: a == b, ast.NotEq: a != b, ast.Lt: a < b, ast.LtE: a <= b,
                   ast.Gt: a > b, ast.GtE: a >= b}
            return int(ops[type(e.ops[0])])
        if isinstance(e, ast.BoolOp):
            vals = [self._eval(v, env) for v in e.values]
            return int(all(vals)) if isinstance(e.op, ast.And) else int(any(vals))
        raise _NotConst

    def _subst(self, e, env):
        # Known names and attributes written as their values (ints only: floats keep their names,
        # so their types stay Tack's).
        fold = self

        class S(ast.NodeTransformer):
            def visit_Name(s, node):
                if isinstance(node.ctx, ast.Load) and node.id in env and isinstance(env[node.id], int) \
                        and not isinstance(env[node.id], bool):
                    return _num(env[node.id])
                return node

            def visit_Attribute(s, node):
                key = _src(node)
                if key in fold.consts and isinstance(fold.consts[key], int):
                    return _num(fold.consts[key])
                return s.generic_visit(node)

            def visit_Subscript(s, node):
                s.generic_visit(node)
                v = fold.value(node, env)
                if isinstance(v, int) and not isinstance(v, bool):
                    return _num(v)
                return node

            def visit_BinOp(s, node):
                s.generic_visit(node)
                v = fold.value(node, env)
                if isinstance(v, int) and not isinstance(v, bool):
                    return _num(v)
                return node
        return S().visit(e)

    def stmts(self, stmts, env):
        out = []
        for i, s in enumerate(stmts):
            reads = {n.value.id for n in ast.walk(s) if isinstance(n, ast.Subscript)
                     and isinstance(n.value, ast.Name)} if isinstance(s, ast.For) else set()
            if isinstance(s, ast.For) and self._fixed(s, env) and not reads & self.written:
                # A loop of known trip count that sums stays a loop (its adjoint a loop too), so the
                # code does not grow with it, if nothing after it reads its temporaries and it reads
                # no array the kernel writes (unrolled, such reads find the elements written).
                kept = self._reduction(s, dict(env), strict=False)
                if kept is not None:
                    temps = _assigned(kept[0].body) - set(kept[0]._carried)
                    later = {n.id for st in stmts[i + 1:] for n in ast.walk(st) if isinstance(n, ast.Name)}
                    if not temps & later:
                        out += self._reduction(s, env)
                        continue
            out += self.stmt(s, env)
        return out

    def _fixed(self, s, env):
        if not (isinstance(s.iter, ast.Call) and isinstance(s.iter.func, ast.Name) and s.iter.func.id == "range"):
            return False
        bounds = [self.value(self._subst(copy.deepcopy(a), env), env) for a in s.iter.args]
        return all(b is not None for b in bounds)

    def _reduction(self, s, env, strict=True):
        # A loop whose trip count is not known is kept as a loop if it is a sum: what it carries
        # from one iteration to the next is only updated as ``x = x + e``, e not depending on
        # anything carried, and it stores nothing. Its adjoint then runs the loop again, each term
        # taking the sum's adjoint.
        try:
            return self._reduction_checked(s, env)
        except _Unsupported:
            if strict:
                raise
            return None

    def _reduction_checked(self, s, env):
        if any(isinstance(n, (ast.Break, ast.Continue)) for n in ast.walk(s)):
            raise _Unsupported("vjp: break or continue in a loop whose trip count is not known")
        if not isinstance(s.target, ast.Name):
            raise _Unsupported("vjp: a loop over a tuple")
        s = copy.deepcopy(s)
        s.iter = self._subst(s.iter, env)
        inner = dict(env)
        for n in _assigned(s.body) | {s.target.id}:
            inner.pop(n, None)         # each iteration sees them anew: none is a known constant
        body = self.stmts(copy.deepcopy(s.body), inner)
        what = f"vjp: the loop {_src(s.iter)}, whose trip count is not known, "
        seen, carried = set(), []
        for st in body:
            if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)):
                raise _Unsupported(what + "has a statement other than an assignment to a name: "
                                   + _src(st)[:60])
            t = st.targets[0].id
            reads = {n.id for n in ast.walk(st.value) if isinstance(n, ast.Name)}
            if t in reads and t not in seen:
                v = st.value
                if not (isinstance(v, ast.BinOp) and isinstance(v.op, ast.Add) and isinstance(v.left, ast.Name)
                        and v.left.id == t and t not in {n.id for n in ast.walk(v.right) if isinstance(n, ast.Name)}):
                    raise _Unsupported(what + f"carries {t} other than as a sum ({_src(st)[:60]})")
                if t in carried:
                    raise _Unsupported(what + f"updates {t} twice")
                carried.append(t)
            seen.add(t)
        for st in body:
            t = st.targets[0].id
            e = st.value.right if t in carried else st.value
            bad = {n.id for n in ast.walk(e) if isinstance(n, ast.Name)} & set(carried)
            if bad:
                raise _Unsupported(what + f"computes from the sum {sorted(bad)} ({_src(st)[:60]})")
        s.body = body
        s._carried = carried
        for n in _assigned(body) | {s.target.id}:
            env.pop(n, None)
        return [s]

    def stmt(self, s, env):
        if isinstance(s, ast.AugAssign):
            tgt = copy.deepcopy(s.target)
            tgt.ctx = ast.Load()
            s = ast.Assign(targets=[s.target], value=_bin(tgt, s.op, s.value))
        if isinstance(s, ast.Assign):
            s.value = self._subst(s.value, env)
            for t in s.targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Subscript):
                        n.slice = self._subst(n.slice, env)
            if len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
                v = self.value(s.value, env)
                if v is not None and isinstance(v, int) and not isinstance(v, bool):
                    env[s.targets[0].id] = v
                else:
                    env.pop(s.targets[0].id, None)
            else:
                for n in _assigned([s]):
                    env.pop(n, None)
            return [s]
        if isinstance(s, ast.If):
            s.test = self._subst(s.test, env)
            v = self.value(s.test, env)
            if v is not None:
                return self.stmts(s.body if v else s.orelse, env)
            e1, e2 = dict(env), dict(env)
            s.body = self.stmts(s.body, e1)
            s.orelse = self.stmts(s.orelse, e2)
            for n in _assigned(s.body + s.orelse):
                env.pop(n, None)
            for n in set(e1) & set(e2):
                if e1[n] == e2[n] and n not in env:
                    env[n] = e1[n]
            return [s]
        if isinstance(s, ast.For):
            if not (isinstance(s.iter, ast.Call) and isinstance(s.iter.func, ast.Name) and s.iter.func.id == "range"):
                raise _Unsupported(f"vjp: the loop {_src(s.iter)}")
            bounds = [self.value(self._subst(a, env), env) for a in s.iter.args]
            if any(b is None for b in bounds):
                return self._reduction(s, env)
            if any(isinstance(n, (ast.Break, ast.Continue)) for n in ast.walk(s)):
                raise _Unsupported("vjp: break or continue in a loop to unroll")
            if not isinstance(s.target, ast.Name):
                raise _Unsupported("vjp: a loop over a tuple")
            out = []
            for i in range(*bounds):
                env[s.target.id] = i
                out += self.stmts(copy.deepcopy(s.body), env)
            env.pop(s.target.id, None)
            return out
        if isinstance(s, ast.Expr):
            s.value = self._subst(s.value, env)
            return [s]
        if isinstance(s, (ast.Pass,)):
            return []
        if isinstance(s, ast.While):
            raise _Unsupported("vjp: while")
        raise _Unsupported(f"vjp: {_src(s)[:60]}")


class _NotConst(Exception):
    pass


# ---------------------------------------------------------------------------------------------- SSA

class _SSA:
    """Every assignment to a name gets a name of its own; a branch that assigns a name ends with
    both arms assigning one more (its merge)."""

    def __init__(self):
        self.n = 0
        self.floats = {}

    def fresh(self, base):
        self.n += 1
        return f"{base.split('__')[0]}__s{self.n}"

    def stmts(self, stmts, env):
        out = []
        for s in stmts:
            out += self.stmt(s, env)
        return out

    def stmt(self, s, env):
        r = _Rename(env, memory=True)
        if isinstance(s, ast.Assign):
            if len(s.targets) != 1:
                raise _Unsupported("vjp: chained assignment")
            t = s.targets[0]
            if isinstance(t, ast.Tuple):
                if not isinstance(s.value, ast.Tuple) or len(s.value.elts) != len(t.elts):
                    raise _Unsupported(f"vjp: {_src(s)}")
                vals = [r.visit(v) for v in s.value.elts]
                out = []
                for x, v in zip(t.elts, vals):
                    out += self._one(x, v, env)
                return out
            return self._one(t, r.visit(s.value), env)
        if isinstance(s, ast.If):
            s.test = r.visit(s.test)
            e1, e2 = dict(env), dict(env)
            body = self.stmts(s.body, e1)
            orelse = self.stmts(s.orelse, e2)
            for n in sorted(set(e1) | set(e2)):
                a, b = e1.get(n), e2.get(n)
                if a == b:
                    continue
                if a is None or b is None:
                    # A name, or an element, set on one side only: not visible after (an element
                    # read after this is refused by the read-after-write check, as its value
                    # depends on the side taken and the other side's index may not be valid).
                    continue
                m = self.fresh(n.split("[")[0].lstrip("@") + "_m" if n.startswith("@") else n)
                body.append(ast.Assign(targets=[_name(m, ast.Store)], value=_name(a)))
                orelse.append(ast.Assign(targets=[_name(m, ast.Store)], value=_name(b)))
                env[n] = m
            s.body = body or [ast.Pass()]
            s.orelse = orelse
            return [s]
        if isinstance(s, ast.Expr):
            return [ast.Expr(value=r.visit(s.value))]
        if isinstance(s, ast.For) and hasattr(s, "_carried"):
            pre, accs = [], {}
            for x in s._carried:
                if x not in env:
                    raise _Unsupported(f"vjp: the sum {x} is not set before its loop")
                a = self.fresh(x + "_acc")
                pre.append(ast.Assign(targets=[_name(a, ast.Store)], value=_name(env[x])))
                accs[x] = a
            inner = dict(env)
            inner.update(accs)
            body = []
            for st in s.body:
                t = st.targets[0].id
                if t in accs:
                    e = _Rename(inner, memory=True).visit(st.value.right)
                    new = ast.Assign(targets=[_name(accs[t], ast.Store)],
                                     value=_bin(_name(accs[t]), ast.Add(), e))
                    new._reduce = (accs[t], e)
                    body.append(new)
                else:
                    body += self._one(st.targets[0], _Rename(inner, memory=True).visit(st.value), inner)
            loop = ast.For(target=s.target, iter=_Rename(env).visit(s.iter), body=body, orelse=[])
            loop._sums = {x: (env[x], accs[x]) for x in accs}
            for x in _assigned(s.body):
                env[x] = "__undefined_" + x       # a temporary of the loop is not visible after it
            env.update(accs)
            return pre + [loop]
        raise _Unsupported(f"vjp: {_src(s)[:60]}")

    def _one(self, x, v, env):
        if isinstance(x, ast.Name):
            m = self.fresh(x.id)
            env[x.id] = m
            return [ast.Assign(targets=[_name(m, ast.Store)], value=v)]
        if isinstance(x, ast.Subscript):
            x = _Rename(env).visit(x)
            m = self.fresh(x.value.id + "_w")
            env[_mem_key(x)] = m
            return [ast.Assign(targets=[_name(m, ast.Store)], value=v),
                    ast.Assign(targets=[x], value=_name(m))]
        raise _Unsupported(f"vjp: assigning {_src(x)}")


# ----------------------------------------------------------------------------------------- adjoints

class _Reverse:
    def __init__(self, arrays):
        self.arrays = set(arrays)      # arrays with adjoints
        self.active = set()            # SSA names with adjoints
        self.n = 0
        self.written = set()

    def _new(self):
        self.n += 1
        return f"__adj_t{self.n}"

    def depends(self, e):
        if isinstance(e, ast.Attribute):
            return False
        if isinstance(e, ast.Name):
            return e.id in self.active
        if isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name) and e.value.id in self.arrays:
            return True
        if isinstance(e, ast.Compare) or isinstance(e, ast.BoolOp):
            return False
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id in ("int", "len"):
            return False
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr in _NODIFF:
            return False
        return any(self.depends(c) for c in ast.iter_child_nodes(e))

    def mark(self, stmts):
        changed = False
        for s in stmts:
            if isinstance(s, ast.Assign):
                t = s.targets[0]
                if self.depends(s.value):
                    if isinstance(t, ast.Name) and t.id not in self.active:
                        self.active.add(t.id)
                        changed = True
                    if isinstance(t, ast.Subscript) and t.value.id not in self.arrays:
                        self.arrays.add(t.value.id)
                        changed = True
            elif isinstance(s, ast.If):
                changed |= self.mark(s.body) | self.mark(s.orelse)
            elif isinstance(s, ast.For):
                changed |= self.mark(s.body)
        return changed

    def check_reads_after_writes(self, stmts):
        # The adjoint kernel stores nothing and reads the launch's inputs, so a thread may read an
        # element of an array it wrote only where it is provably another element: the same index
        # expression with another integer constant added (``f[n * q + 3]`` after ``f[n * q + 4]``).
        # Reads of the element written itself were turned into the value written (SSA).
        def walk(stmts, written):
            for s in stmts:
                if isinstance(s, ast.Assign):
                    for n in ast.walk(s.value):
                        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in written:
                            sym, c = _linear(n.slice)
                            for sym2, c2 in written[n.value.id]:
                                if sym is None or sym != sym2 or c == c2:
                                    raise _Unsupported(f"vjp: {n.value.id}[{_src(n.slice)}] is read after "
                                                       "this thread wrote an element that may be the same")
                    t = s.targets[0]
                    if isinstance(t, ast.Subscript):
                        written.setdefault(t.value.id, []).append(_linear(t.slice))
                elif isinstance(s, ast.For):
                    walk(s.body, written)
                elif isinstance(s, ast.If):
                    a = {k_: list(v_) for k_, v_ in written.items()}
                    b = {k_: list(v_) for k_, v_ in written.items()}
                    walk(s.body, a)
                    walk(s.orelse, b)
                    for d_ in (a, b):
                        for k_, v_ in d_.items():
                            for x in v_:
                                if x not in written.setdefault(k_, []):
                                    written[k_].append(x)
        walk(stmts, {})

    # forward sweep: the SSA body, its stores dropped
    def forward(self, stmts):
        out = []
        for s in stmts:
            if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Subscript):
                self.written.add(s.targets[0].value.id)
                continue
            if isinstance(s, ast.If):
                s = copy.copy(s)
                s.body = self.forward(s.body) or [ast.Pass()]
                s.orelse = self.forward(s.orelse)
            if isinstance(s, ast.For):
                s = ast.For(target=copy.deepcopy(s.target), iter=copy.deepcopy(s.iter),
                            body=self.forward(s.body) or [ast.Pass()], orelse=[])
            if isinstance(s, ast.Expr):
                continue        # prints and the like run in the primal only
            out.append(s)
        return out

    # backward sweep
    def backward(self, stmts):
        out = []
        for s in reversed(stmts):
            if isinstance(s, ast.Assign):
                t = s.targets[0]
                if isinstance(t, ast.Name):
                    if t.id in self.active and self.depends(s.value):
                        out += self.prop(s.value, _name(t.id + "__b"))
                elif isinstance(t, ast.Subscript) and t.value.id in self.arrays:
                    g = self._new()
                    at = ast.Subscript(value=_name(t.value.id + "__b"), slice=copy.deepcopy(t.slice), ctx=ast.Load())
                    out.append(ast.Assign(targets=[_name(g, ast.Store)], value=at))
                    clear = copy.deepcopy(at)
                    clear.ctx = ast.Store()
                    out.append(ast.Assign(targets=[clear], value=_bin(copy.deepcopy(at), ast.Mult(), _num(0.0))))
                    if self.depends(s.value):
                        out += self.prop(s.value, _name(g))
            elif isinstance(s, ast.If):
                body = self.backward(s.body)
                orelse = self.backward(s.orelse)
                if body or orelse:
                    out.append(ast.If(test=copy.deepcopy(s.test), body=body or [ast.Pass()], orelse=orelse))
            elif isinstance(s, ast.For):
                # A sum: the loop runs again, its temporaries recomputed and their adjoints started
                # at zero each time, each term taking the sum's adjoint. (Its value before the loop
                # takes the sum's adjoint from the copy into the accumulator, swept back before it.)
                temps = [st.targets[0].id for st in s.body if not hasattr(st, "_reduce")
                         and st.targets[0].id in self.active]
                inits = [ast.Assign(targets=[_name(t + "__b", ast.Store)], value=_name("__adj_zero")) for t in temps]
                rev = []
                for st in reversed(s.body):
                    if hasattr(st, "_reduce"):
                        acc, e = st._reduce
                        if acc in self.active:
                            rev += self.prop(e, _name(acc + "__b"))
                    else:
                        rev += self.backward([st])
                if rev:
                    out.append(ast.For(target=copy.deepcopy(s.target), iter=copy.deepcopy(s.iter),
                                       body=self.forward([st for st in s.body if not hasattr(st, "_reduce")])
                                       + inits + rev, orelse=[]))
        return out

    def _seed(self, g, out):
        # g as a name, so it is evaluated once
        if isinstance(g, ast.Name):
            return g
        t = self._new()
        out.append(ast.Assign(targets=[_name(t, ast.Store)], value=g))
        return _name(t)

    def prop(self, e, g):
        """Statements adding g d(e)/d(.) into the adjoints of what e is computed from."""
        c = copy.deepcopy
        out = []
        if not self.depends(e):
            return out
        if isinstance(e, ast.Name):
            out.append(ast.AugAssign(target=_name(e.id + "__b", ast.Store), op=ast.Add(), value=g))
            return out
        if isinstance(e, ast.Subscript):
            out.append(ast.Expr(value=ast.Call(
                func=ast.Attribute(value=_name("tack"), attr="atomic_add", ctx=ast.Load()),
                args=[_name(e.value.id + "__b"), c(e.slice), g], keywords=[])))
            return out
        if isinstance(e, ast.UnaryOp):
            if isinstance(e.op, ast.USub):
                return self.prop(e.operand, ast.UnaryOp(op=ast.USub(), operand=g))
            if isinstance(e.op, ast.UAdd):
                return self.prop(e.operand, g)
            return out
        if isinstance(e, ast.BinOp):
            a, b = e.left, e.right
            g = self._seed(g, out)
            if isinstance(e.op, ast.Add):
                return out + self.prop(a, g) + self.prop(b, g)
            if isinstance(e.op, ast.Sub):
                return out + self.prop(a, g) + self.prop(b, ast.UnaryOp(op=ast.USub(), operand=g))
            if isinstance(e.op, ast.Mult):
                return out + self.prop(a, _bin(g, ast.Mult(), c(b))) + self.prop(b, _bin(c(a), ast.Mult(), g))
            if isinstance(e.op, ast.Div):
                return (out + self.prop(a, _bin(g, ast.Div(), c(b)))
                        + self.prop(b, ast.UnaryOp(op=ast.USub(), operand=_bin(_bin(g, ast.Mult(), c(a)), ast.Div(),
                                                                              _bin(c(b), ast.Mult(), c(b))))))
            if isinstance(e.op, ast.Pow):
                if self.depends(b):
                    raise _Unsupported("vjp: a power with an active exponent")
                d = _bin(c(b), ast.Mult(), _bin(c(a), ast.Pow(), _bin(c(b), ast.Sub(), _num(1))))
                return out + self.prop(a, _bin(g, ast.Mult(), d))
            raise _Unsupported(f"vjp: {_src(e)[:60]}")
        if isinstance(e, ast.IfExp):
            g = self._seed(g, out)
            out.append(ast.If(test=c(e.test), body=self.prop(e.body, g) or [ast.Pass()],
                              orelse=self.prop(e.orelse, g)))
            return out
        if isinstance(e, ast.Call):
            fn = e.func
            if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "tack" \
                    and fn.attr in _MATH:
                u = e.args[0]
                if fn.attr == "sqrt":
                    return self.prop(u, _bin(g, ast.Div(), _bin(_num(2.0), ast.Mult(), c(e))))
                if fn.attr == "exp":
                    return self.prop(u, _bin(g, ast.Mult(), c(e)))
                return self.prop(u, _bin(g, ast.Div(), c(u)))
            if isinstance(fn, ast.Name) and fn.id in ("max", "min"):
                a = e.args[0]
                b = e.args[1] if len(e.args) == 2 else ast.Call(func=c(fn), args=e.args[1:], keywords=[])
                g = self._seed(g, out)
                test = ast.Compare(left=c(a), ops=[ast.Gt() if fn.id == "max" else ast.Lt()], comparators=[c(b)])
                out.append(ast.If(test=test, body=self.prop(a, g) or [ast.Pass()], orelse=self.prop(b, g)))
                return out
            if isinstance(fn, ast.Name) and fn.id == "abs":
                u = e.args[0]
                g = self._seed(g, out)
                out.append(ast.If(test=ast.Compare(left=c(u), ops=[ast.GtE()], comparators=[_num(0.0)]),
                                  body=self.prop(u, g) or [ast.Pass()],
                                  orelse=self.prop(u, ast.UnaryOp(op=ast.USub(), operand=g))))
                return out
            if (isinstance(fn, ast.Name) and fn.id == "float") or \
                    (isinstance(fn, ast.Attribute) and fn.attr in ("f32", "f64")):
                return self.prop(e.args[0], g)
            raise _Unsupported(f"vjp: the call {_src(e)[:60]}")
        raise _Unsupported(f"vjp: {_src(e)[:60]}")


def _linear(e):
    """An index as (its terms other than integer constants, their constant sum): a sorted tuple of
    signed terms, or None for the terms when the expression is not a sum."""
    terms, const = [], 0

    def walk(x, sign):
        nonlocal const
        if isinstance(x, ast.BinOp) and isinstance(x.op, (ast.Add, ast.Sub)):
            walk(x.left, sign)
            walk(x.right, sign if isinstance(x.op, ast.Add) else -sign)
        elif isinstance(x, ast.Constant) and isinstance(x.value, int) and not isinstance(x.value, bool):
            const += sign * x.value
        else:
            terms.append(("+" if sign > 0 else "-") + _src(x))
    walk(e, 1)
    return tuple(sorted(terms)), const


def _first_read(stmts, arrays):
    for s in stmts:
        for n in ast.walk(s):
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in arrays \
                    and isinstance(n.ctx, ast.Load):
                return n.value.id
    return None


def vjp(k, active, **consts):
    """The adjoint kernel of ``k`` with respect to the arrays named in ``active``.

    Returns ``(kernel, adjoints)``: the adjoint kernel takes ``k``'s arguments and then, in the order
    of ``adjoints``, an adjoint array for each array that carries one (the active inputs and the
    arrays written from them). ``consts`` gives values to names (or attributes, ``"lat.Q"``) the
    kernel's loops and branches depend on."""
    if not isinstance(k, Kernel):
        raise TypeError("vjp takes a @tack.kernel")
    key = (k.func, tuple(active), tuple(sorted(consts.items())))
    if key in _cache:
        return _cache[key]
    env = dict(k.func.__globals__)
    fdef = _def(k.func, "kernel")
    params = [a.arg for a in fdef.args.args]
    unknown = [a for a in active if a not in params]
    if unknown:
        raise ValueError(f"vjp: {unknown} are not arguments of {k.func.__name__}")
    loops = [i for i, s in enumerate(fdef.body) if isinstance(s, ast.For)]
    if len(loops) != 1:
        raise _Unsupported("vjp: a kernel with one parallel loop")
    pre, loop, post = fdef.body[:loops[0]], fdef.body[loops[0]], fdef.body[loops[0] + 1:]
    if post:
        raise _Unsupported("vjp: statements after the parallel loop")

    def _known(v):
        return (isinstance(v, int) and not isinstance(v, bool)) or \
            (isinstance(v, tuple) and all(isinstance(x, (int, float)) for x in v))

    inliner = _Inliner(env)
    body = inliner.stmts(copy.deepcopy(loop.body))
    env.update(inliner.extra)
    written = {n.value.id for n in ast.walk(ast.Module(body=body, type_ignores=[]))
               if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name)}
    folder = _Fold({k_: v for k_, v in consts.items() if "." in k_}, written)
    cenv = {n: v for n, v in env.items() if _known(v)}
    cenv.update({k_: v for k_, v in consts.items() if "." not in k_})
    for s in pre:
        if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
            if s.targets[0].id in consts:
                continue
            v = folder.value(folder._subst(copy.deepcopy(s.value), cenv), cenv)
            if v is not None:
                cenv[s.targets[0].id] = v
    body = folder.stmts(body, cenv)
    body = _SSA().stmts(body, {})
    rev = _Reverse(active)
    while rev.mark(body):
        pass
    rev.check_reads_after_writes(body)
    adjoints = [p for p in params if p in rev.arrays]
    fwd = rev.forward(body)
    bwd = rev.backward(body)
    zsrc = _first_read(body, rev.arrays)
    if zsrc is None:
        # a kernel that only writes (a fill): its adjoint clears what it wrote; any of its arrays
        # gives the zero its type
        zsrc = sorted(rev.arrays)[0]
    zero = ast.Assign(targets=[_name("__adj_zero", ast.Store)],
                      value=_bin(ast.Subscript(value=_name(zsrc), slice=_num(0), ctx=ast.Load()), ast.Mult(), _num(0.0)))
    in_loops = {st.targets[0].id for n in ast.walk(ast.Module(body=body, type_ignores=[])) if isinstance(n, ast.For)
                for st in n.body if isinstance(st, ast.Assign) and not hasattr(st, "_reduce")}
    inits = [ast.Assign(targets=[_name(v + "__b", ast.Store)], value=_name("__adj_zero"))
             for v in sorted(rev.active - in_loops)]
    loop = copy.deepcopy(loop)
    loop.body = [zero] + inits + fwd + bwd
    fdef.body = pre + [loop]
    fdef.name = k.func.__name__ + "__vjp"
    fdef.args.args += [ast.arg(arg=p + "__b") for p in adjoints]
    fdef.decorator_list = [ast.Attribute(value=_name("tack"), attr="kernel", ctx=ast.Load())]
    tree = ast.Module(body=[fdef], type_ignores=[])
    ast.fix_missing_locations(tree)
    src = "import tack\n\n\n" + _src(tree) + "\n"
    folder_ = Path(os.environ.get("TACK_JVP_DIR", Path(tempfile.gettempdir()) / "tack_jvp"))
    folder_.mkdir(parents=True, exist_ok=True)
    path = folder_ / f"{fdef.name}_{hashlib.sha1(src.encode()).hexdigest()[:12]}.py"
    if not path.exists():
        path.write_text(src)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    module.__dict__.update({n: v for n, v in env.items() if not n.startswith("__")})
    spec.loader.exec_module(module)
    _cache[key] = (getattr(module, fdef.name), adjoints)
    return _cache[key]
