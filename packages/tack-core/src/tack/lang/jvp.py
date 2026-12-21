# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Forward-mode derivatives of kernels (a prototype).

``jvp(kernel, active)`` gives a kernel that does what ``kernel`` does and also carries derivatives:
for each array named in ``active`` it takes a tangent array (``name__d``, after the kernel's own
arguments), and every array the kernel writes with a value that depends on them gets one too.
The tangent kernel writes ``J v`` into those, ``v`` being the tangents of the active inputs, in the
same launch as the values. Device functions the kernel calls are differentiated the same way, a
version for each pattern of active arguments.

The derivative is the source's, statement by statement: sums, products, quotients, constant
powers, ``tack.sqrt``, ``tack.exp``, ``tack.log``, ``abs``; ``min``, ``max``, conditional
expressions and branches take the side the value takes; at a tie ``max`` and ``min`` take their
second argument's (the bound's, in a clip such as ``max(x, 0.0)``). Indices, sizes and conditions carry no
derivative. Tack compiles from source text, so the derived functions are written to a file
(``TACK_JVP_DIR``, a temporary directory by default) and loaded from it, in a namespace that starts
as the kernel's module's.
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

_SUFFIX = "__d"
_MATH = {"sqrt", "exp", "log"}
_NODIFF = {"i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "floor", "ceil"}
_cache = {}


def _d(name):
    return name + _SUFFIX


def _name(n, ctx=ast.Load):
    return ast.Name(id=n, ctx=ctx())


def _num(v):
    return ast.Constant(value=v)


def _bin(a, op, b):
    return ast.BinOp(left=a, op=op, right=b)


def _add(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return _bin(a, ast.Add(), b)


def _neg(a):
    return None if a is None else ast.UnaryOp(op=ast.USub(), operand=a)


def _zero_like(e):
    # A zero of e's type: tack types a bare 0.0 on its own, so derive it from the value.
    return _bin(copy.deepcopy(e), ast.Mult(), _num(0.0))


def _or_zero(d, e):
    return d if d is not None else _zero_like(e)


def _def(fn, kind):
    fdef = ast.parse(textwrap.dedent(read_source(fn, kind))).body[0]
    fdef.decorator_list = []
    return fdef


class _Module:
    """The derived functions of one tangent kernel, and the namespace they are loaded in."""

    def __init__(self, env):
        self.env = env
        self.defs = []
        self.done = {}

    def _rename_apart(self, f, fdef, params):
        # A device function from another module: its globals (functions too) brought into the
        # namespace the derived functions are loaded in, renamed where the kernel's module means
        # something else by the name.
        glob = f.func.__globals__
        if glob is self.env:
            return
        local = set(params) | {n.id for n in ast.walk(fdef) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        table = {}
        for n in ast.walk(fdef):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in local and n.id in glob:
                v = glob[n.id]
                if type(v).__name__ == "module" or self.env.get(n.id) is v:
                    continue
                new = None
                for k_, v_ in self.env.items():
                    if v_ is v and k_.startswith(n.id + "__g"):
                        new = k_
                if new is None:
                    new = f"{n.id}__g{len(self.env)}"
                    self.env[new] = v
                table[n.id] = new
        if table:
            class R(ast.NodeTransformer):
                def visit_Name(s_, node):
                    if node.id in table:
                        return ast.Name(id=table[node.id], ctx=node.ctx)
                    return node
            R().visit(fdef)

    def func(self, f, pattern):
        """The name of ``f``'s derivative for ``pattern`` (which arguments are active)."""
        key = (f.name, pattern)
        if key not in self.done:
            name = f"{f.name}__jvp_" + "".join("1" if p else "0" for p in pattern)
            self.done[key] = name
            fdef = _def(f.func, "device function")
            params = [a.arg for a in fdef.args.args]
            self._rename_apart(f, fdef, params)
            arrays = {p for p, a in zip(params, pattern) if a == "array"}
            scalars = {p for p, a in zip(params, pattern) if a == "scalar"}
            body, out = _Derive(self, arrays, scalars, is_func=True).function(fdef.body)
            fdef.name = name
            fdef.args.args += [ast.arg(arg=_d(p)) for p, a in zip(params, pattern) if a]
            fdef.body = body
            fdef.decorator_list = [ast.Attribute(value=_name("tack"), attr="func", ctx=ast.Load())]
            self.defs.append(fdef)
        return self.done[key]


class _Derive:
    """Differentiates one function's statements."""

    def __init__(self, module, arrays, scalars, is_func=False):
        self.m = module
        self.arrays = set(arrays)      # arrays with tangents
        self.active = set(scalars)     # locals with tangents
        self.is_func = is_func
        self.tmp = 0

    # ---------------------------------------------------------------- helpers

    def _func(self, call):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
            f = self.m.env.get(call.func.id)
            if isinstance(f, Func):
                return f
        return None

    def _depends(self, e):
        # An active local or an active array (read, or passed whole); not through an attribute
        # (``f.shape``), which is an index.
        if isinstance(e, ast.Attribute):
            return False
        if isinstance(e, ast.Name):
            return e.id in self.active or e.id in self.arrays
        return any(self._depends(c) for c in ast.iter_child_nodes(e))

    def _pattern(self, call):
        out = []
        for a in call.args:
            if isinstance(a, ast.Name) and a.id in self.arrays:
                out.append("array")
            elif self._depends(a):
                out.append("scalar")
            else:
                out.append("")
        return tuple(out)

    def _new(self):
        self.tmp += 1
        return f"__jvp_t{self.tmp}"

    # ---------------------------------------------------------------- hoisting

    def _hoist(self, e, pre):
        """e with the device-function calls inside it (that depend on active values) moved into
        temporaries assigned in ``pre``."""
        class H(ast.NodeTransformer):
            def visit_Call(h, node):
                h.generic_visit(node)
                f = self._func(node)
                if f is not None:
                    t = self._new()
                    pre.append(ast.Assign(targets=[_name(t, ast.Store)], value=node))
                    return _name(t)
                return node
        return H().visit(e)

    def _hoisted(self, stmts):
        out = []
        for s in stmts:
            pre = []
            simple = (isinstance(s, ast.Assign) and len(s.targets) == 1
                      and all(isinstance(x, ast.Name) for x in self._targets(s.targets[0])))
            if isinstance(s, (ast.Assign, ast.AugAssign)) and not (simple and self._func(s.value)):
                if self._func(s.value):
                    t = self._new()
                    pre.append(ast.Assign(targets=[_name(t, ast.Store)], value=s.value))
                    s.value = _name(t)
                else:
                    s.value = self._hoist(s.value, pre)
            elif isinstance(s, ast.Return) and s.value is not None and not self._func(s.value):
                s.value = self._hoist(s.value, pre)
            for name in ("body", "orelse"):
                if hasattr(s, name) and isinstance(getattr(s, name), list):
                    setattr(s, name, self._hoisted(getattr(s, name)))
            out += pre + [s]
        return out

    # ---------------------------------------------------------------- activity

    def _targets(self, t):
        return t.elts if isinstance(t, ast.Tuple) else [t]

    def _mark(self, stmts):
        changed = False
        for s in stmts:
            if isinstance(s, (ast.Assign, ast.AugAssign)):
                value = s.value
                targets = s.targets if isinstance(s, ast.Assign) else [s.target]
                f = self._func(value)
                live = any(self._pattern(value)) if f is not None else self._depends(value)
                for t in targets:
                    for x in self._targets(t):
                        if isinstance(x, ast.Name) and live and x.id not in self.active:
                            self.active.add(x.id)
                            changed = True
                        if (isinstance(x, ast.Subscript) and isinstance(x.value, ast.Name) and live
                                and x.value.id not in self.arrays):
                            self.arrays.add(x.value.id)
                            changed = True
            for name in ("body", "orelse"):
                if hasattr(s, name) and isinstance(getattr(s, name), list):
                    changed |= self._mark(getattr(s, name))
        return changed

    # ---------------------------------------------------------------- expressions

    def d(self, e):
        """The tangent of expression e (an AST), or None where it is zero."""
        if isinstance(e, ast.Name):
            return _name(_d(e.id)) if e.id in self.active else None
        if isinstance(e, ast.Constant):
            return None
        if isinstance(e, ast.Subscript):
            if isinstance(e.value, ast.Name) and e.value.id in self.arrays:
                return ast.Subscript(value=_name(_d(e.value.id)), slice=copy.deepcopy(e.slice), ctx=ast.Load())
            return None
        if isinstance(e, ast.UnaryOp):
            if isinstance(e.op, ast.USub):
                return _neg(self.d(e.operand))
            if isinstance(e.op, ast.UAdd):
                return self.d(e.operand)
            return None
        if isinstance(e, ast.BinOp):
            a, b = e.left, e.right
            da, db = self.d(a), self.d(b)
            if da is None and db is None:
                return None
            c = copy.deepcopy
            if isinstance(e.op, ast.Add):
                return _add(da, db)
            if isinstance(e.op, ast.Sub):
                return _add(da, _neg(db))
            if isinstance(e.op, ast.Mult):
                return _add(None if da is None else _bin(da, ast.Mult(), c(b)),
                            None if db is None else _bin(c(a), ast.Mult(), db))
            if isinstance(e.op, ast.Div):
                t1 = None if da is None else _bin(da, ast.Div(), c(b))
                t2 = None if db is None else _bin(_bin(c(a), ast.Mult(), db), ast.Div(), _bin(c(b), ast.Mult(), c(b)))
                return _add(t1, _neg(t2))
            if isinstance(e.op, ast.Pow):
                if db is not None:
                    raise NotImplementedError("jvp: a power with an active exponent")
                k = c(b)
                return _bin(_bin(k, ast.Mult(), _bin(c(a), ast.Pow(), _bin(c(b), ast.Sub(), _num(1)))), ast.Mult(), da)
            return None  # integer arithmetic (//, %, <<, ...)
        if isinstance(e, ast.IfExp):
            db, do = self.d(e.body), self.d(e.orelse)
            if db is None and do is None:
                return None
            return ast.IfExp(test=copy.deepcopy(e.test), body=_or_zero(db, e.body), orelse=_or_zero(do, e.orelse))
        if isinstance(e, ast.Call):
            return self._dcall(e)
        if isinstance(e, (ast.Compare, ast.BoolOp, ast.Attribute)):
            return None
        raise NotImplementedError(f"jvp: {ast.dump(e)[:80]}")

    def _dcall(self, e):
        c = copy.deepcopy
        fn = e.func
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "tack" and fn.attr in _MATH:
            u = e.args[0]
            du = self.d(u)
            if du is None:
                return None
            if fn.attr == "sqrt":
                return _bin(du, ast.Div(), _bin(_num(2.0), ast.Mult(), c(e)))
            if fn.attr == "exp":
                return _bin(c(e), ast.Mult(), du)
            return _bin(du, ast.Div(), c(u))
        if isinstance(fn, ast.Name) and fn.id in ("max", "min"):
            a, b = e.args[0], (e.args[1] if len(e.args) == 2 else ast.Call(func=c(fn), args=e.args[1:], keywords=[]))
            da, db = self.d(a), self.d(b)
            if da is None and db is None:
                return None
            test = ast.Compare(left=c(a), ops=[ast.Gt() if fn.id == "max" else ast.Lt()], comparators=[c(b)])
            return ast.IfExp(test=test, body=_or_zero(da, a), orelse=_or_zero(db, b))
        if isinstance(fn, ast.Name) and fn.id == "abs":
            u = e.args[0]
            du = self.d(u)
            if du is None:
                return None
            return ast.IfExp(test=ast.Compare(left=c(u), ops=[ast.GtE()], comparators=[_num(0.0)]), body=du, orelse=_neg(c(du)))
        if isinstance(fn, ast.Name) and fn.id == "float":
            return self.d(e.args[0])
        if isinstance(fn, ast.Name) and fn.id in ("int", "len"):
            return None
        if isinstance(fn, ast.Attribute) and fn.attr in _NODIFF:
            return None          # integer casts, floor, ceil
        if isinstance(fn, ast.Attribute) and fn.attr in ("f32", "f64"):
            return self.d(e.args[0])
        if self._func(e) is not None and not any(self._pattern(e)):
            return None
        if self._depends(e):
            raise NotImplementedError(f"jvp: the call {ast.unparse(e)}")
        return None

    # ---------------------------------------------------------------- statements

    def function(self, body):
        while self._mark(body):
            pass
        body = self._hoisted(body)
        while self._mark(body):
            pass
        out = self.stmts(body)
        return out, None

    def stmts(self, stmts):
        out = []
        for s in stmts:
            out += self.stmt(s)
        return out

    def _call_jvp(self, value, targets):
        """``targets = f(args)`` with an active argument: the derivative's call, binding the
        targets and their tangents."""
        f = self._func(value)
        pattern = self._pattern(value)
        name = self.m.func(f, pattern)
        args = list(value.args)
        for a, p in zip(value.args, pattern):
            if p == "array":
                args.append(_name(_d(a.id)))
            elif p == "scalar":
                args.append(self.d(a))
        names = [x.id for x in targets]
        tangents = [(_d(n) if n in self.active else self._new()) for n in names]
        lhs = ast.Tuple(elts=[_name(n, ast.Store) for n in names + tangents], ctx=ast.Store())
        return [ast.Assign(targets=[lhs], value=ast.Call(func=_name(name), args=args, keywords=[]))]

    def stmt(self, s):
        c = copy.deepcopy
        if isinstance(s, ast.Assign):
            f = self._func(s.value)
            targets = self._targets(s.targets[0]) if len(s.targets) == 1 else None
            if f is not None and any(self._pattern(s.value)):
                return self._call_jvp(s.value, targets)
            if len(s.targets) == 1 and isinstance(s.targets[0], ast.Tuple) and isinstance(s.value, ast.Tuple):
                pre = []
                for x, v in zip(s.targets[0].elts, s.value.elts):
                    if isinstance(x, ast.Name) and x.id in self.active:
                        pre.append((x.id, _or_zero(self.d(v), v)))
                if pre:
                    lhs = ast.Tuple(elts=[_name(_d(n), ast.Store) for n, _ in pre], ctx=ast.Store())
                    rhs = ast.Tuple(elts=[v for _, v in pre], ctx=ast.Load())
                    return [ast.Assign(targets=[lhs], value=rhs), s]
                return [s]
            out = []
            for t in s.targets:
                if isinstance(t, ast.Name) and t.id in self.active:
                    out.append(ast.Assign(targets=[_name(_d(t.id), ast.Store)], value=_or_zero(self.d(s.value), s.value)))
                elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id in self.arrays:
                    out.append(ast.Assign(targets=[ast.Subscript(value=_name(_d(t.value.id)), slice=c(t.slice), ctx=ast.Store())],
                                          value=_or_zero(self.d(s.value), s.value)))
                elif isinstance(t, ast.Tuple) and self._depends(s.value):
                    raise NotImplementedError(f"jvp: {ast.unparse(s)}")
            return out + [s]
        if isinstance(s, ast.AugAssign):
            t = s.target
            dv = self.d(s.value)
            if dv is not None and not isinstance(s.op, (ast.Add, ast.Sub)):
                raise NotImplementedError(f"jvp: {ast.unparse(s)}")
            if dv is None:
                return [s]
            if isinstance(t, ast.Name) and t.id in self.active:
                return [ast.AugAssign(target=_name(_d(t.id), ast.Store), op=c(s.op), value=dv), s]
            if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id in self.arrays:
                return [ast.AugAssign(target=ast.Subscript(value=_name(_d(t.value.id)), slice=c(t.slice), ctx=ast.Store()),
                                      op=c(s.op), value=dv), s]
            return [s]
        if isinstance(s, (ast.For, ast.While, ast.If)):
            s.body = self.stmts(s.body)
            s.orelse = self.stmts(s.orelse)
            return [s]
        if isinstance(s, ast.Return):
            if not self.is_func:
                return [s]
            vals = s.value.elts if isinstance(s.value, ast.Tuple) else [s.value]
            tans = [_or_zero(self.d(v), v) for v in vals]
            return [ast.Return(value=ast.Tuple(elts=list(vals) + tans, ctx=ast.Load()))]
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and self._depends(s.value):
            raise NotImplementedError(f"jvp: {ast.unparse(s)}")
        return [s]


def jvp(k, active):
    """The tangent kernel of ``k`` with respect to the arrays named in ``active``.

    Returns ``(kernel, tangents)``: the tangent kernel takes ``k``'s arguments and then, in the
    order of ``tangents``, a tangent array for each array that carries one (the active inputs and
    the arrays written from them)."""
    if not isinstance(k, Kernel):
        raise TypeError("jvp takes a @tack.kernel")
    key = (k.func, tuple(active))
    if key in _cache:
        return _cache[key]
    env = dict(k.func.__globals__)
    m = _Module(env)
    fdef = _def(k.func, "kernel")
    params = [a.arg for a in fdef.args.args]
    unknown = [a for a in active if a not in params]
    if unknown:
        raise ValueError(f"jvp: {unknown} are not arguments of {k.func.__name__}")
    der = _Derive(m, active, ())
    body, _ = der.function(fdef.body)
    tangents = [p for p in params if p in der.arrays]
    fdef.name = k.func.__name__ + "__jvp"
    fdef.args.args += [ast.arg(arg=_d(p)) for p in tangents]
    fdef.body = body
    fdef.decorator_list = [ast.Attribute(value=_name("tack"), attr="kernel", ctx=ast.Load())]
    tree = ast.Module(body=m.defs + [fdef], type_ignores=[])
    ast.fix_missing_locations(tree)
    src = "import tack\n\n\n" + ast.unparse(tree) + "\n"
    folder = Path(os.environ.get("TACK_JVP_DIR", Path(tempfile.gettempdir()) / "tack_jvp"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{fdef.name}_{hashlib.sha1(src.encode()).hexdigest()[:12]}.py"
    if not path.exists():
        path.write_text(src)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    module.__dict__.update({n: v for n, v in env.items() if not n.startswith("__")})
    spec.loader.exec_module(module)
    _cache[key] = (getattr(module, fdef.name), tangents)
    return _cache[key]
