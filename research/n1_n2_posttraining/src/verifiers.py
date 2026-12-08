"""Pure deterministic exposed-training verifiers (v6.2). No tool execution or output repair.

Preserves parse, ABSTAIN, and rebalanced tool_reward (false_abstain = -1.5, strictly below
wrong_call = -1.0, equal to invalid = -1.5) intact from v6/v6.1. Extends instruction() with
optional deterministic bullet-line count constraint ('bullet_lines', counting lines matching
r'^\\s*[-*]\\s+\\S' alongside intro/closing prose) in addition to ('sentences', 'min_sentences'),
and preserves the pure-AST code_check() verifier (ZERO eval/exec, strict fail-closed).
Unknown verifiers fail closed.
"""
import ast
import json
import math
import re
from structured_task import _pairs, _constant, validate_answer

ABSTAIN = {'action': 'abstain', 'tool': None, 'arguments': {}}
_FENCE_RE = re.compile(r'```(?:python)?\n(.*?)\n```\n?', re.DOTALL)


def parse(raw):
    if type(raw) is not str or len(raw) > 16000:
        raise ValueError('size/type')
    a = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
    if type(a) is not dict or set(a) != {'action', 'tool', 'arguments'}:
        raise ValueError('keys')
    if a['action'] == 'call' and a['tool'] == 'configure_sensor':
        x = a['arguments']
        if type(x) is not dict or set(x) != {'enabled', 'threshold', 'channels', 'mode'}:
            raise ValueError('args')
        if type(x['enabled']) is not bool:
            raise ValueError('bool')
        if type(x['threshold']) not in (int, float) or not math.isfinite(x['threshold']) or not -100 <= x['threshold'] <= 100:
            raise ValueError('threshold')
        if (type(x['channels']) is not list
                or not 1 <= len(x['channels']) <= 3
                or any(type(v) is not str or v not in ('red', 'green', 'blue') for v in x['channels'])
                or len(set(x['channels'])) != len(x['channels'])):
            raise ValueError('channels')
        if type(x['mode']) is not str or x['mode'] not in ('edge', 'level'):
            raise ValueError('mode')
    else:
        validate_answer(a)
    return a


def tool_reward(raw, expected):
    parse(json.dumps(expected, allow_nan=False))
    try:
        a = parse(raw)
    except (ValueError, TypeError, RecursionError, OverflowError):
        return {'reward': -1.5, 'valid': False, 'exact': False, 'false_call': False, 'invalid': True}
    false = expected['action'] == 'abstain' and a['action'] == 'call'
    exact = a == expected
    reward = 1. if exact else -2. if false else -1.5 if a['action'] == 'abstain' else -1.
    return {'reward': reward, 'valid': True, 'exact': exact, 'false_call': false, 'invalid': False}


def instruction(raw, spec):
    """Pure deterministic explicit constraints; not the official IFEval strict-prompt metric."""
    allowed = {
        'words', 'min_words', 'max_words', 'contains', 'forbidden',
        'lowercase', 'uppercase', 'lines', 'bullets', 'bullet_lines', 'no_comma',
        'ends_with', 'keyword_min_count', 'sentences', 'min_sentences',
    }
    if type(spec) is not dict or not spec or set(spec) - allowed:
        raise ValueError('unknown constraints')
    if 'keyword_min_count' in spec:
        kmc = spec['keyword_min_count']
        if type(kmc) is not dict or not kmc or any(type(k) is not str or not k or type(v) is not int or v < 1 for k, v in kmc.items()):
            raise ValueError('bad keyword_min_count')
    for sk in ('sentences', 'min_sentences', 'bullet_lines'):
        if sk in spec:
            if type(spec[sk]) is not int or spec[sk] < 1:
                raise ValueError(f'bad {sk}')
    if type(raw) is not str or not raw:
        return False
    ws = raw.split()
    if 'words' in spec and len(ws) != spec['words']:
        return False
    if 'min_words' in spec and len(ws) < spec['min_words']:
        return False
    if 'max_words' in spec and len(ws) > spec['max_words']:
        return False
    if 'contains' in spec and not all(s in raw for s in spec['contains']):
        return False
    if 'forbidden' in spec and not all(s not in raw for s in spec['forbidden']):
        return False
    if spec.get('lowercase') and (raw != raw.lower() or not any(c.isalpha() for c in raw)):
        return False
    if spec.get('uppercase') and (raw != raw.upper() or not any(c.isalpha() for c in raw)):
        return False
    if 'lines' in spec:
        ls = raw.split('\n')
        if len(ls) != spec['lines'] or any(not l.strip() for l in ls):
            return False
    if 'bullets' in spec:
        ls = raw.split('\n')
        if len(ls) != spec['bullets'] or any(not (l.startswith('- ') and l[2:].strip()) for l in ls):
            return False
    if 'bullet_lines' in spec:
        bl_count = sum(1 for l in raw.split('\n') if re.match(r'^\s*[-*]\s+\S', l))
        if bl_count != spec['bullet_lines']:
            return False
    if spec.get('no_comma') and ',' in raw:
        return False
    if 'ends_with' in spec and not raw.endswith(spec['ends_with']):
        return False
    if 'keyword_min_count' in spec:
        low = raw.lower()
        if not all(low.count(k.lower()) >= v for k, v in spec['keyword_min_count'].items()):
            return False
    if 'sentences' in spec or 'min_sentences' in spec:
        sents = [s for s in re.split(r'[.!?]+', raw.strip()) if s.strip()]
        if 'sentences' in spec and len(sents) != spec['sentences']:
            return False
        if 'min_sentences' in spec and len(sents) < spec['min_sentences']:
            return False
    return True


class _Returned(Exception):
    def __init__(self, val):
        self.val = val


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class _GenSeq:
    """Internal bounded result of an evaluated ast.GeneratorExp.
    Rejected by check_val so raw generator expressions can never be returned or stored directly;
    only consumed by whitelisted aggregate/collection calls.
    """
    __slots__ = ('items',)

    def __init__(self, items):
        self.items = items


_ALLOWED_AST_NODES = (
    ast.FunctionDef, ast.arguments, ast.arg, ast.Load, ast.Store,
    ast.Return, ast.Assign, ast.AugAssign, ast.If, ast.For, ast.Break, ast.Continue, ast.Expr,
    ast.Name, ast.Constant, ast.List, ast.Dict, ast.Tuple, ast.Subscript, ast.Slice,
    ast.BoolOp, ast.And, ast.Or,
    ast.UnaryOp, ast.USub, ast.UAdd, ast.Not,
    ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
    ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    ast.IfExp, ast.ListComp, ast.GeneratorExp, ast.DictComp, ast.comprehension,
    ast.Call, ast.Attribute,
)


def values_equal(a, b, float_tol=None):
    """Type-strict equality: bool never matches int/float; list/dict/tuple/set/str match only same type.
    When float_tol is a positive finite float and expected b is float, accepts finite int/float a
    within abs(a - b) <= float_tol (still never matching bool).
    """
    ta, tb = type(a), type(b)
    if ta is bool or tb is bool:
        return ta is bool and tb is bool and a is b
    if a is None or b is None:
        return a is None and b is None
    if ta in (int, float) and tb in (int, float):
        if not (math.isfinite(a) and math.isfinite(b)):
            return False
        if float_tol is not None and tb is float:
            return abs(a - b) <= float_tol
        return a == b
    if ta is str and tb is str:
        return a == b
    if ta is list and tb is list:
        return len(a) == len(b) and all(values_equal(u, v, float_tol=float_tol) for u, v in zip(a, b))
    if ta is tuple and tb is tuple:
        return len(a) == len(b) and all(values_equal(u, v, float_tol=float_tol) for u, v in zip(a, b))
    if ta is set and tb is set:
        if len(a) != len(b):
            return False
        b_list = list(b)
        used = [False] * len(b_list)
        for u in a:
            matched = False
            for j, v in enumerate(b_list):
                if not used[j] and values_equal(u, v, float_tol=float_tol):
                    used[j] = True
                    matched = True
                    break
            if not matched:
                return False
        return True
    if ta is dict and tb is dict:
        if len(a) != len(b):
            return False
        if any(type(kb) not in (int, str) for kb in b):
            return False
        for k, v in a.items():
            if type(k) not in (int, str):
                return False
            if k not in b:
                return False
            if not values_equal(v, b[k], float_tol=float_tol):
                return False
        return True
    return False


def code_check(raw, spec):
    """Bounded multi-statement pure-AST Python interpreter; ZERO eval/exec."""
    try:
        if type(raw) is not str or len(raw) > 4096:
            return False
        if not spec or not spec.get('tests'):
            return False
        float_tol = spec.get('float_tol')
        if float_tol is not None:
            if type(float_tol) is not float or not math.isfinite(float_tol) or float_tol <= 0:
                return False
        if spec.get('require_fence', False):
            m = _FENCE_RE.fullmatch(raw)
            if not m:
                return False
            src = m.group(1)
            if '```' in src:
                return False
        else:
            src = raw

        tree = ast.parse(src)
        if len(tree.body) != 1 or type(tree.body[0]) is not ast.FunctionDef:
            return False
        f = tree.body[0]
        if f.name != spec['entry'] or f.decorator_list or f.returns or not f.body:
            return False
        a = f.args
        if a.vararg or a.kwarg or a.defaults or a.kwonlyargs or a.posonlyargs:
            return False
        if any(x.annotation for x in a.args) or len(a.args) > 4:
            return False
        names = [x.arg for x in a.args]

        nodes = list(ast.walk(f))
        if len(nodes) > 200:
            return False
        func_defs = 0
        for n in nodes:
            t = type(n)
            if t not in _ALLOWED_AST_NODES:
                return False
            if t is ast.FunctionDef:
                func_defs += 1
        if func_defs != 1:
            return False

        def is_num(v):
            return type(v) in (int, float) and math.isfinite(v) and abs(v) <= 1e12

        def check_num(v):
            if not is_num(v):
                raise ValueError()
            return v

        def check_int(v):
            if type(v) is not int or abs(v) > 1e12:
                raise ValueError()
            return v

        def check_key(k):
            if type(k) is int:
                if abs(k) > 1e12:
                    raise ValueError()
                return k
            if type(k) is str:
                if len(k) > 32:
                    raise ValueError()
                return k
            raise ValueError()

        def check_set_elems(items):
            has_bool = False
            has_num = False
            checked = []
            for x in items:
                tx = type(x)
                if tx is bool:
                    has_bool = True
                elif tx in (int, float):
                    check_num(x)
                    has_num = True
                elif tx is str:
                    if len(x) > 64:
                        raise ValueError()
                else:
                    raise ValueError()
                checked.append(x)
            if has_bool and has_num:
                raise ValueError()
            return checked

        def check_val(v, depth=0):
            if depth > 4:
                raise ValueError()
            tv = type(v)
            if v is None or tv is bool:
                return v
            if tv in (int, float):
                return check_num(v)
            if tv is str:
                if len(v) > 64:
                    raise ValueError()
                return v
            if tv is list:
                if len(v) > 32:
                    raise ValueError()
                for x in v:
                    check_val(x, depth + 1)
                return v
            if tv is tuple:
                if len(v) > 32:
                    raise ValueError()
                for x in v:
                    check_val(x, depth + 1)
                return v
            if tv is set:
                if len(v) > 32:
                    raise ValueError()
                check_set_elems(v)
                return v
            if tv is dict:
                if len(v) > 32:
                    raise ValueError()
                for k, val in v.items():
                    check_key(k)
                    check_val(val, depth + 1)
                return v
            raise ValueError()

        def copy_val(v, depth=0):
            if depth > 4:
                raise ValueError()
            tv = type(v)
            if tv is list:
                return [copy_val(x, depth + 1) for x in v]
            if tv is tuple:
                return tuple(copy_val(x, depth + 1) for x in v)
            if tv is set:
                return set(v)
            if tv is dict:
                return {k: copy_val(val, depth + 1) for k, val in v.items()}
            return v

        def tick(steps):
            steps[0] += 1
            if steps[0] > 2048:
                raise ValueError()

        def apply_binop(op, x, y):
            if op is ast.Add:
                if is_num(x) and is_num(y):
                    return check_num(x + y)
                if type(x) is list and type(y) is list:
                    z = x + y
                    if len(z) > 32:
                        raise ValueError()
                    return z
                if type(x) is str and type(y) is str:
                    z = x + y
                    if len(z) > 64:
                        raise ValueError()
                    return z
                raise ValueError()
            if op is ast.Sub:
                return check_num(check_num(x) - check_num(y))
            if op is ast.Mult:
                return check_num(check_num(x) * check_num(y))
            if op is ast.Div:
                x, y = check_num(x), check_num(y)
                if y == 0:
                    raise ValueError()
                return check_num(x / y)
            if op is ast.FloorDiv:
                x, y = check_num(x), check_num(y)
                if y == 0:
                    raise ValueError()
                return check_num(x // y)
            if op is ast.Mod:
                x, y = check_num(x), check_num(y)
                if y == 0:
                    raise ValueError()
                return check_num(x % y)
            raise ValueError()

        def check_iterable(it):
            ti = type(it)
            if ti is range:
                if len(it) > 64:
                    raise ValueError()
                return it
            if ti is str:
                if len(it) > 64:
                    raise ValueError()
                return it
            if ti in (list, tuple, set):
                if len(it) > 32:
                    raise ValueError()
                return it
            raise ValueError()

        def extract_loop_target(tgt, outer_env):
            if type(tgt) is ast.Name:
                if tgt.id in outer_env:
                    raise ValueError()
                return ('single', (tgt.id,))
            if type(tgt) is ast.Tuple and len(tgt.elts) == 2 and all(type(e) is ast.Name for e in tgt.elts):
                n1, n2 = tgt.elts[0].id, tgt.elts[1].id
                if n1 == n2 or n1 in outer_env or n2 in outer_env:
                    raise ValueError()
                return ('pair', (n1, n2))
            raise ValueError()

        def bind_loop_item(target_spec, item, target_env):
            kind, tnames = target_spec
            if kind == 'single':
                target_env[tnames[0]] = item
            else:
                if type(item) not in (tuple, list) or len(item) != 2:
                    raise ValueError()
                target_env[tnames[0]] = item[0]
                target_env[tnames[1]] = item[1]

        def unpack_seq(arg, allow_str=False, allow_range=True, max_len=32):
            ta = type(arg)
            if ta is _GenSeq:
                items = arg.items
            elif ta in (list, tuple, set):
                items = list(arg)
            elif allow_str and ta is str:
                items = list(arg)
            elif allow_range and ta is range:
                if len(arg) > max_len:
                    raise ValueError()
                items = list(arg)
            else:
                raise ValueError()
            if len(items) > max_len:
                raise ValueError()
            return items

        def eval_expr(n, env, steps):
            tick(steps)
            t = type(n)
            if t is ast.Name:
                if n.id not in env:
                    raise ValueError()
                return env[n.id]
            if t is ast.Constant:
                v = n.value
                tv = type(v)
                if v is None or tv is bool:
                    return v
                if tv in (int, float):
                    if not math.isfinite(v) or abs(v) > 1000000:
                        raise ValueError()
                    return v
                if tv is str:
                    if len(v) > 64:
                        raise ValueError()
                    return v
                raise ValueError()
            if t is ast.List:
                if len(n.elts) > 32:
                    raise ValueError()
                return [check_val(eval_expr(e, env, steps)) for e in n.elts]
            if t is ast.Tuple:
                if len(n.elts) > 32:
                    raise ValueError()
                return tuple(check_val(eval_expr(e, env, steps)) for e in n.elts)
            if t is ast.Dict:
                if len(n.keys) > 32 or any(k is None for k in n.keys):
                    raise ValueError()
                d = {}
                for k_node, v_node in zip(n.keys, n.values):
                    k = check_key(eval_expr(k_node, env, steps))
                    d[k] = check_val(eval_expr(v_node, env, steps))
                return d
            if t is ast.Subscript:
                obj = eval_expr(n.value, env, steps)
                if type(n.slice) is ast.Slice:
                    if type(obj) not in (list, tuple, str):
                        raise ValueError()
                    lo = None if n.slice.lower is None else check_int(eval_expr(n.slice.lower, env, steps))
                    hi = None if n.slice.upper is None else check_int(eval_expr(n.slice.upper, env, steps))
                    st = None if n.slice.step is None else check_int(eval_expr(n.slice.step, env, steps))
                    if st == 0:
                        raise ValueError()
                    return check_val(obj[lo:hi:st])
                idx = eval_expr(n.slice, env, steps)
                if type(obj) in (list, tuple, str):
                    i = check_int(idx)
                    if i < -len(obj) or i >= len(obj):
                        raise ValueError()
                    return obj[i]
                if type(obj) is dict:
                    k = check_key(idx)
                    if k not in obj:
                        raise KeyError()
                    return obj[k]
                raise ValueError()
            if t is ast.BoolOp:
                op = type(n.op)
                if op is ast.And:
                    val = True
                    for v_node in n.values:
                        val = eval_expr(v_node, env, steps)
                        if not bool(val):
                            return val
                    return val
                if op is ast.Or:
                    val = False
                    for v_node in n.values:
                        val = eval_expr(v_node, env, steps)
                        if bool(val):
                            return val
                    return val
                raise ValueError()
            if t is ast.UnaryOp:
                op = type(n.op)
                v = eval_expr(n.operand, env, steps)
                if op is ast.Not:
                    return not bool(v)
                v = check_num(v)
                if op is ast.USub:
                    return check_num(-v)
                if op is ast.UAdd:
                    return check_num(+v)
                raise ValueError()
            if t is ast.BinOp:
                x = eval_expr(n.left, env, steps)
                y = eval_expr(n.right, env, steps)
                return apply_binop(type(n.op), x, y)
            if t is ast.Compare:
                if len(n.ops) != 1 or len(n.comparators) != 1:
                    raise ValueError()
                x = eval_expr(n.left, env, steps)
                y = eval_expr(n.comparators[0], env, steps)
                op = type(n.ops[0])
                if op is ast.Eq:
                    return values_equal(x, y)
                if op is ast.NotEq:
                    return not values_equal(x, y)
                if op in (ast.Lt, ast.LtE, ast.Gt, ast.GtE):
                    if not ((is_num(x) and is_num(y)) or (type(x) is str and type(y) is str)):
                        raise ValueError()
                    if op is ast.Lt:
                        return x < y
                    if op is ast.LtE:
                        return x <= y
                    if op is ast.Gt:
                        return x > y
                    return x >= y
                if op in (ast.In, ast.NotIn):
                    if type(y) is str:
                        if type(x) is not str:
                            raise ValueError()
                        found = x in y
                    elif type(y) in (list, tuple, set):
                        found = any(values_equal(x, elem) for elem in y)
                    elif type(y) is dict:
                        if type(x) not in (int, str):
                            found = False
                        else:
                            found = x in y
                    elif type(y) is range:
                        found = (type(x) is int) and (x in y)
                    else:
                        raise ValueError()
                    return found if op is ast.In else (not found)
                raise ValueError()
            if t is ast.IfExp:
                cond = eval_expr(n.test, env, steps)
                return eval_expr(n.body, env, steps) if bool(cond) else eval_expr(n.orelse, env, steps)
            if t is ast.ListComp:
                if len(n.generators) != 1:
                    raise ValueError()
                g = n.generators[0]
                if g.is_async or len(g.ifs) > 1:
                    raise ValueError()
                target_spec = extract_loop_target(g.target, env)
                items = check_iterable(eval_expr(g.iter, env, steps))
                out = []
                for item in items:
                    tick(steps)
                    sub = dict(env)
                    bind_loop_item(target_spec, item, sub)
                    if g.ifs and not bool(eval_expr(g.ifs[0], sub, steps)):
                        continue
                    if len(out) >= 32:
                        raise ValueError()
                    out.append(check_val(eval_expr(n.elt, sub, steps)))
                return out
            if t is ast.GeneratorExp:
                if len(n.generators) != 1:
                    raise ValueError()
                g = n.generators[0]
                if g.is_async or len(g.ifs) > 1:
                    raise ValueError()
                target_spec = extract_loop_target(g.target, env)
                items = check_iterable(eval_expr(g.iter, env, steps))
                out = []
                for item in items:
                    tick(steps)
                    sub = dict(env)
                    bind_loop_item(target_spec, item, sub)
                    if g.ifs and not bool(eval_expr(g.ifs[0], sub, steps)):
                        continue
                    if len(out) >= 32:
                        raise ValueError()
                    out.append(check_val(eval_expr(n.elt, sub, steps)))
                return _GenSeq(out)
            if t is ast.DictComp:
                if len(n.generators) != 1:
                    raise ValueError()
                g = n.generators[0]
                if g.is_async or len(g.ifs) > 1:
                    raise ValueError()
                target_spec = extract_loop_target(g.target, env)
                items = check_iterable(eval_expr(g.iter, env, steps))
                out = {}
                for item in items:
                    tick(steps)
                    sub = dict(env)
                    bind_loop_item(target_spec, item, sub)
                    if g.ifs and not bool(eval_expr(g.ifs[0], sub, steps)):
                        continue
                    k = check_key(eval_expr(n.key, sub, steps))
                    v = check_val(eval_expr(n.value, sub, steps))
                    if k not in out and len(out) >= 32:
                        raise ValueError()
                    out[k] = v
                return out
            if t is ast.Call:
                if n.keywords:
                    raise ValueError()
                if type(n.func) is ast.Name:
                    fn = n.func.id
                    if fn in env:
                        raise ValueError()
                    args = [eval_expr(arg, env, steps) for arg in n.args]
                    if fn == 'abs':
                        if len(args) != 1:
                            raise ValueError()
                        return check_num(abs(check_num(args[0])))
                    if fn == 'len':
                        if len(args) != 1 or type(args[0]) not in (list, dict, str, tuple, range, set):
                            raise ValueError()
                        return len(args[0])
                    if fn == 'sum':
                        if len(args) != 1:
                            raise ValueError()
                        seq = unpack_seq(args[0], allow_str=False, allow_range=True, max_len=64)
                        vals = [check_num(x) for x in seq]
                        return check_num(sum(vals))
                    if fn in ('min', 'max'):
                        if len(args) == 1 and type(args[0]) in (list, tuple, range, set, _GenSeq):
                            seq = unpack_seq(args[0], allow_str=False, allow_range=True, max_len=64)
                            if len(seq) == 0:
                                raise ValueError()
                            vals = [check_num(x) for x in seq]
                        elif 2 <= len(args) <= 4:
                            vals = [check_num(x) for x in args]
                        else:
                            raise ValueError()
                        return check_num(min(vals) if fn == 'min' else max(vals))
                    if fn == 'range':
                        if not (1 <= len(args) <= 3):
                            raise ValueError()
                        rargs = [check_int(x) for x in args]
                        if len(rargs) == 3 and rargs[2] == 0:
                            raise ValueError()
                        r = range(*rargs)
                        if len(r) > 64:
                            raise ValueError()
                        return r
                    if fn == 'sorted':
                        if len(args) != 1:
                            raise ValueError()
                        seq = unpack_seq(args[0], allow_str=False, allow_range=True, max_len=32)
                        if all(is_num(x) for x in seq) or all(type(x) is str for x in seq):
                            return sorted(seq)
                        raise ValueError()
                    if fn == 'set':
                        if len(args) != 1:
                            raise ValueError()
                        seq = unpack_seq(args[0], allow_str=True, allow_range=True, max_len=32)
                        res = set(check_set_elems(seq))
                        if len(res) > 32:
                            raise ValueError()
                        return res
                    if fn == 'all':
                        if len(args) != 1:
                            raise ValueError()
                        seq = unpack_seq(args[0], allow_str=False, allow_range=True, max_len=64)
                        return all(bool(x) for x in seq)
                    if fn == 'any':
                        if len(args) != 1:
                            raise ValueError()
                        seq = unpack_seq(args[0], allow_str=False, allow_range=True, max_len=64)
                        return any(bool(x) for x in seq)
                    if fn == 'round':
                        if not (1 <= len(args) <= 2):
                            raise ValueError()
                        x = check_num(args[0])
                        if len(args) == 1:
                            return check_int(round(x))
                        nd = check_int(args[1])
                        if not (0 <= nd <= 8):
                            raise ValueError()
                        return check_num(round(x, nd))
                    if fn == 'list':
                        if len(args) != 1:
                            raise ValueError()
                        seq = unpack_seq(args[0], allow_str=True, allow_range=True, max_len=32)
                        return [copy_val(check_val(x)) for x in seq]
                    if fn == 'tuple':
                        if len(args) != 1:
                            raise ValueError()
                        seq = unpack_seq(args[0], allow_str=True, allow_range=True, max_len=32)
                        return tuple(copy_val(check_val(x)) for x in seq)
                    raise ValueError()
                if type(n.func) is ast.Attribute:
                    meth = n.func.attr
                    if meth.startswith('_'):
                        raise ValueError()
                    obj = eval_expr(n.func.value, env, steps)
                    if meth == 'append' and type(obj) is list and len(n.args) == 1:
                        val = check_val(eval_expr(n.args[0], env, steps))
                        if len(obj) >= 32:
                            raise ValueError()
                        obj.append(val)
                        return None
                    if meth == 'count' and type(obj) is list and len(n.args) == 1:
                        target = check_val(eval_expr(n.args[0], env, steps))
                        return sum(1 for elem in obj if values_equal(elem, target))
                    if meth == 'get' and type(obj) is dict and len(n.args) in (1, 2):
                        k = check_key(eval_expr(n.args[0], env, steps))
                        default = check_val(eval_expr(n.args[1], env, steps)) if len(n.args) == 2 else None
                        return obj.get(k, default)
                    if meth == 'items' and type(obj) is dict and len(n.args) == 0:
                        return list(obj.items())
                    if meth == 'keys' and type(obj) is dict and len(n.args) == 0:
                        return list(obj.keys())
                    if meth == 'values' and type(obj) is dict and len(n.args) == 0:
                        return list(obj.values())
                    if meth == 'lower' and type(obj) is str and len(n.args) == 0:
                        return obj.lower()
                    if meth == 'upper' and type(obj) is str and len(n.args) == 0:
                        return obj.upper()
                    if meth == 'strip' and type(obj) is str and len(n.args) in (0, 1):
                        if len(n.args) == 0:
                            return obj.strip()
                        chars = eval_expr(n.args[0], env, steps)
                        if chars is not None and (type(chars) is not str or len(chars) > 64):
                            raise ValueError()
                        return obj.strip(chars)
                    if meth == 'split' and type(obj) is str and len(n.args) in (0, 1):
                        if len(n.args) == 0:
                            res = obj.split()
                        else:
                            sep = eval_expr(n.args[0], env, steps)
                            if sep is not None and (type(sep) is not str or not sep or len(sep) > 32):
                                raise ValueError()
                            res = obj.split(sep)
                        if len(res) > 32:
                            raise ValueError()
                        return check_val(res)
                    if meth == 'join' and type(obj) is str and len(n.args) == 1:
                        raw_arg = eval_expr(n.args[0], env, steps)
                        if type(raw_arg) is _GenSeq:
                            parts = raw_arg.items
                        elif type(raw_arg) in (list, tuple):
                            parts = raw_arg
                        else:
                            raise ValueError()
                        if len(parts) > 32 or any(type(x) is not str for x in parts):
                            raise ValueError()
                        res = obj.join(parts)
                        if len(res) > 64:
                            raise ValueError()
                        return res
                    if meth == 'replace' and type(obj) is str and len(n.args) == 2:
                        old_s = eval_expr(n.args[0], env, steps)
                        new_s = eval_expr(n.args[1], env, steps)
                        if type(old_s) is not str or type(new_s) is not str or len(old_s) > 64 or len(new_s) > 64:
                            raise ValueError()
                        res = obj.replace(old_s, new_s)
                        if len(res) > 64:
                            raise ValueError()
                        return res
                    if meth == 'count' and type(obj) is str and len(n.args) == 1:
                        sub = eval_expr(n.args[0], env, steps)
                        if type(sub) is not str or len(sub) > 64:
                            raise ValueError()
                        return obj.count(sub)
                    raise ValueError()
                raise ValueError()
            raise ValueError()

        def exec_block(stmts, env, steps):
            for st in stmts:
                tick(steps)
                ts = type(st)
                if ts is ast.Return:
                    if st.value is None:
                        raise ValueError()
                    raise _Returned(check_val(eval_expr(st.value, env, steps)))
                if ts is ast.Assign:
                    if len(st.targets) != 1:
                        raise ValueError()
                    tgt = st.targets[0]
                    val = check_val(eval_expr(st.value, env, steps))
                    if type(tgt) is ast.Name:
                        env[tgt.id] = val
                    elif type(tgt) is ast.Subscript:
                        if type(tgt.slice) is ast.Slice:
                            raise ValueError()
                        obj = eval_expr(tgt.value, env, steps)
                        idx = eval_expr(tgt.slice, env, steps)
                        if type(obj) is list:
                            i = check_int(idx)
                            if i < -len(obj) or i >= len(obj):
                                raise ValueError()
                            obj[i] = val
                        elif type(obj) is dict:
                            k = check_key(idx)
                            if k not in obj and len(obj) >= 32:
                                raise ValueError()
                            obj[k] = val
                        else:
                            raise ValueError()
                    else:
                        raise ValueError()
                elif ts is ast.AugAssign:
                    op = type(st.op)
                    if op not in (ast.Add, ast.Sub, ast.Mult, ast.Div):
                        raise ValueError()
                    rhs = check_val(eval_expr(st.value, env, steps))
                    tgt = st.target
                    if type(tgt) is ast.Name:
                        if tgt.id not in env:
                            raise ValueError()
                        env[tgt.id] = check_val(apply_binop(op, env[tgt.id], rhs))
                    elif type(tgt) is ast.Subscript:
                        if type(tgt.slice) is ast.Slice:
                            raise ValueError()
                        obj = eval_expr(tgt.value, env, steps)
                        idx = eval_expr(tgt.slice, env, steps)
                        if type(obj) is list:
                            i = check_int(idx)
                            if i < -len(obj) or i >= len(obj):
                                raise ValueError()
                            obj[i] = check_val(apply_binop(op, obj[i], rhs))
                        elif type(obj) is dict:
                            k = check_key(idx)
                            if k not in obj:
                                raise KeyError()
                            obj[k] = check_val(apply_binop(op, obj[k], rhs))
                        else:
                            raise ValueError()
                    else:
                        raise ValueError()
                elif ts is ast.If:
                    if bool(eval_expr(st.test, env, steps)):
                        exec_block(st.body, env, steps)
                    elif st.orelse:
                        exec_block(st.orelse, env, steps)
                elif ts is ast.For:
                    if st.orelse:
                        raise ValueError()
                    target_spec = extract_loop_target(st.target, env)
                    items = check_iterable(eval_expr(st.iter, env, steps))
                    iters = 0
                    for item in items:
                        iters += 1
                        if iters > 64:
                            raise ValueError()
                        tick(steps)
                        bind_loop_item(target_spec, item, env)
                        try:
                            exec_block(st.body, env, steps)
                        except _Continue:
                            continue
                        except _Break:
                            break
                elif ts is ast.Break:
                    raise _Break()
                elif ts is ast.Continue:
                    raise _Continue()
                elif ts is ast.Expr:
                    if (type(st.value) is not ast.Call
                            or type(st.value.func) is not ast.Attribute
                            or st.value.func.attr != 'append'):
                        raise ValueError()
                    eval_expr(st.value, env, steps)
                else:
                    raise ValueError()

        for xs, y in spec['tests']:
            if len(xs) != len(names):
                return False
            env = {k: copy_val(check_val(v)) for k, v in zip(names, xs)}
            exp_y = check_val(y)
            try:
                exec_block(f.body, env, [0])
            except _Returned as ret:
                res = check_val(ret.val)
            except (_Break, _Continue):
                return False
            else:
                return False
            if not values_equal(res, exp_y, float_tol=float_tol):
                return False
        return True
    except (SyntaxError, ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError, ZeroDivisionError):
        return False


def score_row(raw, row, truncated=False):
    """Fail-closed unified v6.2 pool-row verifier; no stripping, repair, or retries."""
    if truncated:
        return {'reward': -1.5, 'valid': False, 'exact': False, 'false_call': False, 'invalid': True, 'truncated': True}
    kind = row.get('kind')
    if kind == 'tool':
        meta = row.get('meta') or {}
        expected = meta['expected'] if 'expected' in meta else row['expected']
        res = tool_reward(raw, expected)
        res['truncated'] = False
        return res
    if kind == 'replay':
        meta = row.get('meta') or {}
        verifier = meta.get('verifier', 'exact')
        if verifier == 'exact':
            ok = type(raw) is str and raw == row['target']
        elif verifier == 'code':
            ok = code_check(raw, meta['spec'])
        elif verifier == 'instruction':
            ok = instruction(raw, meta['spec'])
        else:
            raise ValueError(f'unknown verifier: {verifier!r}')
        return {'reward': 1. if ok else -1., 'valid': ok, 'exact': ok, 'false_call': False, 'invalid': not ok, 'truncated': False}
    raise ValueError(f'unknown row kind: {kind!r}')


def score(raw, row, truncated=False):
    # Backward-compatible entry point; dispatches pool rows via score_row.
    if truncated:
        return {'reward': -1.5, 'exact': False, 'invalid': True, 'truncated': True}
    if row['kind'] in ('tool', 'replay'):
        return score_row(raw, row, truncated=False)
    if row['kind'] == 'integer':
        ok = bool(re.fullmatch(r'-?(0|[1-9][0-9]*)', raw)) and raw == row['target']
    elif row['kind'] == 'instruction':
        ok = instruction(raw, row['spec'])
    elif row['kind'] == 'code':
        ok = code_check(raw, row['spec'])
    else:
        raise ValueError('unknown verifier')
    return {'reward': 1. if ok else -1., 'exact': ok, 'invalid': not ok}


def validate_splits(splits):
    """Connected mechanism/source roots, not random row-level split assertions."""
    seen_ids = set()
    seen_prompts = set()
    seen_roots = set()
    for name, rows in splits.items():
        if not rows:
            raise ValueError('empty split')
        ids = [r['id'] for r in rows]
        prompts = [r['prompt'] for r in rows]
        roots = {v for r in rows for v in (r['family'], r['source_root'])}
        if len(ids) != len(set(ids)) or len(prompts) != len(set(prompts)):
            raise ValueError('duplicate')
        if set(ids) & seen_ids or set(prompts) & seen_prompts or roots & seen_roots:
            raise ValueError('cross-split leakage')
        for r in rows:
            if r['exposure'] != 'EXPOSED' or r['license'] != 'PROJECT_AUTHORED':
                raise ValueError('provenance')
            if not score(r['target'], r)['exact']:
                raise ValueError('unverified gold')
        seen_ids.update(ids)
        seen_prompts.update(prompts)
        seen_roots.update(roots)
    return {
        'exact_prompt_id_and_declared_family_source_disjoint': True,
        'semantic_independence': 'NOT_CERTIFIED; shared author, grammar and operation ontology',
    }
