# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Finite original-domain memory proof for block batching.

Pointer roots are not assumed disjoint. All write/read and write/write spans
are checked on every call, including roots unaffected by the batched axis.
No tensor data or allocation capacity is read. Unknown domains select baseline.
"""
import math
import operator

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

I32_MAX = (1 << 31) - 1
_MAX_NODES = 1024


class GuardFailure(ValueError):
    """An unestablished proof, converted to a refusal by guard entry points."""


def _require(condition, reason):
    if not condition:
        raise GuardFailure(reason)


def _index(value):
    return type(value) is int and value >= 0


def _valid_shape(shape):
    return isinstance(shape, list) and all(type(n) is int and n > 0 for n in shape)


def _memory_width(value):
    return type(value) is int and value in (1, 2, 4, 8)


@dataclass(frozen=True)
class Affine:
    offset: int
    # The v1 element domain is fixed at [grid0, grid1, grid2, extent]. Byte
    # domains are N-dimensional and must always pass their own width.
    coefficients: tuple = (0, 0, 0, 0)

    @property
    def uniform(self):
        return not any(self.coefficients)

    def add(self, other, sign=1):
        # A truncated zip would silently omit part of the address range.
        _require(len(self.coefficients) == len(other.coefficients), "AFFINE_DIMENSION_MISMATCH")
        return Affine(self.offset + sign * other.offset,
                      tuple(a + sign * b for a, b in zip(self.coefficients, other.coefficients)))

    def scale(self, scale):
        return Affine(self.offset * scale, tuple(c * scale for c in self.coefficients))

    def bounds(self, counts):
        _require(len(counts) == len(self.coefficients), "AFFINE_DIMENSION_MISMATCH")
        lo = hi = self.offset
        for coefficient, count in zip(self.coefficients, counts):
            delta = coefficient * (count - 1)
            if delta < 0:
                lo += delta
            else:
                hi += delta
        return lo, hi


def integer(value):
    if type(value) is int:
        return value
    _require(not isinstance(value, bool), "BOOLEAN_INDEX")
    try:
        return operator.index(value)
    except TypeError as error:
        raise GuardFailure("NON_INTEGER_INDEX") from error


def checked(lo, hi, bits=64, unsigned=False):
    minimum = 0 if unsigned else -(1 << (bits - 1))
    maximum = (1 << bits) - 1 if unsigned else (1 << (bits - 1)) - 1
    _require(minimum <= lo <= hi <= maximum, "INDEX_OVERFLOW")
    return lo, hi


def positive_span(dimensions, span, is_exclusive, overlap_reason):
    for stride, count in dimensions:
        _require(stride >= 0, "NEGATIVE_STRIDE")
        _require(count <= 1 or stride != 0 or not is_exclusive(), overlap_reason)
    for stride, count in sorted((s, n) for s, n in dimensions if n > 1 and s):
        _require(not is_exclusive() or stride > span, overlap_reason)
        span += stride * (count - 1)
    return span


def check_write_alias(ranges):
    for (lo, hi, write), (a, b, other_write) in combinations(ranges, 2):
        _require(not (write or other_write) or lo >= b or a >= hi, "WRITE_ALIAS")


def _pointer(value):
    return integer(value.data_ptr()) if hasattr(value, "data_ptr") else integer(value)


def _memory_pointer(arguments, access):
    index = access["root"]
    _require(_index(index), "INVALID_ARGUMENT_INDEX")
    return _pointer(arguments[index])


def _grid(grid):
    grid = tuple(map(integer, grid))
    _require(len(grid) == 3 and all(0 <= n <= I32_MAX for n in grid), "GRID_OUT_OF_RANGE")
    _require(0 not in grid, "EMPTY_GRID")
    return grid


def _valid_request(axis, factor, unified):
    return (type(axis) is int and axis in (0, 1, 2) and type(factor) is int and factor >= 2
            and (not unified or factor <= 64))


def _interval(start, end, access):
    checked(start, end, 64, unsigned=True)
    _require(end > start, "INVALID_MEMORY_INTERVAL")
    return start, end, access["write"]


class _Expressions:
    """Same finite arithmetic for all schemas, with distinct v1 element rules."""

    allowed = None

    def constant(self, value):
        return Affine(value) if self.element_units else Affine(value, (0, ) * len(self.full))

    def expression(self, node):
        if not self.element_units:
            before = self.budget
            cached = self.memo.get(id(node))
            if cached and cached[0] is node and before >= cached[2]:
                self.budget -= cached[2]
                return cached[1]
            self.budget -= 1
            if self.budget < 0:
                raise GuardFailure("ANALYSIS_BUDGET_EXCEEDED")
        if not isinstance(node, list) or not node or (self.allowed is not None and node[0] not in self.allowed):
            raise GuardFailure("INVALID_GUARD_EXPRESSION")
        name = node[0]
        if name in ("arg", "const"):
            _require(name != "arg" or _index(node[1]), "INVALID_ARGUMENT_INDEX")
            value = self.arguments[node[1]] if name == "arg" else node[1]
            if name == "arg" or not self.element_units:
                value = integer(value)
            checked(value, value, self.bits(node[2]))
            return self.constant(value)
        if name == "grid":
            axis = node[1] if self.element_units else integer(node[1])
            _require(self.element_units or 0 <= axis < 3, "INVALID_PROGRAM_AXIS")
            return self.constant(self.grid[axis])
        if name in ("addi", "subi", "muli") or (not self.element_units and name in ("minsi", "maxsi")):
            lhs, rhs = self.expression(node[2]), self.expression(node[3])
            if name in ("minsi", "maxsi"):
                _require(lhs.uniform and rhs.uniform, "NON_UNIFORM_SCALAR_BOUND")
                result = self.constant((min if name == "minsi" else max)(lhs.offset, rhs.offset))
            elif name == "muli":
                _require(lhs.uniform or rhs.uniform, "NON_AFFINE_ADDRESS")
                result = rhs.scale(lhs.offset) if lhs.uniform else lhs.scale(rhs.offset)
            else:
                result = lhs.add(rhs, -1 if name == "subi" else 1)
        elif name in ("extsi", "extui", "trunci"):
            result = self.expression(node[2])
            if name == "extui" and not self.element_units:
                source_bits = self.bits(node[3])
                lo, hi = result.bounds(self.full)
                _require(lo >= 0 or hi < 0, "NON_AFFINE_UNSIGNED_EXTENSION")
                if hi < 0:
                    result = result.add(self.constant(1 << source_bits))
        else:
            return self.coordinate(node)
        self.checks.append((result, self.bits(node[1])))
        if not self.element_units:
            # Checks are pending or already proved on this exact full box.
            self.memo[id(node)] = node, result, before - self.budget
        elif name == "extui":
            self.checks.append((result, -node[1]))  # v1 requires nonnegative input.
        return result

    def validate(self):
        for value, bits in self.checks:
            checked(*value.bounds(self.full), abs(bits), unsigned=bits < 0)
        self.checks.clear()


class Domain(_Expressions):
    element_units = True

    @staticmethod
    def bits(value):
        return value

    def __init__(self, arguments, grid):
        self.arguments, self.grid = arguments, grid
        self.extent = None
        self.checks = []

    def coordinate(self, node):
        if node[0] == "pid":
            coeff = [0, 0, 0, 0]
            coeff[node[1]] = 1
            return Affine(0, tuple(coeff))
        if node[0] == "range":
            extent = node[2] - node[1]
            _require(extent > 0 and (self.extent is None or self.extent == extent), "INCOMPATIBLE_INDEX_RANGES")
            self.extent = extent
            return Affine(node[1], (0, 0, 0, 1))
        raise GuardFailure("UNSUPPORTED_GUARD_EXPRESSION")

    def interval(self, access):
        lo, hi = self.access(access)
        pointer = _memory_pointer(self.arguments, access)
        width = access["bytes"]
        _require(width in (2, 4) and pointer > 0, "INVALID_MEMORY_ARGUMENT")
        return _interval(pointer + lo * width, pointer + (hi + 1) * width, access)

    def access(self, access):
        address = self.expression(access["offset"])
        column_axis = None
        mask = access["mask"]
        if mask is not None:
            _require(mask[0] == "lt", "UNSUPPORTED_ACCESS_MASK")
            index, limit = self.expression(mask[1]), self.expression(mask[2])
        self.full = (*self.grid, self.extent or 1)
        self.validate()
        counts = list(self.full)
        if mask is not None:
            _require(
                limit.uniform and limit.offset > 0 and index.offset >= 0 and min(index.coefficients) >= 0
                and index.coefficients[3] == 1, "UNSUPPORTED_MASK_DOMAIN")
            bound = limit.offset - index.offset
            _require(bound > 0, "EMPTY_ACCESS_DOMAIN")
            columns = [axis for axis in range(3) if index.coefficients[axis]]
            _require(len(columns) <= 1, "MULTI_AXIS_MASK")
            if columns:
                column_axis = columns[0]
                block = counts[3]
                _require(index.coefficients[column_axis] == block, "NON_CONTIGUOUS_COLUMN_DOMAIN")
                _require(address.coefficients[column_axis] == address.coefficients[3] * block,
                         "MASK_ADDRESS_DOMAIN_MISMATCH")
                counts[3] *= self.grid[column_axis]
            counts[3] = min(counts[3], bound)
        _require(self.extent is None or address.coefficients[3] == 1, "NON_UNIT_COLUMN_STRIDE")
        dimensions = [(c, n) for i, (c, n) in enumerate(zip(address.coefficients, counts)) if i != column_axis]
        span = positive_span(dimensions, 0, lambda: access["write"], "OVERLAPPING_BLOCK_WRITES")
        return checked(address.offset, address.offset + span)


def _cv_prefix_refusal(shape, active, width, axes):
    quantum = min(16, 32 // width)
    if any(not n or (n - 1) // quantum != (full - 1) // quantum for n, full in zip(active, shape)):
        return "CV_BATCH_PADDING_NOT_PROVEN"
    if any(active[axis] < shape[axis] for axis in axes):
        return "CV_BATCH_REDUCTION_MASK_NOT_PROVEN"


def _same_expression(a, b):
    # Container equality conflates bool, float and int. Compare typed leaves
    # iteratively so deep and repeated subgraphs stay within the same bound.
    pending, seen = [(a, b)], set()
    while pending:
        x, y = pending.pop()
        if x is y:
            continue
        if type(x) is not type(y):
            return False
        if isinstance(x, (list, dict)):
            key = id(x), id(y)
            if key in seen:
                continue
            seen.add(key)
            if len(x) != len(y) or (isinstance(x, dict) and x.keys() != y.keys()):
                return False
            pending.extend(zip(x, y) if isinstance(x, list) else ((x[k], y[k]) for k in x))
        elif x != y:
            return False
    return True


_loop_nodes = operator.itemgetter("lower", "upper", "step")


def _loop_values(loop, arguments, grid, bounds, grouped=False):
    # Loop expressions use the original grid even for a physical layout.
    # A shared ID alone does not prove that all three bounds are identical.
    nodes = _loop_nodes(loop)
    identity = loop["id"]
    previous = bounds.get(identity) if bounds else None
    if previous and all(a is b or _same_expression(a, b) for a, b in zip(nodes, previous[0])):
        return previous[1]
    domain = ByteDomain(arguments, grid, {} if grouped else {"pointer_checks": nodes})
    lower, upper, step = map(domain.expression, nodes)
    _require(not grouped or (upper.uniform and step.uniform and step.offset > 0), "INVALID_LOOP_SCHEDULE")
    _require(step.uniform, "NON_UNIFORM_LOOP_DOMAIN")
    domain.validate()
    result = lower, upper, step.offset, domain.full
    # The source split scan charges two extra roots (offset and mask).
    if bounds is not None and (not grouped or domain.budget >= 2):
        bounds[identity] = nodes, result
    return result


class ByteDomain(_Expressions):
    element_units = False

    @staticmethod
    def bits(value):
        if type(value) is not int or value not in (1, 32, 64):
            raise GuardFailure("INVALID_INDEX_WIDTH")
        return value

    def __init__(self, arguments, grid, access, bounds=None, *, projected=False):
        self.arguments, self.grid, self.access = arguments, grid, access
        schema = arguments.schema if isinstance(arguments, _BoundArguments) and "root" in access else None
        key = id(access), projected
        cached = schema.get(key) if schema is not None else None
        loops = access.get("loops", ())
        if cached is None:
            self.shape = tuple(map(integer, access.get("shape", ())))
            _require(len(self.shape) <= 8 and all(n > 0 for n in self.shape), "UNSUPPORTED_ACCESS_RANK")
            _require(isinstance(loops, (tuple, list)) and len(loops) <= 8, "INVALID_LOOP_DOMAIN")
        else:
            self.shape, splits = cached
        self.checks, self.memo, self.budget = [], {}, _MAX_NODES
        self.loop_axes, self.absorbed, self.program_splits = {}, {}, {}
        full = [*grid, *self.shape]
        for loop in loops:
            identity = integer(loop["id"])
            _require(identity >= 0 and identity not in self.loop_axes, "INVALID_LOOP_DOMAIN")
            lower, upper_expr, step, box = _loop_values(loop, arguments, grid, bounds)
            upper_lo, upper = upper_expr.bounds(box)
            bits = self.bits(loop["bits"])
            _require(step > 0, "UNPROVEN_POSITIVE_LOOP_STEP")
            stride = step
            if not lower.uniform:
                # With lower = off + p*R and step = grid*R, programs partition
                # one IV of stride R. An independent trip axis invents extra pairs.
                axis = next(i for i, c in enumerate(lower.coefficients) if c)
                stride = lower.coefficients[axis]
                _require(upper_expr.uniform and axis < 3 and stride > 0 and step == grid[axis] * stride
                         and not any(lower.coefficients[axis + 1:]), "NON_UNIFORM_LOOP_DOMAIN")
                self.absorbed[axis] = identity
            checked(min(lower.offset, upper_lo), max(lower.offset, upper), bits)
            # An affine upper bound gives a superset only. Never erase a
            # mask or infer independence from this box.
            count = max(0, (upper - lower.offset + stride - 1) // stride)
            # Absorbing a grid axis changes the spacing of the union of IVs.
            # Each original program still increments its last IV by step.
            if count:
                checked(lower.offset, lower.offset + (count - 1) * stride + step, bits)
            self.loop_axes[identity] = (len(full), lower.offset, stride, bits)
            full.append(count)
        self.loop_counts = tuple(full[-len(loops):]) if loops else ()
        # The split scan follows the loop proof. Only its static inputs survive a launch.
        if cached is None:
            splits = self._scan_splits(access, loops, projected)
            if schema is not None:
                schema[key] = self.shape, splits
        for axis, divisor in splits:
            _require(grid[axis] % divisor == 0, "NON_RECTANGULAR_PROGRAM_SPLIT")
            self.program_splits[axis] = (divisor, len(full))
            full[axis] //= divisor
            full.append(divisor)
        if projected:
            # Only PID counts change. Grid leaves and loop bounds retain original extents.
            axis, factor = access["axis"], access["factor"]
            _require(axis not in self.program_splits, "INVALID_LAYOUT_PROGRAM_SPLIT")
            full[axis] = (grid[axis] + factor - 1) // factor
        self.full = tuple(full)
        # Scalar arguments and the original grid are fixed for this proof.
        # Equal extents alone do not establish equal IVs or PID coordinates.
        if schema is not None and arguments.proofs is not None:
            domain = (projected, self.shape, self.full, tuple(self.loop_axes.items()), tuple(self.absorbed.items()),
                      splits)
            # Accesses run serially. Failure aborts this proof, including its memo.
            self.memo = arguments.proofs.setdefault(domain, self.memo)

    def _scan_splits(self, access, loops, projected):
        checks = access.get("pointer_checks", ())
        if isinstance(self.arguments, _BoundArguments) and isinstance(checks, (list, tuple)):
            roots = 2 + len(checks) + 3 * len(loops)
            if projected:
                roots += len(access["positive"]) + len(access["checks"])
            if roots <= self.arguments.schema.free_roots:
                return ()
        pending = [access.get("offset"), access.get("mask")]
        if projected:
            pending.extend(access["positive"] + access["checks"])
        pending.extend(checks)
        for loop in loops:
            pending.extend(_loop_nodes(loop))
        pending.reverse()
        splits = {}
        for _ in range(_MAX_NODES):
            if not pending:
                break
            node = pending.pop()
            if not isinstance(node, list) or not node:
                continue
            if node[0] in ("pid_div", "pid_rem"):
                _require(len(node) == 4 and self.bits(node[3]) == 32, "INVALID_PROGRAM_SPLIT")
                axis, divisor = integer(node[1]), integer(node[2])
                _require(0 <= axis < 3 and 0 < divisor <= I32_MAX, "INVALID_PROGRAM_SPLIT")
                _require(splits.setdefault(axis, divisor) == divisor, "INCOMPATIBLE_PROGRAM_SPLITS")
                continue
            for operand in reversed(node):
                if isinstance(operand, list):
                    pending.append(operand)
        _require(not pending, "ANALYSIS_BUDGET_EXCEEDED")
        return tuple(sorted(splits.items()))

    def coordinate(self, node):
        name = node[0]
        coefficients = [0] * len(self.full)
        lower, step = 0, 1
        if name == "iv":
            identity = integer(node[1])
            _require(identity in self.loop_axes, "UNSUPPORTED_LOOP_CAPTURE")
            axis, lower, step, bits = self.loop_axes[identity]
            _require(self.bits(node[2]) == bits, "INVALID_LOOP_DOMAIN")
        elif name == "coord":
            axis = integer(node[1]) + 3
            _require(3 <= axis < 3 + len(self.shape) and self.full[axis] == integer(node[2]), "INVALID_LOCAL_AXIS")
        elif name == "pid":
            axis = integer(node[1])
            _require(0 <= axis < 3, "INVALID_PROGRAM_AXIS")
            if axis in self.program_splits:
                coefficients[axis], axis = self.program_splits[axis]
        elif name in ("pid_div", "pid_rem"):
            axis, divisor = integer(node[1]), integer(node[2])
            split = self.program_splits.get(axis)
            _require(split and split[0] == divisor, "INVALID_PROGRAM_SPLIT")
            if name == "pid_rem":
                axis = split[1]
        else:
            raise GuardFailure("UNSUPPORTED_GUARD_EXPRESSION")
        coefficients[axis] = step
        return Affine(lower, tuple(coefficients))

    def check_pointers(self, pointer, nodes, last_byte=0):
        # Private proofs already intern children. For direct calls, use an
        # equal checked root without dropping its expanded expression cost.
        roots = () if isinstance(self.arguments, _BoundArguments) else self.access.get(
            "checks", (self.access.get("offset"), ))
        steps = []
        for node in nodes:
            for root in roots:
                hit = self.memo.get(id(root))
                if hit and self.budget >= hit[2] and _same_expression(node, root):
                    self.budget -= hit[2]
                    steps.append(hit[1])
                    break
            else:
                steps.append(self.expression(node))
        self.validate()
        pointer = _pointer(pointer)
        for step in steps:
            lo, hi = step.bounds(self.full)
            checked(pointer + lo, pointer + hi + last_byte, 64, unsigned=True)

    def _conjuncts(self, mask, reason=None, allowed=("slt", "ult", "eq"), *, static=False):
        # Static CV filtering visits the right operand first and skips unknown
        # clauses. At launch, preserve left-to-right failure order and all uses.
        pending = [(None, mask)]
        while pending and (not static or self.budget > 0):
            if static:
                self.budget -= 1
            parent, child = pending.pop()
            node = child if parent is None else parent[child]
            if node is None or node == ["true"] or (static and (not isinstance(node, list) or not node)):
                continue
            if reason:
                _require(isinstance(node, list) and node, reason)
            strict = static or reason
            if node[0] == "and" and (not strict or len(node) == 3):
                pending.extend(((node, 1), (node, 2)) if static else ((node, 2), (node, 1)))
            elif node[0] in allowed and (not strict or len(node) == 4):
                yield node
            elif reason:
                raise GuardFailure(reason)
            elif node == ["false"] and not static:
                yield node

    def _cv_delta(self, node, lhs, rhs, *, full=False):
        bits = self.bits(node[3]) if full or node[0] == "ult" else None
        if full:
            self.validate()
        if node[0] == "ult":
            for value in (lhs, rhs):
                checked(*value.bounds(self.full), bits, unsigned=True)
        delta = lhs.add(rhs, -1)
        if full:
            lo, hi = delta.bounds(self.full)
            _require(lo == hi == 0 if node[0] == "eq" else hi < 0, "CV_FULL_TILE_MASK_NOT_PROVEN")
        return delta

    def require_full_mask(self, mask):
        """Prove every conjunct on the full original box before eliding the mask."""
        for node in self._conjuncts(mask, "CV_FULL_TILE_MASK_NOT_PROVEN"):
            self._cv_delta(node, self.expression(node[1]), self.expression(node[2]), full=True)

    def require_same_fractal_bounds(self, axes):
        """Prove both 32-byte padding quanta after transpose, preserving K.

        Matching NZ allocation alone can leave DMA rows undefined, e.g. f32
        rows 24:32 in a 23/32 tile. Retained masks still govern GM access.
        """
        mask = self.access.get("mask")
        if self.access["write"]:
            return
        reason = "CV_BATCH_PADDING_NOT_PROVEN"
        width = self.access["bytes"]
        if len(self.shape) != 2 or type(width) is not int or width not in (2, 4):
            try:
                self.require_full_mask(mask)
            except GuardFailure:
                raise GuardFailure(reason)
            if axes:
                _require(len(self.shape) == 2, "CV_BATCH_DOT_CONTRACT_NOT_PROVEN")
                self._cv_prefix(mask, "CV_BATCH_REDUCTION_MASK_NOT_PROVEN", axes)
            return
        if mask is None or mask == ["true"]:
            return
        address = self.expression(self.access["offset"])
        strides = address.coefficients[3:5]
        _require(min(strides) > 0 and strides.count(width) == 1, reason)
        # This also implies the 16-row NZ allocation extent is unchanged.
        # Keep both axes constrained; the physical layout alone is not enough
        # to prove the zero-filled reduction lanes of a transposed operand.
        before = self.budget
        active = self._cv_prefix(mask, reason)
        failure = _cv_prefix_refusal(self.shape, active, width, axes or ())
        if axes and failure != reason:
            # Preserve both charges. Replay a short budget in predicate order.
            cost = before - self.budget
            if self.budget < cost:
                self._cv_prefix(mask, "CV_BATCH_REDUCTION_MASK_NOT_PROVEN", axes)
                return
            if not failure:
                self.budget -= cost
        if failure:
            raise GuardFailure(failure)

    def _cv_prefix(self, mask, reason=None, reduction=()):
        """Static filtering skips unknown clauses. A runtime proof requires every clause."""
        active = list(self.shape)
        for node in self._conjuncts(mask, reason, ("slt", "ult"), static=reason is None):
            before = self.budget
            try:
                lhs, rhs = self.expression(node[1]), self.expression(node[2])
                if reason is None:
                    self.validate()
                elif node[0] == "slt" and lhs.uniform and lhs.offset == -1:
                    # Charge the full-box obligation without evaluating it twice.
                    self.budget -= before - self.budget
                    _require(self.budget >= 0, reason)
                    try:
                        self._cv_delta(node, lhs, rhs, full=True)
                    except GuardFailure:
                        raise GuardFailure(reason)
                    continue
                delta = self._cv_delta(node, lhs, rhs)
                local = delta.coefficients[3:5]
                _require(local in ((0, 1), (1, 0)), reason)
                _, highest = delta.bounds((*self.full[:3], 1, 1, *self.full[5:]))
                axis = local.index(1)
                active[axis] = min(active[axis], max(0, -highest))
                _require(axis not in reduction or active[axis] == self.shape[axis], reason)
            except (GuardFailure, KeyError, IndexError, TypeError, OverflowError):
                if reason is not None:
                    raise
                # Static filtering may skip an unknown clause but cannot retain its proofs.
                self.checks.clear()
                self.memo.clear()
        self.validate()
        return active

    def interval(self, pointer):
        if 0 in self.loop_counts:
            return None
        width = self.access["bytes"]
        volatile = self.access.get("volatile", False)
        _require(type(volatile) is bool, "INVALID_MEMORY_ARGUMENT")
        exclusive = self.access["write"] or volatile
        overlap_reason = "OVERLAPPING_VOLATILE_READS" if volatile else "OVERLAPPING_BLOCK_WRITES"
        _require(_memory_width(width), "INVALID_MEMORY_ARGUMENT")
        address = self.expression(self.access["offset"])
        predicates = [(node[0], self.expression(node[1]), self.expression(node[2]),
                       self.bits(node[3])) if node[0] != "false" else ("false", None, None, 0)
                      for node in self._conjuncts(self.access.get("mask"))]
        self.check_pointers(pointer, self.access.get("pointer_checks", ()))
        # Only trim the domain after checking all source intermediates and
        # pointers. Keep stride gaps in the conservative alias interval.
        counts = list(self.full)
        # An absorbed program axis cannot also vary independently in the address.
        for program in self.absorbed:
            _require(not address.coefficients[program], "LOOP_AXIS_REUSES_PROGRAM")
            counts[program] = 1
        merged = {}
        for predicate, index, bound, bits in predicates:
            if predicate == "false":
                return None
            if not bound.uniform:
                continue
            limit = bound.offset
            if predicate == "ult":
                if index.bounds(self.full)[0] < 0:
                    continue
                limit %= 1 << bits
            if index.uniform:
                if not (index.offset == limit if predicate == "eq" else index.offset < limit):
                    return None
                continue
            nonzero = [axis for axis, c in enumerate(index.coefficients) if c]
            if index.offset < 0 or min(index.coefficients) < 0:
                continue
            remaining = limit - index.offset
            if predicate == "eq":
                # A nonnegative affine sum equals zero only at zero on each
                # participating axis. Other equalities retain the full box.
                if remaining == 0:
                    for axis in nonzero:
                        counts[axis] = min(counts[axis], 1)
                continue
            if remaining <= 0:
                return None
            if len(nonzero) == 1 and index.coefficients[nonzero[0]] == 1:
                axis = nonzero[0]
                counts[axis] = min(counts[axis], remaining)
            elif len(nonzero) == 2:
                # Merge a program or loop tile only when its exact flattening
                # also matches the address. Padded K lanes then have no span.
                locals_ = range(3, 3 + len(self.shape))
                loops = range(locals_.stop, locals_.stop + len(self.loop_axes))
                g, local = nonzero if nonzero[1] in locals_ else reversed(nonzero)
                if local not in locals_ or (g >= 3 and g not in loops):
                    continue
                block = self.full[local]
                if (index.coefficients[g] != block or index.coefficients[local] != 1
                        or address.coefficients[g] != address.coefficients[local] * block):
                    continue
                total = min(remaining, counts[g] * block)
                key = (g, local)
                merged[key] = min(merged.get(key, total), total)
                counts[g] = min(counts[g], (total + block - 1) // block)
                counts[local] = min(counts[local], total)
        covered = set()
        dimensions = []
        for (g, local), count in merged.items():
            if g in covered or local in covered:
                continue
            covered.update((g, local))
            dimensions.append((address.coefficients[local], count))
        dimensions += [(stride, counts[axis])
                       for axis, stride in enumerate(address.coefficients)
                       if axis not in covered]
        if any(count <= 0 for _, count in dimensions):
            return None
        span = positive_span(dimensions, width - 1, lambda: exclusive, overlap_reason)
        start = pointer + address.offset
        return _interval(start, start + span + 1, self.access)


def _matches_int(row, key, expected):
    return type(row.get(key)) is int and row[key] == expected


def _layout_proofs(guard, factor):
    """Validate each layout at its first use, preserving source failure order."""
    layouts, accesses = guard.get("layout_checks", []), guard["accesses"]
    reason = "INVALID_LAYOUT_GUARD"
    _require(isinstance(layouts, list) and len(layouts) <= min(1024, len(accesses)), reason)
    fields = {"version", "access_id", "axis", "factor", "root", "bytes", "shape", "loops", "positive", "checks",
              "pointer_checks"}
    seen = set()
    for layout in layouts:
        _require(isinstance(layout, dict) and layout.keys() == fields, reason)
        identity = layout["access_id"]
        _require(
            _index(identity) and identity not in seen and identity < len(accesses)
            and _matches_int(layout, "version", 1) and _matches_int(layout, "axis", guard["axis"])
            and _matches_int(layout, "factor", factor), reason)
        source = accesses[identity]
        _require(
            _index(layout["root"]) and layout["root"] == source["root"]
            and _matches_int(layout, "bytes", source["bytes"])
            and _same_expression(layout["loops"], source.get("loops", [])), reason)
        _require(guard["version"] != 3 or not source["device_address"], "INVALID_LAYOUT_PROOF")
        seen.add(identity)
        for key, minimum, maximum in (("positive", 1, 1), ("checks", 1, 16), ("pointer_checks", 2, 2)):
            _require(isinstance(layout[key], list) and minimum <= len(layout[key]) <= maximum, reason)
        _require(isinstance(layout["shape"], list) and layout["shape"], reason)
        yield layout


def check_layout_guards(guard, arguments, grid, factor, bounds=None):
    """Physical PID counts change. Grid leaves retain the original extents."""
    schema = arguments.schema if isinstance(arguments, _BoundArguments) else None
    layouts = schema.layouts if schema is not None else None
    for layout in _layout_proofs(guard, factor) if layouts is None else layouts:
        domain = ByteDomain(arguments, grid, layout, bounds, projected=True)
        stride = domain.expression(layout["positive"][0])
        _require(stride.uniform and stride.offset > 0, "NON_POSITIVE_LAYOUT_STRIDE")
        for expr in layout["checks"]:
            domain.expression(expr)
        domain.check_pointers(arguments[layout["root"]], layout["pointer_checks"], layout["bytes"] - 1)
    if schema is not None and layouts is None:
        schema.layouts = guard.get("layout_checks", ())


def cv_reduction_axes(guard):
    """Validate dot operands once per contract and retain every K axis per load."""
    contract = guard.get("cv_mask_contract")
    accesses = guard.get("accesses")
    if not isinstance(accesses, (tuple, list)) or type(contract) is not dict or not _matches_int(contract, "version", 1):
        return None
    inputs, outputs = contract.get("inputs"), contract.get("outputs")
    if type(inputs) is not list or len(inputs) != 2 or type(outputs) is not list or not outputs:
        return None

    def matches(index, write):
        return (_index(index) and index < len(accesses) and isinstance(accesses[index], dict)
                and accesses[index].get("write") is write)

    axes, operands = {}, {0, 1}
    for item in inputs:
        if type(item) is not dict:
            return None
        aid, operand, order = item.get("access"), item.get("operand"), item.get("axes")
        if (not matches(aid, False) or type(operand) is not int or operand not in operands or type(order) is not list
                or order not in ([0, 1], [1, 0]) or any(type(i) is not int for i in order)):
            return None
        operands.remove(operand)
        axes.setdefault(aid, set()).add(order[1 - operand])
    return axes if all(matches(i, True) for i in outputs) else None


def static_cv_mask_refusal(guard):
    """Refuse constant prefixes that would reach an unsupported ND2NZ shape.

    Unknowns require runtime proof. No launch value is fabricated here.
    """
    if guard.get("require_same_fractal_bounds") is not True:
        return None
    reduction_axes = cv_reduction_axes(guard)
    if reduction_axes is None:
        return "CV_BATCH_DOT_CONTRACT_NOT_PROVEN"
    for aid, access in enumerate(guard.get("accesses", [])):
        shape, width = access.get("shape", []), access.get("bytes")
        if access.get("write") or len(shape) != 2 or width not in (2, 4) or not _valid_shape(shape):
            continue
        # Unit axes are placeholders. No launch leaf may read them.
        domain = ByteDomain((), (1, 1, 1), {"shape": shape})
        domain.allowed = ("const", "coord", "addi", "subi", "muli", "extsi", "extui", "trunci")
        domain.budget = 256
        active = domain._cv_prefix(access.get("mask"))
        if reason := _cv_prefix_refusal(shape, active, width, reduction_axes.get(aid, ())):
            return reason


def iteration_schedule(guard, factor):
    """Validate the schedule against the existing original loop facts."""
    schedule = guard.get('loop_schedule')
    if schedule is None:
        return None
    reason = 'INVALID_LOOP_SCHEDULE'
    _require(
        type(schedule) is dict and schedule.keys() == {'version', 'kind', 'grid_policy', 'factor', 'loop'}
        and _matches_int(schedule, 'version', 1) and schedule['kind'] == 'sequential_iterations_v1'
        and schedule['grid_policy'] == 'preserve' and _matches_int(schedule, 'factor', factor), reason)
    loop = schedule['loop']
    _require(
        type(loop) is dict and loop.keys() == {'id', 'bits', 'lower', 'upper', 'step'} and any(
            _same_expression(loop, fact) for access in guard.get('accesses', []) for fact in access.get('loops', []))
        and not guard.get('layout_checks'), reason)
    return loop


def check_iteration_arithmetic(loop, arguments, grid, factor, bounds=None):
    lower, upper, stride, full = _loop_values(loop, arguments, grid, bounds, grouped=True)
    lo, hi = lower.bounds(full)
    ub, bits = upper.offset, ByteDomain.bits(loop['bits'])
    # SCF's dynamic unroller uses positive ceil-div for (ub-lb)/step.
    # Require a complete group for every original program. Short/empty loops
    # retain baseline, just as a singleton program grid does for program lanes.
    _require(0 <= lo and ub > hi and (ub - hi + stride - 1) // stride >= factor, "LOOP_GROUP_NOT_FORMED")
    # Bound every new ceil-div, scaled step, group endpoint and IV increment.
    checked(0, max(ub - lo + stride - 1, factor * stride, ub + factor * stride), bits)


def _effect_needs_interval(access, proof, identity, has_writes):
    _require(
        isinstance(proof, dict) and proof.keys() == {"access_id", "rule", "proof"}
        and _matches_int(proof, "access_id", identity) and type(access.get("device_address")) is bool,
        "INVALID_PROOF_SCHEMA")
    fields = {
        "root", "shape", "offset", "mask", "bytes", "write", "pointer_checks", "loops", "volatile", "device_address"
    }
    _require(
        isinstance(access, dict) and access.keys() == fields and _index(access["root"])
        and type(access["write"]) is bool and type(access["volatile"]) is bool and _memory_width(access["bytes"])
        and _valid_shape(access["shape"]) and len(access["shape"]) <= 8
        and isinstance(access["pointer_checks"], list) and isinstance(access["loops"], list), "INVALID_EFFECT_SCHEMA")
    rule, scope = proof["rule"], proof["proof"]
    ordinary_read = not access["write"] and not access["volatile"]
    reason = "INVALID_EFFECT_PROOF"
    if scope == "lane_correspondence":
        _require(rule == "ReplicateEffect" and ordinary_read, reason)
        if access["device_address"]:
            _require(access["offset"] is None and not access["pointer_checks"], reason)
            return False
        _require(not has_writes or access["offset"] is not None, reason)
        return has_writes
    _require(not access["device_address"] and scope == "byte_domain" and access["offset"] is not None, reason)
    _require(
        rule == "SupportedEffect" or (rule in ("ShareInvariantLoad", "ReplicateEffect") and ordinary_read)
        or (rule == "PreserveVolatile" and access["volatile"]), reason)
    return True


def _check_byte_accesses(guard, arguments, grid, bounds, schema):
    accesses = guard["accesses"]
    unified = guard["version"] == 3
    bound = unified and isinstance(arguments, _BoundArguments)
    # Publish only complete structural checks. First-use slot checks must
    # remain interleaved with dynamic reads to preserve refusal order.
    policy = schema.policy
    if policy is None:
        if unified:
            obligations = guard["obligations"]
            _require(isinstance(accesses, list) and accesses and isinstance(obligations, list)
                     and len(accesses) == len(obligations), "INVALID_PROOF_SCHEMA")
            writes = [i for i, a in enumerate(accesses) if a["write"]]
            devices = [i for i, a in enumerate(accesses) if a["device_address"]]
            terminal = guard["terminal_read_ids"]
            _require(isinstance(terminal, list) and all(type(i) is int for i in terminal), "INVALID_EFFECT_DEPENDENCY")
        full, same = guard.get("require_full_masks", False), guard.get("require_same_fractal_bounds", False)
        _require(type(full) is bool and type(same) is bool, "INVALID_GUARD_SCHEMA")
        axes = cv_reduction_axes(guard) if same else None
        _require(not same or axes is not None, "CV_BATCH_DOT_CONTRACT_NOT_PROVEN")
        cv = any(key in guard for key in ("require_full_masks", "require_same_fractal_bounds", "cv_mask_contract"))
    else:
        cv, full, axes = policy
    if bound and not cv:
        arguments.proofs = {}
    ranges = []
    for identity, access in enumerate(accesses):
        if unified and policy is None and identity not in schema:
            schema[identity] = _effect_needs_interval(access, obligations[identity], identity, bool(writes))
        pointer = _memory_pointer(arguments, access)
        _require(0 < pointer < 1 << 64, "INVALID_MEMORY_ARGUMENT")
        _require(not (unified and cv and access["device_address"]), "CV_DEVICE_ADDRESS_NOT_PROVEN")
        if unified and not cv and not schema[identity]:
            continue
        # CV padding and byte intervals share a fresh domain and budget.
        domain = ByteDomain(arguments, grid, access, bounds)
        if full:
            domain.require_full_mask(access.get("mask"))
        if axes is not None:
            domain.require_same_fractal_bounds(axes.get(identity))
        if (interval := domain.interval(pointer)) is not None:
            ranges.append(interval)
    if unified and policy is None:
        if terminal:
            _require(len(writes) == 1 and terminal == devices and terminal[-1] < writes[0]
                     and not any(a["volatile"] for a in accesses), "INVALID_EFFECT_DEPENDENCY")
        else:
            _require(not writes or not devices, "UNPROVEN_MEMORY_NONINTERFERENCE")
        schema.policy = cv, full, axes
    return ranges


def _valid_header(guard, factor):
    version = guard.get("version") if isinstance(guard, dict) else None
    if type(version) is not int or version not in (1, 2, 3) or not isinstance(guard.get("accesses"), (list, tuple)):
        return False
    if version < 3:
        return bool(guard["accesses"])
    return (guard.get("plan_kind") == "unified" and _matches_int(guard, "semantic_contract_version", 4)
            and guard.get("memory_policy") == "disjoint_or_terminal_store" and "ordered_effects" not in guard
            and "noninterference_pairs" not in guard and _matches_int(guard, "factor", factor))


def valid_plan_header(guard, factor):
    return (isinstance(guard, dict) and _valid_request(guard.get("axis"), factor, True) and _valid_header(guard, factor)
            and guard["version"] == 3 and isinstance(guard.get("terminal_read_ids"), list))


_PROOF_ERRORS = (GuardFailure, KeyError, IndexError, TypeError, OverflowError, AttributeError, RecursionError)


def _failure_reason(error):
    return "ANALYSIS_BUDGET_EXCEEDED" if isinstance(error, RecursionError) else str(error)


def check_guard(guard, arguments, grid, factor):
    """Prove a schema 1/2/3 plan without changing arguments or device state."""
    try:
        if isinstance(arguments, _BoundArguments):
            schema = arguments.schema
        else:
            _require(_valid_header(guard, factor), "INVALID_GUARD_SCHEMA")
            grid = _grid(grid)
            schema = _ProofSchema()
        # Only the private copy survives a call. Publish the complete request
        # before doing any launch-dependent arithmetic.
        if schema.request is None:
            axis, unified = guard["axis"], guard["version"] == 3
            _require(_valid_request(axis, factor, unified), "INVALID_BATCH_REQUEST")
            schema.request = axis, iteration_schedule(guard, factor) if unified else None
        axis, loop = schema.request
        bounds = {}
        if loop is not None:
            check_iteration_arithmetic(loop, arguments, grid, factor, bounds)
        tasks = math.prod(grid)
        if loop is None:
            tasks = tasks // grid[axis] * ((grid[axis] + factor - 1) // factor)
        _require(tasks <= I32_MAX, "G0_TASK_COUNT_OVERFLOW")
        if guard["version"] == 1:
            ranges = [Domain(arguments, grid).interval(access) for access in guard["accesses"]]
        else:
            ranges = _check_byte_accesses(guard, arguments, grid, bounds, schema)
            check_layout_guards(guard, arguments, grid, factor, bounds)
        check_write_alias(ranges)
        return True, "PROVEN_AT_RUNTIME"
    except _PROOF_ERRORS as error:
        return False, _failure_reason(error)


def plan_digest(guard):
    import hashlib
    import json
    payload = {key: value for key, value in guard.items() if key != 'plan_fingerprint'}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def bind_plan(guard, source):
    import hashlib
    from .block_batching import IMPLEMENTATION_VERSION
    guard['source_fingerprint'] = hashlib.sha256(source.encode()).hexdigest()
    guard['implementation_version'] = IMPLEMENTATION_VERSION
    guard['plan_fingerprint'] = plan_digest(guard)


def validate_plan_binding(guard):
    from .block_batching import IMPLEMENTATION_VERSION
    try:
        return (isinstance(guard, dict) and valid_plan_header(guard, guard.get('factor'))
                and _matches_int(guard, "implementation_version", IMPLEMENTATION_VERSION)
                and isinstance(guard.get('source_fingerprint'), str) and len(guard['source_fingerprint']) == 64
                and guard.get('plan_fingerprint') == plan_digest(guard))
    except (TypeError, ValueError, RecursionError):
        return False


class _ProofSchema(dict):
    """Private structural facts. Never retain launch arguments or ranges."""
    free_roots = 0
    request = layouts = policy = None


def copy_report(root, dependencies=None, *, splits=None):
    """Keep public containers independent. Only a private proof interns operands."""
    from copy import deepcopy
    if type(root) not in (list, dict):
        return deepcopy(root)
    memo, pool, result = {}, {}, [root]
    pending = [(root, result, 0, False)]
    while pending:
        value, parent, index, ready = pending.pop()
        if ready:
            # Children are canonical. Only exact int and str compare by value:
            # e.g. True and 1.0 must never become a valid argument index.
            node = parent[index]
            key = tuple(v if type(v) in (int, str) else (type(v), id(v)) for v in node)
            parent[index] = memo[id(value)] = pool.setdefault(key, node)
            continue
        if id(value) in memo:
            splits = None  # Shared or cyclic input may expand a child more than once.
            parent[index] = memo[id(value)]
            continue
        parent[index] = memo[id(value)] = node = value.copy()
        if dependencies is not None and type(value) is list and node and type(node[0]) is str:
            if node[0] == "arg" and len(node) >= 2 and _index(node[1]):
                dependencies.add(node[1])
            elif node[0] in ("pid_div", "pid_rem"):
                splits = None
            pending.append((value, parent, index, True))
        items = enumerate(value) if type(value) is list else value.items()
        for k, child in items:
            if type(child) is int or type(child) is str:
                continue
            if type(child) in (list, dict):
                pending.append((child, node, k, False))
            elif child is not None and type(child) not in (bool, float):
                node[k] = deepcopy(child, memo)
                if dependencies is not None:
                    dependencies.add(None)  # Legacy tuples may hide reads outside the JSON traversal.
    if splits is not None and dependencies is not None:
        # In an unshared JSON tree each non-root visit consumes a distinct
        # original list. Count before interning, including unused metadata.
        splits.free_roots = _MAX_NODES - len(memo)
    return result[0]


class _BoundArguments(dict):
    """Report a failed argument read only when the original proof reaches it."""

    proofs = None

    def __getitem__(self, index):
        value = super().__getitem__(index)
        if type(value) is str:
            raise GuardFailure(value)
        return value


class RuntimeGuard:
    """Cache by current grid, addresses and scalar indices, retaining no tensors."""

    def __init__(self, guard, factor):
        dependencies = set()
        splits = _ProofSchema()
        specification = copy_report(guard, dependencies, splits=splits)
        self._roots = {a["root"] for a in specification["accesses"] if isinstance(a, dict) and _index(a.get("root"))} \
            if _valid_header(specification, factor) else None
        # A single slot cannot encode both data_ptr() and __index__().
        if self._roots is None or None in dependencies or not self._roots.isdisjoint(dependencies):
            self._direct = lambda args, grid: check_guard(specification, args, grid, factor)
            return
        self._direct = None
        self._indices = indices = tuple(sorted(dependencies | self._roots))

        @lru_cache(maxsize=64)
        def prove(values, grid):
            arguments = _BoundArguments(zip(indices, values))
            arguments.schema = splits
            return check_guard(specification, arguments, grid, factor)

        self._prove = prove

    def __call__(self, arguments, grid):
        if self._direct:
            return self._direct(arguments, grid)
        try:
            grid = _grid(grid)
        except _PROOF_ERRORS as error:
            return False, _failure_reason(error)
        values = []
        prove = self._prove
        for index in self._indices:
            try:
                value = arguments[index]
                values.append(_pointer(value) if index in self._roots else integer(value))
            except _PROOF_ERRORS as error:
                values.append(_failure_reason(error))
                prove = self._prove.__wrapped__  # Keep the cache integer-only.
        return prove(tuple(values), grid)
