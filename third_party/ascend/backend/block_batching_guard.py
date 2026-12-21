# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Finite original-domain memory proof for block batching.

Pointer roots are not assumed disjoint. All write/read and write/write spans
are checked on every call, including roots unaffected by the batched axis.
No tensor data or allocation capacity is read. Unknown domains select baseline.
"""
import operator

from dataclasses import dataclass

I32_MAX = (1 << 31) - 1


class GuardFailure(ValueError):
    """An unestablished proof, converted to a refusal by guard entry points."""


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
        # zip would truncate to the shorter operand and silently drop the
        # remaining coefficients. Under-counting a dimension under-estimates
        # the proved address range, so refuse the proof instead.
        if len(self.coefficients) != len(other.coefficients):
            raise GuardFailure("AFFINE_DIMENSION_MISMATCH")
        return Affine(self.offset + sign * other.offset,
                      tuple(a + sign * b for a, b in zip(self.coefficients, other.coefficients)))

    def scale(self, scale):
        return Affine(self.offset * scale, tuple(c * scale for c in self.coefficients))

    def bounds(self, counts):
        if len(counts) != len(self.coefficients):
            raise GuardFailure("AFFINE_DIMENSION_MISMATCH")
        lo = hi = self.offset
        for coefficient, count in zip(self.coefficients, counts):
            delta = coefficient * (count - 1)
            lo += min(0, delta)
            hi += max(0, delta)
        return lo, hi


def integer(value):
    if isinstance(value, bool):
        raise GuardFailure("BOOLEAN_INDEX")
    try:
        return operator.index(value)
    except TypeError as error:
        raise GuardFailure("NON_INTEGER_INDEX") from error


def checked(lo, hi, bits=64, unsigned=False):
    minimum = 0 if unsigned else -(1 << (bits - 1))
    maximum = (1 << bits) - 1 if unsigned else (1 << (bits - 1)) - 1
    if lo < minimum or hi > maximum or lo > hi:
        raise GuardFailure("INDEX_OVERFLOW")
    return lo, hi


def positive_span(dimensions, span, is_exclusive, overlap_reason):
    for stride, count in dimensions:
        if stride < 0:
            raise GuardFailure("NEGATIVE_STRIDE")
        if count > 1 and stride == 0 and is_exclusive():
            raise GuardFailure(overlap_reason)
    for stride, count in sorted((s, n) for s, n in dimensions if n > 1 and s):
        if is_exclusive() and stride <= span:
            raise GuardFailure(overlap_reason)
        span += stride * (count - 1)
    return span


def check_write_alias(ranges):
    for i, (lo, hi, write) in enumerate(ranges):
        for a, b, other_write in ranges[:i]:
            if (write or other_write) and lo < b and a < hi:
                raise GuardFailure("WRITE_ALIAS")


def _pointer(value):
    return integer(value.data_ptr()) if hasattr(value, "data_ptr") else integer(value)


def _memory_pointer(arguments, access):
    index = access["root"]
    if type(index) is not int or index < 0:
        raise GuardFailure("INVALID_ARGUMENT_INDEX")
    return _pointer(arguments[index])


def _grid(grid):
    grid = tuple(integer(n) for n in grid)
    if len(grid) != 3 or any(n < 0 or n > I32_MAX for n in grid):
        raise GuardFailure("GRID_OUT_OF_RANGE")
    return grid


def _check_request(guard, arguments, grid, factor, bounds):
    axis = guard["axis"]
    unified = guard["version"] == 3
    if (type(axis) is not int or axis not in (0, 1, 2) or type(factor) is not int or factor < 2
            or (unified and factor > 64)):
        raise GuardFailure("INVALID_BATCH_REQUEST")
    loop = iteration_schedule(guard, factor) if unified else None
    if loop is not None:
        check_iteration_arithmetic(loop, arguments, grid, factor, bounds)
    tasks = 1
    for d, n in enumerate(grid):
        tasks *= (n + factor - 1) // factor if d == axis and loop is None else n
    if tasks > I32_MAX:
        raise GuardFailure("G0_TASK_COUNT_OVERFLOW")


def _interval(start, end, access):
    checked(start, end, 64, unsigned=True)
    if end <= start:
        raise GuardFailure("INVALID_MEMORY_INTERVAL")
    return start, end, access["write"]


def _check_element_accesses(guard, arguments, grid):
    ranges = []
    for access in guard["accesses"]:
        lo, hi = Domain(arguments, grid).access(access)
        pointer = _memory_pointer(arguments, access)
        width = access["bytes"]
        if width not in (2, 4) or pointer <= 0:
            raise GuardFailure("INVALID_MEMORY_ARGUMENT")
        start, end = pointer + lo * width, pointer + (hi + 1) * width
        ranges.append(_interval(start, end, access))
    return ranges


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
            if name == "arg" and (type(node[1]) is not int or node[1] < 0):
                raise GuardFailure("INVALID_ARGUMENT_INDEX")
            value = self.arguments[node[1]] if name == "arg" else node[1]
            if name == "arg" or not self.element_units:
                value = integer(value)
            checked(value, value, self.bits(node[2]))
            return self.constant(value)
        if name == "grid":
            axis = node[1] if self.element_units else integer(node[1])
            if not self.element_units and not 0 <= axis < 3:
                raise GuardFailure("INVALID_PROGRAM_AXIS")
            return self.constant(self.grid[axis])
        if name in ("addi", "subi", "muli"):
            lhs, rhs = self.expression(node[2]), self.expression(node[3])
            if name == "muli":
                if not lhs.uniform and not rhs.uniform:
                    raise GuardFailure("NON_AFFINE_ADDRESS")
                result = rhs.scale(lhs.offset) if lhs.uniform else lhs.scale(rhs.offset)
            else:
                result = lhs.add(rhs, -1 if name == "subi" else 1)
        elif name in ("extsi", "extui", "trunci"):
            result = self.expression(node[2])
            if name == "extui" and not self.element_units:
                source_bits = self.bits(node[3])
                lo, hi = result.bounds(self.full)
                if lo < 0 <= hi:
                    raise GuardFailure("NON_AFFINE_UNSIGNED_EXTENSION")
                if hi < 0:
                    result = result.add(self.constant(1 << source_bits))
        elif not self.element_units and name in ("minsi", "maxsi"):
            lhs, rhs = self.expression(node[2]), self.expression(node[3])
            if not lhs.uniform or not rhs.uniform:
                raise GuardFailure("NON_UNIFORM_SCALAR_BOUND")
            result = self.constant((min if name == "minsi" else max)(lhs.offset, rhs.offset))
        else:
            return self.coordinate(node)
        self.checks.append((result, self.bits(node[1])))
        if not self.element_units:
            # Checks are pending or already proved on this exact full box.
            # Charge expanded occurrences even when their arithmetic is shared.
            self.memo[id(node)] = node, result, before - self.budget
        if self.element_units and name == "extui":
            # Legacy unsigned widening requires an already nonnegative value.
            self.checks.append((result, -node[1]))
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
            if extent <= 0 or (self.extent is not None and self.extent != extent):
                raise GuardFailure("INCOMPATIBLE_INDEX_RANGES")
            self.extent = extent
            return Affine(node[1], (0, 0, 0, 1))
        raise GuardFailure("UNSUPPORTED_GUARD_EXPRESSION")

    def access(self, access):
        address = self.expression(access["offset"])
        column_axis = None
        mask = access["mask"]
        if mask is not None:
            if mask[0] != "lt":
                raise GuardFailure("UNSUPPORTED_ACCESS_MASK")
            index, limit = self.expression(mask[1]), self.expression(mask[2])
        self.full = (*self.grid, self.extent or 1)
        self.validate()
        counts = list(self.full)
        if mask is not None:
            if (not limit.uniform or limit.offset <= 0 or index.offset < 0 or any(c < 0 for c in index.coefficients)
                    or index.coefficients[3] != 1):
                raise GuardFailure("UNSUPPORTED_MASK_DOMAIN")
            bound = limit.offset - index.offset
            if bound <= 0:
                raise GuardFailure("EMPTY_ACCESS_DOMAIN")
            columns = [axis for axis in range(3) if index.coefficients[axis]]
            if len(columns) > 1:
                raise GuardFailure("MULTI_AXIS_MASK")
            if columns:
                column_axis = columns[0]
                block = counts[3]
                if index.coefficients[column_axis] != block:
                    raise GuardFailure("NON_CONTIGUOUS_COLUMN_DOMAIN")
                if address.coefficients[column_axis] != address.coefficients[3] * block:
                    raise GuardFailure("MASK_ADDRESS_DOMAIN_MISMATCH")
                counts[3] = min(bound, self.grid[column_axis] * block)
            else:
                counts[3] = min(counts[3], bound)
        if self.extent is not None and address.coefficients[3] != 1:
            raise GuardFailure("NON_UNIT_COLUMN_STRIDE")
        dimensions = [(c, n) for i, (c, n) in enumerate(zip(address.coefficients, counts)) if i != column_axis]
        span = positive_span(dimensions, 0, lambda: access["write"], "OVERLAPPING_BLOCK_WRITES")
        return checked(address.offset, address.offset + span)


def _cv_padding_incomplete(shape, active, width):
    quantum = min(16, 32 // width)
    return any(n == 0 or (n + quantum - 1) // quantum != (full + quantum - 1) // quantum
               for n, full in zip(active, shape))


def _cv_reduction_incomplete(shape, active, axes):
    return any(active[axis] < shape[axis] for axis in axes)


def _same_expression(a, b):
    # Python container equality treats bool, float and int as interchangeable.
    pending = [(a, b)]
    seen = set()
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
            if len(x) != len(y):
                return False
            if isinstance(x, dict):
                if x.keys() != y.keys():
                    return False
                pending.extend((x[k], y[k]) for k in x)
            else:
                pending.extend(zip(x, y))
        elif x != y:
            return False
    return True


def _loop_values(loop, arguments, grid, bounds, grouped=False):
    # Loop expressions use the original grid even for a physical layout.
    # A shared ID alone does not prove that all three bounds are identical.
    nodes = [loop[key] for key in ("lower", "upper", "step")]
    identity = loop["id"]
    if bounds and identity in bounds and _same_expression(nodes, bounds[identity][0]):
        return bounds[identity][1]
    domain = ByteDomain(arguments, grid, {} if grouped else {"pointer_checks": nodes})
    lower, upper, step = map(domain.expression, nodes)
    if grouped and (not upper.uniform or not step.uniform or step.offset <= 0):
        raise GuardFailure("INVALID_LOOP_SCHEDULE")
    if not step.uniform:
        raise GuardFailure("NON_UNIFORM_LOOP_DOMAIN")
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
        self.shape = tuple(integer(n) for n in access.get("shape", ()))
        if len(self.shape) > 8 or any(n <= 0 for n in self.shape):
            raise GuardFailure("UNSUPPORTED_ACCESS_RANK")
        self.checks = []
        self.memo = {}
        self.budget = 1024
        self.loop_axes = {}
        self.absorbed = {}
        loops = access.get("loops", ())
        if not isinstance(loops, (tuple, list)) or len(loops) > 8:
            raise GuardFailure("INVALID_LOOP_DOMAIN")
        counts = []
        for loop in loops:
            identity = integer(loop["id"])
            if identity < 0 or identity in self.loop_axes:
                raise GuardFailure("INVALID_LOOP_DOMAIN")
            lower, upper_expr, step, full = _loop_values(loop, arguments, grid, bounds)
            upper_lo, upper = upper_expr.bounds(full)
            bits = self.bits(loop["bits"])
            if step <= 0:
                raise GuardFailure("UNPROVEN_POSITIVE_LOOP_STEP")
            stride, absorbed = step, None
            if not lower.uniform:
                # lower = p*R with step = G*R. Then p runs over every residue
                # class, so the induction variable takes exactly the values
                # off + R*m below the upper bound -- one axis of stride R, not
                # a program axis crossed with a trip axis. Modelling it as the
                # cross product would admit (p, k) pairs that never happen and
                # push the proved address range a whole step past the buffer.
                axes = [a for a, c in enumerate(lower.coefficients) if c]
                rows = lower.coefficients[axes[0]] if len(axes) == 1 else 0
                if (not upper_expr.uniform or rows <= 0 or axes[0] >= 3 or step != grid[axes[0]] * rows):
                    raise GuardFailure("NON_UNIFORM_LOOP_DOMAIN")
                stride, absorbed = rows, axes[0]
            checked(min(lower.offset, upper_lo), max(lower.offset, upper), bits)
            # With an affine upper bound this box is a SUPERSET of every
            # actual (program, iv) pair. Do not use it to erase masks or infer
            # independence. The byte interval, write injection and alias
            # checks below must all succeed on the larger box.
            count = max(0, (upper - lower.offset + stride - 1) // stride)
            # Absorbing a grid axis changes the spacing of the union of IVs.
            # Each original program still increments its last IV by step.
            if count:
                checked(lower.offset, lower.offset + (count - 1) * stride + step, bits)
            position = 3 + len(self.shape) + len(counts)
            self.loop_axes[identity] = (position, lower.offset, stride, bits)
            if absorbed is not None:
                self.absorbed[absorbed] = identity
            counts.append(count)
        self.loop_counts = tuple(counts)
        self.program_splits = {}
        # Only a bound proof owns stable access identities. Temporary loop
        # domains have no root. Reapply grid divisibility on every new launch.
        cache = arguments.splits if isinstance(arguments, _BoundArguments) and "root" in access else {}
        key = id(access), projected
        splits = cache.get(key)
        if splits is None:
            cache[key] = splits = self._scan_splits(access, loops, projected)
        full = [*grid, *self.shape, *counts]
        for axis, divisor in splits:
            if grid[axis] % divisor:
                raise GuardFailure("NON_RECTANGULAR_PROGRAM_SPLIT")
            self.program_splits[axis] = (divisor, len(full))
            full[axis] //= divisor
            full.append(divisor)
        if projected:
            # Only PID counts change. Grid leaves and loop bounds retain original extents.
            axis, factor = access["axis"], access["factor"]
            if axis in self.program_splits:
                raise GuardFailure("INVALID_LAYOUT_PROGRAM_SPLIT")
            full[axis] = (grid[axis] + factor - 1) // factor
        self.full = tuple(full)
        # Scalar arguments and the original grid are fixed for this proof.
        # Equal extents alone do not establish equal IVs or PID coordinates.
        self.proofs = arguments.proofs if isinstance(arguments, _BoundArguments) and "root" in access else None
        if self.proofs is not None:
            self.domain = (projected, self.shape, self.full, tuple(self.loop_axes.items()), tuple(self.absorbed.items()),
                           tuple(self.program_splits.items()))
            self.memo = self.proofs.get(self.domain, self.memo)

    def _scan_splits(self, access, loops, projected):
        loop_bounds = [loop[name] for loop in loops for name in ("lower", "upper", "step")]
        checks = access.get("pointer_checks", ())
        if projected:
            checks = access["positive"] + access["checks"] + checks
        pending = [access.get("offset"), access.get("mask"), *checks, *loop_bounds]
        if isinstance(self.arguments, _BoundArguments) and len(pending) <= self.arguments.splits.free_roots:
            return ()
        pending.reverse()
        splits = {}
        budget = 1024
        while pending:
            if not budget:
                raise GuardFailure("ANALYSIS_BUDGET_EXCEEDED")
            budget -= 1
            node = pending.pop()
            if not isinstance(node, list) or not node:
                continue
            if node[0] in ("pid_div", "pid_rem"):
                if len(node) != 4 or self.bits(node[3]) != 32:
                    raise GuardFailure("INVALID_PROGRAM_SPLIT")
                axis, divisor = integer(node[1]), integer(node[2])
                if not 0 <= axis < 3 or not 0 < divisor <= I32_MAX:
                    raise GuardFailure("INVALID_PROGRAM_SPLIT")
                if splits.setdefault(axis, divisor) != divisor:
                    raise GuardFailure("INCOMPATIBLE_PROGRAM_SPLITS")
                continue
            for operand in reversed(node):
                if isinstance(operand, list):
                    pending.append(operand)
        return tuple(sorted(splits.items()))

    def coordinate(self, node):
        name = node[0]
        coefficients = [0] * len(self.full)
        if name == "iv":
            identity = integer(node[1])
            if identity not in self.loop_axes:
                raise GuardFailure("UNSUPPORTED_LOOP_CAPTURE")
            axis, lower, step, bits = self.loop_axes[identity]
            if self.bits(node[2]) != bits:
                raise GuardFailure("INVALID_LOOP_DOMAIN")
            coefficients[axis] = step
            return Affine(lower, tuple(coefficients))
        if name == "coord":
            axis = integer(node[1]) + 3
            if not 3 <= axis < 3 + len(self.shape) or self.full[axis] != integer(node[2]):
                raise GuardFailure("INVALID_LOCAL_AXIS")
            coefficients[axis] = 1
        elif name == "pid":
            axis = integer(node[1])
            if not 0 <= axis < 3:
                raise GuardFailure("INVALID_PROGRAM_AXIS")
            if axis in self.program_splits:
                divisor, remainder_axis = self.program_splits[axis]
                coefficients[axis] = divisor
                coefficients[remainder_axis] = 1
            else:
                coefficients[axis] = 1
        elif name in ("pid_div", "pid_rem"):
            axis, divisor = integer(node[1]), integer(node[2])
            if axis not in self.program_splits or self.program_splits[axis][0] != divisor:
                raise GuardFailure("INVALID_PROGRAM_SPLIT")
            coefficients[axis if name == "pid_div" else self.program_splits[axis][1]] = 1
        else:
            raise GuardFailure("UNSUPPORTED_GUARD_EXPRESSION")
        return Affine(0, tuple(coefficients))

    def check_pointers(self, pointer, nodes, last_byte=0):
        # Direct diagnostic calls can pass distinct lists for equal roots.
        # Bound calls already have canonical children and use only the memo.
        roots = () if isinstance(self.arguments, _BoundArguments) else self.access.get(
            "checks", (self.access.get("offset"), ))

        def step(node):
            for root in roots:
                hit = self.memo.get(id(root))
                if hit and self.budget >= hit[2] and _same_expression(node, root):
                    self.budget -= hit[2]
                    return hit[1]
            return self.expression(node)

        steps = [step(node) for node in nodes]
        self.validate()
        pointer = _pointer(pointer)
        for step in steps:
            lo, hi = step.bounds(self.full)
            checked(pointer + lo, pointer + hi + last_byte, 64, unsigned=True)
        # Accesses run serially. Failure aborts this proof, including its memo.
        if self.proofs is not None:
            self.proofs[self.domain] = self.memo

    @staticmethod
    def _conjuncts(mask, reason=None, allowed=("slt", "ult", "eq")):
        # Intervals can ignore an unknown condition. CV must prove every
        # conjunct. Preserve source order, including repeated conditions.
        pending = [(None, mask)]
        while pending:
            parent, child = pending.pop()
            node = child if parent is None else parent[child]
            if node is None or node == ["true"]:
                continue
            if reason and (not isinstance(node, list) or not node):
                raise GuardFailure(reason)
            if node[0] == "and" and (not reason or len(node) == 3):
                pending.extend(((node, 2), (node, 1)))
            elif node[0] in allowed and (not reason or len(node) == 4):
                yield node
            elif reason:
                raise GuardFailure(reason)
            elif node == ["false"]:
                yield node

    def _cv_delta(self, node, lhs, rhs, *, full=False):
        bits = self.bits(node[3]) if full or node[0] == "ult" else None
        if full:
            self.validate()
        if node[0] == "ult":
            for value in (lhs, rhs):
                checked(*value.bounds(self.full), bits, unsigned=True)
        return lhs.add(rhs, -1)

    def _check_full(self, node, lhs, rhs):
        lo, hi = self._cv_delta(node, lhs, rhs, full=True).bounds(self.full)
        if (node[0] == "eq" and (lo != 0 or hi != 0)) or (node[0] != "eq" and hi >= 0):
            raise GuardFailure("CV_FULL_TILE_MASK_NOT_PROVEN")

    def require_full_mask(self, mask):
        """Prove every conjunct on the full original box before eliding the mask."""
        for node in self._conjuncts(mask, "CV_FULL_TILE_MASK_NOT_PROVEN"):
            self._check_full(node, self.expression(node[1]), self.expression(node[2]))

    def require_same_fractal_bounds(self, axes):
        """Allow tails only inside the final 32-byte padding quantum per axis.

        Evaluate prefixes over the original program grid. Retained masks still
        control GM access. A matching NZ allocation footprint is insufficient:
        f32 rows 23/32 can occupy two NZ row blocks while batch DMA still leaves
        rows 24:32 undefined. Require the stricter 32-byte extent in BOTH axes,
        including before/after a normalized transpose. Never reduce original K.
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
                if len(self.shape) != 2:
                    raise GuardFailure("CV_BATCH_DOT_CONTRACT_NOT_PROVEN")
                self._cv_prefix(mask, "CV_BATCH_REDUCTION_MASK_NOT_PROVEN", axes)
            return
        if mask is None or mask == ["true"]:
            return
        address = self.expression(self.access["offset"])
        strides = address.coefficients[3:5]
        if any(s <= 0 for s in strides) or sum(s == width for s in strides) != 1:
            raise GuardFailure(reason)
        # This also implies the 16-row NZ allocation extent is unchanged.
        # Keep both axes constrained; the physical layout alone is not enough
        # to prove the zero-filled reduction lanes of a transposed operand.
        before = self.budget
        active = self._cv_prefix(mask, reason)
        if _cv_padding_incomplete(self.shape, active, width):
            raise GuardFailure(reason)
        if axes:
            # Preserve both charges. Replay a short budget in predicate order.
            cost = before - self.budget
            reason = "CV_BATCH_REDUCTION_MASK_NOT_PROVEN"
            if self.budget < cost:
                self._cv_prefix(mask, reason, axes)
            elif _cv_reduction_incomplete(self.shape, active, axes):
                raise GuardFailure(reason)
            else:
                self.budget -= cost

    def _cv_limit(self, node, lhs, rhs, reason):
        delta = self._cv_delta(node, lhs, rhs)
        local = delta.coefficients[3:5]
        if local not in ((0, 1), (1, 0)):
            raise GuardFailure(reason)
        _, highest_offset = delta.bounds((*self.full[:3], 1, 1, *self.full[5:]))
        return local.index(1), max(0, -highest_offset)

    def _cv_prefix(self, mask, reason, reduction=()):
        active = list(self.shape)

        for node in self._conjuncts(mask, reason, ("slt", "ult")):
            before = self.budget
            lhs, rhs = self.expression(node[1]), self.expression(node[2])
            if node[0] == "slt" and lhs.uniform and lhs.offset == -1:
                # Charge the full-box obligation for -1 < x without evaluating it twice.
                self.budget -= before - self.budget
                if self.budget < 0:
                    raise GuardFailure(reason)
                try:
                    self._check_full(node, lhs, rhs)
                except GuardFailure:
                    raise GuardFailure(reason)
                continue
            axis, limit = self._cv_limit(node, lhs, rhs, reason)
            active[axis] = min(active[axis], limit)
            if axis in reduction and active[axis] < self.shape[axis]:
                raise GuardFailure(reason)

        self.validate()
        return active

    def interval(self, pointer):
        if any(count == 0 for count in self.loop_counts):
            return None
        width = self.access["bytes"]
        volatile = self.access.get("volatile", False)
        if type(volatile) is not bool:
            raise GuardFailure("INVALID_MEMORY_ARGUMENT")
        exclusive = self.access["write"] or volatile
        overlap_reason = "OVERLAPPING_VOLATILE_READS" if volatile else "OVERLAPPING_BLOCK_WRITES"
        if type(width) is not int or width not in (1, 2, 4, 8):
            raise GuardFailure("INVALID_MEMORY_ARGUMENT")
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
            if address.coefficients[program]:
                raise GuardFailure("LOOP_AXIS_REUSES_PROGRAM")
            counts[program] = 1
        merged = {}
        for predicate, index, bound, bits in predicates:
            if predicate == "false":
                return None
            if not bound.uniform:
                continue
            if predicate == "ult":
                lo, hi = index.bounds(self.full)
                if lo < 0:
                    continue
                limit = bound.offset % (1 << bits)
            else:
                limit = bound.offset
            if index.uniform:
                truth = index.offset == limit if predicate == "eq" else index.offset < limit
                if not truth:
                    return None
                continue
            nonzero = [axis for axis, c in enumerate(index.coefficients) if c]
            if index.offset < 0 or any(c < 0 for c in index.coefficients):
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
                # A uniform loop tile has the same exact flattening as a
                # program tile: j = iteration * tile + local. When the
                # predicate/address coefficients agree, j covers precisely
                # [0, min(limit, trip_count * tile)); padded K lanes are not
                # part of the memory footprint. Keep all arithmetic checks
                # above, and do not approximate non-unit/gapped recurrences.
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
        start, end = pointer + address.offset, pointer + address.offset + span + 1
        return _interval(start, end, self.access)


def check_layout_guards(guard, arguments, grid, factor, bounds=None):
    """Check emitted wide arithmetic before masks trim any padded batch lane.

    Program coordinates use the physical grid; `grid` leaves still denote the
    original hidden extents. The original access guard remains responsible for
    effects/aliases and source-width arithmetic.
    """
    layouts = guard.get("layout_checks", [])
    if not isinstance(layouts, list) or len(layouts) > min(1024, len(guard["accesses"])):
        raise GuardFailure("INVALID_LAYOUT_GUARD")
    fields = {
        "version", "access_id", "axis", "factor", "root", "bytes", "shape", "loops", "positive", "checks",
        "pointer_checks"
    }
    seen = set()
    for layout in layouts:
        if (not isinstance(layout, dict) or set(layout) != fields or type(layout["version"]) is not int
                or layout["version"] != 1 or type(layout["axis"]) is not int or layout["axis"] != guard["axis"]
                or type(layout["factor"]) is not int or layout["factor"] != factor):
            raise GuardFailure("INVALID_LAYOUT_GUARD")
        identity = layout["access_id"]
        root = layout["root"]
        if (type(identity) is not int or not 0 <= identity < len(guard["accesses"]) or identity in seen
                or type(root) is not int or root < 0 or root != guard["accesses"][identity]["root"]
                or type(layout["bytes"]) is not int or layout["bytes"] != guard["accesses"][identity]["bytes"]):
            raise GuardFailure("INVALID_LAYOUT_GUARD")
        # A layout may remap coordinates but may not invent a loop or
        # introduce loop arguments outside the source proof's dependencies.
        source = guard["accesses"][identity]
        if not _same_expression(layout["loops"], source.get("loops", [])):
            raise GuardFailure("INVALID_LAYOUT_GUARD")
        if guard["version"] == 3 and source["device_address"]:
            raise GuardFailure("INVALID_LAYOUT_PROOF")
        seen.add(identity)
        for key, minimum, maximum in (("positive", 1, 1), ("checks", 1, 16), ("pointer_checks", 2, 2)):
            if not isinstance(layout[key], list) or not minimum <= len(layout[key]) <= maximum:
                raise GuardFailure("INVALID_LAYOUT_GUARD")
        if not isinstance(layout["shape"], list) or not layout["shape"]:
            raise GuardFailure("INVALID_LAYOUT_GUARD")
        domain = ByteDomain(arguments, grid, layout, bounds, projected=True)
        for expr in layout["positive"]:
            value = domain.expression(expr)
            if not value.uniform or value.offset <= 0:
                raise GuardFailure("NON_POSITIVE_LAYOUT_STRIDE")
        for expr in layout["checks"]:
            domain.expression(expr)
        domain.check_pointers(arguments[root], layout["pointer_checks"], layout["bytes"] - 1)


def cv_reduction_axes(guard):
    """Validate dot operands once per contract and retain every K axis per load."""
    contract = guard.get("cv_mask_contract")
    accesses = guard.get("accesses")
    if (type(contract) is not dict or type(contract.get("version")) is not int or contract["version"] != 1
            or type(contract.get("inputs")) is not list or len(contract["inputs"]) != 2
            or type(contract.get("outputs")) is not list or not contract["outputs"]
            or not isinstance(accesses, (tuple, list))):
        return None

    def matches(index, write):
        return (type(index) is int and 0 <= index < len(accesses) and isinstance(accesses[index], dict)
                and accesses[index].get("write") is write)

    axes, operands = {}, {0, 1}
    for item in contract["inputs"]:
        if type(item) is not dict:
            return None
        aid, operand, order = item.get("access"), item.get("operand"), item.get("axes")
        if (not matches(aid, False) or type(operand) is not int or operand not in operands or type(order) is not list
                or order not in ([0, 1], [1, 0]) or any(type(i) is not int for i in order)):
            return None
        operands.remove(operand)
        axes.setdefault(aid, set()).add(order[1 - operand])
    return axes if all(matches(i, True) for i in contract["outputs"]) else None


def static_cv_mask_refusal(guard):
    """Reject a provably ineligible constant prefix before backend compilation.

    This only rejects; it never authorizes a launch or substitutes fabricated
    values for runtime arguments/grid. Unknown expressions remain the existing
    runtime guard's responsibility. In particular JIT specialization of scalar
    one can otherwise reach an unsupported ND2NZ shape before that guard runs.
    """
    if guard.get("require_same_fractal_bounds") is not True:
        return None
    reduction_axes = cv_reduction_axes(guard)
    if reduction_axes is None:
        return "CV_BATCH_DOT_CONTRACT_NOT_PROVEN"
    for aid, access in enumerate(guard.get("accesses", [])):
        shape, width = access.get("shape", []), access.get("bytes")
        if (access.get("write") or len(shape) != 2 or width not in (2, 4)
                or any(type(n) is not int or n <= 0 for n in shape)):
            continue
        active = list(shape)
        pending = [access.get("mask")]
        domain = ByteDomain((), (1, 1, 1), {"shape": shape})
        # The three unit axes are placeholders. No launch leaf can read them.
        domain.allowed = ("const", "coord", "addi", "subi", "muli", "extsi", "extui", "trunci")
        domain.budget = 256
        while pending and domain.budget > 0:
            mask = pending.pop()
            domain.budget -= 1
            if not isinstance(mask, list) or not mask:
                continue
            if mask[0] == "and" and len(mask) == 3:
                pending.extend(mask[1:])
            elif len(mask) == 4 and mask[0] in ("slt", "ult"):
                try:
                    lhs, rhs = domain.expression(mask[1]), domain.expression(mask[2])
                    domain.validate()
                    axis, limit = domain._cv_limit(mask, lhs, rhs, "CV_BATCH_PADDING_NOT_PROVEN")
                    active[axis] = min(active[axis], limit)
                except (GuardFailure, KeyError, IndexError, TypeError, OverflowError):
                    # An unproved clause cannot supply a cached subproof.
                    domain.checks.clear()
                    domain.memo.clear()
        if _cv_padding_incomplete(shape, active, width):
            return "CV_BATCH_PADDING_NOT_PROVEN"
        if _cv_reduction_incomplete(shape, active, reduction_axes.get(aid, ())):
            return "CV_BATCH_REDUCTION_MASK_NOT_PROVEN"
    return None


def iteration_schedule(guard, factor):
    """Validate the schedule against the existing original loop facts."""
    schedule = guard.get('loop_schedule')
    if schedule is None:
        return None
    if (type(schedule) is not dict or set(schedule) != {'version', 'kind', 'grid_policy', 'factor', 'loop'}
            or type(schedule['version']) is not int or schedule['version'] != 1
            or schedule['kind'] != 'sequential_iterations_v1' or schedule['grid_policy'] != 'preserve'
            or type(schedule['factor']) is not int or schedule['factor'] != factor):
        raise GuardFailure('INVALID_LOOP_SCHEDULE')
    loop = schedule['loop']
    if (type(loop) is not dict or set(loop) != {'id', 'bits', 'lower', 'upper', 'step'} or not any(
            _same_expression(loop, fact) for access in guard.get('accesses', []) for fact in access.get('loops', []))
            or guard.get('layout_checks')):
        raise GuardFailure('INVALID_LOOP_SCHEDULE')
    return loop


def check_iteration_arithmetic(loop, arguments, grid, factor, bounds=None):
    lower, upper, stride, full = _loop_values(loop, arguments, grid, bounds, grouped=True)
    lo, hi = lower.bounds(full)
    ub, bits = upper.offset, ByteDomain.bits(loop['bits'])
    # SCF's dynamic unroller uses positive ceil-div for (ub-lb)/step.
    # Require a complete group for every original program. Short/empty loops
    # retain baseline, just as a singleton program grid does for program lanes.
    if lo < 0 or ub <= hi or (ub - hi + stride - 1) // stride < factor:
        raise GuardFailure('LOOP_GROUP_NOT_FORMED')
    # Bound every new ceil-div, scaled step, group endpoint and IV increment.
    checked(0, max(ub - lo + stride - 1, factor * stride, ub + factor * stride), bits)


def _effect_needs_interval(access, proof, identity, has_writes):
    if (not isinstance(proof, dict) or set(proof) != {"access_id", "rule", "proof"}
            or type(proof["access_id"]) is not int or proof["access_id"] != identity
            or type(access.get("device_address")) is not bool):
        raise GuardFailure("INVALID_PROOF_SCHEMA")
    fields = {
        "root", "shape", "offset", "mask", "bytes", "write", "pointer_checks", "loops", "volatile", "device_address"
    }
    if (not isinstance(access, dict) or set(access) != fields or type(access["root"]) is not int or access["root"] < 0
            or type(access["write"]) is not bool or type(access["volatile"]) is not bool
            or type(access["bytes"]) is not int or access["bytes"] not in (1, 2, 4, 8)
            or not isinstance(access["shape"], list) or len(access["shape"]) > 8
            or any(type(n) is not int or n <= 0 for n in access["shape"])
            or not isinstance(access["pointer_checks"], list) or not isinstance(access["loops"], list)):
        raise GuardFailure("INVALID_EFFECT_SCHEMA")
    if access["device_address"]:
        if (proof["rule"] != "ReplicateEffect" or proof["proof"] != "lane_correspondence"
                or access["write"] is not False or access["volatile"] is not False or access["offset"] is not None
                or access["pointer_checks"]):
            raise GuardFailure("INVALID_EFFECT_PROOF")
        return False
    if proof["rule"] == "ReplicateEffect":
        if access["write"] or access["volatile"] or proof["proof"] not in ("byte_domain", "lane_correspondence"):
            raise GuardFailure("INVALID_EFFECT_PROOF")
        if proof["proof"] == "lane_correspondence" and not has_writes:
            return False
    elif (proof["proof"] != "byte_domain"
          or proof["rule"] not in ("SupportedEffect", "ShareInvariantLoad", "PreserveVolatile")
          or (proof["rule"] == "ShareInvariantLoad" and (access["write"] or access["volatile"]))
          or (proof["rule"] == "PreserveVolatile" and not access["volatile"])):
        raise GuardFailure("INVALID_EFFECT_PROOF")
    if access["offset"] is None:
        raise GuardFailure("INVALID_EFFECT_PROOF")
    return True


def _check_byte_accesses(guard, arguments, grid, bounds):
    accesses = guard["accesses"]
    unified = guard["version"] == 3
    cv_required = any(key in guard for key in ("require_full_masks", "require_same_fractal_bounds", "cv_mask_contract"))
    if unified:
        obligations = guard["obligations"]
        if (not isinstance(accesses, list) or not accesses or not isinstance(obligations, list)
                or len(accesses) != len(obligations)):
            raise GuardFailure("INVALID_PROOF_SCHEMA")
        write_ids = [i for i, access in enumerate(accesses) if access["write"]]
        device_ids = [i for i, access in enumerate(accesses) if access["device_address"]]
        terminal = guard["terminal_read_ids"]
        if not isinstance(terminal, list) or any(type(i) is not int for i in terminal):
            raise GuardFailure("INVALID_EFFECT_DEPENDENCY")
    full_masks = guard.get("require_full_masks", False)
    same_bounds = guard.get("require_same_fractal_bounds", False)
    if type(full_masks) is not bool or type(same_bounds) is not bool:
        raise GuardFailure("INVALID_GUARD_SCHEMA")
    if same_bounds:
        input_axes = cv_reduction_axes(guard)
        if input_axes is None:
            raise GuardFailure("CV_BATCH_DOT_CONTRACT_NOT_PROVEN")
    if unified and not cv_required and isinstance(arguments, _BoundArguments):
        arguments.proofs = {}
    ranges = []
    for identity, access in enumerate(accesses):
        needs_interval = not unified or _effect_needs_interval(access, obligations[identity], identity, bool(write_ids))
        pointer = _memory_pointer(arguments, access)
        if not 0 < pointer < (1 << 64):
            raise GuardFailure("INVALID_MEMORY_ARGUMENT")
        if unified and cv_required and access["device_address"]:
            raise GuardFailure("CV_DEVICE_ADDRESS_NOT_PROVEN")
        if not needs_interval and not cv_required:
            continue
        # CV constraints and the interval proof share one fresh domain and its
        # expression budget. Effect correspondence alone cannot prove padding
        # or reduction safety, even for a read-only replicated access.
        domain = ByteDomain(arguments, grid, access, bounds)
        if full_masks:
            domain.require_full_mask(access.get("mask"))
        if same_bounds:
            domain.require_same_fractal_bounds(input_axes.get(identity))
        interval = domain.interval(pointer)
        if interval is not None:
            ranges.append(interval)
    if unified:
        if terminal:
            if (len(write_ids) != 1 or terminal != device_ids or any(i >= write_ids[0] for i in terminal)
                    or any(access["volatile"] for access in accesses)):
                raise GuardFailure("INVALID_EFFECT_DEPENDENCY")
        elif write_ids and device_ids:
            raise GuardFailure("UNPROVEN_MEMORY_NONINTERFERENCE")
    return ranges


def _valid_header(guard, factor):
    if not isinstance(guard, dict) or not isinstance(guard.get("accesses"), (list, tuple)):
        return False
    version = guard.get("version")
    if type(version) is not int or version not in (1, 2, 3):
        return False
    if version < 3:
        return bool(guard["accesses"])
    return (guard.get("plan_kind") == "unified" and type(guard.get("semantic_contract_version")) is int
            and guard["semantic_contract_version"] == 4 and guard.get("memory_policy") == "disjoint_or_terminal_store"
            and "ordered_effects" not in guard and "noninterference_pairs" not in guard
            and type(guard.get("factor")) is int and guard["factor"] == factor)


def valid_plan_header(guard, factor):
    return (type(factor) is int and 2 <= factor <= 64 and _valid_header(guard, factor) and guard["version"] == 3
            and type(guard.get("axis")) is int and guard["axis"] in (0, 1, 2)
            and isinstance(guard.get("terminal_read_ids"), list))


_PROOF_ERRORS = (GuardFailure, KeyError, IndexError, TypeError, OverflowError, AttributeError, RecursionError)


def _failure_reason(error):
    return "ANALYSIS_BUDGET_EXCEEDED" if isinstance(error, RecursionError) else str(error)


def check_guard(guard, arguments, grid, factor):
    """Prove a schema 1/2/3 plan without changing arguments or device state."""
    try:
        if not isinstance(arguments, _BoundArguments):
            if not _valid_header(guard, factor):
                return False, "INVALID_GUARD_SCHEMA"
            grid = _grid(grid)
        if 0 in grid:
            return False, "EMPTY_GRID"
        bounds = {}
        _check_request(guard, arguments, grid, factor, bounds)
        if guard["version"] == 1:
            ranges = _check_element_accesses(guard, arguments, grid)
        else:
            ranges = _check_byte_accesses(guard, arguments, grid, bounds)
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
                and type(guard.get('implementation_version')) is int
                and guard['implementation_version'] == IMPLEMENTATION_VERSION
                and isinstance(guard.get('source_fingerprint'), str) and len(guard['source_fingerprint']) == 64
                and guard.get('plan_fingerprint') == plan_digest(guard))
    except (TypeError, ValueError, RecursionError):
        return False


class _ProgramSplits(dict):
    # Above this many roots the expanded traversal may still hit its budget.
    __slots__ = ("free_roots", )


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
        if type(value) is list:
            if dependencies is not None and node and type(node[0]) is str:
                if node[0] == "arg" and len(node) >= 2 and type(node[1]) is int and node[1] >= 0:
                    dependencies.add(node[1])
                elif node[0] in ("pid_div", "pid_rem"):
                    splits = None
                pending.append((value, parent, index, True))
            items = enumerate(value)
        else:
            items = value.items()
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
        splits.free_roots = 1024 - len(memo)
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
    """Cache a proof only under all its current scalar and pointer dependencies.

    Every invocation reads the current addresses, scalar indices and grid. Keys
    retain integers, never tensor owners; changing an alias, stride or extent
    therefore cannot reuse a proof made for different memory geometry.
    """

    def __init__(self, guard, factor):
        from functools import lru_cache
        dependencies = set()
        splits = _ProgramSplits()
        splits.free_roots = 0
        specification = copy_report(guard, dependencies, splits=splits)
        self._roots = {
            a["root"]
            for a in specification["accesses"]
            if isinstance(a, dict) and type(a.get("root")) is int and a["root"] >= 0
        } if _valid_header(specification, factor) else None
        # A single slot cannot encode both data_ptr() and __index__().
        if self._roots is None or None in dependencies or not self._roots.isdisjoint(dependencies):
            self._direct = lambda args, grid: check_guard(specification, args, grid, factor)
            return
        self._direct = None
        self._indices = indices = tuple(sorted(dependencies | self._roots))

        @lru_cache(maxsize=64)
        def prove(values, grid):
            arguments = _BoundArguments(zip(indices, values))
            arguments.splits = splits
            return check_guard(specification, arguments, grid, factor)

        self._prove = prove

    def __call__(self, arguments, grid):
        if self._direct:
            return self._direct(arguments, grid)
        try:
            grid = _grid(grid)
            if 0 in grid:
                return False, "EMPTY_GRID"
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
