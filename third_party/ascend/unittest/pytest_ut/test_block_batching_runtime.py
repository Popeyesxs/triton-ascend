# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Runtime guards, dispatch and public compile/JIT binding; CPU-only."""
from dataclasses import FrozenInstanceError
import importlib
import random
import pytest
import ast
import hashlib
import sys
import shutil
import subprocess
import unittest
from block_batching_test_utils import batching, bundle_environment, guard_module, PACKAGE, worker_module, assign_npu  # noqa: F401 - pytest fixtures
from collections import namedtuple
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace, ModuleType
from unittest.mock import Mock, patch

pytestmark = pytest.mark.backend('native')

# Guard arithmetic and dispatch


@pytest.mark.parametrize('bits', [32, 64])
def test_absorbed_loop_checks_original_increment(bits):
    pid = ['pid', 0, 32]
    if bits == 64:
        pid = ['extsi', bits, pid, 32]
    loop = dict(id=0, bits=bits, lower=['muli', bits, pid, ['const', 4, bits]], upper=['arg', 0, bits],
                step=['const', 8, bits])

    def domain(upper, grid=2):
        return guard_module.ByteDomain([upper], (grid, 1, 1), dict(shape=[], loops=[loop]))

    limit = 1 << (bits - 1)
    assert domain(0).loop_counts == (0, )
    assert domain(limit - 8).loop_counts == ((limit - 8) // 4, )
    with pytest.raises(guard_module.GuardFailure, match='INDEX_OVERFLOW'):
        domain(limit - 7)
    with pytest.raises(guard_module.GuardFailure, match='NON_UNIFORM_LOOP_DOMAIN'):
        domain(17, 3)


@pytest.mark.parametrize('rank', [0, 1, 4, 8, 19])
def test_affine_arithmetic_preserves_values_and_dimensions(rank):
    cls = guard_module.Affine
    rng = random.Random(9741 + rank)
    for _ in range(100):
        a, b = (cls(rng.randrange(-2**63, 2**63), tuple(rng.randrange(-8, 9) for _ in range(rank))) for _ in range(2))
        for sign in [-1, 1]:
            assert a.add(b, sign=sign) == cls(a.offset + sign * b.offset,
                                              tuple(x + sign * y for x, y in zip(a.coefficients, b.coefficients)))
        scaled = a.scale(scale=-3)
        assert scaled.offset == -3 * a.offset
        assert scaled.coefficients == tuple(-3 * x for x in a.coefficients)
        assert a.uniform == all(x == 0 for x in a.coefficients)
        counts = tuple(rng.randrange(1, 8) for _ in range(rank))
        deltas = [k * (n - 1) for k, n in zip(a.coefficients, counts)]
        assert a.bounds(counts) == (a.offset + sum(min(0, v)
                                                   for v in deltas), a.offset + sum(max(0, v) for v in deltas))
    assert cls(3).coefficients == (0, 0, 0, 0)
    with pytest.raises(FrozenInstanceError):
        a.offset = 0


def test_affine_refuses_mismatched_dimensions_and_keeps_concrete_result_type():

    class Derived(guard_module.Affine):
        pass

    assert type(Derived(2).scale(scale=3)) is guard_module.Affine
    assert Derived(1, (1, 2)).add(guard_module.Affine(2, (3, 4))).coefficients == (4, 6)
    # Zipping down to the shorter operand used to drop the remaining
    # coefficients silently, which under-estimates the proved address range
    # and is therefore unsafe in the permissive direction. Refuse instead.
    with pytest.raises(guard_module.GuardFailure, match='AFFINE_DIMENSION_MISMATCH'):
        Derived(1, (1, 2)).add(guard_module.Affine(2, (3, )))
    with pytest.raises(guard_module.GuardFailure, match='AFFINE_DIMENSION_MISMATCH'):
        guard_module.Affine(1, (1, 2)).bounds((4, ))


def test_affine_dimension_mismatch_selects_baseline_instead_of_raising(monkeypatch):
    specification = {
        'version':
        1,
        'axis':
        0,
        'accesses': [{
            'root': 0,
            'bytes': 4,
            'write': False,
            'mask': None,
            'offset': ['addi', 64, ['pid', 0, 32], ['const', 4, 64]],
        }],
    }
    arguments, grid = [4096], (4, 1, 1)
    assert guard_module.check_guard(specification, arguments, grid, 2) == (True, 'PROVEN_AT_RUNTIME')

    # Model a call site drifting to another width: scalars become one-wide
    # while program ids stay four-wide. The refusal has to reach the caller as
    # a baseline selection; an escaping exception would abort the launch.
    affine = guard_module.Affine
    monkeypatch.setattr(guard_module, 'Affine', lambda offset, coefficients=(0, ): affine(offset, coefficients))
    refused = (False, 'AFFINE_DIMENSION_MISMATCH')
    assert guard_module.check_guard(specification, arguments, grid, 2) == refused
    assert guard_module.RuntimeGuard(specification, 2)(arguments, grid) == refused


@pytest.mark.parametrize('grid,cv,preserve,capture,floor,expected,queries', [
    ((0, 1, 1), False, False, True, 99, 'EMPTY_GRID', []),
    ((2, 1, 1), True, False, True, 99, 'CV_GRID_NOT_DIVISIBLE', ['capture']),
    ((1, 1, 1), False, False, True, 99, 'GRID_NOT_REDUCED', ['capture']),
    ((6, 1, 1), False, False, True, 3, 'GRID_BELOW_CORE_FLOOR', ['capture', 'floor']),
    ((6, 1, 1), False, False, True, 2, 'CAPTURE_BASELINE', ['capture', 'floor']),
    ((6, 1, 1), False, False, None, 2, 'CAPTURE_QUERY_UNAVAILABLE', ['capture', 'floor']),
    ((6, 1, 1), False, False, False, 2, 'PROVEN_AT_RUNTIME', ['capture', 'floor', 'guard']),
    ((1, 1, 1), False, True, False, 1, 'PROVEN_AT_RUNTIME', ['capture', 'floor', 'guard']),
])
def test_dispatch_keeps_gate_order_and_schedule_grid(bundle_environment, monkeypatch, grid, cv, preserve, capture,
                                                     floor, expected, queries):
    env = bundle_environment
    env.report["cv_mode"] = "independent_batch_v1" if cv else "disabled"
    calls = []

    def query_capture():
        calls.append('capture')
        return capture

    def query_floor():
        calls.append('floor')
        return floor

    def guard(args, original_grid):
        calls.append('guard')
        assert original_grid == grid
        return True, 'PROVEN_AT_RUNTIME'

    env.report['vv_lowering'] = 'sequential_iterations_v1' if preserve else 'vector_lanes_v1'
    monkeypatch.setattr(guard_module, 'RuntimeGuard', lambda specification, factor: guard)
    env.wrapper = batching.BatchKernel(env.base, env.candidate, batching.BatchRequest(3, 0), env.report, [0, 1, 2, 3])
    env.wrapper._init_handles()
    monkeypatch.setattr(batching, '_capture_state', query_capture)
    monkeypatch.setattr(batching, '_core_floor', query_floor)
    env.wrapper._dispatch(*grid, *env.launch[3:])
    report = env.wrapper.last_launch
    assert calls == queries
    assert report.get('reason', report['runtime_status']) == expected
    if expected == 'PROVEN_AT_RUNTIME':
        assert env.launches[-1][0] == 'candidate'
        assert report['batch_grid'] == (grid if preserve else ((grid[0] + 2) // 3, *grid[1:]))
        assert report['grouping'] == ('loop_iterations' if preserve else 'programs')
    elif expected == 'EMPTY_GRID':
        assert not env.launches
    else:
        assert env.launches[-1][0] == 'baseline'


def test_no_candidate_does_not_query_capture_floor_or_guard(bundle_environment, monkeypatch):
    env = bundle_environment
    env.report['reason'] = 'STATIC_REFUSAL'
    env.wrapper = batching.BatchKernel(env.base, None, batching.BatchRequest(3, 0), env.report, [0, 1, 2, 3])

    def forbidden(*args):
        raise AssertionError('unavailable candidate must not query launch prerequisites')

    monkeypatch.setattr(batching, '_capture_state', forbidden)
    monkeypatch.setattr(batching, '_core_floor', forbidden)
    env.wrapper._guard = forbidden
    env.wrapper._dispatch(*env.launch)
    assert env.wrapper.last_launch['reason'] == 'STATIC_REFUSAL'
    assert env.launches[-1][0] == 'baseline'


def test_core_query_failure_still_precedes_capture_refusal(bundle_environment, monkeypatch):
    env = bundle_environment
    monkeypatch.setattr(batching, '_capture_state', lambda: True)

    def invalid_floor():
        raise ValueError('invalid core configuration')

    monkeypatch.setattr(batching, '_core_floor', invalid_floor)
    with pytest.raises(ValueError, match='invalid core configuration'):
        env.wrapper._dispatch(*env.launch)
    assert not env.launches


def test_vv_diagnostic_mutations_cannot_change_execution(bundle_environment):
    env = bundle_environment
    env.wrapper._dispatch(*env.launch)
    assert env.wrapper.last_launch['runtime_status'] == 'APPLIED'
    env.report['selected_axis'] = 1
    env.candidate.metadata.block_batching['guard'].clear()
    env.wrapper.block_batching.update(selected_axis=2, lane_width=99, cv_mode='independent_batch_v1', owner='none')
    env.wrapper.block_batching['guard'].clear()
    env.wrapper.request = batching.BatchRequest(99, 2)
    env.wrapper.positions[:] = [999]
    snapshot = env.wrapper.last_launch
    snapshot['applied_factor'] = 99
    env.wrapper._dispatch(*env.launch)
    assert env.wrapper.last_launch['runtime_status'] == 'APPLIED'
    assert env.wrapper.last_launch['applied_factor'] == 3
    assert env.wrapper.last_launch['selected_axis'] == 0
    assert env.wrapper.last_launch['batch_grid'] == (1, 1, 1)
    alias = list(env.launch)
    alias[10] = alias[9]
    env.wrapper._dispatch(*alias)
    assert env.wrapper.last_launch['reason'] == 'WRITE_ALIAS'
    assert [name for name, _ in env.launches] == ['candidate', 'candidate', 'baseline']


def test_cv_keeps_existing_report_and_dispatch_behavior(bundle_environment):
    env = bundle_environment
    env.report['cv_mode'] = 'independent_batch_v1'
    env.wrapper = batching.BatchKernel(env.base, env.candidate, batching.BatchRequest(3, 0), env.report, [0, 1, 2, 3])
    env.wrapper._dispatch(6, *env.launch[1:])
    assert env.wrapper.last_launch['runtime_status'] == 'APPLIED'
    env.report['selected_axis'] = 1
    env.wrapper._dispatch(6, *env.launch[1:])
    assert env.wrapper.last_launch['reason'] == 'CV_GRID_NOT_DIVISIBLE'


def test_vv_candidates_own_factor_and_guard_state(bundle_environment):
    from copy import deepcopy
    env = bundle_environment
    wrappers = []
    for factor in (2, 4):
        report = deepcopy(env.report)
        report['lane_width'] = factor
        candidate = env.Kernel('candidate_' + str(factor), report)
        wrappers.append(
            batching.BatchKernel(env.base, candidate, batching.BatchRequest(factor, 0), report, [0, 1, 2, 3]))
        report['guard'].clear()
        report['selected_axis'] = 2
    for wrapper, factor in zip(wrappers, (2, 4)):
        wrapper._dispatch(8, *env.launch[1:])
        assert wrapper.last_launch['applied_factor'] == factor
        assert wrapper.last_launch['batch_grid'] == (8 // factor, 1, 1)
        assert env.launches[-1][0] == 'candidate_' + str(factor)


def test_candidate_execution_error_is_not_replayed_on_baseline(bundle_environment):
    env = bundle_environment

    def fail(*launch):
        raise RuntimeError('candidate launch failed')

    env.candidate.run = fail
    with pytest.raises(RuntimeError, match='candidate launch failed'):
        env.wrapper._dispatch(*env.launch)
    assert not env.launches
    assert env.wrapper.last_launch['runtime_status'] == 'NOT_LAUNCHED'


def test_cv_binding_reads_live_mode_and_an_initially_bound_empty_report(bundle_environment):
    env = bundle_environment
    env.report['cv_mode'] = 'independent_batch_v1'
    wrapper = batching.BatchKernel(env.base, env.candidate, batching.BatchRequest(3, 0), env.report, [0, 1, 2, 3])
    wrapper._dispatch(5, *env.launch[1:])
    assert wrapper.last_launch['reason'] == 'CV_GRID_NOT_DIVISIBLE'
    env.report['cv_mode'] = 'disabled'
    wrapper._dispatch(5, *env.launch[1:])
    assert wrapper.last_launch['runtime_status'] == 'APPLIED'
    env.report.clear()
    with pytest.raises(KeyError, match='selected_axis'):
        wrapper._dispatch(5, *env.launch[1:])


def test_element_span_reports_negative_stride_before_reading_missing_write_policy():
    domain = guard_module.Domain([], (2, 1, 1))
    access = {'offset': ['muli', 64, ['pid', 0, 32], ['const', -1, 64]], 'mask': None}
    with pytest.raises(guard_module.GuardFailure, match='NEGATIVE_STRIDE'):
        domain.access(access)


def _guard_spec(version, accesses):
    guard = dict(version=version, axis=0, accesses=accesses)
    if version == 3:
        guard.update(
            plan_kind='unified', semantic_contract_version=4, memory_policy='disjoint_or_terminal_store', factor=2,
            terminal_read_ids=[],
            obligations=[dict(access_id=i, rule='SupportedEffect', proof='byte_domain') for i in range(len(accesses))])
    return guard


@pytest.mark.parametrize('version', [2, 3])
def test_layout_guard_uses_source_loops_and_bound_arguments(version):
    zero = ['const', 0, 64]
    access = dict(root=0, bytes=4, write=False, offset=zero, mask=None, shape=[1], pointer_checks=[], loops=[],
                  volatile=False, device_address=False)
    spec = _guard_spec(version, [access])
    layout = dict(version=1, access_id=0, axis=0, factor=2, root=0, bytes=4, shape=[2], loops=[],
                  positive=[['arg', 1, 32]], checks=[zero], pointer_checks=[zero, zero])
    spec['layout_checks'] = [layout]
    grid = (3, 1, 1)
    cached = guard_module.RuntimeGuard(spec, 2)
    assert cached([4096, 1], grid) == (True, 'PROVEN_AT_RUNTIME')
    assert cached([4096, 0], grid) == (False, 'NON_POSITIVE_LAYOUT_STRIDE')
    extra = dict(id=0, bits=32, lower=zero, upper=['arg', 2, 32], step=['const', 1, 32])
    for invalid in (None, dict(layout, access_id={}), dict(layout, loops=[extra])):
        spec['layout_checks'] = [invalid]
        cached = guard_module.RuntimeGuard(spec, 2)
        expected = (False, 'INVALID_LAYOUT_GUARD')
        assert guard_module.check_guard(spec, [4096, 1], grid, 2) == expected
        assert cached([4096, 1], grid) == expected
        assert cached([], (0, 1, 1)) == (False, 'EMPTY_GRID')


@pytest.mark.parametrize('remaining', [5, 6, 7])
def test_shared_offset_still_counts_towards_expression_budget(remaining):
    offset = ['addi', 32, ['const', 0, 32], ['const', 1, 32]]
    access = dict(bytes=1, write=False, offset=offset, pointer_checks=[offset.copy()])
    domain = guard_module.ByteDomain([], (1, 1, 1), access)
    domain.budget = remaining
    if remaining < 6:
        with pytest.raises(guard_module.GuardFailure, match='ANALYSIS_BUDGET_EXCEEDED'):
            domain.interval(4096)
    else:
        assert domain.interval(4096) == (4097, 4098, False)
        assert domain.budget == remaining - 6


def test_shared_checks_preserve_pointer_steps_types_and_domain(monkeypatch):
    zero, one = ['const', 0, 64], ['const', 1, 64]
    offset = ['muli', 64, ['pid', 0, 32], ['const', 4, 64]]
    access = dict(root=0, bytes=4, write=False, shape=[1], mask=['false'], offset=offset,
                  pointer_checks=[offset.copy()])
    spec = _guard_spec(2, [access])
    layout = dict(version=1, access_id=0, axis=0, factor=2, root=0, bytes=4, shape=[2], loops=[], positive=[one],
                  checks=[offset], pointer_checks=[zero, offset.copy()])
    spec['layout_checks'] = [layout]
    seen = []
    evaluate = guard_module.ByteDomain.expression

    def record(domain, node):
        if node == offset:
            seen.append(domain.full[0])
        return evaluate(domain, node)

    monkeypatch.setattr(guard_module.ByteDomain, 'expression', record)
    grid = (3, 1, 1)
    assert guard_module.check_guard(spec, [4096], grid, 2) == (True, 'PROVEN_AT_RUNTIME')
    assert seen == [3, 2]  # Each domain executes its own root once.
    # A false mask must not hide overflow in the last pointer step.
    assert guard_module.check_guard(spec, [(1 << 64) - 8], grid, 2) == (False, 'INDEX_OVERFLOW')
    layout.update(checks=[one], pointer_checks=[zero, ['const', True, 64]])
    assert guard_module.check_guard(spec, [4096], grid, 2) == (False, 'BOOLEAN_INDEX')


def test_loop_values_scoped_to_one_call_and_identical_bounds(monkeypatch):
    lower = ['const', 0, 32]
    loop = dict(id=0, bits=32, lower=lower, upper=['arg', 2, 32], step=['const', 1, 32])
    accesses = [
        dict(root=i, bytes=4, write=False, offset=lower, mask=None, pointer_checks=[], loops=[loop.copy()], shape=[],
             volatile=False, device_address=False) for i in range(2)
    ]
    spec = _guard_spec(3, accesses)
    spec['loop_schedule'] = dict(version=1, kind='sequential_iterations_v1', grid_policy='preserve', factor=2,
                                 loop=loop)
    calls = []
    evaluate = guard_module.ByteDomain.expression

    def record(domain, node):
        if node == loop['upper']:
            calls.append(domain.arguments[2])
        return evaluate(domain, node)

    monkeypatch.setattr(guard_module.ByteDomain, 'expression', record)
    cached = guard_module.RuntimeGuard(spec, 2)
    grid = (2, 1, 1)
    assert cached([4096, 8192, 8], grid) == (True, 'PROVEN_AT_RUNTIME')
    assert cached([4096, 8192, 1], grid) == (False, 'LOOP_GROUP_NOT_FORMED')
    assert calls == [8, 1]
    accesses[1]['loops'][0]['step'] = lower
    assert guard_module.check_guard(spec, [4096, 8192, 8], grid, 2) == (False, 'UNPROVEN_POSITIVE_LOOP_STEP')


@pytest.mark.parametrize('version', [1, 2, 3])
def test_shared_expression_rules_preserve_legacy_contract(version):
    one = ['const', 1, 32]
    minus_one = ['subi', 32, one, ['const', 2, 32]]
    access = dict(root=0, write=False, bytes=4, shape=[], mask=None, pointer_checks=[], loops=[], volatile=False,
                  device_address=False)
    spec = _guard_spec(version, [access])
    for expr, legacy, byte in [
        (['extui', 64, minus_one, 32], 'INDEX_OVERFLOW', 'PROVEN_AT_RUNTIME'),
        (['minsi', 32, one, one], 'UNSUPPORTED_GUARD_EXPRESSION', 'PROVEN_AT_RUNTIME'),
        (['trunci', 16, one, 32], 'PROVEN_AT_RUNTIME', 'INVALID_INDEX_WIDTH'),
        (['muli', 32, ['pid', 0, 32], ['pid', 1, 32]], 'NON_AFFINE_ADDRESS', 'NON_AFFINE_ADDRESS'),
    ]:
        access['offset'] = expr
        reason = legacy if version == 1 else byte
        expected = (reason == 'PROVEN_AT_RUNTIME', reason)
        assert guard_module.check_guard(spec, [4096], (2, 1, 1), 2) == expected
        assert guard_module.RuntimeGuard(spec, 2)([4096], (2, 1, 1)) == expected


def test_cv_lower_predicate_reuses_checked_operands_and_charges_full_box(monkeypatch):
    coord = ['coord', 0, 32, 32]
    mask = ['slt', ['const', -1, 32], coord, 32]
    domain = guard_module.ByteDomain([], (2, 1, 1), dict(shape=[32, 32]))
    calls = Mock(wraps=domain.expression)
    monkeypatch.setattr(domain, 'expression', calls)
    domain.budget = 4
    assert domain._cv_prefix(mask, 'CV_BATCH_PADDING_NOT_PROVEN') == [32, 32]
    assert calls.call_count == 2 and domain.budget == 0
    domain.budget = 3
    with pytest.raises(guard_module.GuardFailure, match='CV_BATCH_PADDING_NOT_PROVEN'):
        domain._cv_prefix(mask, 'CV_BATCH_PADDING_NOT_PROVEN')


def _candidate_grid(kind, requested):
    grouped, cv = kind == 'iterations', kind == 'cv'
    guard = _guard_spec(3, [dict(root=0, offset=['const', 0, 64], mask=None, loops=[])])
    guard['axis'] = 2
    if grouped:
        loop = dict(id=0, bits=32, lower=['const', 0, 32], upper=['const', 8, 32], step=['const', 1, 32])
        guard['accesses'][0]['loops'].append(loop)
        guard['loop_schedule'] = dict(version=1, kind='sequential_iterations_v1', grid_policy='preserve', factor=2,
                                      loop=loop)
    report = dict(implementation_version=batching.IMPLEMENTATION_VERSION, requested_axis=requested, selected_axis=2,
                  lane_width=2, requested_factor=2, candidate_factor=2, guard=guard, cv_mode='disabled',
                  vv_lowering='sequential_iterations_v1' if grouped else 'vector_lanes_v1')
    if cv:
        report.update(cv_mode='independent_batch_v1', cv_lowering='batched_matmul', vv_lowering='',
                      tail_policy='full_groups_only')
    grid = dict(
        version=3, extent_source='runtime_original_grid', hidden_extent_axes=[0, 1, 2],
        hidden_argument_order=['originalGridX', 'originalGridY', 'originalGridZ'], hidden_argument_types=['i32'] * 3,
        transforms=[
            dict(order=0, kind='ceil_div', axis=2, factor=2, persistent_coverage=False, grid_stride_abi_verified=False)
        ])
    return dict(block_batching=report, block_batching_factor=2, block_batching_axis=requested,
                mix_mode='mix' if cv else 'aiv', auto_blockify_enabled=False, ptsm_cap_authorized=False,
                row_coalescing_applied=False, program_grid_mapping_applied=not grouped,
                program_grid_transforms=None if grouped else grid)


@pytest.mark.parametrize("workspace", [None, 0, 64])
def test_vv_rebind_rechecks_published_resources(workspace):
    reports = importlib.import_module(PACKAGE + '.block_batching_report')
    md = _candidate_grid("lanes", -1)
    if workspace is not None:
        md["workspace_size"] = workspace
    guard = md["block_batching"]["guard"]
    guard_module.bind_plan(guard, "input")
    md.update(block_batching_plan_sha256=guard["plan_fingerprint"],
              block_batching_binary_sha256=hashlib.sha256(b"code").hexdigest())
    assert reports.validate_compilation_result(md) is None

    def bind(kernel=b"code", **changes):
        fields = dict(md, **changes)
        candidate = SimpleNamespace(metadata=namedtuple("Meta", fields)(**fields), kernel=kernel)
        return reports.validated_candidate_report(candidate, batching.BatchRequest(2), batching.IMPLEMENTATION_VERSION)

    assert bind()["workspace_bytes"] == (workspace or 0)
    for bad in (True, None, float(batching.IMPLEMENTATION_VERSION)):
        changed = dict(md["block_batching"], implementation_version=bad)
        with pytest.raises(worker_module.BatchCompileError, match="CANDIDATE_LAYOUT_MISMATCH"):
            bind(block_batching=changed)
        opt = SimpleNamespace(block_batching_implementation=batching.IMPLEMENTATION_VERSION)
        with pytest.raises(worker_module.BatchCompileError, match="REWRITER_IMPLEMENTATION_MISMATCH"):
            reports.admit_batch_rewrite(changed, opt, "auto", "input")
    for mode in (dict(mix_mode="mix"), dict(is_pure_simt=True)):
        with pytest.raises(worker_module.BatchCompileError, match="UNSUPPORTED_FINAL_EXECUTION_MODE"):
            bind(**mode)
    for bad in (-1, False, 1.0):
        with pytest.raises(worker_module.BatchCompileError, match="INVALID_WORKSPACE_SIZE"):
            bind(workspace_size=bad)
    with pytest.raises(worker_module.BatchCompileError, match="CANDIDATE_WORKSPACE_MISMATCH"):
        bind(workspace_size=0 if workspace is None else workspace + 1)
    with pytest.raises(worker_module.BatchCompileError, match="CANDIDATE_BINARY_CHANGED"):
        bind(kernel=b"other", workspace_size=-1)


@pytest.mark.parametrize('kind', ['lanes', 'iterations', 'cv'])
@pytest.mark.parametrize('requested', [-1, 2])
def test_compiled_grid_matches_request_and_guard(kind, requested):
    reports = importlib.import_module(PACKAGE + '.block_batching_report')
    metadata = _candidate_grid(kind, requested)
    metadata.update(coalesce_factor=1, coalesce_axis=-1, coalesce_grid_ceil_div=False)
    guard = metadata['block_batching']['guard']
    guard_module.bind_plan(guard, 'input')
    metadata.update(block_batching_plan_sha256=guard['plan_fingerprint'],
                    block_batching_binary_sha256=hashlib.sha256(b'code').hexdigest())
    assert reports.validate_compilation_result(metadata) is None
    candidate = SimpleNamespace(metadata=namedtuple('Metadata', metadata)(**metadata), kernel=b'code')
    request = batching.BatchRequest(2, requested)
    assert reports.validated_candidate_report(candidate, request, batching.IMPLEMENTATION_VERSION)['selected_axis'] == 2
    with pytest.raises(worker_module.BatchCompileError, match='CANDIDATE_LAYOUT_MISMATCH'):
        reports.validated_candidate_report(candidate, batching.BatchRequest(2, 0), batching.IMPLEMENTATION_VERSION)
    stale = dict(candidate.metadata.block_batching, implementation_version=batching.IMPLEMENTATION_VERSION - 1)
    invalid = SimpleNamespace(metadata=candidate.metadata._replace(block_batching=stale), kernel=b'code')
    with pytest.raises(worker_module.BatchCompileError, match='CANDIDATE_LAYOUT_MISMATCH'):
        reports.validated_candidate_report(invalid, request, batching.IMPLEMENTATION_VERSION)
    for corrupt in (
        {'coalesce_axis': 0},
        {'coalesce_grid_ceil_div': True},
        {'coalesce_factor': True},
        {'auto_blockify_enabled': None},
    ):
        changed = dict(metadata, **corrupt)
        with pytest.raises(worker_module.BatchCompileError, match='MAPPING_CONFLICT|GRID_CONTRACT_MISMATCH'):
            reports.validate_compilation_result(changed)
        invalid = SimpleNamespace(metadata=candidate.metadata._replace(**changed), kernel=b'code')
        with pytest.raises(worker_module.BatchCompileError, match='MAPPING_CONFLICT|GRID_CONTRACT_MISMATCH'):
            reports.validated_candidate_report(invalid, request, batching.IMPLEMENTATION_VERSION)
    for field in ("vv_lowering", "cv_lowering"):
        stale = dict(metadata["block_batching"], **{field: "invalid"})
        invalid = SimpleNamespace(metadata=candidate.metadata._replace(block_batching=stale), kernel=b'code')
        with pytest.raises(worker_module.BatchCompileError, match="LOWERING_CONTRACT_MISSING"):
            reports.validate_compilation_result(invalid.metadata._asdict())
        with pytest.raises(worker_module.BatchCompileError, match="LOWERING_CONTRACT_MISSING"):
            reports.validated_candidate_report(invalid, request, batching.IMPLEMENTATION_VERSION)
        invalid.kernel = b'changed'
        with pytest.raises(worker_module.BatchCompileError, match="CANDIDATE_BINARY_CHANGED"):
            reports.validated_candidate_report(invalid, request, batching.IMPLEMENTATION_VERSION)
    if kind == "cv":
        for lowering, reason in (("static_integer_lanes_v1", "CV_INTEGER_LANE_CONTRACT_MISSING"),
                                 ("static_uniform_control_lanes_v1", "CV_UNIFORM_CONTROL_CONTRACT_MISSING"),
                                 ("rank3_masked_batch_v1", "CV_MASKED_BATCH_CONTRACT_MISSING")):
            stale = dict(metadata["block_batching"], cv_lowering=lowering)
            invalid = SimpleNamespace(metadata=candidate.metadata._replace(block_batching=stale), kernel=b'code')
            with pytest.raises(worker_module.BatchCompileError, match=reason):
                reports.validated_candidate_report(invalid, request, batching.IMPLEMENTATION_VERSION)
    # Metadata can diverge after compilation without changing the binary or guard digest.
    if kind == 'iterations':
        metadata['program_grid_mapping_applied'] = True
    else:
        metadata['program_grid_transforms']['transforms'][0]['factor'] = 4
    candidate.metadata = candidate.metadata._replace(**metadata)
    with pytest.raises(worker_module.BatchCompileError, match='GRID_CONTRACT_MISMATCH'):
        reports.validated_candidate_report(candidate, request, batching.IMPLEMENTATION_VERSION)


def test_grid_application_normalizes_each_input_once(monkeypatch):
    grid = importlib.import_module(PACKAGE + '.program_grid')
    normalize = Mock(wraps=grid.normalize_program_grid_transforms)
    monkeypatch.setattr(grid, 'normalize_program_grid_transforms', normalize)
    contract = _candidate_grid('lanes', 2)['program_grid_transforms']
    assert grid.apply_program_grid_transforms((3, 4, 5), contract) == (3, 4, 3)
    normalize.assert_called_once_with(contract)


@pytest.mark.parametrize('where,field,bad', [
    ('metadata', 'program_grid_transforms', None),
    ('metadata', 'program_grid_mapping_applied', False),
    ('metadata', 'row_coalescing_applied', True),
    ('metadata', 'ptsm_cap_authorized', True),
    ('metadata', 'block_batching_factor', 4),
    ('metadata', 'block_batching_axis', -1),
    ('transform', 'axis', 1),
    ('transform', 'factor', 4),
    ('guard', 'axis', 0),
    ('guard', 'factor', 4),
    ('report', 'selected_axis', 0),
    ('report', 'requested_axis', 1),
    ('report', 'lane_width', 4),
])
def test_inconsistent_vv_grid_rejected_before_publication(where, field, bad):
    reports = importlib.import_module(PACKAGE + '.block_batching_report')
    metadata = _candidate_grid('lanes', 2)
    report = metadata['block_batching']
    dict(metadata=metadata, guard=report['guard'], report=report,
         transform=metadata['program_grid_transforms']['transforms'][0])[where][field] = bad
    with pytest.raises(worker_module.BatchCompileError, match='MISMATCH|MAPPING_CONFLICT'):
        reports.validate_compilation_result(metadata)
    assert 'compile_status' not in report


@pytest.mark.parametrize('version', [1, 2, 3])
def test_guard_schemas_preserve_alias_overflow_and_cache_invalidation(version):
    lane = ['range', 0, 8, 32] if version == 1 else ['coord', 0, 8, 32]
    offset = ['addi', 32, ['muli', 32, ['pid', 0, 32], ['const', 8, 32]], lane]
    if version != 1:
        offset = ['muli', 64, offset, ['const', 4, 64]]
    accesses = [dict(root=i, bytes=4, write=bool(i), mask=None, offset=offset) for i in range(2)]
    if version != 1:
        for access in accesses:
            access.update(shape=[8], pointer_checks=[], loops=[], volatile=False, device_address=False)
    spec = _guard_spec(version, accesses)
    cached = guard_module.RuntimeGuard(spec, 2)
    for arguments, grid, expected in [
        ([4096, 8192], (2, 1, 1), (True, 'PROVEN_AT_RUNTIME')),
        ([4096, 4096], (2, 1, 1), (False, 'WRITE_ALIAS')),
        ([4096, 8192], (2**29, 1, 1), (False, 'INDEX_OVERFLOW')),
        ([4096, 8192], (0, 1, 1), (False, 'EMPTY_GRID')),
        ([0, 8192], (2, 1, 1), (False, 'INVALID_MEMORY_ARGUMENT')),
        ([4096, 8192], (2, 1, 1), (True, 'PROVEN_AT_RUNTIME')),
    ]:
        assert guard_module.check_guard(spec, arguments, grid, 2) == expected
        assert cached(arguments, grid) == expected


@pytest.mark.parametrize('version', [2, 3])
@pytest.mark.parametrize('order', [(0, 1), (1, 0)])
def test_cv_effect_proof_keeps_both_reduction_axes_and_padding(version, order):
    row, column = ['coord', 0, 32, 32], ['coord', 1, 32, 32]
    offset = [
        'addi', 64, ['muli', 64, ['pid', 0, 32], ['const', 4096, 64]],
        ['addi', 64, ['muli', 64, row, ['const', 128, 64]], ['muli', 64, column, ['const', 4, 64]]]
    ]
    accesses = [
        dict(root=i, bytes=4, write=bool(i), mask=None, offset=offset, shape=[32, 32], pointer_checks=[], loops=[],
             volatile=False, device_address=False) for i in range(2)
    ]
    spec = _guard_spec(version, accesses)
    spec.update(
        require_same_fractal_bounds=True,
        cv_mask_contract=dict(version=1, inputs=[dict(access=0, operand=i, axes=[0, 1]) for i in order], outputs=[1]))
    for limit, expected in [(32, (True, 'PROVEN_AT_RUNTIME')), (31, (False, 'CV_BATCH_REDUCTION_MASK_NOT_PROVEN')),
                            (24, (False, 'CV_BATCH_PADDING_NOT_PROVEN'))]:
        for coord in (row, column):
            accesses[0]['mask'] = ['slt', coord, ['arg', 2, 32], 32]
            assert guard_module.static_cv_mask_refusal(spec) is None
            assert guard_module.check_guard(spec, [1 << 20, 1 << 30, limit], (2, 1, 1), 2) == expected
            accesses[0]['mask'] = ['slt', coord, ['const', limit, 32], 32]
            assert guard_module.static_cv_mask_refusal(spec) == (None if expected[0] else expected[1])
            assert guard_module.check_guard(spec, [1 << 20, 1 << 30], (2, 1, 1), 2) == expected
    # For A @ A.T, both reduction obligations refer to the column.
    spec['cv_mask_contract']['inputs'][order.index(1)]['axes'] = [1, 0]
    accesses[0]['mask'] = ['slt', row, ['const', 31, 32], 32]
    assert guard_module.static_cv_mask_refusal(spec) is None
    assert guard_module.check_guard(spec, [1 << 20, 1 << 30], (2, 1, 1), 2) == (True, 'PROVEN_AT_RUNTIME')

    # The shared prefix still counts towards padding, K and interval budgets.
    leaf = ['slt', row, ['const', 32, 32], 32]
    mask = ['and', ['and', leaf, leaf], leaf]
    for _ in range(6):
        mask = ['and', mask, mask]
    accesses[0]['mask'] = mask
    assert guard_module.check_guard(spec, [1 << 20, 1 << 30], (2, 1, 1), 2) == (False, 'ANALYSIS_BUDGET_EXCEEDED')
    if version == 3:
        accesses[0]['mask'] = None
        spec['obligations'][1]['rule'] = 'ShareInvariantLoad'
        assert guard_module.check_guard(spec, [1 << 20, 1 << 30, 32], (2, 1, 1), 2) == (False, 'INVALID_EFFECT_PROOF')


# Public compile and deferred JIT hooks


@pytest.fixture(scope='module')
def packaged_entries(tmp_path_factory):
    root = Path(__file__).resolve().parents[4]
    staging = tmp_path_factory.mktemp('bundle-hook')
    files = ('python/triton/compiler/compiler.py', 'python/triton/runtime/jit.py')
    for name in files:
        out = staging / name
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, out)
    # CI can run from the already-patched worktree. Otherwise apply the same
    # distribution patch as the package build, restricted to the two inputs.
    if 'def _compile(' not in (staging / files[0]).read_text():
        patch = root / 'third_party/ascend/patch/triton-ascend-3.6.0.patch'
        subprocess.run(['git', 'apply', *('--include=' + f for f in files), str(patch)], cwd=staging, check=True)
    compiler, jit = [ast.parse((staging / name).read_text()) for name in files]
    entry = next(n for n in compiler.body if isinstance(n, ast.FunctionDef) and n.name == 'compile')
    jit_cls = next(n for n in jit.body if isinstance(n, ast.ClassDef) and n.name == 'JITFunction')
    do_compile = next(n for n in jit_cls.body if isinstance(n, ast.FunctionDef) and n.name == '_do_compile')
    cache_path = root / 'python/triton/runtime/cache.py'
    cache_key = next(n for n in ast.parse(cache_path.read_text()).body
                     if isinstance(n, ast.FunctionDef) and n.name == 'get_cache_key')

    def bind(node, path, namespace):
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
        return namespace[node.name]

    return (lambda scope: bind(entry, staging / files[0], scope),
            lambda scope: bind(do_compile, staging / files[1], scope),
            bind(cache_key, cache_path, {'triton_key': lambda: 'host-test-installation'}))


@pytest.fixture
def boundary(packaged_entries, bundle_environment, monkeypatch):  # noqa: F811
    public, jit, cache_key = packaged_entries
    host = bundle_environment
    host.knobs.compilation = SimpleNamespace(override=False)
    host.knobs.cache = SimpleNamespace(manager_class=None, remote_manager_class=None)
    cache = sys.modules['triton.runtime.cache']
    monkeypatch.setattr(cache, 'get_cache_key', cache_key, raising=False)
    worker = importlib.import_module(PACKAGE + '.block_batching_worker')
    target = SimpleNamespace(arch='Ascend950')

    class Options(SimpleNamespace):

        def hash(self):
            return str(sorted(vars(self).items()))

    def parse_options(opts):
        normalized = dict(is_pure_simt=False, compile_mode='simd', block_batching_backend_revision='test')
        normalized.update(opts)
        return Options(**normalized)

    backend = SimpleNamespace(target=target, hash=lambda: 'ascend', parse_options=parse_options)
    source = SimpleNamespace(fn=SimpleNamespace(arg_names=[]), signature={}, hash=lambda: 'source',
                             parse_options=lambda: {})
    backend.compile_bundle = lambda src, options, base: worker_module.compile_bundle(backend, src, options, base)
    current = {'COMPILER_ENV': 'current'}
    groups = {}
    candidates = []

    def single(src, selected_target, options, env):
        assert selected_target is target
        environment = current if env is None else env
        normalized = backend.parse_options(dict(options))
        key = cache_key(src, backend, normalized, environment)
        fingerprint = hashlib.sha256(key.encode()).hexdigest()
        if fingerprint not in groups:
            fields = dict(hash=fingerprint, **vars(normalized), **environment)
            groups[fingerprint] = namedtuple('Metadata', fields)(**fields)
        return SimpleNamespace(hash=fingerprint, metadata=groups[fingerprint])

    def observe_candidate(compiler, base, options, request, positions):
        candidates.append((base.hash, dict(compiler.env_vars)))
        return base

    monkeypatch.setattr(worker.CandidateCompiler, 'compile', observe_candidate)
    compile_fn = public(
        dict(make_backend=lambda _: backend, GPUTarget=object, _compile=single,
             get_cache_invalidating_env_vars=lambda: dict(current),
             driver=SimpleNamespace(active=SimpleNamespace(get_current_target=lambda: target))))
    return SimpleNamespace(compile=compile_fn, jit=jit, cache_key=cache_key, backend=backend, target=target, src=source,
                           current=current, groups=groups, candidates=candidates, worker=worker)


@pytest.mark.parametrize('submitted', [{}, {'COMPILER_ENV': 'submitted', 'CUSTOM_ENV': 'caller-only'}])
def test_cold_and_cached_baseline_prove_exact_environment(boundary, submitted):
    b = boundary
    standard = b.compile(b.src, options={'block_batching_factor': 1, 'block_batching_axis': -1}, _env_vars=submitted)
    assert b.candidates == []
    b.groups.clear()  # Exercise a cold callback first, then a metadata cache hit.
    for _ in range(2):
        b.current['COMPILER_ENV'] = 'after submission'
        result = b.compile(b.src, options={'block_batching_factor': 4}, _env_vars=submitted)
        assert b.candidates[-1] == (standard.hash, submitted)
        assert result.metadata == standard.metadata
    assert len(b.candidates) == 2 and len(b.groups) == 1


@pytest.mark.parametrize('submitted', [None, {}, {'TRITON_ENABLE_ASAN': '1', 'CUSTOM_ENV': 'caller'}])
def test_auto_hook_freezes_the_same_environment_for_selection_and_f1(boundary, submitted):
    b = boundary
    opts = {'block_batching_factor': 1, 'block_batching_axis': -1}
    expected = dict(b.current if submitted is None else submitted)
    standard = b.compile(b.src, options=opts, _env_vars=expected)

    def select(src, options, compile_variant, *, env_vars):
        b.current['COMPILER_ENV'] = 'changed after submission'
        if submitted is not None:
            submitted['CUSTOM_ENV'] = 'changed after submission'
        assert env_vars == expected
        return compile_variant(opts, src)

    b.backend.compile_bundle = select
    actual = b.compile(b.src, options={'block_batching_factor': 'auto'}, _env_vars=submitted)
    assert actual.hash == standard.hash and actual.metadata == standard.metadata


def test_unprovable_environment_falls_back_without_compiling_candidate(boundary):
    b = boundary
    result = b.compile(b.src, options={'block_batching_factor': 4}, _env_vars={'mixedCase': 'unprovable'})
    assert result.candidate is None and result.baseline.metadata.mixedCase == 'unprovable'
    assert result.block_batching['reason'] == 'BASELINE_ENVIRONMENT_NOT_PROVEN'
    assert b.candidates == []


def test_mismatched_baseline_identity_is_an_error(boundary):
    b = boundary
    opts = {'block_batching_factor': 1, 'block_batching_axis': -1}
    baseline = b.compile(b.src, options=opts, _env_vars={})
    baseline.metadata = baseline.metadata._replace(hash='different-artifact')
    with pytest.raises(b.worker.BatchCompileError) as caught:
        b.worker._baseline_environment(b.src, b.backend, opts, baseline)
    assert (caught.value.kind, caught.value.stage) == ('InvalidArtifact', 'bind')


def test_deferred_jit_uses_submission_environment_for_baseline_and_candidate(boundary):
    b = boundary
    submitted = dict(b.current)
    submit = Mock(return_value='pending')
    cache = {}
    kernel = SimpleNamespace(device_caches={0: (cache, {}, b.target, b.backend, None)}, _call_hook=lambda *args: False,
                             ASTSource=lambda *args: b.src, compile=b.compile)
    options = b.backend.parse_options({'block_batching_factor': 4})
    active = ContextVar('async_compile_mode', default=SimpleNamespace(submit=submit))
    run = b.jit(
        dict(knobs=SimpleNamespace(runtime=SimpleNamespace(jit_cache_hook=None, jit_post_compile_hook=None)),
             _async_compile=SimpleNamespace(active_mode=active),
             get_cache_invalidating_env_vars=lambda: dict(b.current), get_cache_key=b.cache_key))
    assert run(kernel, 'jit-key', {}, 0, {}, options, {}, False) == 'pending'
    key, deferred, finalize = submit.call_args.args
    assert key == b.cache_key(b.src, b.backend, options, submitted)
    b.current.clear()
    result = deferred()
    finalize(result)
    assert result.metadata.COMPILER_ENV == 'current'
    assert b.candidates == [(result.hash, submitted)] and cache == {'jit-key': result}


# Selected-CV dispatch


class TestSelectedDispatch(unittest.TestCase):

    def setUp(self):
        package = ModuleType('_selected_dispatch_test')
        package.__path__ = [str(Path(__file__).resolve().parents[2] / 'backend')]
        self.patcher = patch.dict(sys.modules, {package.__name__: package})
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.batching = importlib.import_module(package.__name__ + '.block_batching')
        self.events = []
        self.guard = Mock(return_value=(True, 'PROVEN_AT_RUNTIME'))

        def kernel(role):
            return SimpleNamespace(hash=role, metadata=SimpleNamespace(_asdict=lambda: {}), function=role,
                                   packed_metadata=role, launch_metadata=lambda *args: None,
                                   run=lambda *args: self.events.append(args[4]))

        self.baseline, self.candidate = kernel('baseline'), kernel('candidate')
        guard = importlib.import_module(package.__name__ + '.block_batching_guard')
        make_guard = patch.object(guard, 'RuntimeGuard', return_value=self.guard)
        make_guard.start()
        self.addCleanup(make_guard.stop)
        self.bundle = self.make_bundle('independent_batch_v1')
        self.knobs = SimpleNamespace(ascend=SimpleNamespace(compile_only=False))

    def make_bundle(self, cv_mode, *, automatic=True):
        report = dict(cv_mode=cv_mode, selected_axis=0, lane_width=2, guard={}, owner='block_batching')
        bundle = self.batching.BatchKernel(self.baseline, self.candidate, self.batching.BatchRequest(2, 0), report, [0],
                                           publish_manifest=False)
        if automatic:
            bundle.block_auto_selection = dict(model_complete=True, selected_factor=2)
        return bundle

    def dispatch(self, grid=4, capture=False):
        triton = ModuleType('triton')
        triton.knobs = self.knobs
        with patch.dict(sys.modules, {'triton': triton}), \
             patch.object(self.batching, '_capture_state', return_value=capture), \
             patch.object(self.batching, '_core_floor', return_value=56) as core_query:
            self.bundle._dispatch(grid, 1, 1, 0, None, None, None, None, None, 1234)
        self.core_queries = core_query.call_count
        return self.bundle.last_launch

    def test_manual_and_automatic_cv_accept_small_grids(self):
        for mode in ('independent_batch_v1', 'spatial_concat_v1'):
            for automatic in (False, True):
                with self.subTest(mode=mode, automatic=automatic):
                    self.bundle = self.make_bundle(mode, automatic=automatic)
                    launch = self.dispatch(grid=2)
                    self.assertEqual(self.events[-1], 'candidate')
                    self.assertEqual(launch['applied_factor'], 2)
                    self.assertEqual(launch['batch_grid'], (1, 1, 1))
                    self.assertEqual(self.core_queries, 0)

    def test_manual_and_automatic_vv_retain_the_existing_floor(self):
        for automatic in (False, True):
            with self.subTest(automatic=automatic):
                self.bundle = self.make_bundle('disabled', automatic=automatic)
                self.assertEqual(self.dispatch()['reason'], 'GRID_BELOW_CORE_FLOOR')
                self.assertEqual(self.core_queries, 1)
        self.assertEqual(self.events, ['baseline', 'baseline'])

    def test_manual_and_automatic_cv_still_check_aliases(self):
        self.guard.return_value = (False, 'WRITE_ALIAS')
        for mode in ('independent_batch_v1', 'spatial_concat_v1'):
            for automatic in (False, True):
                with self.subTest(mode=mode, automatic=automatic):
                    self.bundle = self.make_bundle(mode, automatic=automatic)
                    self.assertEqual(self.dispatch()['reason'], 'WRITE_ALIAS')
                    self.assertEqual(self.events[-1], 'baseline')

    def test_manual_and_automatic_cv_still_check_divisibility_and_capture(self):
        for mode in ('independent_batch_v1', 'spatial_concat_v1'):
            for automatic in (False, True):
                with self.subTest(mode=mode, automatic=automatic):
                    self.bundle = self.make_bundle(mode, automatic=automatic)
                    self.assertEqual(self.dispatch(grid=3)['reason'], 'CV_GRID_NOT_DIVISIBLE')
                    self.assertEqual(self.dispatch(capture=True)['reason'], 'CAPTURE_BASELINE')
                    self.assertEqual(self.dispatch(capture=None)['reason'], 'CAPTURE_QUERY_UNAVAILABLE')
                    self.assertEqual(self.events[-3:], ['baseline'] * 3)


class TestPreparedFallback(unittest.TestCase):

    def setUp(self):
        self.events = []

        def kernel(role):
            return SimpleNamespace(hash=role, metadata=SimpleNamespace(_asdict=lambda: {}), function=role,
                                   packed_metadata=role, launch_metadata=lambda *args: None, _init_handles=Mock(),
                                   _run=True, run=lambda *args: self.events.append((args[4], args[5])))

        self.original = kernel("f1")
        self.candidate = kernel("f2")
        self.guard = Mock(return_value=(True, "PROVEN_AT_RUNTIME"))
        with patch.object(guard_module, "RuntimeGuard", return_value=self.guard):
            self.bundle = batching.BatchKernel(
                self.original, self.candidate, batching.BatchRequest(2, 0),
                dict(cv_mode="independent_batch_v1", selected_axis=0, lane_width=2, guard={}, owner="block_batching"),
                [0], publish_manifest=False)
        self.bundle.block_auto_selection = dict(selected_factor=2)

    def dispatch(self, *, capture=False):
        with patch.object(batching, "_capture_state", return_value=capture), \
             patch.object(batching, "_core_floor", return_value=56):
            self.bundle._dispatch(4, 1, 1, 0, None, None, None, None, None, 1234)

    def test_eager_initialization_keeps_capture_fallback_ready(self):
        with patch.object(batching, "_capture_state", return_value=False):
            self.bundle._init_handles()
        self.original._init_handles.assert_called_once()
        self.candidate._init_handles.assert_called_once()
        self.dispatch()
        self.dispatch(capture=True)
        self.assertEqual(self.events, [("f2", "f2"), ("f1", "f1")])

    def test_alias_fallback_uses_the_complete_prepared_baseline(self):
        self.guard.return_value = False, "WRITE_ALIAS"
        self.dispatch()
        self.dispatch()
        self.assertEqual(self.events, [("f1", "f1"), ("f1", "f1")])
        self.assertEqual(self.bundle.last_launch["applied_factor"], 1)

    def test_candidate_load_resource_failure_uses_complete_f1(self):
        from triton.runtime.errors import OutOfResources
        self.candidate._init_handles.side_effect = OutOfResources(4096, 1024, "shared memory")
        cache = {}
        with patch.object(batching, "_capture_state", return_value=False):
            self.assertIs(batching.initialize_auto_kernel(cache, self.bundle), self.bundle)
            self.assertIs(batching.initialize_auto_kernel(cache, self.bundle), self.bundle)
        self.candidate._init_handles.assert_called_once()
        self.original._init_handles.assert_called_once()
        self.dispatch()
        self.assertIsNone(self.bundle.candidate)
        self.assertEqual(self.events, [("f1", "f1")])


@pytest.mark.parametrize('depth,extend,ok', [(509, True, True), (510, False, True), (510, True, False)])
def test_deep_guard_snapshot_and_budget(bundle_environment, depth, extend, ok):
    env = bundle_environment
    node = ['arg', 1, 32]
    for _ in range(depth):
        node = ['addi', 32, node, ['arg', 1, 32]]
    if extend:
        node = ['extsi', 64, node, 32]
    bits = 64 if extend else 32
    access = dict(root=0, bytes=4, write=False, offset=['const', 0, 64], shape=[], loops=[], pointer_checks=[],
                  mask=['slt', node, ['const', 1000, bits], bits], volatile=False, device_address=False)
    spec = _guard_spec(3, [access])
    guard_module.bind_plan(spec, 'deep-guard')
    assert guard_module.validate_plan_binding(spec)
    report = dict(env.report, guard=spec, lane_width=2, cv_mode='disabled')
    wrapper = batching.BatchKernel(env.base, env.candidate, batching.BatchRequest(2, 0), report, [0, 1],
                                   publish_manifest=False)
    args, grid = [4096, 1], (2, 1, 1)
    expected = (True, 'PROVEN_AT_RUNTIME') if ok else (False, 'ANALYSIS_BUDGET_EXCEEDED')
    assert guard_module.check_guard(spec, args, grid, 2) == expected
    spec.clear()
    assert guard_module.validate_plan_binding(wrapper.block_batching['guard'])
    wrapper.block_batching['guard'].clear()
    assert wrapper._contract.guard(args, grid) == expected


def test_typed_loop_proofs_and_guard_error_order():
    zero = ['const', 0, 32]
    loop = dict(id=0, bits=32, lower=zero, upper=['arg', 1, 32], step=['const', 1, 32])
    access = dict(root=0, bytes=4, write=False, offset=zero, mask=None, shape=[], pointer_checks=[], loops=[loop],
                  volatile=False, device_address=False)
    spec = _guard_spec(3, [access])
    layout = dict(version=1, access_id=0, axis=0, factor=2, root=0, bytes=4, shape=[2], loops=[loop],
                  positive=[['const', 1, 32]], checks=[zero], pointer_checks=[zero, zero])
    args, grid = [4096, 8], (2, 1, 1)

    def check(reason):
        cached = guard_module.RuntimeGuard(spec, 2)
        assert cached([], (0, 1, 1)) == (False, 'EMPTY_GRID')
        assert guard_module.check_guard(spec, args, grid, 2) == cached(args, grid) == (False, reason)

    for bad in (dict(loop, id=False), dict(loop, upper=['arg', 1.0, 32])):
        spec['layout_checks'] = [dict(layout, loops=[bad])]
        check('INVALID_LAYOUT_GUARD')
        spec.pop('layout_checks')
        spec['loop_schedule'] = dict(version=1, kind='sequential_iterations_v1', grid_policy='preserve', factor=2,
                                     loop=bad)
        check('INVALID_LOOP_SCHEDULE')
        spec.pop('loop_schedule')
    for index in (-1, True, 1.0):
        spec['layout_checks'] = [dict(layout, positive=[['arg', index, 32]])]
        check('INVALID_ARGUMENT_INDEX')
    spec['layout_checks'] = [dict(layout, access_id=-1, positive=[['arg', 99, 32]])]
    check('INVALID_LAYOUT_GUARD')
    spec['layout_checks'] = []
    access['offset'] = ['addi', 32, None, zero]
    access['offset'][2] = access['offset']
    assert not guard_module.validate_plan_binding(spec)
    check('ANALYSIS_BUDGET_EXCEEDED')


def test_private_proof_interns_operands_without_aliasing_public_report():
    from copy import deepcopy
    leaf = ['arg', 4, 32]
    shared = ['addi', 32, leaf, ['const', 0, 32]]
    nodes = [shared, deepcopy(shared), ['arg', 4.0, 32], ['arg', False, 32], ['arg', 0, 32]]
    public = guard_module.copy_report(nodes)
    dependencies = set()
    private = guard_module.copy_report(public, dependencies)
    assert dependencies == {0, 4}
    assert private[0] is private[1] and public[0] is not public[1]
    assert private[0][2] is not private[2] and private[3] is not private[4]
    assert private[0] is not guard_module.copy_report(nodes, set())[0]
    public[0][2][1] = 99
    shared.clear()
    assert private[0][2][1] == public[1][2][1] == 4


def test_runtime_guard_defers_failed_read_without_rereading_pointers():
    access = dict(root=0, bytes=4, write=False, shape=[], mask=None, offset=['arg', 1, 32], pointer_checks=[])
    spec = _guard_spec(2, [access])
    spec['layout_checks'] = [dict(access_id=-1, positive=[['arg', 2, 32]])]
    cached = guard_module.RuntimeGuard(spec, 2)
    calls = []

    class Pointer:

        def data_ptr(self):
            calls.append(1)
            return 4096

    grid = (2, 1, 1)
    assert cached([Pointer()], grid) == (False, 'list index out of range')
    assert cached([Pointer(), 0], grid) == (False, 'INVALID_LAYOUT_GUARD')
    assert cached([Pointer(), 0], (0, 1, 1)) == (False, 'EMPTY_GRID')
    assert len(calls) == 2
    assert cached._prove.cache_info().currsize == 0


def test_bound_arithmetic_replays_cost_on_its_own_domain():
    from copy import deepcopy
    node = ['muli', 64, ['pid', 0, 32], ['const', 8, 64]]
    expr = guard_module.copy_report(['addi', 64, node, deepcopy(node)], set())
    for grid in (3, 7):
        d = guard_module.ByteDomain([], (grid, 1, 1), {})
        d.budget = 7
        result = d.expression(expr)
        assert d.budget == 0 and len(d.checks) == 2
        assert result.bounds(d.full) == (0, 16 * (grid - 1))
        d.validate()
        d.budget = 6
        with pytest.raises(guard_module.GuardFailure, match='ANALYSIS_BUDGET_EXCEEDED'):
            d.expression(expr)
        assert d.budget == -1


def test_bound_splits_do_not_cache_rectangularity_or_arguments():
    node = ['muli', 64, ['pid_rem', 0, 4, 32], ['arg', 1, 64]]
    access = dict(root=0, bytes=4, write=False, shape=[], mask=None, offset=node, pointer_checks=[node])
    guard = guard_module.RuntimeGuard(_guard_spec(2, [access]), 2)
    assert guard([4096, 4], (4, 1, 1)) == (True, 'PROVEN_AT_RUNTIME')
    assert guard([4096, 4], (5, 1, 1)) == (False, 'NON_RECTANGULAR_PROGRAM_SPLIT')
    assert guard([4096, 1 << 62], (4, 1, 1)) == (False, 'INDEX_OVERFLOW')
    assert guard([8192, 8], (8, 1, 1)) == (True, 'PROVEN_AT_RUNTIME')


def test_mask_conjunctions_preserve_each_obligation_and_first_error():
    zero = ['const', 0, 32]
    valid = ['slt', zero, ['const', 1, 32], 32]
    unknown = ['unknown']
    access = dict(root=0, bytes=4, write=False, shape=[], mask=['and', valid, unknown], offset=zero, pointer_checks=[])
    spec = _guard_spec(2, [access])

    def check(reason):
        expected = reason == 'PROVEN_AT_RUNTIME', reason
        args, grid = [4096], (2, 1, 1)
        assert guard_module.check_guard(spec, args, grid, 2) == guard_module.RuntimeGuard(spec, 2)(args,
                                                                                                   grid) == expected

    check('PROVEN_AT_RUNTIME')
    spec['require_full_masks'] = True
    check('CV_FULL_TILE_MASK_NOT_PROVEN')
    invalid = ['slt', zero, ['arg', False, 32], 32]
    access['mask'] = ['and', invalid, unknown]
    check('INVALID_ARGUMENT_INDEX')
    access['mask'] = ['and', unknown, invalid]
    check('CV_FULL_TILE_MASK_NOT_PROVEN')
    access['mask'] = ['and', valid, valid]
    domain = guard_module.ByteDomain([], (2, 1, 1), access)
    domain.budget = 3
    with pytest.raises(guard_module.GuardFailure, match='ANALYSIS_BUDGET_EXCEEDED'):
        domain.require_full_mask(access['mask'])


@pytest.mark.parametrize('version', [1, 2, 3])
def test_guard_rejects_non_index_roots_and_keeps_header_error_first(version):
    access = dict(root=0, bytes=4, write=False, shape=[], mask=None, offset=['const', 0, 32], pointer_checks=[],
                  loops=[], volatile=False, device_address=False)
    spec = _guard_spec(version, [access])

    def check(grid, expected):
        args = [4096]
        assert guard_module.check_guard(spec, args, grid, 2) == (False, expected)
        assert guard_module.RuntimeGuard(spec, 2)(args, grid) == (False, expected)

    for index in (-1, False, 0.0):
        access['root'] = index
        check((2, 1, 1), 'INVALID_EFFECT_SCHEMA' if version == 3 else 'INVALID_ARGUMENT_INDEX')
    spec['version'] = True
    check((0, 1, 1), 'INVALID_GUARD_SCHEMA')


def test_guard_never_caches_untracked_or_dual_role_arguments():
    access = dict(root=0, bytes=4, write=False, shape=[], mask=None, offset=['const', 0, 32],
                  pointer_checks=(['arg', 1, 32], ))
    spec = _guard_spec(2, [access])
    grid = (2, 1, 1)
    cached = guard_module.RuntimeGuard(spec, 2)
    access['pointer_checks'] = []
    assert cached([4096, 1], grid) == (True, 'PROVEN_AT_RUNTIME')
    assert cached([4096, 1 << 32], grid) == (False, 'INDEX_OVERFLOW')

    class Pointer:

        def data_ptr(self):
            return 4096

    access['offset'] = ['arg', 0, 32]
    cached = guard_module.RuntimeGuard(spec, 2)
    for args in ([4096], [Pointer()]):
        assert cached(args, grid) == guard_module.check_guard(spec, args, grid, 2)


@pytest.mark.parametrize("field,value", [("access", False), ("operand", False), ("operand", 1), ("axes", [False, 1]),
                                         ("axes", [0.0, 1]), ("axes", [0, 0]), ("axes", [0, "1"])])
def test_cv_dot_contract_has_one_typed_reduction_mapping(field, value):
    access = dict(root=0, bytes=4, write=False, shape=[32, 32], mask=None, offset=['const', 0, 32], pointer_checks=[],
                  loops=[], volatile=False, device_address=False)
    spec = _guard_spec(3, [access, dict(access, root=1, write=True)])
    inputs = [dict(access=0, operand=i, axes=[0, 1]) for i in (0, 1)]
    spec.update(require_same_fractal_bounds=True, cv_mask_contract=dict(version=1, inputs=inputs, outputs=[1]))
    assert guard_module.cv_reduction_axes(spec) == {0: {0, 1}}
    inputs[0][field] = value
    reason = 'CV_BATCH_DOT_CONTRACT_NOT_PROVEN'
    assert guard_module.static_cv_mask_refusal(spec) == reason
    args, grid = [4096, 8192], (2, 1, 1)
    assert guard_module.RuntimeGuard(spec, 2)(args, grid) == (False, reason)
    assert guard_module.check_guard(spec, args, grid, 2) == (False, reason)


def test_static_cv_mask_reuses_only_proved_constant_operands():
    row = ['coord', 0, 32, 32]
    access = dict(write=False, shape=[32, 32], bytes=4)
    spec = dict(
        require_same_fractal_bounds=True, accesses=[access, dict(write=True)],
        cv_mask_contract=dict(version=1, inputs=[dict(access=0, operand=i, axes=[0, 1]) for i in (0, 1)], outputs=[1]))
    limit = ['const', 24, 32]
    for rhs in (['pid', 0, 32], ['grid', 0, 32], ['arg', 0, 32], ['minsi', 32, limit, limit]):
        access['mask'] = ['slt', row, rhs, 32]
        assert guard_module.static_cv_mask_refusal(spec) is None
    overflow = ['addi', 32, ['const', (1 << 31) - 1, 32], ['const', 1, 32]]
    index = ['addi', 32, row, overflow]
    access['mask'] = ['and', ['slt', index, limit, 32], ['slt', index, ['arg', 1, 32], 32]]
    assert guard_module.static_cv_mask_refusal(spec) is None
    access['mask'] = ['and', ['slt', row, limit, 32], access['mask']]
    assert guard_module.static_cv_mask_refusal(spec) == 'CV_BATCH_PADDING_NOT_PROVEN'


@pytest.mark.parametrize("field,value", [("axis", False), ("axis", 0.0), ("factor", 2.0),
                                         ("semantic_contract_version", 4.0), ("cv_mask_contract", {})])
def test_invalid_native_guard_is_never_signed(field, value):
    import json
    reports = importlib.import_module(PACKAGE + ".block_batching_report")
    opt = SimpleNamespace(block_batching_implementation=batching.IMPLEMENTATION_VERSION, block_batching_layout="auto",
                          block_batching_factor=2)
    spec = _guard_spec(3, [])
    spec[field] = value
    report = dict(implementation_version=opt.block_batching_implementation, compile_status="REWRITTEN", lane_width=2,
                  selected_axis=0, layout_json="{}", guard_json=json.dumps(spec), cv_lowering="rank3_masked_batch_v1")
    reason = "CV_MASKED_BATCH_DOT_CONTRACT_MISSING" if field == "cv_mask_contract" else "CANDIDATE_LAYOUT_MISMATCH"
    with pytest.raises(worker_module.BatchCompileError, match=reason) as error:
        reports.admit_batch_rewrite(report, opt, "auto", "source")
    assert (error.value.kind, error.value.stage) == ("InvalidArtifact", "ttir")
    assert 'plan_fingerprint' not in report['guard']


@pytest.mark.parametrize("version", [2, 3])
def test_split_scan_accounts_for_expansion_before_skipping_opaque_masks(version):
    access = dict(root=0, bytes=4, write=False, offset=['const', 0, 32], mask=None, shape=[], pointer_checks=[],
                  loops=[], volatile=False, device_address=False)
    spec = _guard_spec(version, [access])
    args, grid = [4096], (5, 1, 1)

    def check(mask, reason):
        access['mask'] = mask
        expected = reason == 'PROVEN_AT_RUNTIME', reason
        direct = guard_module.check_guard(spec, args, grid, 2)
        assert direct == guard_module.RuntimeGuard(spec, 2)(args, grid) == expected

    # Ignoring an unknown predicate in the interval does not waive the
    # separate budget or divisibility check on its nested operands.
    check(['unknown', ['pid_div', 0, 4, 32]], 'NON_RECTANGULAR_PROGRAM_SPLIT')
    shared = ['unknown']
    for _ in range(9):
        shared = ['unknown', shared, shared]
    check(shared, 'PROVEN_AT_RUNTIME')  # 1 offset and 1023 predicate visits
    check(['unknown', shared], 'ANALYSIS_BUDGET_EXCEEDED')
    check(['unknown', *[[] for _ in range(1022)]], 'PROVEN_AT_RUNTIME')
    check(['unknown', *[[] for _ in range(1023)]], 'ANALYSIS_BUDGET_EXCEEDED')


@pytest.mark.parametrize("error", [AttributeError, RecursionError, OverflowError])
@pytest.mark.parametrize("slot", ["grid", "pointer", "scalar", "invalid_first"])
def test_bound_failure_preserves_direct_reason_and_order(error, slot):

    class Invalid:
        reads = 0

        def __index__(self):
            self.reads += 1
            raise error("bad value")

        data_ptr = __index__

    bad = Invalid()
    spec = _guard_spec(
        2,
        [dict(root=0, bytes=4, write=False, shape=[], loops=[], mask=None, offset=["arg", 1, 32], pointer_checks=[])])
    args, grid = [4096, 0], [2, 1, 1]
    if slot == "grid":
        grid[0] = bad
    elif slot == "pointer":
        args[0] = bad
    else:
        args[1] = bad
        if slot == "invalid_first":
            args[0] = 0
    expected = guard_module.check_guard(spec, args, grid, 2)
    assert not expected[0]
    if slot == "invalid_first":
        assert expected[1] == "INVALID_MEMORY_ARGUMENT"
    bad.reads = 0
    guard = guard_module.RuntimeGuard(spec, 2)
    assert guard(args, grid) == expected
    assert bad.reads == 1 and guard._prove.cache_info().currsize == 0


def test_bound_proof_reuses_only_checked_arithmetic(monkeypatch):
    # Equal full boxes share arithmetic. Every pointer still needs its own check.
    node = ["muli", 32, ["pid", 0, 32], ["const", 4, 32]]
    access = dict(root=0, bytes=4, write=False, shape=[], offset=node, pointer_checks=[node], loops=[], mask=None,
                  volatile=False, device_address=False)
    spec = _guard_spec(3, [access, dict(access, root=1)])
    guard = guard_module.RuntimeGuard(spec, 2)
    calls = []
    original = guard_module.ByteDomain.coordinate

    def record(self, expr):
        calls.append(self.full)
        return original(self, expr)

    monkeypatch.setattr(guard_module.ByteDomain, "coordinate", record)
    assert guard([4096, 8192], (2, 1, 1))[0]
    assert calls == [(2, 1, 1)]
    assert guard([4096, (1 << 64) - 1], (2, 1, 1)) == (False, "INDEX_OVERFLOW")
    assert len(calls) == 2
    assert not guard([4096, 8192], (1 << 30, 1, 1))[0]


def test_bound_proof_separates_induction_origins():
    iv = ["addi", 32, ["iv", 0, 32], ["const", 1, 32]]

    def access(root, lower):
        loop = dict(id=0, bits=32, lower=["const", lower, 32], upper=["const", lower + 1, 32], step=["const", 1, 32])
        return dict(root=root, bytes=1, write=False, shape=[], offset=iv, pointer_checks=[iv], loops=[loop], mask=None,
                    volatile=False, device_address=False)

    spec = _guard_spec(3, [access(0, 0), access(1, 32)])
    args, grid = [4096, (1 << 64) - 16], (2, 1, 1)
    expected = guard_module.check_guard(spec, args, grid, 2)
    assert not expected[0] and guard_module.RuntimeGuard(spec, 2)(args, grid) == expected


def test_bound_domain_rechecks_distinct_loop_steps_and_dynamic_split():
    zero = ['const', 0, 32]
    loop = dict(id=0, lower=zero, upper=['arg', 2, 32], step=['const', 1, 32], bits=32)
    first = dict(root=0, bytes=4, write=False, offset=['pid_rem', 0, 2, 32], mask=None, shape=[],
                 pointer_checks=[], loops=[loop], volatile=False, device_address=False)
    spec = _guard_spec(3, [first, dict(first, root=1, loops=[dict(loop, step=['arg', 3, 32])])])
    bound = guard_module.RuntimeGuard(spec, 2)
    for size, step, reason in [(4, 1, 'PROVEN_AT_RUNTIME'), (3, 0, 'NON_RECTANGULAR_PROGRAM_SPLIT'),
                               (4, 0, 'UNPROVEN_POSITIVE_LOOP_STEP'), (6, 2, 'PROVEN_AT_RUNTIME')]:
        args, grid = [4096, 8192, 8, step], (size, 1, 1)
        assert bound(args, grid) == guard_module.check_guard(spec, args, grid, 2)
        assert bound(args, grid)[1] == reason


def test_bound_schedule_does_not_cache_launch_arithmetic(monkeypatch):
    zero = ['const', 0, 32]
    loop = dict(id=0, lower=zero, upper=['arg', 1, 32], step=['const', 1, 32], bits=32)
    spec = _guard_spec(3, [dict(root=0, write=False, offset=zero, mask=None, shape=[], bytes=4,
                                 pointer_checks=[], loops=[loop.copy()], volatile=False, device_address=False)])
    spec['loop_schedule'] = dict(version=1, grid_policy='preserve', kind='sequential_iterations_v1', factor=2, loop=loop)
    bound = guard_module.RuntimeGuard(spec, 2)
    original = guard_module.iteration_schedule
    calls = []

    def count(guard, factor):
        calls.append(factor)
        return original(guard, factor)

    monkeypatch.setattr(guard_module, 'iteration_schedule', count)
    grid = (2, 1, 1)
    assert bound([4096, 1], grid)[1] == 'LOOP_GROUP_NOT_FORMED'
    assert bound([0, 8], grid)[1] == 'INVALID_MEMORY_ARGUMENT'
    assert bound([4096, 8], grid)[0]
    assert calls == [2]
    loop['bits'] = True
    assert guard_module.check_guard(spec, [4096, 8], grid, 2)[1] == 'INVALID_LOOP_SCHEDULE'
    assert bound([8192, 8], grid)[0]


def test_bound_schema_reuses_only_validated_slots(monkeypatch):
    zero = ["const", 0, 32]
    read = dict(root=0, bytes=4, write=False, offset=zero, mask=None, shape=[], pointer_checks=[], loops=[],
                volatile=False, device_address=False)
    spec = _guard_spec(3, [read, dict(read, root=1)])
    layout = dict(version=1, access_id=0, axis=0, factor=2, root=0, bytes=4, shape=[2], loops=[],
                  positive=[["arg", 2, 32]], checks=[zero], pointer_checks=[zero, zero])
    spec["layout_checks"] = [layout]
    original = guard_module._effect_needs_interval
    calls = []

    def count(access, proof, identity, writes):
        calls.append(identity)
        return original(access, proof, identity, writes)

    monkeypatch.setattr(guard_module, "_effect_needs_interval", count)
    bound = guard_module.RuntimeGuard(spec, 2)
    grid = (3, 1, 1)
    assert bound([0, 0, 1], grid) == (False, "INVALID_MEMORY_ARGUMENT")
    assert calls == [0]
    assert bound([4096, 8192, 1], grid)[0]
    assert bound([8192, 4096, 0], grid) == (False, "NON_POSITIVE_LAYOUT_STRIDE")
    assert calls == [0, 1]
    spec["obligations"][1]["access_id"] = True
    malformed = guard_module.RuntimeGuard(spec, 2)
    assert malformed([0, 0, 1], grid) == (False, "INVALID_MEMORY_ARGUMENT")
    assert malformed([4096, 8192, 1], grid) == (False, "INVALID_PROOF_SCHEMA")
    assert bound([8192, 16384, 1], grid)[0]


@pytest.mark.parametrize("change", ["missing", "empty", "duplicate", "axis", "boolean_id", "legacy", "float",
                                    "rewritten", "no_check", "extra_check", "wrong_check", "no_schedule",
                                    "suppressed", "keep", "root", "bytes", "loops", "bridge", "scope", "form",
                                    "original_shape", "axes", "physical_shape", "boolean_extent", "tile", "stride",
                                    "positive", "stride_type", "source_width", "missing_stride", "endpoint", "short"])
def test_native_layout_covers_exactly_the_guarded_accesses(change):
    reports = importlib.import_module(PACKAGE + '.block_batching_report')
    report = _candidate_grid('lanes', 2)['block_batching']
    report.update(owner='block_batching', layout=dict(planner_version=3, accesses=[]))
    rows = report['layout']['accesses']
    for i in range(2):
        rows.append(dict(access_id=i, rewritten=i == 1, selected_grid_axis=2, original_shape=[4], local_axes=[0],
                         symbolic_bridge="not_required", action="MemoryView", requires_layout_guard=True,
                         bridge="ordered_view" if i else "not_applied",
                         proof_scope="original_and_layout_runtime_guard" if i else "existing_guard_no_wrap",
                         expected_memory_form="strided_block_candidate" if i else "semantic"))
    one = ['const', 1, 64]
    checks = [dict(access_id=1, version=1, axis=2, factor=2, root=1, bytes=4, shape=[8], loops=[],
                   positive=[one], checks=[one], pointer_checks=[one, one])]
    sources = [dict(root=i, bytes=4, shape=[4], loops=[], device_address=False) for i in range(2)]
    report['guard'].update(accesses=sources, layout_checks=checks)
    assert reports.vv_layout_refusal(report, current=True) is None
    report.update(compile_status="REWRITTEN")
    rows[1].update(element_stride=["extsi", 64, ["arg", 4, 32]], tile_extent=4)
    checks[0]["positive"] = [["extsi", 64, ["arg", 4, 32]]]
    width = ["const", 4, 64]
    checks[0].update(checks=[one] * 6, pointer_checks=[
        ["muli", 64, one, width], ["muli", 64, ["addi", 64, one, one], width]])
    assert reports.vv_layout_refusal(report, current=True) is None
    if change == "endpoint":
        checks[0]["pointer_checks"][1] = checks[0]["pointer_checks"][0]
    elif change == "short":
        checks[0]["checks"].pop()
    elif change == "tile":
        rows[1]["tile_extent"] = 321
    elif change == "stride":
        rows[1]["element_stride"] = one
    elif change == "positive":
        checks[0]["positive"] = [one]
    elif change == "stride_type":
        checks[0]["positive"][0][2][1] = 4.0
    elif change == "source_width":
        sources[1]["bytes"] = 4.0
    elif change == "missing_stride":
        rows[1].pop("element_stride")
    elif change == "missing":
        rows.pop()
    elif change == "empty":
        rows.clear()
    elif change == "duplicate":
        rows[1]['access_id'] = 0
    elif change == "axis":
        rows[0]['selected_grid_axis'] = 0
    elif change == "boolean_id":
        rows[0]['access_id'] = False
    elif change in ("legacy", "float"):
        report['layout']['planner_version'] = 2 if change == "legacy" else 3.0
    elif change == "rewritten":
        rows[1]['rewritten'] = 1
    elif change in ("no_check", "suppressed"):
        checks.clear()
        if change == "suppressed":
            rows[1]['rewritten'] = False
    elif change in ("root", "bytes", "loops"):
        checks[0][change] = {"root": 0, "bytes": 8, "loops": [{}]}[change]
    elif change == "keep":
        rows[1]["action"] = "Keep"
    elif change in ("bridge", "scope", "form"):
        rows[0][{"bridge": "bridge", "scope": "proof_scope", "form": "expected_memory_form"}[change]] = "bad"
    elif change == "original_shape":
        rows[1]["original_shape"] = [27]
    elif change == "axes":
        rows[1]["local_axes"] = [False]
    elif change in ("physical_shape", "boolean_extent"):
        checks[0]["shape"] = [4 if change == "physical_shape" else True]
    elif change == "extra_check":
        checks.append(dict(access_id=1))
    elif change == "wrong_check":
        checks[0]['access_id'] = 0
    else:
        report['vv_lowering'] = "sequential_iterations_v1"
    with pytest.raises(worker_module.BatchCompileError, match="CANDIDATE_LAYOUT_MISMATCH"):
        reports.vv_layout_refusal(report, current=True)


@pytest.mark.parametrize('field,value', [('version', True), ('dot_rank', 2.0), ('if_count', 2),
                                         ('for_count', -1), ('scf.for', False), ('scf.if', None)])
def test_cv_control_proof_matches_source_counts(field, value):
    reports = importlib.import_module(PACKAGE + '.block_batching_report')
    metadata = _candidate_grid('cv', 2)
    report = metadata['block_batching']
    report.update(cv_lowering='static_uniform_control_lanes_v1', operations={'scf.for': 0, 'scf.if': 1})
    proof = dict(version=1, dot_rank=2, lane_semantics='original_program_clone', uniform_bounds=True,
                 for_count=0, if_count=1)
    report['guard']['cv_control_flow_contract'] = proof
    assert reports.validate_compilation_result(metadata) is None
    (report['operations'] if field.startswith('scf.') else proof)[field] = value
    with pytest.raises(worker_module.BatchCompileError, match='CV_UNIFORM_CONTROL_CONTRACT_MISSING'):
        reports.validate_compilation_result(metadata)
