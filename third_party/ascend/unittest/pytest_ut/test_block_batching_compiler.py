# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Source admission, lowering contracts and frontend/native IR invariants; CPU-only."""
import json
import tempfile
import unittest
from pathlib import Path
import pytest
from copy import deepcopy
from triton._C.libtriton import ascend, ir
from triton.backends.ascend.block_batching_report import vv_computation_refusal
from block_batching_test_utils import parse, pointwise, tiled_scan_ir, reduction_ir, report_module as reports, assign_npu  # noqa: F401 - pytest fixtures
from types import SimpleNamespace
from triton.backends.ascend import block_batching_report as lowering_reports

pytestmark = pytest.mark.backend('native')


@pytest.mark.parametrize('factor,axis,cv,reason', [
    (True, 0, False, 'must be integers'),
    (2, False, False, 'must be integers'),
    (2, 1 << 32, False, 'invalid block batching factor or axis'),
    (0, -1, False, 'invalid block batching factor or axis'),
    (2, 0, 1, 'cv must be bool'),
])
def test_native_batch_request_validation(tmp_path, factor, axis, cv, reason):
    module = parse(tmp_path, pointwise(0))
    before = str(module)
    ttir = ascend.passes.ttir
    for call in (ttir.analyze_block_batching, ttir.rewrite_block_batching):
        with pytest.raises(ValueError, match=reason):
            call(module, factor, axis, cv=cv)
        assert str(module) == before


@pytest.mark.parametrize('options,reason', [
    (dict(cv_batch_matmul=1), 'must be bool or None'),
    (dict(cv_batch_matmul=None), 'requires CV opt-in'),
    (dict(layout_policy='unknown'), 'invalid block batching layout policy'),
])
def test_native_rewrite_request_validation(tmp_path, options, reason):
    module = parse(tmp_path, pointwise(0))
    before = str(module)
    with pytest.raises(ValueError, match=reason):
        ascend.passes.ttir.rewrite_block_batching(module, 2, 0, **options)
    assert str(module) == before


def test_native_request_only_outcomes_preserve_input(tmp_path):
    ttir = ascend.passes.ttir
    module = parse(tmp_path, 'module {}')
    before = str(module)
    for call in (ttir.analyze_block_batching, ttir.rewrite_block_batching):
        assert call(module, 1, 0)['compile_status'] == 'DISABLED'
    assert ttir.analyze_block_batching(module, 65, 0)['reason'] == 'EXPECTED_SINGLE_PUBLIC_ENTRY'
    assert ttir.rewrite_block_batching(module, 65, 0)['reason'] == 'FACTOR_EXCEEDS_LANE_CAPACITY'
    assert ttir.rewrite_block_batching(module, 3, 0, cv=True)['reason'] == 'CV_FACTOR_REQUIRES_POWER_OF_TWO'
    assert str(module) == before


# Normalized computation domains


def _check_batch_mapping(module, *, preserve=False):
    text = str(module)
    assert text.count('hacc.block_mapping_owner = "block_batching"') == 2
    assert ('hacc.program_grid_transforms' in text) == (not preserve)
    assert ('__hacc_original_grid_x' in text) == (not preserve)


def _shared_accumulator_ir(direction, initializer):
    path = Path(__file__).parents[1] / 'Conversion/General/BlockBatching/cv.mlir'
    section = 'n' if direction == 'n' else 'm'
    source = path.read_text().split(f'//--- cv-spatial-{section}.mlir\n')[1].split('//---')[0]
    source = source.replace('%limit: i32)', '%limit: i32, %init: !tt.ptr<f32>)')
    if direction == 'batch':
        source = source.replace('%bp = tt.addptr %yp, %boff', '%bp = tt.addptr %yp, %coff')
    if initializer == 'zero':
        return source
    if initializer == 'same_operand':
        # The unchanged matrix input and the widened accumulator share one SSA value.
        inputs = '%a, %zero, %zero' if direction == 'm' else '%zero, %b, %zero'
        return source.replace('%a, %b, %zero', inputs)
    if initializer == 'constant':
        setup = '%initial = arith.constant dense<1.25> : tensor<4x4xf32>'
    elif initializer == 'scalar':
        setup = '''%loaded = tt.load %init : !tt.ptr<f32>
    %initial = tt.splat %loaded : f32 -> tensor<4x4xf32>'''
    elif initializer == 'matrix':
        pointer = '%ap' if direction == 'n' else '%bp'
        setup = f'%initial = tt.load {pointer} : tensor<4x4x!tt.ptr<f32>>'
    else:
        axis, shape = (0, '1x4') if initializer == 'column' else (1, '4x1')
        setup = f'''%ip = tt.splat %init : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %ix = tt.addptr %ip, %range : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %loaded = tt.load %ix : tensor<4x!tt.ptr<f32>>
    %expanded = tt.expand_dims %loaded {{axis = {axis} : i32}} : tensor<4xf32> -> tensor<{shape}xf32>
    %initial = tt.broadcast %expanded : tensor<{shape}xf32> -> tensor<4x4xf32>'''
    return source.replace('    %dot =', f'    {setup}\n    %dot =').replace('%a, %b, %zero,', '%a, %b, %initial,')


@pytest.mark.parametrize('factor', [2, 4])
@pytest.mark.parametrize('direction,initializer', [('m', 'constant'), ('m', 'scalar'), ('m', 'column'),
                                                   ('n', 'constant'), ('n', 'scalar'), ('n', 'row'),
                                                   ('m', 'same_operand'), ('n', 'same_operand')])
def test_spatial_widens_shared_accumulator(tmp_path, factor, direction, initializer):
    module = parse(tmp_path, _shared_accumulator_ir(direction, initializer))
    report = dict(ascend.passes.ttir.rewrite_block_batching(module, factor, 0, 'semantic_only', True, None))
    assert report['compile_status'] == 'REWRITTEN', report
    assert report['cv_lowering'] == f'{direction}_concat_matmul'
    _check_batch_mapping(module)
    assert module.verify()
    dot, = [line for line in str(module).splitlines() if ' = tt.dot ' in line]
    a, b, c = ((f'{4 * factor}x4', '4x4', f'{4 * factor}x4') if direction == 'm' else
               ('4x4', f'4x{4 * factor}', f'4x{4 * factor}'))
    assert f'tensor<{a}xf32> * tensor<{b}xf32> -> tensor<{c}xf32>' in dot


@pytest.mark.parametrize('direction,initializer,reason', [
    ('m', 'matrix', 'CV_SPATIAL_UNIFORM_VALUE_NOT_PROVEN'),
    ('m', 'row', 'CV_SPATIAL_UNIFORM_VALUE_NOT_PROVEN'),
    ('n', 'column', 'CV_SPATIAL_UNIFORM_VALUE_NOT_PROVEN'),
    ('n', 'matrix', 'CV_SPATIAL_UNIFORM_VALUE_NOT_PROVEN'),
    ('batch', 'constant', 'CV_SHARED_ACCUMULATOR_NOT_VALIDATED'),
    ('batch', 'scalar', 'CV_SHARED_ACCUMULATOR_NOT_VALIDATED'),
])
def test_shared_accumulator_keeps_unproven_paths_rejected(tmp_path, direction, initializer, reason):
    module = parse(tmp_path, _shared_accumulator_ir(direction, initializer))
    before = str(module)
    report = dict(ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'semantic_only', True, None))
    assert report['compile_status'] == 'REJECTED', report
    assert report['reason'] == reason, report
    assert str(module) == before


@pytest.mark.parametrize('old,new,reason', [
    ('tt.dot %a,', 'tt.dot %zero,', 'CV_SPATIAL_DOT_AXIS_NOT_PROVEN'),
    ('tt.store %cp,', 'tt.store %bp,', 'CV_SPATIAL_STORE_NOT_CONCATENATED'),
])
def test_spatial_requires_an_inferred_dot_and_store_axis(tmp_path, old, new, reason):
    source = _shared_accumulator_ir('m', 'same_operand').replace(old, new)
    module = parse(tmp_path, source)
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'semantic_only', True, None)
    assert (report['compile_status'], report['reason']) == ('REJECTED', reason)
    assert str(module) == before


def test_default_batch_mma_keeps_control_flow_on_existing_lowering(tmp_path):
    path = Path(__file__).parents[1] / 'Conversion/General/BlockBatching/cv.mlir'
    source = path.read_text().split('//--- cv-batch-loop.mlir\n')[1]
    module = parse(tmp_path, source)
    report = dict(ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'semantic_only', True, None))
    assert report['compile_status'] == 'REWRITTEN', report
    assert report['cv_lowering'] == 'static_uniform_control_lanes_v1'
    _check_batch_mapping(module)
    assert 'tt.cv_batch_full_mkn' not in str(module)


def test_prepared_batch_mma_resolves_default_only_after_target_proof():
    from triton.backends.ascend.compiler import _masked_batch_compile_options
    from triton.backends.ascend.block_batching_worker import BatchDecline

    report = dict(cv_lowering='rank3_masked_batch_v1', guard=dict(require_same_fractal_bounds=True))
    metadata = dict(target=SimpleNamespace(arch='Ascend950'), block_batching=report, enable_hivm_batch_matmul=None)
    assert _masked_batch_compile_options(metadata) == []
    assert metadata['enable_hivm_batch_matmul'] is True
    assert report['cv_memory_lowering'] == 'full_reduction_guard_v3'
    for arch in ('Ascend910_9391', 'Ascend910B4'):
        other = dict(metadata, target=SimpleNamespace(arch=arch), enable_hivm_batch_matmul=None)
        assert isinstance(_masked_batch_compile_options(other), BatchDecline)
        assert other['enable_hivm_batch_matmul'] is None
    baseline = dict(target=metadata['target'], enable_hivm_batch_matmul=None)
    assert _masked_batch_compile_options(baseline) == []
    assert baseline['enable_hivm_batch_matmul'] is None


def rewrite(tmp_path, text, factor=3, axis=0):
    module = parse(tmp_path, text)
    report = dict(ascend.passes.ttir.rewrite_block_batching(module, factor, axis))
    report['computation'] = json.loads(report['computation_json'])
    report['owner'] = 'block_batching'
    return module, report


@pytest.mark.parametrize('kind', ['sum', 'scan', 'reverse_scan'])
@pytest.mark.parametrize('factor', [2, 3, 8])
def test_original_aggregation_axis_is_not_batch_axis(tmp_path, kind, factor):
    module, report = rewrite(tmp_path, reduction_ir(kind), factor)
    assert report['compile_status'] == 'REWRITTEN', report
    assert vv_computation_refusal(report) is None
    aggregation, = report['computation']['aggregations']
    assert aggregation['original_shape'] == [4]
    assert aggregation['effective_shape'] == [4]
    assert aggregation['original_axis'] == 0
    assert aggregation['lifted_axis'] == 1
    assert aggregation['effective_axis'] == 0
    assert aggregation['axis_extent'] == 4
    assert 'axis = 1 : i32' in str(module)


@pytest.mark.parametrize('shape,axis', [('1x4', 1), ('4x1', 0)])
def test_equivalent_scan_shapes_have_same_effective_domain(tmp_path, shape, axis):
    text = tiled_scan_ir().replace('4x4xf32', f'{shape}xf32').replace('axis = 0', f'axis = {axis}')
    _, report = rewrite(tmp_path, text, axis=1)
    assert report['compile_status'] == 'REWRITTEN', report
    assert vv_computation_refusal(report) is None
    aggregation, = report['computation']['aggregations']
    assert aggregation['effective_shape'] == [4]
    assert aggregation['effective_axis'] == 0
    assert aggregation['domain'] == 'independent_row_scan'


def test_unsupported_scan_preserves_structural_reason_without_mutation(tmp_path):
    source = tiled_scan_ir()
    module = parse(tmp_path, source)
    before = str(module)
    report = dict(ascend.passes.ttir.rewrite_block_batching(module, 3, 1))
    assert report['reason'] == 'VV_SCAN_DOMAIN_NOT_SUPPORTED'
    aggregation, = json.loads(report['computation_json'])['aggregations']
    assert aggregation['effective_shape'] == [4, 4]
    assert aggregation['domain'] == 'unsupported_multidimensional_scan'
    assert str(module) == before


@pytest.mark.parametrize('mutation', ['missing', 'axis', 'domain', 'count'])
def test_incomplete_or_inconsistent_domain_cannot_pass_as_pointwise(tmp_path, mutation):
    _, report = rewrite(tmp_path, reduction_ir('sum'))
    report = deepcopy(report)
    if mutation == 'missing':
        report.pop('computation')
    elif mutation == 'axis':
        report['computation']['aggregations'][0]['lifted_axis'] = 0
    elif mutation == 'domain':
        report['computation']['aggregations'][0]['domain'] = 'unknown'
    else:
        report['computation']['aggregations'] = []
    assert vv_computation_refusal(report) == 'VV_COMPUTATION_DOMAIN_NOT_PROVEN'


def test_pointwise_contract_does_not_require_aggregation(tmp_path):
    _, report = rewrite(tmp_path, pointwise(0))
    assert report['compile_status'] == 'REWRITTEN'
    assert report['computation']['aggregations'] == []
    assert vv_computation_refusal(report) is None


@pytest.mark.parametrize('policy,expected_axis', [('auto', 0), ('semantic_only', 1)])
@pytest.mark.parametrize('inside', [False, True])
@pytest.mark.parametrize('kind', ['reduce', 'scan', 'reverse_scan'])
@pytest.mark.parametrize('factor', [3, 6])
def test_actual_aggregation_mapping_for_both_schedules(tmp_path, policy, expected_axis, inside, kind, factor):
    from block_batching_test_utils import recurrent_ir
    scan = kind != 'reduce'
    op = 'scan' if scan else 'reduce'
    source = '%v' if inside else '%sum'
    result_type = 'tensor<4xf32>' if scan else 'f32'
    reverse = ', reverse = ' + ('true' if kind == 'reverse_scan' else 'false') if scan else ''
    aggregation = f'''    %aggregation = "tt.{op}"({source}) <{{axis = 0 : i32{reverse}}}> ({{
      ^bb0(%a: f32, %b: f32):
        %s = arith.addf %a, %b : f32
        tt.{op}.return %s : f32
    }}) : (tensor<4xf32>) -> {result_type}
'''
    output = '%aggregation'
    if not scan:
        aggregation += '    %repeated = tt.splat %aggregation : f32 -> tensor<4xf32>\n'
        output = '%repeated'
    text = recurrent_ir()
    if inside:
        text = text.replace('      %next = arith.addf %acc, %v',
                            aggregation + f'      %next = arith.addf %acc, {output}')
    else:
        text = text.replace('    tt.store %op, %sum', aggregation + f'    tt.store %op, {output}')
    module = parse(tmp_path, text)
    report = dict(ascend.passes.ttir.rewrite_block_batching(module, factor, 0, policy))
    assert report['compile_status'] == 'REWRITTEN', report
    report['owner'] = 'block_batching'
    report['computation'] = json.loads(report['computation_json'])
    assert vv_computation_refusal(report) is None
    record, = report['computation']['aggregations']
    targets = record['mapped_operations']
    assert record['loop_depth'] == int(inside)
    assert record['conditional_depth'] == 0
    assert record['direct_input_aggregations'] == [None]
    assert [t['id'] for t in targets] == list(range(len(targets)))
    assert record['lifted_axis'] == expected_axis
    assert all(t['axis'] == expected_axis for t in targets)
    assert all(t['shape'] == ([4] if policy == 'auto' else [factor, 4]) for t in targets)
    assert len(targets) == (factor + 1 if inside and policy == 'auto' else 1)
    assert '__vv_aggregation_id' not in str(module)
    assert module.verify()


def test_cyclic_uniform_yield_preserves_inactive_lanes(tmp_path):
    from block_batching_test_utils import recurrent_ir
    text = recurrent_ir().replace('%next = arith.addf %acc, %v : tensor<4xf32>',
                                  '%next = arith.constant dense<1.0> : tensor<4xf32>')
    module = parse(tmp_path, text)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'semantic_only')
    assert report['compile_status'] == 'REWRITTEN', report
    assert module.verify()
    loop = str(module).split('scf.for ', 1)[1].split('scf.yield ', 1)[0]
    assert 'arith.ceildivsi' in loop
    assert any('arith.select' in line and 'tensor<2x4xf32>' in line for line in loop.splitlines())


@pytest.mark.parametrize('field,value', [('axis', 0), ('shape', [4]), ('shape', [3, 4.0]),
                                         ('batch_prefix', False), ('id', 99)])
def test_generated_mapping_tampering_is_rejected(tmp_path, field, value):
    _, report = rewrite(tmp_path, reduction_ir('sum'))
    report['computation']['aggregations'][0]['mapped_operations'][0][field] = value
    assert vv_computation_refusal(report) == 'VV_COMPUTATION_DOMAIN_NOT_PROVEN'


@pytest.mark.parametrize('field,value', [('version', 1), ('version', 2.0), ('schedule', 'sequential_iterations'),
                                         ('stage', 'device_ir')])
def test_mapping_stage_and_schedule_cannot_be_substituted(tmp_path, field, value):
    _, report = rewrite(tmp_path, reduction_ir('sum'))
    report['computation'][field] = value
    assert vv_computation_refusal(report) == 'VV_COMPUTATION_DOMAIN_NOT_PROVEN'


@pytest.mark.parametrize('change', [dict(owner='none'), dict(lane_width=1), dict(cv_mode='independent_batch_v1')])
def test_domain_policy_does_not_change_other_owners(change):
    report = dict(owner='block_batching', cv_mode='disabled', lane_width=3)
    report.update(change)
    assert vv_computation_refusal(report) is None


def tile_reduction_ir(form):
    import re
    source = re.sub(r'%r\b', '%row_offset', tiled_scan_ir()).replace('%column', '%column_pid')
    begin, end = source.index('    %out ='), source.index('    tt.store')

    def reduce(name, value, shape, axis, result):
        return f'''    %{name} = "tt.reduce"(%{value}) <{{axis = {axis} : i32}}> ({{
          ^bb0(%a: f32, %b: f32):
            %s = arith.addf %a, %b : f32
            tt.reduce.return %s : f32
        }}) : (tensor<{shape}xf32>) -> {result}
'''

    body = reduce('r', 'v', '4x4', 1, 'tensor<4xf32>')
    value = 'r'
    if form == 'elementwise':
        body += '    %r2 = arith.addf %r, %r : tensor<4xf32>\n'
        value = 'r2'
    elif form in ('loop', 'loop_row'):
        body += '''    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %r2 = scf.for %i = %zero to %n step %one iter_args(%acc = %r) -> (tensor<4xf32>) : i32 {
      %next = arith.addf %acc, %r : tensor<4xf32>
      scf.yield %next : tensor<4xf32>
    }
'''
        value = 'r2'
    elif form == 'branch':
        body += '''    %cond = arith.cmpi slt, %row, %n : i32
    %r2 = scf.if %cond -> (tensor<4xf32>) {
      scf.yield %r : tensor<4xf32>
    } else {
      %next = arith.addf %r, %r : tensor<4xf32>
      scf.yield %next : tensor<4xf32>
    }
'''
        value = 'r2'
    if form in ('row', 'loop_row'):
        body += f'''    %expanded = tt.expand_dims %{value} {{axis = 1 : i32}} : tensor<4xf32> -> tensor<4x1xf32>
    %broadcast = tt.broadcast %expanded : tensor<4x1xf32> -> tensor<4x4xf32>
    %biased = arith.addf %v, %broadcast : tensor<4x4xf32>
'''
        body += reduce('again', 'biased', '4x4', 1, 'tensor<4xf32>')
        body += '''    %e = tt.expand_dims %again {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
    %out = tt.broadcast %e : tensor<4x1xf32> -> tensor<4x4xf32>
'''
    elif form in ('singleton', 'transpose'):
        if form == 'singleton':
            body += '    %e = tt.reshape %r : tensor<4xf32> -> tensor<1x4xf32>\n'
        else:
            body += '''    %column = tt.expand_dims %r {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
    %e = tt.trans %column {order = array<i32: 1, 0>} : tensor<4x1xf32> -> tensor<1x4xf32>
'''
        body += reduce('last', 'e', '1x4', 1, 'tensor<1xf32>')
        body += '''    %e2 = tt.expand_dims %last {axis = 1 : i32} : tensor<1xf32> -> tensor<1x1xf32>
    %out = tt.broadcast %e2 : tensor<1x1xf32> -> tensor<4x4xf32>
'''
    else:
        body += reduce('last', value, '4', 0, 'f32')
        body += '    %out = tt.splat %last : f32 -> tensor<4x4xf32>\n'
    return source[:begin] + body + source[end:]


@pytest.mark.parametrize('form', ['direct', 'elementwise', 'singleton', 'transpose', 'loop', 'branch'])
@pytest.mark.parametrize('factor', [2, 3, 8])
def test_multiaxis_tile_reduction_is_not_admitted_as_independent_rows(tmp_path, form, factor):
    module = parse(tmp_path, tile_reduction_ir(form))
    before = str(module)
    report = dict(ascend.passes.ttir.rewrite_block_batching(module, factor, 1))
    assert report['reason'] == 'VV_MULTI_AXIS_REDUCTION_NOT_SUPPORTED', report
    assert report['operation'] == 'tt.reduce'
    computation = json.loads(report['computation_json'])
    assert computation['version'] == 1
    first, last = computation['aggregations']
    assert [first['id'], last['id']] == [0, 1]
    assert last['direct_input_aggregations'] == ([0] if form == 'direct' else [None])
    assert str(module) == before


@pytest.mark.parametrize('form', ['row', 'loop_row'])
@pytest.mark.parametrize('factor', [2, 3])
def test_repeated_row_reduction_preserves_domain_even_through_loop(tmp_path, form, factor):
    module, report = rewrite(tmp_path, tile_reduction_ir(form), factor, 1)
    assert report['compile_status'] == 'REWRITTEN', report
    assert vv_computation_refusal(report) is None
    assert module.verify()


@pytest.mark.parametrize('second,swap,upper,slot,rejected', [
    ('%seed', False, '%n', 1, False),
    ('%seed', False, '%n', 0, True),
    ('%r', False, '%n', 1, True),
    ('%seed', True, '%n', 1, True),
    ('%seed', True, '%zero', 1, True),
    ('%seed', True, '%one', 1, True),
])
def test_vv_row_domain_through_nested_if_for(tmp_path, second, swap, upper, slot, rejected):
    # Only %r carries row coordinates. Both branches and the backedge are
    # considered even for a statically empty or single-iteration loop.
    alternate = '%right, %left' if swap else '%left, %right'
    pair = 'tensor<4xf32>, tensor<4xf32>'
    loop = f"""    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %seed = arith.constant dense<1.0> : tensor<4xf32>
    %loop:2 = scf.for %i = %zero to {upper} step %one iter_args(%left = %r, %right = {second}) -> ({pair}) : i32 {{
      %cond = arith.cmpi eq, %i, %zero : i32
      %branch:2 = scf.if %cond -> ({pair}) {{
        scf.yield %left, %right : {pair}
      }} else {{
        scf.yield {alternate} : {pair}
      }}
      scf.yield %branch#0, %branch#1 : {pair}
    }}
"""
    source = tile_reduction_ir('direct').replace('    %last = "tt.reduce"(%r)',
                                                 loop + f'    %last = "tt.reduce"(%loop#{slot})')
    module = parse(tmp_path, source)
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 3, 1, 'semantic_only')
    if rejected:
        assert report['compile_status'] == 'REJECTED', report
        assert report['reason'] == 'VV_MULTI_AXIS_REDUCTION_NOT_SUPPORTED', report
        assert report['operation'] == 'tt.reduce'
        assert str(module) == before
    else:
        assert report['compile_status'] == 'REWRITTEN', report
        first, last = json.loads(report['computation_json'])['aggregations']
        assert (first['lifted_axis'], last['lifted_axis']) == (2, 0)
        assert module.verify()


@pytest.mark.parametrize('terminal', [False, True])
@pytest.mark.parametrize('capture', ['%g', '%p'])
def test_vv_scan_combiner_capture(tmp_path, terminal, capture):
    source = reduction_ir('tuple_scan')
    if terminal:
        source = source.replace('tt.scan.return %value, %which', f'tt.scan.return %value, {capture}')
    else:
        source = source.replace('arith.addi %lhs_index, %rhs_index', f'arith.addi {capture}, {capture}')
    module = parse(tmp_path, source)
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 3, 0, 'semantic_only')
    if capture == '%p':
        assert report['compile_status'] == 'REJECTED', report
        assert report['reason'] == 'UNSUPPORTED_REGION_CAPTURE', report
        assert report['operation'] == 'tt.scan'
        assert str(module) == before
    else:
        assert report['compile_status'] == 'REWRITTEN', report
        assert 'tt.get_num_programs' not in str(module)
        assert module.verify()


def test_vv_tuple_reduce_rejects_external_return(tmp_path):
    module = parse(tmp_path, reduction_ir('maxnum_capture'))
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 3, 0, 'semantic_only')
    assert report['compile_status'] == 'REJECTED', report
    assert report['reason'] == 'UNSUPPORTED_REDUCTION_RETURN_CAPTURE', report
    assert (report['operation'], report['context']) == ('tt.reduce.return', 'ReduceCombiner')
    assert str(module) == before


def test_singleton_source_tile_does_not_become_a_multiaxis_refusal(tmp_path):
    source = tile_reduction_ir('direct').replace('4x4xf32', '1x4xf32').replace('tensor<4xf32>', 'tensor<1xf32>')
    module, report = rewrite(tmp_path, source, 3, 1)
    assert report['compile_status'] == 'REWRITTEN', report
    assert vv_computation_refusal(report) is None
    assert module.verify()


@pytest.mark.parametrize('split', ['1x4x1', '2x2x1'])
def test_row_dimensions_require_matching_nonunit_extents(tmp_path, split):
    source = tile_reduction_ir('singleton').replace(
        '%e = tt.reshape %r : tensor<4xf32> -> tensor<1x4xf32>',
        f"""%tmp = tt.reshape %r : tensor<4xf32> -> tensor<{split}xf32>
    %e = tt.reshape %tmp : tensor<{split}xf32> -> tensor<1x4xf32>""")
    module = parse(tmp_path, source)
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 3, 1)
    expected = 'VV_MULTI_AXIS_REDUCTION_NOT_SUPPORTED' if split == '1x4x1' else 'VV_AGGREGATION_DOMAIN_NOT_PROVEN'
    assert report['reason'] == expected, report
    assert str(module) == before


def test_unproven_flattened_row_coordinates_cannot_enter_next_reduction(tmp_path):
    source = tile_reduction_ir('singleton').replace(
        '%e = tt.reshape %r : tensor<4xf32> -> tensor<1x4xf32>',
        '''%column = tt.expand_dims %r {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
    %matrix = tt.broadcast %column : tensor<4x1xf32> -> tensor<4x4xf32>
    %e = tt.reshape %matrix : tensor<4x4xf32> -> tensor<1x16xf32>''').replace(
            '}) : (tensor<1x4xf32>) -> tensor<1xf32>', '}) : (tensor<1x16xf32>) -> tensor<1xf32>')
    module = parse(tmp_path, source)
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 3, 1)
    assert report['reason'] == 'VV_AGGREGATION_DOMAIN_NOT_PROVEN', report
    assert str(module) == before


@pytest.mark.parametrize('marker', ['__vv_effect_id', '__vv_aggregation_id'])
def test_source_cannot_supply_private_vv_provenance(tmp_path, marker):
    from block_batching_test_utils import constant_recurrence
    source = constant_recurrence(0, 8, 1, 32).replace('tt.load %xp :', 'tt.load %xp {' + marker + ' = 0 : i64} :')
    module = parse(tmp_path, source)
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 3, 0)
    assert report['compile_status'] == 'REJECTED', report
    assert str(module) == before


@pytest.mark.parametrize('policy', ['auto', 'semantic_only'])
def test_shared_vv_geometry_keeps_each_pointer_and_symbolic_stride(tmp_path, policy):
    # Three accesses cross the inline result capacity. Both loads and the store
    # have the same symbolic offset, but different roots and effect identities.
    source = pointwise(0).replace('%n: i32)', '%n: i32, %z: !tt.ptr<f32>, %s: i32)')
    source = source.replace(', %idx : tensor<4x!tt.ptr<f32>>', ', %offset : tensor<4x!tt.ptr<f32>>')
    source = source.replace('    %xp =', '''    %pitch = tt.splat %s : i32 -> tensor<4xi32>
    %offset = arith.muli %idx, %pitch : tensor<4xi32>
    %zp = tt.splat %z : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %za = tt.addptr %zp, %offset : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %xp =''')
    source = source.replace('    %result = arith.addf %v, %gv',
                            '''    %w = tt.load %za, %mask, %zero : tensor<4x!tt.ptr<f32>>
    %sum = arith.addf %v, %w : tensor<4xf32>
    %result = arith.addf %sum, %gv''')
    module = parse(tmp_path, source)
    report = ascend.passes.ttir.rewrite_block_batching(module, 3, 0, policy)
    assert report['compile_status'] == 'REWRITTEN', report
    assert module.verify()
    guard = json.loads(report['guard_json'])
    rows = json.loads(report['layout_json'])['accesses']
    stride = ['extsi', 64, ['arg', 4, 32], 32]
    assert [a['root'] for a in guard['accesses']] == [0, 3, 1]
    assert [(a['access_id'], a['rewritten'], a['element_stride']) for a in rows] == [
        (i, policy == 'auto', stride) for i in range(3)
    ]
    checks = guard.get('layout_checks', [])
    assert [(c['access_id'], c['root'], c['positive']) for c in checks] == (
        [(0, 0, [stride]), (1, 3, [stride]), (2, 1, [stride])] if policy == 'auto' else [])
    if checks:
        assert checks[0]['checks'] == checks[1]['checks'] == checks[2]['checks']
        assert checks[0]['pointer_checks'] == checks[1]['pointer_checks'] == checks[2]['pointer_checks']


@pytest.mark.parametrize('semantic_only', [False, True])
@pytest.mark.parametrize('factor', [3, 6])
def test_finalized_vv_effect_markers_never_escape_sandbox(tmp_path, semantic_only, factor):
    from block_batching_test_utils import constant_recurrence
    module = parse(tmp_path, constant_recurrence(0, 14, 1, 32))
    report = ascend.passes.ttir.rewrite_block_batching(module, factor, 0, "semantic_only" if semantic_only else "auto")
    assert report['compile_status'] == 'REWRITTEN', report
    assert (report['vv_lowering'] == 'sequential_iterations_v1') == (not semantic_only)
    if not semantic_only:
        assert json.loads(report['layout_json']) == dict(accesses=[], planner_version=3)
    _check_batch_mapping(module, preserve=not semantic_only)
    assert '__vv_effect_id' not in str(module)
    assert '__vv_aggregation_id' not in str(module)
    assert module.verify()


# Independent-row admission


def report():
    return dict(
        owner="block_batching", cv_mode="disabled", lane_width=2,
        operations={"tt.load": 1, "tt.store": 1, "math.exp": 1}, layout=dict(accesses=[
            dict(action="Keep", rewritten=False, mask_class="independent_axes", original_shape=[4096]) for _ in range(2)
        ]))


@pytest.mark.parametrize("operation", ["math.exp", "arith.mulf", "arith.addf"])
@pytest.mark.parametrize("width", [64, 1024, 4096, 8192])
def test_independent_row_pointwise_requires_a_memory_view(operation, width):
    value = report()
    value["operations"] = {"tt.load": 1, "tt.store": 1, operation: 1}
    for access in value["layout"]["accesses"]:
        access["original_shape"] = [width]
    before = deepcopy(value)
    assert reports.vv_layout_refusal(value) == "VV_POINTWISE_MEMORY_VIEW_REQUIRED"
    assert value == before


@pytest.mark.parametrize("shape", [[], [64], [4096]])
@pytest.mark.parametrize("width", [128, 8192])
def test_shared_parameters_do_not_form_an_independent_row_memory_view(shape, width):
    value = report()
    for access in value["layout"]["accesses"]:
        access["original_shape"] = [width]
    value["layout"]["accesses"].append(dict(action="Keep", rewritten=False, mask_class="shared", original_shape=shape))
    before = deepcopy(value)
    assert reports.vv_layout_refusal(value) == "VV_POINTWISE_MEMORY_VIEW_REQUIRED"
    assert value == before


@pytest.mark.parametrize('operation', ['arith.addf', 'tt.reduce', 'tt.scan'])
def test_unsupported_symbolic_bridge_requires_complete_fallback(operation):
    value = report()
    value['operations'][operation] = 1
    value['layout']['accesses'][0].update(original_shape=[10, 4, 4], symbolic_stride=True, mask_class='linear_prefix',
                                          reason='SYMBOLIC_LAYOUT_BRIDGE_UNSUPPORTED')
    before = deepcopy(value)
    assert reports.vv_layout_refusal(value) == 'VV_SYMBOLIC_LAYOUT_NOT_PROVEN'
    assert value == before
    value['layout']['accesses'][0].update(action='MemoryView', rewritten=True, reason='PROVEN_SYMBOLIC_STRIDE_CHAIN')
    assert reports.vv_layout_refusal(value) is None
    value['layout']['accesses'][0]['reason'] = 'SYMBOLIC_LAYOUT_BRIDGE_UNSUPPORTED'
    value['cv_mode'] = 'spatial_concat_v1'
    assert reports.vv_layout_refusal(value) is None


@pytest.mark.parametrize("kind", [
    "baseline", "no_owner", "cv", "reduction", "scan", "dot", "loop", "if", "shared_only", "shared_high_rank", "view",
    "higher_rank", "empty", "scalar", "unknown_mask"
])
def test_other_structures_keep_their_existing_admission(kind):
    value = report()
    if kind == "baseline":
        value["lane_width"] = 1
    elif kind == "no_owner":
        value["owner"] = "none"
    elif kind == "cv":
        value["cv_mode"] = "independent_batch_v1"
    elif kind in ("reduction", "scan", "dot", "loop", "if"):
        value["operations"][dict(reduction="tt.reduce", scan="tt.scan", dot="tt.dot", loop="scf.for",
                                 **{"if": "scf.if"})[kind]] = 1
    elif kind == "shared_only":
        for access in value["layout"]["accesses"]:
            access["mask_class"] = "shared"
    elif kind == "shared_high_rank":
        value["layout"]["accesses"].append(
            dict(action="Keep", rewritten=False, mask_class="shared", original_shape=[32, 128]))
    elif kind == "view":
        value["layout"]["accesses"][0].update(action="MemoryView", rewritten=True, mask_class="linear_prefix")
    elif kind == "higher_rank":
        value["layout"]["accesses"][0]["original_shape"] = [32, 128]
    elif kind == "empty":
        value["layout"]["accesses"] = []
    elif kind == "scalar":
        value["layout"]["accesses"][0]["original_shape"] = []
    elif kind == "unknown_mask":
        value["layout"]["accesses"][0]["mask_class"] = "unknown"
    assert reports.vv_layout_refusal(value) is None


@pytest.mark.parametrize('shape', [[1, 256], [256, 1], [1, 256, 1]])
def test_singleton_dimensions_preserve_independent_row_decision(shape):
    value = report()
    for access in value['layout']['accesses']:
        access['original_shape'] = shape
    assert reports.vv_layout_refusal(value) == 'VV_POINTWISE_MEMORY_VIEW_REQUIRED'


@pytest.mark.parametrize('op', ['scf.if', 'scf.for'])
def test_value_only_control_flow_keeps_memory_view_requirement(op):
    value = report()
    value['operations'][op] = 1
    for access in value['layout']['accesses']:
        access['control_flow_independent'] = True
    assert reports.vv_layout_refusal(value) == 'VV_POINTWISE_MEMORY_VIEW_REQUIRED'
    value['layout']['accesses'][0]['control_flow_independent'] = False
    assert reports.vv_layout_refusal(value) is None


def structured_rows():
    value = report()
    for access in value['layout']['accesses']:
        access.update(reason='ALREADY_STRUCTURED', control_flow_independent=True, proof_scope='existing_guard_no_wrap')
    return value


@pytest.mark.parametrize('shape', [[128], [1, 128], [128, 1], [1]])
def test_proved_top_level_rows_reach_backend_memory_validation(shape):
    value = structured_rows()
    for access in value['layout']['accesses']:
        access['original_shape'] = shape
    before = deepcopy(value)
    assert reports.vv_layout_refusal(value) is None
    # Source layout evidence cannot replace backend memory validation.
    assert reports.vv_memory_lowering_refusal(value) == 'VV_MEMORY_LOWERING_NOT_PROVEN'
    assert value == before


@pytest.mark.parametrize('field,bad', [('reason', 'UNKNOWN'),
                                       ('control_flow_independent', False), ('proof_scope', None),
                                       ('requires_layout_guard', True), ('symbolic_layout', True)])
def test_partial_row_evidence_retains_structural_refusal(field, bad):
    value = structured_rows()
    value['layout']['accesses'][0][field] = bad
    assert reports.vv_layout_refusal(value) == 'VV_POINTWISE_MEMORY_VIEW_REQUIRED'


@pytest.mark.parametrize('operation', ['scf.for', 'scf.if'])
def test_row_exception_does_not_admit_control_flow(operation):
    value = structured_rows()
    value['operations'][operation] = 1
    assert reports.vv_layout_refusal(value) == 'VV_POINTWISE_MEMORY_VIEW_REQUIRED'


def test_row_exception_does_not_admit_shared_parameters_or_indirect_memory():
    value = structured_rows()
    value['layout']['accesses'][0].update(reason='SHARED_ACCESS', mask_class='shared')
    assert reports.vv_layout_refusal(value) == 'VV_POINTWISE_MEMORY_VIEW_REQUIRED'
    value = structured_rows()
    value['layout']['lowering_observation'] = dict(stage='ttadapter', scope='module', indirect_load_ops=1,
                                                   indirect_store_ops=0)
    assert reports.vv_memory_lowering_refusal(value) == 'VV_INDIRECT_MEMORY_NOT_SUPPORTED'


def metadata():
    return dict(
        block_batching_factor=2, target=SimpleNamespace(arch="Ascend950PR_9579"), mix_mode="aiv", parallel_mode="simd",
        block_batching=dict(owner="block_batching", cv_mode="disabled",
                            memory_lowering=dict(dynamic_contiguous_copy=True)))


@pytest.mark.parametrize("change",
                         ["none", "baseline", "no_report", "wrong_owner", "cv", "no_copy", "arch", "mix", "simt"])
def test_compile_policy_is_candidate_only(change):
    value = metadata()
    if change == "baseline":
        value["block_batching_factor"] = 1
    if change == "no_report":
        del value["block_batching"]
    if change == "wrong_owner":
        value["block_batching"]["owner"] = "legacy"
    if change == "cv":
        value["block_batching"]["cv_mode"] = "batch"
    if change == "no_copy":
        value["block_batching"]["memory_lowering"]["dynamic_contiguous_copy"] = False
    if change == "arch":
        value["target"].arch = "Ascend910B4"
    if change == "mix":
        value["mix_mode"] = "mix"
    if change == "simt":
        value["parallel_mode"] = "simt"
    calls = []

    def supported(path):
        calls.append(path)
        return True

    options = reports.memory_compile_options(value, "/compiler", supported)
    assert options == (["--enable-lib-call-no-inline=false"] if change == "none" else [])
    assert calls == (["/compiler"] if change == "none" else [])


def test_unsupported_compiler_keeps_candidate_policy_default():
    value = metadata()
    assert reports.memory_compile_options(value, "/compiler", lambda _: False) == []
    assert value["block_batching_factor"] == 2
    assert value["block_batching"]["memory_lowering"]["libcall_inlining"] is False


@pytest.mark.parametrize(
    'change', ['none', 'missing_proof', 'indirect', 'missing_observation', 'no_copy', 'cv', 'baseline', 'unsupported'])
def test_structured_row_inlining_requires_source_and_backend_evidence(change):
    value = metadata()
    report = value['block_batching']
    report['memory_lowering']['dynamic_contiguous_copy'] = False
    report['layout'] = dict(
        accesses=[
            dict(action='Keep', rewritten=False, original_shape=[128], reason='ALREADY_STRUCTURED',
                 control_flow_independent=True, proof_scope='existing_guard_no_wrap', mask_class='independent_axes')
        ], lowering_observation=dict(stage='ttadapter', scope='module', indirect_load_ops=0, indirect_store_ops=0,
                                     memref_copy_ops=1))
    if change == 'missing_proof':
        del report['layout']['accesses'][0]['proof_scope']
    if change == 'indirect':
        report['layout']['lowering_observation']['indirect_load_ops'] = 1
    if change == 'missing_observation':
        del report['layout']['lowering_observation']
    if change == 'no_copy':
        report['layout']['lowering_observation']['memref_copy_ops'] = 0
    if change == 'cv':
        report['cv_mode'] = 'spatial_concat_v1'
    if change == 'baseline':
        value['block_batching_factor'] = 1
    calls = []

    def supported(path):
        calls.append(path)
        return change != 'unsupported'

    options = reports.memory_compile_options(value, '/compiler', supported)
    assert options == (['--enable-lib-call-no-inline=false'] if change == 'none' else [])
    assert calls == (['/compiler'] if change in ('none', 'unsupported') else [])
    assert report['memory_lowering']['dynamic_contiguous_copy'] is False


# Lowered-memory evidence


def test_memory_observation_only_clears_owner_on_request(tmp_path):
    module, report = rewrite(tmp_path, pointwise(0))
    assert report['compile_status'] == 'REWRITTEN'
    ttir = ascend.passes.ttir
    before = str(module)
    observed = ttir.block_batching_memory_observation(module)
    dynamic, counts = observed
    assert dynamic is False
    assert counts == dict(indirect_load_ops=0, indirect_store_ops=0, memref_copy_ops=0, linalg_transpose_ops=0)
    assert not ttir.block_batching_has_dynamic_contiguous_copy(module)
    assert str(module) == before
    assert ttir.block_batching_memory_observation(module, clear_owner=True) == observed
    assert 'hacc.block_mapping_owner' not in str(module)
    assert 'hacc.batch_effect_order_verified' not in str(module)
    assert ttir.block_batching_memory_observation(module, clear_owner=True) is None
    assert ttir.block_batching_memory_observation(module) == observed
    assert not ttir.clear_block_batching_owner(module)


def lowered_report(operation, loads=0, stores=0):
    return dict(
        owner='block_batching', cv_mode='disabled', lane_width=2,
        operations={'tt.load': 1, 'tt.store': 1, operation: 1}, layout={
            'lowering_observation':
            dict(scope='module', stage='ttadapter', indirect_load_ops=loads, indirect_store_ops=stores,
                 memref_copy_ops=3)
        })


@pytest.mark.parametrize('operation', ['arith.mulf', 'tt.reduce', 'tt.scan'])
@pytest.mark.parametrize('loads,stores', [(1, 0), (0, 1), (2, 1)])
def test_unsupported_lowered_memory_cannot_bypass_admission(operation, loads, stores):
    report = lowered_report(operation, loads, stores)
    before = deepcopy(report)
    assert lowering_reports.vv_memory_lowering_refusal(report) == 'VV_INDIRECT_MEMORY_NOT_SUPPORTED'
    assert report == before


@pytest.mark.parametrize('operation', ['tt.reduce', 'tt.scan', 'scf.for', 'arith.mulf'])
def test_structured_memory_keeps_existing_compute_support(operation):
    report = lowered_report(operation)
    report['lane_scans_lowered'] = 2 if operation == 'tt.scan' else 0
    assert lowering_reports.vv_memory_lowering_refusal(report) is None


@pytest.mark.parametrize('change', [dict(owner='none'), dict(lane_width=1), dict(cv_mode='independent_batch_v1')])
def test_lowering_refusal_is_owned_by_vv_batching(change):
    report = lowered_report('tt.reduce', loads=1, stores=1)
    report.update(change)
    assert lowering_reports.vv_memory_lowering_refusal(report) is None


@pytest.mark.parametrize('observation', [
    None, {}, {'stage': 'ttadapter'}, {'stage': 'ttadapter', 'scope': 'module', 'indirect_load_ops': 0}, {
        'stage': 'ttadapter', 'scope': 'module', 'indirect_load_ops': -1, 'indirect_store_ops': 0
    }, {'stage': 'ttir', 'scope': 'module', 'indirect_load_ops': 0, 'indirect_store_ops': 0},
    {'stage': 'ttadapter', 'scope': 'module', 'indirect_load_ops': False, 'indirect_store_ops': 0}
])
def test_missing_lowering_proof_is_not_zero_indirect_memory(observation):
    report = lowered_report('tt.reduce')
    report['layout']['lowering_observation'] = observation
    assert lowering_reports.vv_memory_lowering_refusal(report) == 'VV_MEMORY_LOWERING_NOT_PROVEN'


# Frontend snapshots and native proof invariants


class TestFrontendSnapshot(unittest.TestCase):

    def test_frontend_snapshot_preserves_llvm_assume_properties(self):
        context = ir.context()
        ir.load_dialects(context)
        ascend.load_dialects(context)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'input.mlir'
            source.write_text('''module {
              tt.func @kernel(%cond: i1) {
                "llvm.intr.assume"(%cond) <{op_bundle_sizes = array<i32>}> : (i1) -> ()
                tt.return
              }
            }''')
            module = ir.parse_mlir_module(str(source), context)
            bytecode = ascend.serialize_block_input(module)
            self.assertTrue(bytecode.startswith(b'ML\xefR'))
            source.write_bytes(bytecode)
            restored = ir.parse_mlir_module(str(source), context)
            self.assertIn('llvm.intr.assume', str(restored))


@pytest.mark.parametrize('target', ['TestAscendBatchEffectProjection', 'TestAscendBatchAffineProfiles'])
def test_checked_batching_values_under_ubsan(tmp_path, target):
    import os
    from pathlib import Path
    import re
    import shutil
    import subprocess
    root = Path(__file__).resolve().parents[2]
    llvm = shutil.which('llvm-config')
    if os.getenv('LLVM_SYSPATH'):
        llvm = str(Path(os.environ['LLVM_SYSPATH']) / 'bin/llvm-config')
    if not llvm:
        for cache in (root.parents[1] / 'build').glob('*/CMakeCache.txt'):
            match = re.search(r'^LLVM_DIR:[^=]+=(.+)/lib/cmake/llvm$', cache.read_text(), re.M)
            if match:
                llvm = str(Path(match[1]) / 'bin/llvm-config')
                break
    compiler = os.getenv('CXX', 'g++')
    if not llvm or not Path(llvm).is_file() or not shutil.which(compiler):
        pytest.skip('owned-fact UBSan test needs a C++ compiler and LLVM development installation')
    llvm_dir = Path(subprocess.check_output([llvm, '--cmakedir'], text=True).strip())
    cmake = [
        'cmake', '-S',
        str(root / 'unittest/BlockBatching'), '-B',
        str(tmp_path), '-G', 'Ninja', f'-DCMAKE_CXX_COMPILER={compiler}', f'-DLLVM_DIR={llvm_dir}',
        f'-DMLIR_DIR={llvm_dir.parent / "mlir"}'
    ]
    subprocess.run(cmake, check=True)
    subprocess.run(['cmake', '--build', str(tmp_path), '--target', target, '--parallel', '4'], check=True)
    result = subprocess.run([str(tmp_path / target)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    if target == 'TestAscendBatchEffectProjection':
        assert 'owned effect projection regressions passed' in result.stdout
    assert not result.stderr


@pytest.mark.parametrize('status', ['unknown', 'unsupported', None])
def test_v3_symbolic_bridge_admission_is_independent_of_diagnostics(status):
    value = report()
    value['layout']['planner_version'] = 3
    for access in value['layout']['accesses']:
        access.update(reason='STRIDE_CHAIN_UNPROVEN', symbolic_bridge=status)
    assert reports.vv_layout_refusal(value) == 'VV_SYMBOLIC_LAYOUT_NOT_PROVEN'
    for access in value['layout']['accesses']:
        access.update(reason='SYMBOLIC_LAYOUT_BRIDGE_UNSUPPORTED', symbolic_bridge='proven', action='MemoryView')
    assert reports.vv_layout_refusal(value) is None


@pytest.mark.parametrize('factor', [2, 4])
def test_cv_static_clones_resolve_nested_program_queries(tmp_path, factor):
    path = Path(__file__).parents[1] / 'Conversion/General/BlockBatching/cv.mlir'
    source = path.read_text().split('//--- cv-batch-loop.mlir\n')[1]
    source = source.replace(
        '%bound = tt.splat %limit', """%inner_pid = tt.get_program_id x : i32
      %inner_grid = tt.get_num_programs y : i32
      %tail = arith.subi %inner_grid, %inner_pid : i32
      %bound = tt.splat %tail""")
    module = parse(tmp_path, source)
    report = ascend.passes.ttir.rewrite_block_batching(module, factor, 0, 'semantic_only', True, None)
    assert report['compile_status'] == 'REWRITTEN' and module.verify(), report
    assert report['cv_lowering'] == 'static_uniform_control_lanes_v1'
    assert str(module).count('tt.get_program_id') == 1 and 'tt.get_num_programs' not in str(module)
    pairs = []

    def collect(op):
        if op.get_name() == 'arith.subi':
            pairs.append((op.get_operand(0).id(), op.get_operand(1).id()))

    module.walk(collect)
    assert len(pairs) == factor and len({grid for grid, _ in pairs}) == 1
    assert len({pid for _, pid in pairs}) == factor


def _uniform_if(source):
    return source.replace(
        '    %dot =', """    %ny = tt.get_num_programs y : i32
    %ok = arith.cmpi sgt, %limit, %ny : i32
    scf.if %ok {
      %dot =""").replace('    tt.return', '    }\n    tt.return')


@pytest.mark.parametrize("factor", [2, 4])
@pytest.mark.parametrize("integer,control,lowering", [
    (False, False, "rank3_masked_batch_v1"),
    (False, True, "rank3_uniform_control_batch_v1"),
    (True, False, "static_integer_lanes_v1"),
    (True, True, "static_uniform_control_lanes_v1"),
])
def test_cv_contract_belongs_to_committed_lowering(tmp_path, factor, integer, control, lowering):
    source = _shared_accumulator_ir('batch', 'zero').replace('tt.store %cp, %dot, %mask', 'tt.store %cp, %dot')
    if integer:
        def typed(line):
            if 'tt.func public' in line or 'tt.dot ' in line:
                return line.replace('f32', 'i8', 2).replace('f32', 'i32')
            if line.strip().startswith(('%xp =', '%yp =', '%ap =', '%bp =', '%a =', '%b =')):
                return line.replace('f32', 'i8')
            return line.replace('f32', 'i32').replace('dense<0.0>', 'dense<0>')

        source = '\n'.join(map(typed, source.splitlines()))
    module = parse(tmp_path, _uniform_if(source) if control else source)
    report = ascend.passes.ttir.rewrite_block_batching(module, factor, 0, 'semantic_only', True, True)
    assert report['compile_status'] == 'REWRITTEN' and module.verify(), report
    assert report['cv_lowering'] == lowering and report['vv_lowering'] == 'disabled'
    guard = json.loads(report['guard_json'])
    assert ('cv_mask_contract' in guard) == (not integer)
    assert ('cv_integer_contract' in guard) == (integer and not control)
    assert ('cv_control_flow_contract' in guard) == control
    assert guard.get('cv_loop_fusion_rejection') == ('CV_INTEGER_BATCH_MATMUL_UNAVAILABLE'
                                                     if integer and control else None)
    if control:
        proof = guard['cv_control_flow_contract']
        assert proof['dot_rank'] == (2 if integer else 3)
        assert proof['for_count'] == report['operations']['scf.for'] == 0
        assert proof['if_count'] == report['operations']['scf.if'] == 1
    else:
        assert 'scf.for' not in report['operations'] and 'scf.if' not in report['operations']


@pytest.mark.parametrize("factor", [2, 4])
@pytest.mark.parametrize("initializer", ["matrix", "constant"])
def test_cv_spatial_control_commit_or_retry(tmp_path, factor, initializer):
    source = _shared_accumulator_ir('m', initializer)
    source = _uniform_if(source)
    module = parse(tmp_path, source)
    report = ascend.passes.ttir.rewrite_block_batching(module, factor, 0, 'semantic_only', True, True)
    assert report['compile_status'] == 'REWRITTEN' and module.verify(), report
    _check_batch_mapping(module)
    guard = json.loads(report['guard_json'])
    count = factor if initializer == 'matrix' else 1
    text = str(module)
    assert text.count('tt.dot ') == text.count('tt.store ') == text.count('scf.if ') == count
    assert text.count('tt.get_program_id') == 1 and 'tt.get_num_programs' not in text
    assert len(guard['accesses']) == len(guard['obligations']) == (4 if initializer == 'matrix' else 3)
    if initializer == 'matrix':
        assert report['cv_lowering'] == 'static_uniform_control_lanes_v1'
        assert guard['cv_loop_fusion_rejection'] == 'CV_SPATIAL_UNIFORM_VALUE_NOT_PROVEN'
        assert guard['cv_control_flow_contract']['lane_semantics'] == 'original_program_clone'
        assert 'cv_mask_contract' not in guard and 'tt.cv_batch_full_mkn' not in text
        assert f'tensor<{factor * 4}x4xf32>' not in text
    else:
        assert report['cv_lowering'] == 'm_concat_matmul_uniform_control'
        assert 'cv_loop_fusion_rejection' not in guard
        assert guard['cv_control_flow_contract']['lane_semantics'] == 'spatial_concatenation'


@pytest.mark.parametrize("kind,extra,accepted", [("sum", "", True), ("sum", " efficient_layout", False),
                                                 ("scan", "", False)])
def test_collect_normalizes_only_safe_reduction_reshapes(tmp_path, kind, extra, accepted):
    aggregate = 'tt.reduce' if kind == 'sum' else 'tt.scan'
    source = reduction_ir(kind).replace(
        f'%reduced = "{aggregate}"(%v)',
        f'%flat = tt.reshape %v allow_reorder{extra} : tensor<4xf32> -> tensor<4xf32>\n'
        f'    %reduced = "{aggregate}"(%flat)')
    module = parse(tmp_path, source)
    before = str(module)
    assert 'allow_reorder' in before
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0)
    assert module.verify()
    if accepted:
        assert report["compile_status"] == "REWRITTEN", report
        assert report["operations"].get("tt.reshape", 0) == 0
        assert "allow_reorder" not in str(module) and "__vv_aggregation_id" not in str(module)
        assert json.loads(report["computation_json"])["aggregations"][0]["lifted_axis"] == 1
    else:
        assert report["compile_status"] == "REJECTED" and str(module) == before


@pytest.mark.parametrize("opcode", ["divsi", "remsi"])
@pytest.mark.parametrize("pid,period,accepted", [("x", 4, True), ("x", 3, False), ("x", None, False), ("y", 3, True)])
def test_cv_split_period_is_checked_even_outside_the_address(tmp_path, opcode, pid, period, accepted):
    # Keep the split out of the pointer. A dynamic period must still prevent
    # a discontinuous group on the chosen axis, independent of the byte proof.
    text = _shared_accumulator_ir('batch', 'zero').replace('tt.store %cp, %dot, %mask', 'tt.store %cp, %dot')
    divisor = '%limit' if period is None else '%period'
    setup = '' if period is None else f'%period = arith.constant {period} : i32\n    '
    setup += f'%query = tt.get_program_id {pid} : i32\n    %split = arith.{opcode} %query, {divisor} : i32\n    '
    module = parse(tmp_path, text.replace('%base =', setup + '%base ='))
    before = str(module)
    report = dict(ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'semantic_only', True, True))
    assert module.verify()
    if accepted:
        assert report['compile_status'] == 'REWRITTEN' and report['cv_lowering'] == 'rank3_masked_batch_v1'
    else:
        assert report['reason'] == 'CV_BATCH_QUOTIENT_GROUP_CROSSES_PERIOD'
        assert str(module) == before


@pytest.mark.parametrize('count', [True, 1.0, -1, None])
def test_aggregation_counts_are_exact_integers(tmp_path, count):
    _, report = rewrite(tmp_path, reduction_ir('sum'))
    report['operations']['tt.reduce'] = count
    assert vv_computation_refusal(report) == 'VV_COMPUTATION_DOMAIN_NOT_PROVEN'


def test_vv_physical_access_cannot_be_relabelled_as_semantic(tmp_path):
    module = parse(tmp_path, pointwise(0))
    report, *native = ascend.passes.ttir._rewrite_vv(module, 2, 0, "auto")
    options = SimpleNamespace(block_batching_factor=2, block_batching_layout="auto",
                              block_batching_implementation=report["implementation_version"])
    assert lowering_reports._admit_rewrite(dict(report), options, "auto", "input", native=native) is None
    layout, guard = map(json.loads, native)
    slot = guard["layout_checks"].pop(0)["access_id"]
    layout["accesses"][slot].update(rewritten=False, bridge="not_applied", proof_scope="existing_guard_no_wrap",
                                    expected_memory_form="semantic")
    report.update(layout_json=json.dumps(layout), guard_json=json.dumps(guard))
    with pytest.raises(lowering_reports.BatchCompileError, match="CANDIDATE_LAYOUT_MISMATCH"):
        lowering_reports._admit_rewrite(report, options, "auto", "input", native=native)


def test_vv_internal_admission_consumes_emitted_geometry(tmp_path, monkeypatch):
    report, *native = ascend.passes.ttir._rewrite_vv(parse(tmp_path, pointwise(0)), 2, 0, "auto")
    options = SimpleNamespace(block_batching_factor=2, block_batching_layout="auto",
                              block_batching_implementation=report["implementation_version"])
    strict = dict(report)
    assert lowering_reports.admit_batch_rewrite(strict, options, "auto", "input") is None
    monkeypatch.setattr(lowering_reports, "_layout_proofs", lambda *_: pytest.fail("repeated physical proof"))
    assert lowering_reports._admit_rewrite(report, options, "auto", "input", native=native) is None
    assert report == strict
