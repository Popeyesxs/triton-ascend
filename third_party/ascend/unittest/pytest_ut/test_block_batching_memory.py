# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Pointer, mask and row/column proofs; CPU-only."""
import json
import pytest
from triton._C.libtriton import ascend
from block_batching_test_utils import tiled_scan_ir, parse, pointwise, analyze, symbolic_columns_ir, assign_npu  # noqa: F401 - pytest fixtures
from triton.backends.ascend.block_batching_guard import RuntimeGuard

pytestmark = pytest.mark.backend('native')


@pytest.mark.parametrize('attr',
                         ['isVolatile = true', 'padding = 1 : i32', 'operandSegmentSizes = array<i32: 1, 1, 1>'])
def test_store_rejects_load_only_attributes(tmp_path, attr):
    source = pointwise(0).replace('%ya, %result, %mask :', f'%ya, %result, %mask {{{attr}}} :')
    module = parse(tmp_path, source)
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'semantic_only')
    assert report['compile_status'] == 'REJECTED' and report['operation'] == 'tt.store'
    assert report['reason'] == 'UNSUPPORTED_OPERATION_ATTRIBUTE'
    assert module.verify() and str(module) == before


@pytest.mark.parametrize('op, before, after', [
    ('arith.muli', '%p, %b : i32', '%p, %b overflow<nsw> : i32'),
    ('arith.addf', '%v, %gv :', '%v, %gv fastmath<nnan> :'),
    ('arith.addi', '%basev, %range :', '%basev, %range {axis = 0 : i32} :'),
    ('tt.make_range', '{start =', '{unknown = true, start ='),
])
def test_reject_unproven_operator_attributes(tmp_path, op, before, after):
    module = parse(tmp_path, pointwise(0).replace(before, after))
    original = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'semantic_only')
    assert report['compile_status'] == 'REJECTED' and report['operation'] == op
    assert report['reason'] == 'UNSUPPORTED_OPERATION_ATTRIBUTE'
    assert module.verify() and str(module) == original


@pytest.mark.parametrize('operands', ['%v, %second', '%v, %v', '%second, %second'])
def test_opaque_reads_must_all_reach_the_terminal_store(tmp_path, operands):
    source = pointwise(0).replace(
        '%xa = tt.addptr %xp, %idx', '''%opaque = arith.xori %idx, %nv : tensor<4xi32>
    %xa = tt.addptr %xp, %opaque''').replace(
            '%result = arith.addf %v, %gv', f'''%second = tt.load %xa, %mask, %zero : tensor<4x!tt.ptr<f32>>
    %result = arith.addf {operands}''')
    module = parse(tmp_path, source)
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'semantic_only')
    assert module.verify()
    if operands == '%v, %second':
        assert report['compile_status'] == 'REWRITTEN', report
        assert json.loads(report['guard_json'])['terminal_read_ids'] == [0, 1]
    else:
        assert report['reason'] == 'UNPROVEN_MEMORY_NONINTERFERENCE', report
        assert report['compile_status'] == 'REJECTED' and report['operation'] == 'tt.load'
        diagnostics = json.loads(report['guard_json'])
        assert diagnostics['version'] == 2 and 'terminal_read_ids' not in diagnostics
        assert str(module) == before


@pytest.mark.parametrize('stride,accepted', [(4, True), (2, False)])
def test_pointer_roundtrip_shared_offsets(tmp_path, stride, accepted):
    # The alignment proof must still hold on both paths through a shared offset.
    address = f"""%addr = tt.ptr_to_int %x : !tt.ptr<f32> -> i64
    %s = arith.constant {stride} : i64
    %gap = arith.constant 8 : i64
    %left = arith.addi %s, %gap : i64
    %right = arith.subi %s, %gap : i64
    %delta = arith.addi %left, %right : i64
    %adjusted = arith.addi %addr, %delta : i64
    %ptr = tt.int_to_ptr %adjusted : i64 -> !tt.ptr<f32>
    %xp = tt.splat %ptr"""
    module = parse(tmp_path, pointwise(0).replace('%xp = tt.splat %x', address))
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'semantic_only')
    assert module.verify()
    if accepted:
        assert report['compile_status'] == 'REWRITTEN', report
        assert 'tt.int_to_ptr' not in str(module)
    else:
        assert report['reason'] == 'POINTER_ROUNDTRIP_NOT_LOWERABLE', report
        assert str(module) == before


@pytest.mark.parametrize('depth,delta,used,accepted', [
    (2, 2, True, False),  # Aligned sum, two unaligned byte steps.
    (32, 4, True, True),
    (33, 4, True, False),
    (2, 4, False, True),
    (2, 2, False, False),
])
def test_pointer_roundtrip_byte_steps(tmp_path, depth, delta, used, accepted):
    lines = ['%a0 = tt.ptr_to_int %x : !tt.ptr<f32> -> i64', f'%d = arith.constant {delta} : i64']
    lines.extend(f'%a{i + 1} = arith.addi %d, %a{i} : i64' for i in range(depth))
    lines.append(f'%ptr = tt.int_to_ptr %a{depth} : i64 -> !tt.ptr<f32>')
    lines.append('%xp = tt.splat %ptr' if used else '%xp = tt.splat %x')
    module = parse(tmp_path, pointwise(0).replace('%xp = tt.splat %x', '\n    '.join(lines)))
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'semantic_only')
    assert module.verify()
    if accepted:
        assert report['compile_status'] == 'REWRITTEN', report
        assert 'tt.int_to_ptr' not in str(module)
        checks = json.loads(report['guard_json'])['accesses'][0]['pointer_checks']
        assert len(checks) == (depth + 1 if used else 1)
    else:
        assert report['reason'] == 'POINTER_ROUNDTRIP_NOT_LOWERABLE', report
        assert str(module) == before


@pytest.mark.parametrize('step,reason', [
    ('subi %addr, %d', ''),
    ('subi %d, %addr', 'UNKNOWN_POINTER_ROOT'),
    ('addi %addr, %addr', 'MERGED_POINTER_ROOTS'),
    ('addi %addr, %other', 'MERGED_POINTER_ROOTS'),
])
def test_pointer_roundtrip_root_order(tmp_path, step, reason):
    address = f"""%addr = tt.ptr_to_int %x : !tt.ptr<f32> -> i64
    %other = tt.ptr_to_int %y : !tt.ptr<f32> -> i64
    %d = arith.constant 4 : i64
    %adjusted = arith.{step} : i64
    %ptr = tt.int_to_ptr %adjusted : i64 -> !tt.ptr<f32>
    %xp = tt.splat %ptr"""
    module = parse(tmp_path, pointwise(0).replace('%xp = tt.splat %x', address))
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'semantic_only')
    assert module.verify()
    if reason:
        assert report['reason'] == reason and str(module) == before, report
    else:
        assert report['compile_status'] == 'REWRITTEN', report
        checks = json.loads(report['guard_json'])['accesses'][0]['pointer_checks']
        assert [node[0] for node in checks] == ['subi', 'addi']


@pytest.mark.parametrize('depth,compile_reason,runtime_reason', [
    (6, '', 'PROVEN_AT_RUNTIME'),
    (7, '', 'ANALYSIS_BUDGET_EXCEEDED'),
    (8, 'ANALYSIS_BUDGET_EXCEEDED', None),
    (9, 'ANALYSIS_BUDGET_EXCEEDED', None),
])
def test_pointer_dag_charges_every_logical_occurrence(tmp_path, depth, compile_reason, runtime_reason):
    from triton.backends.ascend.block_batching_guard import check_guard
    lines = [
        '%addr = tt.ptr_to_int %x : !tt.ptr<f32> -> i64',
        '%step = arith.constant 4 : i64',
        '%v64 = arith.extsi %n : i32 to i64',
        '%d0 = arith.muli %v64, %step : i64',
    ]
    lines.extend(f'%d{i+1} = arith.addi %d{i}, %d{i} : i64' for i in range(depth))
    lines.extend([
        f'%adjusted = arith.addi %addr, %d{depth} : i64', '%ptr = tt.int_to_ptr %adjusted : i64 -> !tt.ptr<f32>',
        '%xp = tt.splat %ptr'
    ])
    module = parse(tmp_path, pointwise(0).replace('%xp = tt.splat %x', '\n    '.join(lines)))
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'auto')
    assert module.verify() and report['reason'] == compile_reason, report
    if compile_reason:
        assert report['compile_status'] == 'REJECTED' and str(module) == before
    else:
        assert report['compile_status'] == 'REWRITTEN'
        assert check_guard(json.loads(report['guard_json']), [4096, 32768, 8], (2, 1, 1), 2)[1] == runtime_reason


@pytest.mark.parametrize('depth,accepted', [(32, True), (33, False)])
def test_byte_step_alignment_depth_is_relative_to_delta(tmp_path, depth, accepted):
    lines = [
        '%addr = tt.ptr_to_int %x : !tt.ptr<f32> -> i64', '%d0 = arith.constant 4 : i64',
        '%zero64 = arith.constant 0 : i64'
    ]
    lines.extend(f'%d{i+1} = arith.addi %d{i}, %zero64 : i64' for i in range(depth))
    lines.extend([
        f'%adjusted = arith.addi %addr, %d{depth} : i64', '%ptr = tt.int_to_ptr %adjusted : i64 -> !tt.ptr<f32>',
        '%xp = tt.splat %ptr'
    ])
    module = parse(tmp_path, pointwise(0).replace('%xp = tt.splat %x', '\n    '.join(lines)))
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'semantic_only')
    assert module.verify()
    assert (report['compile_status'] == 'REWRITTEN') == accepted, report
    if not accepted:
        assert report['reason'] == 'POINTER_ROUNDTRIP_NOT_LOWERABLE'


@pytest.mark.parametrize('policy', ['auto', 'semantic_only'])
def test_native_proof_wire(tmp_path, policy):
    # Include a quote in the location. A writer must escape user-supplied strings.
    folder = tmp_path / 'origin-"quoted"'
    folder.mkdir()
    module = parse(folder, pointwise(0))
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, policy)
    assert report['compile_status'] == 'REWRITTEN' and module.verify()
    guard = json.loads(report['guard_json'])
    layout = json.loads(report['layout_json'])['accesses']
    assert guard['version'] == 3 and guard['semantic_contract_version'] == 4
    assert len(layout) == len(guard['accesses']) == len(guard['obligations']) == 2
    assert all(type(a['write']) is bool for a in guard['accesses'])
    assert ('layout_checks' in guard) == (policy == 'auto')
    for check in guard.get('layout_checks', ()):
        i = check['access_id']
        assert check['positive'] == [layout[i]['element_stride']]
        assert check['loops'] == guard['accesses'][i]['loops']
    for key in ('layout_json', 'guard_json', 'computation_json'):
        raw = report[key]
        assert raw == json.dumps(json.loads(raw), sort_keys=True, separators=(',', ':'), ensure_ascii=False)


# Rectangular masks and shared origins


@pytest.mark.parametrize('kind,depth,accepted', [
    ('shared', 0, True),
    ('shared', 8, True),
    ('shared', 9, False),
    ('shared', 10, False),
    ('shared', 12, False),
    ('diamond', 16, False),
    ('chain', 255, True),
    ('chain', 256, False),
    ('compare', 10, False),
])
def test_mask_budget_counts_expanded_uses(tmp_path, kind, depth, accepted):
    if kind == 'compare':
        # Integer budget exhaustion must not turn into an unknown predicate.
        lines = [f'%v{i + 1} = arith.addi %v{i}, %v{i} : tensor<4xi32>' for i in range(depth)]
        lines.append(f'%mask = arith.cmpi slt, %v{depth}, %nv : tensor<4xi32>')
        mask = '\n    '.join(lines).replace('%v0', '%idx')
    else:
        lines = ['%m0 = arith.constant dense<true> : tensor<4xi1>']
        if kind == 'diamond':
            lines = [
                '%m0 = arith.cmpi slt, %idx, %nv : tensor<4xi32>', '%m1 = arith.cmpi slt, %range, %nv : tensor<4xi32>'
            ]
        for i in range(len(lines) - 1, depth):
            rhs = {'shared': i, 'diamond': i - 1, 'chain': 0}[kind]
            lines.append(f'%m{i + 1} = arith.andi %m{i}, %m{rhs} : tensor<4xi1>')
        mask = '\n    '.join(lines).replace(f'%m{depth} =', '%mask =')
    source = pointwise(0).replace('%mask = arith.cmpi slt, %idx, %nv : tensor<4xi32>', mask)
    module = parse(tmp_path, source)
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'semantic_only')
    assert module.verify()
    if accepted:
        assert report['compile_status'] == 'REWRITTEN', report
        if kind == 'shared':
            # Two access guards still encode both edges of every conjunction.
            assert report['guard_json'].count('"and"') == 2 * (2**depth - 1)
        guard = RuntimeGuard(json.loads(report['guard_json']), 2)
        assert guard([1 << 34, 1 << 46, 8], (2, 1, 1))[0]
    else:
        assert report['compile_status'] == 'REJECTED', report
        assert report['reason'] == 'ANALYSIS_BUDGET_EXCEEDED'
        if kind in ('chain', 'shared'):
            assert report['operation'] == 'arith.constant'
        assert not report['guard_json'] and str(module) == before


def with_lower_bound(text, value='%idx', bound='0'):
    extra = f'''%lower = arith.constant dense<{bound}> : tensor<4xi32>
    %nonnegative = arith.cmpi sge, {value}, %lower : tensor<4xi32>
    %rectangle = arith.andi %mask, %nonnegative : tensor<4xi1>
    %xp ='''
    return text.replace('%xp =', extra).replace('tt.load %xa, %mask',
                                                'tt.load %xa, %rectangle').replace('%result, %mask',
                                                                                   '%result, %rectangle')


@pytest.mark.parametrize('axis', [0, 1, 2])
@pytest.mark.parametrize('factor', [2, 3, 6])
def test_nonnegative_program_coordinate_keeps_memory_view(tmp_path, axis, factor):
    source = with_lower_bound(pointwise(axis))
    assert all(row['action'] == 'MemoryView' for row in analyze(tmp_path, source, factor, axis))
    module = parse(tmp_path, source)
    report = ascend.passes.ttir.rewrite_block_batching(module, factor, axis)
    assert report['compile_status'] == 'REWRITTEN', report
    assert all(row['rewritten'] for row in json.loads(report['layout_json'])['accesses'])
    # The original nonnegative check remains in the guard proof.
    assert '["const",-1,32]' in report['guard_json'].replace(' ', '')
    assert module.verify()


@pytest.mark.parametrize('case', ['negative_origin', 'negative_coefficient', 'dynamic_origin', 'positive_lower'])
def test_unproven_lower_bound_does_not_disappear(tmp_path, case):
    text = pointwise(0)
    if case == 'negative_origin':
        text = text.replace('%idx = arith.addi %basev, %range', '%raw = arith.addi %basev, %range').replace(
            '%nv = tt.splat',
            '%one = arith.constant dense<1> : tensor<4xi32>\n    %idx = arith.subi %raw, %one : tensor<4xi32>\n    %nv = tt.splat'
        )
    elif case == 'dynamic_origin':
        text = text.replace('%idx = arith.addi %basev, %range', '%raw = arith.addi %basev, %range').replace(
            '%nv = tt.splat',
            '%shift = tt.splat %n : i32 -> tensor<4xi32>\n    %idx = arith.addi %raw, %shift : tensor<4xi32>\n    %nv = tt.splat'
        )
    elif case == 'negative_coefficient':
        text = text.replace('%idx = arith.addi %basev, %range', '%idx = arith.subi %range, %basev')
    rows = analyze(tmp_path, with_lower_bound(text, bound='1' if case == 'positive_lower' else '0'))
    assert all(row['action'] == 'Keep' for row in rows)


def test_nonnegative_simplification_retains_runtime_overflow_refusal(tmp_path):
    from triton.backends.ascend.block_batching_guard import check_guard
    module = parse(tmp_path, with_lower_bound(pointwise(0)))
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0)
    guard = dict(json.loads(report['guard_json']), axis=0)
    pointers = [1 << 32, 1 << 45]
    assert check_guard(guard, [*pointers, 64], (16, 1, 1), 2) == (True, 'PROVEN_AT_RUNTIME')
    assert check_guard(guard, [*pointers, 2**31 - 1], (2**30, 1, 1), 2) == (False, 'INDEX_OVERFLOW')
    assert check_guard(guard, [*pointers, 64], (16, 1, 1), 2) == (True, 'PROVEN_AT_RUNTIME')


def divided_origin(axis):
    text = with_lower_bound(pointwise(0))
    extra = f'''%other = tt.get_program_id {axis} : i32
    %four = arith.constant 4 : i32
    %eight = arith.constant 8 : i32
    %q = arith.divsi %other, %four : i32
    %q8 = arith.divsi %other, %eight : i32
    %rem = arith.remsi %other, %four : i32
    %scaled = arith.muli %q, %n : i32
    %base1 = arith.addi %scaled, %rem : i32
    %shared = arith.addi %base1, %q8 : i32
    %rootx = tt.addptr %x, %shared : !tt.ptr<f32>, i32
    %rooty = tt.addptr %y, %shared : !tt.ptr<f32>, i32
    %xp ='''
    return text.replace('%xp =', extra).replace('tt.splat %x :',
                                                'tt.splat %rootx :').replace('tt.splat %y :', 'tt.splat %rooty :')


def test_other_axis_quotient_remainder_preserves_divisors_and_guard(tmp_path):
    module = parse(tmp_path, divided_origin('y'))
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0)
    assert report['compile_status'] == 'REWRITTEN', report
    assert all(row['rewritten'] for row in json.loads(report['layout_json'])['accesses'])
    guard = json.loads(report['guard_json'])
    checks = json.dumps(guard['layout_checks'])
    assert '["pid_div", 1, 4, 32]' in checks
    assert '["pid_div", 1, 8, 32]' in checks
    assert '["pid_rem", 1, 4, 32]' in checks
    assert 'arith.divsi' in str(module) and 'arith.remsi' in str(module)
    assert module.verify()


def test_selected_axis_quotient_cannot_be_a_shared_origin(tmp_path):
    rows = analyze(tmp_path, divided_origin('x'), 2, 0)
    assert all(row['action'] == 'Keep' for row in rows)


def test_shared_program_split_layout_guard_rejects_overflow_and_recovers(tmp_path):
    from triton.backends.ascend.block_batching_guard import check_guard
    text = tiled_scan_ir().replace(
        '%column =', '''%bh = tt.get_program_id z : i32
    %heads = arith.constant 2 : i32
    %width = arith.constant 8 : i32
    %pitch = arith.constant 16 : i32
    %batch = arith.divsi %bh, %heads : i32
    %head = arith.remsi %bh, %heads : i32
    %batch_row = arith.muli %batch, %n : i32
    %batch_base = arith.muli %batch_row, %pitch : i32
    %head_base = arith.muli %head, %width : i32
    %base = arith.addi %batch_base, %head_base : i32
    %rootx = tt.addptr %x, %base : !tt.ptr<f32>, i32
    %rooty = tt.addptr %y, %base : !tt.ptr<f32>, i32
    %stride = arith.constant 16 : i64
    %column =''').replace('tt.make_tensor_ptr %x,', 'tt.make_tensor_ptr %rootx,').replace(
            'tt.make_tensor_ptr %y,', 'tt.make_tensor_ptr %rooty,').replace('[%c8, %c1]', '[%stride, %c1]')
    begin, end = text.index('    %out ='), text.index('    tt.store')
    text = text[:begin] + '    %out = arith.addf %v, %v : tensor<4x4xf32>\n' + text[end:]
    module = parse(tmp_path, text)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 1)
    assert report['compile_status'] == 'REWRITTEN', report
    assert all(row['rewritten'] for row in json.loads(report['layout_json'])['accesses'])
    guard = dict(json.loads(report['guard_json']), axis=1)
    pointers = [1 << 32, 1 << 45]
    assert check_guard(guard, [*pointers, 64], (2, 16, 4), 2) == (True, 'PROVEN_AT_RUNTIME')
    assert check_guard(guard, [*pointers, 2**31 - 1], (2, 16, 4), 2) == (False, 'INDEX_OVERFLOW')
    assert check_guard(guard, [*pointers, 64], (2, 16, 4), 2) == (True, 'PROVEN_AT_RUNTIME')


@pytest.mark.parametrize('axis', [-1, 0, 1])
@pytest.mark.parametrize('scan_axis', [0, 1])
def test_multidimensional_scan_is_refused_before_layout_rewrite(tmp_path, axis, scan_axis):
    text = tiled_scan_ir().replace('axis = 0', f'axis = {scan_axis}')
    module = parse(tmp_path, text)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, axis)
    assert report['compile_status'] == 'REJECTED', report
    assert report['reason'] == 'VV_SCAN_DOMAIN_NOT_SUPPORTED', report
    assert 'block_mapping_owner' not in str(module)
    assert module.verify()


@pytest.mark.parametrize('shape,scan_axis', [('1x4', 1), ('4x1', 0)])
@pytest.mark.parametrize('factor', [2, 3])
def test_singleton_scan_shapes_keep_the_independent_row_contract(tmp_path, shape, scan_axis, factor):
    source = tiled_scan_ir().replace('4x4xf32', f'{shape}xf32').replace('axis = 0', f'axis = {scan_axis}')
    module = parse(tmp_path, source)
    report = ascend.passes.ttir.rewrite_block_batching(module, factor, 1)
    assert report['compile_status'] == 'REWRITTEN', report
    assert module.verify()


# Automatic axis preference


@pytest.mark.parametrize('axis,policy,selected', [(-1, 'auto', 1), (0, 'auto', 0), (1, 'auto', 1),
                                                  (-1, 'semantic_only', 0)])
def test_auto_axis_uses_proven_column_region_and_preserves_explicit_axis(tmp_path, axis, policy, selected):
    module = parse(tmp_path, symbolic_columns_ir())
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, axis, policy)
    assert report['compile_status'] == 'REWRITTEN', report
    assert report['selected_axis'] == selected
    assert module.verify()


def test_auto_column_selection_respects_singleton_grid_hint(tmp_path):
    source = symbolic_columns_ir().replace(
        'module {', 'module attributes {hacc.block_batching_grid = [128 : i32, 1 : i32, 1 : i32]} {')
    module = parse(tmp_path, source)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, -1)
    assert report['compile_status'] == 'REWRITTEN', report
    assert report['selected_axis'] == 0


@pytest.mark.parametrize('grid,factor,axis,selected',
                         [((128, 4, 1), 8, -1, 0),  # Avoid an inactive half-group in every column tile.
                          ((128, 4, 1), 6, -1, 0),  # The complete-row preference also covers nonpowers of two.
                          ((128, 4, 1), 4, -1, 1),  # Keep the established contiguous column path.
                          ((2, 4, 1), 8, -1, 1),  # Partial groups remain supported when neither axis fits F.
                          ((1, 1, 1), 4, -1, 0),  # Preserve the first used axis when no group fits.
                          ((1, 2, 1), 4, -1, 1),  # A single eligible column needs no trial.
                          ((128, 4, 1), 8, 1, 1),  # Explicit requests are unchanged.
                          ])
def test_auto_column_preference_preserves_available_full_groups(tmp_path, grid, factor, axis, selected):
    hint = ', '.join(f'{extent} : i32' for extent in grid)
    source = symbolic_columns_ir().replace('module {', f'module attributes {{hacc.block_batching_grid = [{hint}]}} {{')
    module = parse(tmp_path, source)
    report = ascend.passes.ttir.rewrite_block_batching(module, factor, axis)
    assert report['compile_status'] == 'REWRITTEN', report
    assert report['selected_axis'] == selected
    assert module.verify()


@pytest.mark.parametrize('column_first', [False, True])
@pytest.mark.parametrize('calculation', [
    '%pf = arith.sitofp %column_p : i32 to f32\n'
    '    %pv = tt.splat %pf : f32 -> tensor<2x4xf32>\n'
    '    %out = arith.addf %v, %pv : tensor<2x4xf32>',
    '%cast = arith.fptosi %v : tensor<2x4xf32> to tensor<2x4xi32>\n'
    '    %out = arith.sitofp %cast : tensor<2x4xi32> to tensor<2x4xf32>',
])
def test_auto_column_selection_retains_old_axis_for_unbridged_dataflow(tmp_path, calculation, column_first):
    source = symbolic_columns_ir().replace('%out = arith.addf %v, %one : tensor<2x4xf32>', calculation)
    if column_first:
        source = source.replace('program_id x', 'program_id z').replace('program_id y', 'program_id x')
    module = parse(tmp_path, source)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, -1)
    assert report['compile_status'] == 'REWRITTEN', report
    assert report['selected_axis'] == 0
    assert module.verify()
    # A failed column probe must leave no variation facts on the fallback axis.
    explicit = parse(tmp_path, source)
    reference = ascend.passes.ttir.rewrite_block_batching(explicit, 2, 0)
    assert report == dict(reference, requested_axis=-1)
    assert str(module) == str(explicit)


# Row-relative vectors


def row_vector_ir(axis=1, calculation=None):
    other = (axis + 1) % 3
    calculation = calculation or '%out = arith.mulf %v, %sv : tensor<4xf32>'
    return f'''module {{
  tt.func public @row_vector(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>, %n: i32, %sx: i32, %sy: i32, %scale: f32) {{
    %row = tt.get_program_id {"xyz"[other]} : i32
    %rw = arith.extsi %row : i32 to i64
    %p = tt.get_program_id {"xyz"[axis]} : i32
    %pw = arith.extsi %p : i32 to i64
    %four = arith.constant 4 : i64
    %base = arith.muli %pw, %four : i64
    %bv = tt.splat %base : i64 -> tensor<4xi64>
    %r = tt.make_range {{start = 0 : i32, end = 4 : i32}} : tensor<4xi32>
    %r64 = arith.extsi %r : tensor<4xi32> to tensor<4xi64>
    %idx = arith.addi %bv, %r64 : tensor<4xi64>
    %nw = arith.extsi %n : i32 to i64
    %nv = tt.splat %nw : i64 -> tensor<4xi64>
    %mask = arith.cmpi slt, %idx, %nv : tensor<4xi64>
    %sxw = arith.extsi %sx : i32 to i64
    %syw = arith.extsi %sy : i32 to i64
    %xo = arith.muli %rw, %sxw : i64
    %yo = arith.muli %rw, %syw : i64
    %xr = tt.addptr %x, %xo : !tt.ptr<f32>, i64
    %yr = tt.addptr %y, %yo : !tt.ptr<f32>, i64
    %xp = tt.splat %xr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %yp = tt.splat %yr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %xa = tt.addptr %xp, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
    %ya = tt.addptr %yp, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
    %zero = arith.constant dense<0.0> : tensor<4xf32>
    %sv = tt.splat %scale : f32 -> tensor<4xf32>
    %v = tt.load %xa, %mask, %zero : tensor<4x!tt.ptr<f32>>
    {calculation}
    tt.store %ya, %out, %mask : tensor<4x!tt.ptr<f32>>
    tt.return
  }}
}}'''


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("factor", [2, 3, 8])
@pytest.mark.parametrize("requested", [-1, None])
def test_row_relative_vector_uses_contiguous_region(tmp_path, axis, factor, requested):
    module = parse(tmp_path, row_vector_ir(axis))
    report = ascend.passes.ttir.rewrite_block_batching(module, factor, axis if requested is None else requested)
    assert report['compile_status'] == 'REWRITTEN', report
    assert report['selected_axis'] == axis
    assert module.verify()
    plans = json.loads(report['layout_json'])['accesses']
    assert all(p['rewritten'] and p['action'] == 'PointwiseRegion' for p in plans), plans
    assert f'tensor<{4 * factor}xf32>' in str(module)
    assert 'tt.trans' not in str(module)
    guard = json.loads(report['guard_json'])
    guard['axis'] = axis
    assert len(guard['layout_checks']) == 2
    runtime = RuntimeGuard(guard, factor)
    grid = [1, 1, 1]
    grid[axis], grid[(axis + 1) % 3] = 5, 3
    args = [1 << 32, 1 << 45, 17, 31, 37, .5]
    assert runtime(args, grid)[0]
    # Overlapping output rows must still be rejected, then recover with the
    # same compiled guard and a safe pitch.
    assert not runtime(args[:4] + [2, .5], grid)[0]
    assert runtime(args, grid)[0]


@pytest.mark.parametrize('opcode', ['divsi', 'remsi'])
@pytest.mark.parametrize('split_pid', ['%p', '%row'], ids=['tile-axis', 'row-axis'])
@pytest.mark.parametrize('requested', [2, -1], ids=['rewrite', 'auto-probe'])
def test_residual_program_split_requires_uniform_axis(tmp_path, opcode, split_pid, requested):
    # Axis z tiles the vector; x selects a row. Auto prefers x unless the
    # column-region probe proves z admits a contiguous pointwise rewrite.
    text = row_vector_ir(2).replace(
        '%mask = arith.cmpi slt, %idx, %nv : tensor<4xi64>', f'''%prefix = arith.cmpi slt, %idx, %nv : tensor<4xi64>
    %three = arith.constant 3 : i32
    %split = arith.{opcode} {split_pid}, %three : i32
    %enabled = arith.cmpi slt, %split, %n : i32
    %residual = tt.splat %enabled : i1 -> tensor<4xi1>
    %mask = arith.andi %prefix, %residual : tensor<4xi1>''')
    module = parse(tmp_path, text)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, requested)
    assert module.verify()
    assert report['compile_status'] == 'REWRITTEN', report
    layouts = json.loads(report['layout_json'])['accesses']
    assert len(layouts) == 2
    if split_pid == '%row':
        assert report['selected_axis'] == 2
        assert all(p['rewritten'] and p['action'] == 'PointwiseRegion' for p in layouts), layouts
        assert 'tensor<8xf32>' in str(module)
    else:
        assert report['selected_axis'] == (0 if requested == -1 else 2)
        assert all(not p['rewritten'] for p in layouts), layouts
        assert 'tensor<8xf32>' not in str(module)


def test_row_relative_vector_preserves_explicit_row_axis(tmp_path):
    module = parse(tmp_path, row_vector_ir(1))
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 2)
    assert report['selected_axis'] == 2
    assert all(not p['rewritten'] for p in json.loads(report['layout_json'])['accesses'])
    assert module.verify()


@pytest.mark.parametrize('calculation', [
    '%pf = arith.sitofp %p : i32 to f32\n'
    '    %pv = tt.splat %pf : f32 -> tensor<4xf32>\n'
    '    %out = arith.addf %v, %pv : tensor<4xf32>',
    '%iv = arith.fptosi %v : tensor<4xf32> to tensor<4xi32>\n'
    '    %out = arith.sitofp %iv : tensor<4xi32> to tensor<4xf32>',
])
def test_row_relative_vector_does_not_expand_unbridged_dataflow(tmp_path, calculation):
    module = parse(tmp_path, row_vector_ir(1, calculation))
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, -1)
    # Axis 1 is encountered first by ordinary selection as well. Validate the
    # actual layout decision rather than merely observing the chosen axis.
    assert not any(p['rewritten'] and p['action'] == 'PointwiseRegion'
                   for p in json.loads(report['layout_json'])['accesses'])
    assert module.verify()


@pytest.mark.parametrize('requested,selected', [(-1, 0), (2, 2)])
@pytest.mark.parametrize('out_operand', ['%branch', '%sv'], ids=['reverse-and-forward', 'forward-only'])
def test_row_vector_capture_blocks_pointwise_region(tmp_path, requested, selected, out_operand):
    # The load has a same-block consumer and a use captured by a nested block.
    # Neither the source probe nor the semantic clone may widen just one path.
    calculation = '''%square = arith.mulf %v, %v : tensor<4xf32>
    %cond = arith.cmpi slt, %n, %sx : i32
    %branch = scf.if %cond -> (tensor<4xf32>) {
      scf.yield %v : tensor<4xf32>
    } else {
      scf.yield %sv : tensor<4xf32>
    }
    %out = arith.addf %square, RESULT : tensor<4xf32>'''.replace('RESULT', out_operand)
    module = parse(tmp_path, row_vector_ir(2, calculation))
    report = ascend.passes.ttir.rewrite_block_batching(module, 3, requested)
    assert report['compile_status'] == 'REWRITTEN', report
    assert report['selected_axis'] == selected
    assert module.verify()
    layouts = json.loads(report['layout_json'])['accesses']
    assert len(layouts) == 2
    assert all(not plan['rewritten'] and plan['action'] == 'Keep' for plan in layouts), layouts
    if requested == 2:
        assert all(plan['reason'] == 'EXPENSIVE_LAYOUT_BRIDGE' for plan in layouts), layouts
        semantic = parse(tmp_path, row_vector_ir(2, calculation))
        ascend.passes.ttir.rewrite_block_batching(semantic, 3, requested, 'semantic_only')
        assert str(module) == str(semantic)
    assert not json.loads(report['guard_json']).get('layout_checks')


def test_view_widens_iv_before_subtracting_negative_origin(tmp_path):
    from triton.backends.ascend.block_batching_guard import check_guard
    # The last iteration uses row 2**31. Narrow subtraction would give -2**31.
    loop = """%col = arith.extsi %idx : tensor<4xi32> to tensor<4xi64>
    %lo = arith.constant -2147483648 : i32
    %hi = arith.constant 1 : i32
    %step = arith.constant 1073741824 : i32
    %bias = arith.constant 2147483648 : i64
    scf.for %i = %lo to %hi step %step : i32 {
      %iv = arith.extsi %i : i32 to i64
      %row = arith.addi %iv, %bias : i64
      %rows = tt.splat %row : i64 -> tensor<4xi64>
      %offset = arith.addi %rows, %col : tensor<4xi64>
      %xp ="""
    source = pointwise(0).replace('%xp =', loop).replace('p, %idx :', 'p, %offset :')
    source = source.replace('x!tt.ptr<f32>>, tensor<4xi32>',
                            'x!tt.ptr<f32>>, tensor<4xi64>').replace('    tt.return', '    }\n    tt.return')
    module = parse(tmp_path, source)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0)
    assert report['compile_status'] == 'REWRITTEN', report
    assert module.verify()
    widths = []

    def collect(op):
        if op.get_name() == 'arith.subi':
            widths.append(str(op.get_result(0).get_type()))

    module.walk(collect)
    assert widths == ['i64']
    assert 'batch.range' not in str(module) and 'batch.implicit' not in str(module)
    # Address and mask share one widened local coordinate across both accesses.
    assert str(module).count('tt.make_range {end = 8 : i32, start = 0 : i32}') == 1
    guard = json.loads(report['guard_json'])
    load, store = guard['layout_checks']
    assert load['root'] != store['root'] and load['checks'] == store['checks']
    base, offset = load['checks'][4:6]
    pointers = [['muli', 64, x, ['const', 4, 64]] for x in (base, ['addi', 64, base, offset])]
    for layout in (load, store):
        assert layout['pointer_checks'] == pointers
        assert not any(node in layout['checks'] for node in pointers)
    assert load['checks'][4][-1] == ['subi', 64, ['iv', 0, 32], ['const', -2147483648, 32]]
    assert check_guard(guard, [1 << 36, 1 << 45, 8], (2, 1, 1), 2) == (True, 'PROVEN_AT_RUNTIME')


@pytest.mark.parametrize('layout', ['e-p:64:64', 'e-p:32:32', 'e-p:64:64:64:32', 'e-p:32:32-p1:64:64', None])
@pytest.mark.parametrize('mask_only', [True, False])
def test_view_index_induction_requires_proven_layout(tmp_path, layout, mask_only):
    source = pointwise(0)
    if layout:
        source = source.replace('module {', f'module attributes {{llvm.data_layout = "{layout}"}} {{')
    loop = """%lo = arith.constant 0 : index
    %hi = arith.constant 1 : index
    %col = arith.extsi %idx : tensor<4xi32> to tensor<4xi64>
    %limit = arith.extsi %nv : tensor<4xi32> to tensor<4xi64>
    scf.for %i = %lo to %hi step %hi : index {
      %iv = arith.index_cast %i : index to i64
      %rows = tt.splat %iv : i64 -> tensor<4xi64>
      %shifted = arith.addi %rows, %col : tensor<4xi64>"""
    mask, addr = ('%shifted', '%col') if mask_only else ('%col', '%shifted')
    source = source.replace('%mask = arith.cmpi slt, %idx, %nv : tensor<4xi32>',
                            loop + f'\n      %mask = arith.cmpi slt, {mask}, %limit : tensor<4xi64>')
    source = source.replace('p, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>',
                            f'p, {addr} : tensor<4x!tt.ptr<f32>>, tensor<4xi64>')
    module = parse(tmp_path, source.replace('    tt.return', '    }\n    tt.return'))
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0)
    assert module.verify()
    if layout != 'e-p:64:64':
        assert report['reason'] == 'INDEX_LAYOUT_NOT_PROVEN', report
        assert str(module) == before
        return
    assert report['compile_status'] == 'REWRITTEN', report
    assert len(json.loads(report['guard_json'])['layout_checks']) == 2
    assert all(view['rewritten'] for view in json.loads(report['layout_json'])['accesses'])


def test_static_view_checks_padded_addresses(tmp_path):
    from triton.backends.ascend.block_batching_guard import check_guard
    module = parse(tmp_path, pointwise(0))
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0)
    assert module.verify() and report['compile_status'] == 'REWRITTEN'
    guard = json.loads(report['guard_json'])
    assert len(guard['layout_checks']) == 2
    prove = RuntimeGuard(guard, 2)
    # Three original rows of four f32 values are widened to two rows of eight.
    for distance in (64, 60, 52, 44, 64):
        args = [2**64 - distance, 2**30, 12]
        expected = (True, 'PROVEN_AT_RUNTIME') if distance >= 64 else (False, 'INDEX_OVERFLOW')
        assert check_guard(guard, args, (3, 1, 1), 2) == prove(args, (3, 1, 1)) == expected


def test_semantic_loop_keeps_source_mask_proof(tmp_path):
    from block_batching_test_utils import recurrent_ir
    source = recurrent_ir()
    planned = analyze(tmp_path, source)
    report = ascend.passes.ttir.rewrite_block_batching(parse(tmp_path, source), 3, 0, 'semantic_only')
    assert report['compile_status'] == 'REWRITTEN'
    assert json.loads(report['layout_json'])['accesses'] == planned
    assert planned[0]['proof_scope'] == 'existing_guard_no_wrap'
    assert not json.loads(report['guard_json']).get('layout_checks')


def test_division_repeated_slots_and_sibling_captures(tmp_path):
    # One value has two safe fills. The scale is captured by both branches
    # and its lane broadcast must dominate the use in each sibling block.
    calculation = '''%iv = arith.fptosi %v : tensor<4xf32> to tensor<4xi32>
    %one = arith.constant dense<1> : tensor<4xi32>
    %odd = arith.ori %iv, %one : tensor<4xi32>
    %q = arith.divsi %odd, %odd : tensor<4xi32>
    %qf = arith.sitofp %q : tensor<4xi32> to tensor<4xf32>
    %cond = arith.cmpi slt, %n, %sx : i32
    %out = scf.if %cond -> (tensor<4xf32>) {
      %a = arith.addf %qf, %sv : tensor<4xf32>
      scf.yield %a : tensor<4xf32>
    } else {
      %b = arith.subf %qf, %sv : tensor<4xf32>
      scf.yield %b : tensor<4xf32>
    }'''
    module = parse(tmp_path, row_vector_ir(2, calculation))
    report = ascend.passes.ttir.rewrite_block_batching(module, 3, 2, 'semantic_only')
    assert report['compile_status'] == 'REWRITTEN', report
    assert module.verify()
    selects, divisions = {}, []

    def collect(op):
        if op.get_name() == 'arith.select':
            selects[op.get_result(0).id()] = tuple(op.get_operand(i).id() for i in range(3))
        if op.get_name() == 'arith.divsi':
            divisions.append((op.get_operand(0).id(), op.get_operand(1).id()))

    module.walk(collect)
    (dividend, divisor), = divisions
    assert selects[dividend][:2] == selects[divisor][:2]
    assert selects[dividend][2] != selects[divisor][2]


def _bool_pointer_ir(root):
    return '''module {
  tt.func public @mixed_bool_root(%x: !tt.ptr<ROOT>, %y: !tt.ptr<f32>, %n: i32) {
    %p = tt.get_program_id x : i32
    %b = arith.constant 4 : i32
    %base = arith.muli %p, %b : i32
    %range = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %basev = tt.splat %base : i32 -> tensor<4xi32>
    %idx = arith.addi %basev, %range : tensor<4xi32>
    %nv = tt.splat %n : i32 -> tensor<4xi32>
    %mask = arith.cmpi slt, %idx, %nv : tensor<4xi32>
    %xb = tt.bitcast %x : !tt.ptr<ROOT> -> !tt.ptr<i1>
    %xp = tt.splat %xb : !tt.ptr<i1> -> tensor<4x!tt.ptr<i1>>
    %yp = tt.splat %y : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %xa = tt.addptr %xp, %idx : tensor<4x!tt.ptr<i1>>, tensor<4xi32>
    %ya = tt.addptr %yp, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %xbp = tt.bitcast %xa : tensor<4x!tt.ptr<i1>> -> tensor<4x!tt.ptr<i8>>
    %zero = arith.constant dense<0> : tensor<4xi8>
    %v = tt.load %xbp, %mask, %zero {was_bool_to_int8 = true} : tensor<4x!tt.ptr<i8>>
    %flag = arith.cmpi ne, %v, %zero : tensor<4xi8>
    %one = arith.constant dense<1.0> : tensor<4xf32>
    %other = arith.constant dense<0.0> : tensor<4xf32>
    %result = arith.select %flag, %one, %other : tensor<4xi1>, tensor<4xf32>
    tt.store %ya, %result, %mask : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}'''.replace('ROOT', root)


@pytest.mark.parametrize('root', ['f32', 'f16', 'bf16', 'i1'])
def test_bool_view_steps_use_byte_units(tmp_path, root):
    module = parse(tmp_path, _bool_pointer_ir(root))
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'auto')
    assert report['compile_status'] == 'REWRITTEN' and module.verify(), report
    ops = [line for line in str(module).splitlines() if 'tt.addptr' in line]
    assert sum(': !tt.ptr<i1>, i64' in line for line in ops) == 1
    assert sum(': tensor<8x!tt.ptr<i1>>, tensor<8xi64>' in line for line in ops) == 1
    assert 'tensor<8x!tt.ptr<i1>> -> tensor<8x!tt.ptr<i8>>' in str(module)


@pytest.mark.parametrize('marker', ['', ' {was_bool_to_int8 = false}'])
def test_bool_view_requires_valid_marker(tmp_path, marker):
    module = parse(tmp_path, _bool_pointer_ir('f32').replace(' {was_bool_to_int8 = true}', marker))
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'auto')
    assert report['compile_status'] == 'REJECTED' and module.verify() and str(module) == before


def test_large_cancellation_preserves_source_overflow(tmp_path):
    s = pointwise(0)
    s = s.replace(
        "    %xa = ", """    %pw = arith.extsi %p : i32 to i64
    %big = arith.constant 1152921504606846976 : i64
    %half = arith.constant 576460752303423488 : i64
    %two = arith.constant 2 : i64
    %a = arith.muli %pw, %big : i64
    %h = arith.muli %pw, %half : i64
    %d = arith.muli %h, %two : i64
    %diff = arith.subi %a, %d : i64
    %diffv = tt.splat %diff : i64 -> tensor<4xi64>
    %idxw = arith.extsi %idx : tensor<4xi32> to tensor<4xi64>
    %final = arith.addi %idxw, %diffv : tensor<4xi64>
    %xa = """)
    s = s.replace(", %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>", ", %final : tensor<4x!tt.ptr<f32>>, tensor<4xi64>")
    module = parse(tmp_path, s)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'auto')
    assert report['compile_status'] == 'REWRITTEN' and module.verify(), report
    assert all(a['rewritten'] for a in json.loads(report['layout_json'])['accesses'])
    guard = RuntimeGuard(json.loads(report['guard_json']), 2)
    assert guard([4096, 16384, 8], (2, 1, 1)) == (True, 'PROVEN_AT_RUNTIME')
    assert guard([4096, 16384, 8], (9, 1, 1)) == (False, 'INDEX_OVERFLOW')


@pytest.mark.parametrize('op,expected', [('subi', 'unsupported'), ('addi', 'unknown')])
def test_unavailable_symbolic_column_bridge(tmp_path, op, expected):
    pitch = f"""%big = arith.constant 4611686018427387906 : i64
    %next = arith.constant 4611686018427387904 : i64
    %large = arith.muli %sxw, %big : i64
    %small = arith.muli %sxw, %next : i64
    %pitch = arith.{op} %large, %small : i64
    %pitchv = tt.splat %pitch : i64 -> tensor<2x4xi64>
    %shift = arith.muli %cols, %pitchv : tensor<2x4xi64>
    %xo = arith.addi %xm, %shift"""
    s = symbolic_columns_ir().replace('%xo = arith.addi %xm, %cols', pitch)
    assert analyze(tmp_path, s, factor=2, axis=1)[0]['symbolic_bridge'] == expected


@pytest.mark.parametrize('policy', ['auto', 'semantic_only'])
def test_layout_proof_scope_follows_materialized_access_ids(tmp_path, policy):
    source = symbolic_columns_ir()
    planned = analyze(tmp_path, source, factor=2, axis=1)
    report = ascend.passes.ttir.rewrite_block_batching(parse(tmp_path, source), 2, 1, policy)
    assert report['compile_status'] == 'REWRITTEN', report
    actual = json.loads(report['layout_json'])['accesses']
    checks = json.loads(report['guard_json']).get('layout_checks', [])
    checked = [x['access_id'] for x in checks]
    for check in checks:
        assert check['positive'] == [actual[check['access_id']]['element_stride']]
    assert checked == ([0, 1] if policy == 'auto' else [])
    assert all(a['proof_scope'] == 'existing_guard_no_wrap' for a in planned)
    for a in planned + actual:
        assert a['symbolic_layout'] and not a['symbolic_stride']
        assert a['element_stride'] == ['const', 1, 64] and a['requires_layout_guard']
    for a in actual:
        emitted = a['access_id'] in checked
        assert a['rewritten'] == emitted
        assert a['proof_scope'] == ('original_and_layout_runtime_guard' if emitted else 'existing_guard_no_wrap')


@pytest.mark.parametrize('wrapped', [False, True])
def test_read_root_survives_unprojectable_pointer_reshape(tmp_path, wrapped):
    # A 2D source cannot be decomposed as a one-dimensional range.
    # Only the ordinary pointer chain can fall back to terminal-read proof.
    root = ('%addr = tt.ptr_to_int %x : !tt.ptr<f32> -> i64\n'
            '    %cast = tt.int_to_ptr %addr : i64 -> !tt.ptr<f32>\n    ') if wrapped else ''
    source = pointwise(0).replace(
        '%xa = tt.addptr %xp, %idx',
        root + f"""%q = tt.splat {'%cast' if wrapped else '%x'} : !tt.ptr<f32> -> tensor<2x2x!tt.ptr<f32>>
    %flat = tt.reshape %q : tensor<2x2x!tt.ptr<f32>> -> tensor<4x!tt.ptr<f32>>
    %xa = tt.addptr %flat, %idx""")
    module = parse(tmp_path, source)
    original = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'semantic_only')
    assert module.verify()
    if wrapped:
        assert report['compile_status'] == 'REJECTED' and report['reason'] == 'UNSUPPORTED_INDEX_RESHAPE', report
        assert str(module) == original
    else:
        assert report['compile_status'] == 'REWRITTEN', report
        guard = json.loads(report['guard_json'])
        read = guard['accesses'][0]
        assert guard['terminal_read_ids'] == [0] and read['root'] == 0 and read['device_address']
        assert read['offset'] is None and read['pointer_checks'] == []


def test_memory_view_reuse_stays_within_dominating_block(tmp_path):
    load = 'tt.load %xa, %mask, %zero : tensor<4x!tt.ptr<f32>>'
    source = pointwise(0).replace(
        '%v = ' + load, f"""%cond = arith.cmpi slt, %n, %b : i32
    %v = scf.if %cond -> (tensor<4xf32>) {{
      %first = {load}
      %second = {load}
      %sum = arith.addf %first, %second : tensor<4xf32>
      scf.yield %sum : tensor<4xf32>
    }} else {{
      %third = {load}
      scf.yield %third : tensor<4xf32>
    }}""")
    module = parse(tmp_path, source)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'auto')
    assert report['compile_status'] == 'REWRITTEN' and module.verify(), report
    checks = json.loads(report['guard_json'])['layout_checks']
    assert [item['access_id'] for item in checks] == [0, 1, 2, 3]
    masks = []

    def collect(op):
        if op.get_name() == 'tt.load':
            masks.append(op.get_operand(1).id())

    module.walk(collect)
    # Both reads survive even when the mask computation is shared.
    assert len(masks) == 3 and masks[0] == masks[1] != masks[2]


@pytest.mark.parametrize("truth", ["true", "false"])
@pytest.mark.parametrize("splat", [True, False])
def test_mask_projection_keeps_boolean_literals(tmp_path, truth, splat):
    mask = (f"%bit = arith.constant {truth}\n    %mask = tt.splat %bit : i1 -> tensor<4xi1>"
            if splat else f"%mask = arith.constant dense<{truth}> : tensor<4xi1>")
    source = pointwise(0).replace("%mask = arith.cmpi slt, %idx, %nv : tensor<4xi32>", mask)
    module = parse(tmp_path, source)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, "semantic_only")
    assert module.verify() and report["compile_status"] == "REWRITTEN", report
    assert [a["mask"] for a in json.loads(report["guard_json"])["accesses"]] == [[truth], [truth]]


@pytest.mark.parametrize("depth", [510, 988, 990, 1006, 1008])
def test_guard_nesting_is_checked_before_commit(tmp_path, depth):
    steps, value = [], "%n"
    for i in range(depth):
        op, types = ("trunci", "i64 to i32") if i % 2 else ("extsi", "i32 to i64")
        steps.append(f"%z{i} = arith.{op} {value} : {types}")
        value = f"%z{i}"
    steps.append(f"%nv = tt.splat {value} :")
    source = pointwise(0).replace("%nv = tt.splat %n :", "\n    ".join(steps))
    module = parse(tmp_path, source)
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, "auto")
    if depth == 510:
        assert report["compile_status"] == "REWRITTEN"
        assert json.loads(report["guard_json"])["accesses"]
    else:
        assert report["compile_status"] == "REJECTED"
        assert report["reason"] == "ANALYSIS_BUDGET_EXCEEDED"
        assert module.verify() and str(module) == before


def test_legacy_guard_decode_budget():
    from types import SimpleNamespace
    from triton.backends.ascend.block_batching_report import admit_batch_rewrite

    report = dict(implementation_version=1, lane_width=2, compile_status="REWRITTEN", layout_json="{}",
                  guard_json="[" * 2048 + "]" * 2048)
    options = SimpleNamespace(block_batching_implementation=1, block_batching_factor=2, block_batching_layout="auto")
    assert admit_batch_rewrite(report, options, "auto", "source").reason == "ANALYSIS_BUDGET_EXCEEDED"
