# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Loop bounds, step proofs and per-access analysis budgets."""

import re

import pytest
from triton._C.libtriton import ascend
from block_batching_test_utils import parse, pointwise

pytestmark = pytest.mark.backend('native')


def _products(seed, depth):
    definitions = [f'    %v0 = arith.muli {seed}, {seed} : i32']
    definitions.extend(f'    %v{i} = arith.muli %v{i - 1}, %v{i - 1} : i32' for i in range(1, depth))
    return '\n'.join(definitions)


@pytest.mark.parametrize('seed', ['%one', '%n'])
def test_step_proof_visits_shared_factors_once(tmp_path, seed):
    # No memory in the loop. The per-access budget does not bound step analysis.
    loop = f"""    %one = arith.constant 1 : i32
{_products(seed, 2048)}
    %out = scf.for %iv = %one to %n step %v2047 iter_args(%a = %result) -> (tensor<4xf32>) : i32 {{
      scf.yield %a : tensor<4xf32>
    }}
    tt.store %ya, %out,"""
    module = parse(tmp_path, pointwise(0).replace('    tt.store %ya, %result,', loop))
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 3, 0, 'semantic_only')
    if seed == '%one':
        assert report['compile_status'] == 'REWRITTEN', report
        assert module.verify()
    else:
        assert report['reason'] == 'UNPROVEN_POSITIVE_LOOP_STEP', report
        assert report['operation'] == 'scf.for'
        assert str(module) == before


def test_rebuild_resultless_loop_and_one_sided_if(tmp_path):
    # Both source regions have implicit yields. Only the loop's zero-trip
    # guard needs a second branch.
    body = """    scf.for %i = %b to %n step %b : i32 {
      %first = arith.cmpi eq, %i, %b : i32
      scf.if %first {
        tt.store %ya, %result, %mask : tensor<4x!tt.ptr<f32>>
      }
    }"""
    module = parse(tmp_path, pointwise(0).replace('    tt.store %ya, %result, %mask : tensor<4x!tt.ptr<f32>>', body))
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'semantic_only')
    assert report['compile_status'] == 'REWRITTEN', report
    assert module.verify()
    parent, region = {}, {}

    def collect(op):
        name = op.get_name()
        if name == 'scf.if':
            name = 'branch' if op.get_region(1).empty() else 'gate'
        if name in ('gate', 'scf.for', 'branch', 'tt.store'):
            assert name not in parent
            parent[name] = op.get_block().get_parent().id()
            if op.get_num_regions():
                region[name] = op.get_region(0).id()

    module.walk(collect)
    assert parent['scf.for'] == region['gate']
    assert parent['branch'] == region['scf.for']
    assert parent['tt.store'] == region['branch']


@pytest.mark.parametrize('capped,reason,operation', [
    (True, 'UNSUPPORTED_ADDRESS_EXPRESSION', 'arith.minsi'),
    (False, 'ANALYSIS_BUDGET_EXCEEDED', 'arith.constant'),
])
def test_loop_bounds_keep_original_access_diagnostics(tmp_path, capped, reason, operation):
    # minsi remains limited to scalar mask bounds. A second access using
    # the 511-node expanded step as an offset must still pay for both uses.
    source = f"""module {{
  tt.func public @bounds(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>, %n: i32) {{
    %p = tt.get_program_id x : i32
    %one = arith.constant 1 : i32
    %next = arith.addi %p, %one : i32
    %cap = arith.minsi %next, %n : i32
{_products('%one', 8)}
    scf.for %i = %p to {'%cap' if capped else '%n'} step %v7 : i32 {{
      %value = tt.load %x : !tt.ptr<f32>
      %ptr = tt.addptr %y, %v7 : !tt.ptr<f32>, i32
      tt.store %ptr, %value : !tt.ptr<f32>
    }}
    tt.return
  }}
}}"""
    module = parse(tmp_path, source)
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 3, 0, 'semantic_only')
    assert report['compile_status'] == 'REJECTED', report
    assert (report['reason'], report['operation']) == (reason, operation)
    assert str(module) == before


@pytest.mark.parametrize('mode', ['cyclic', 'literal', 'swapped', 'computed'])
def test_retile_all_program_queries_on_selected_axis(tmp_path, mode):
    from block_batching_test_utils import recurrent_ir
    # The first query remains live after the loop. Only the second sets the lower bound.
    source = recurrent_ir().replace('%lo = arith.muli %p, %c',
                                    '%q = tt.get_program_id x : i32\n    %lo = arith.muli %q, %c')
    source = source.replace('%pv = tt.splat %lo', '%post = arith.muli %p, %c : i32\n    %pv = tt.splat %post')
    if mode != 'cyclic':
        source = source.replace('step %step', 'step %c')
    if mode == 'swapped':
        source = source.replace('%q, %c', '%c, %q')
    if mode == 'computed':
        source = source.replace(
            '%lo = arith.muli %q, %c', '%two = arith.constant 2 : i32\n'
            '    %width = arith.addi %two, %two : i32\n    %lo = arith.muli %q, %width')
    module = parse(tmp_path, source)
    report = ascend.passes.ttir.rewrite_block_batching(module, 2, 0, 'semantic_only')
    assert report['compile_status'] == 'REWRITTEN', report
    assert report['vv_lowering'] == 'vector_lanes_v1'
    assert module.verify()
    text = str(module)
    assert text.count('tt.get_program_id') == 1
    prefix, body = text.split('scf.for', 1)
    # Only a computed width needs lower(1)-lower(0). All paths protect
    # the accumulator of a lane that finished before the last iteration.
    assert prefix.count('arith.subi') == (mode == 'computed')
    assert 'arith.ceildivsi' in body
    previous = re.search(r'iter_args\((%\w+) = ', body).group(1)
    assert re.search(rf'arith.select %\w+, %\w+, {previous} :', body)
    if mode in ('literal', 'swapped'):
        width = re.search(r'(%\w+) = arith.constant 4 : i32', prefix).group(1)
        assert f'arith.maxsi {width},' in body
        assert f'tt.splat {width} : i32 -> tensor<2xi32>' in body


@pytest.mark.parametrize('factor', [2, 3, 4])
def test_loop_and_lanes_share_the_truncated_wide_group_base(tmp_path, factor):
    from block_batching_test_utils import recurrent_ir
    module = parse(tmp_path, recurrent_ir())
    report = ascend.passes.ttir.rewrite_block_batching(module, factor, 0, 'semantic_only')
    assert report['compile_status'] == 'REWRITTEN'
    assert module.verify()
    ir = str(module)
    start = re.search(r'(%\w+) = arith.trunci (%\w+) : i64 to i32', ir)
    assert start and f'{start[2]} = arith.muli ' in ir
    assert f'tt.splat {start[1]} : i32 -> tensor<{factor}xi32>' in ir
    lower = re.search(rf'(%\w+) = arith.muli {start[1]}, %\w+ : i32', ir)
    assert lower and re.search(rf'scf.for %\w+ = {lower[1]} to ', ir)
