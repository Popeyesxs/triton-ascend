# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Loop bounds, step proofs and per-access analysis budgets."""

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
