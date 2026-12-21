# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Replay the native block batching matrix and record CPU time outside production.

Run this file with a built Triton package on PYTHONPATH. Compare JSONL records
by the first four fields. Timings exclude parsing, verification by the driver
and formatting. Keep all declines in the matrix to detect coverage changes.
"""
import argparse
import json
import time
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from triton._C.libtriton import ascend
from block_batching_test_utils import (REDUCTION_KINDS, parse, pointwise, recurrent_ir, reduction_ir,
                                       symbolic_columns_ir, tiled_scan_ir)
from test_block_batching_compiler import tile_reduction_ir


def cases():
    yield from ((f"point-{i}", pointwise(i)) for i in range(3))
    yield from ((kind, reduction_ir(kind)) for kind in REDUCTION_KINDS)
    for kind in ("direct", "elementwise", "singleton", "transpose", "loop", "branch", "row", "loop_row"):
        yield f"tile-{kind}", tile_reduction_ir(kind)
    yield "symbolic", symbolic_columns_ir()
    yield "recurrent", recurrent_ir()
    yield "tiled", tiled_scan_ir()
    root = Path(__file__).resolve().parents[1] / "Conversion/General/BlockBatching"
    for filename in ("cv.mlir", "vv-lanes.mlir", "vv-pointwise-region.mlir", "rejections.mlir"):
        text = (root / filename).read_text()
        if filename.startswith("vv-"):
            yield filename, text
            continue
        for section in text.split("//--- ")[1:]:
            name, text = section.split("\n", 1)
            yield "cv-" + name if name == "varying-control.mlir" else name, text


def replay(directory, output, reference=None):

    def canonical(record):
        return json.dumps(record, sort_keys=True).replace(str(directory), "/FIXTURE")

    api = ascend.passes.ttir
    for (name, text), axis, factor, policy in product(cases(), (-1, 0, 1, 2), (1, 2, 3, 4, 8, 64, 65),
                                                      ("analyze", "semantic_only", "auto")):
        module = parse(directory, text)
        assert module.verify()
        before = str(module)
        cv = name.startswith("cv-")
        start = time.thread_time_ns()
        if policy == "analyze":
            result = api.analyze_block_batching(module, factor, axis, cv)
        else:
            result = api.rewrite_block_batching(module, factor, axis, policy, cv, cv)
        elapsed = time.thread_time_ns() - start
        assert module.verify()
        after = str(module)
        if policy == "analyze" or result["compile_status"] != "REWRITTEN":
            assert before == after, (name, axis, factor, policy)
        record = [name, axis, factor, policy, result, after, elapsed]
        # Compare nested report strings verbatim. Timing is the only volatile field.
        if reference:
            expected = json.loads(reference.readline())
            if json.loads(canonical(record[:-1])) != expected[:-1]:
                raise ValueError(f"batch rewrite changed for {record[:4]}")
        output.write(canonical(record) + "\n")
    if reference and reference.readline():
        raise ValueError("unused batch rewrite reference entries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=argparse.FileType("r"), help="compare TTIR and original native report")
    args = parser.parse_args()
    with args.output.open("x") as output, TemporaryDirectory() as directory:
        replay(Path(directory), output, args.reference)
