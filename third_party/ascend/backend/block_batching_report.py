# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compile-time admission, memory lowering policy and final artifact checks.

Source/layout checks precede backend code generation. Final contract checks
follow successful compilation and verification of the output binary.
UB numbers are optional diagnostics, not another resource admission gate.
"""
from math import prod

from .block_batching import _is_cv_report
from .block_batching_guard import (GuardFailure, _index, _layout_proofs, _matches_int, _same_expression,
                                   _valid_request, _valid_shape, cv_reduction_axes, validate_plan_binding)
from .block_batching_worker import BatchCompileError, BatchDecline

VALIDATION_POLICY = "ta_only_v1"
CV_VALIDATION_POLICY = "ta_cv_integer_rank_two_v23"

CV_MASKED_BATCH_LOWERINGS = ("rank3_masked_batch_v1", "rank3_uniform_control_batch_v1")
_SPATIAL = ("m_concat_matmul", "n_concat_matmul")
_SPATIAL_CONTROL = tuple(name + "_uniform_control" for name in _SPATIAL)
CV_SPATIAL_LOWERINGS = _SPATIAL + _SPATIAL_CONTROL
_STATIC = ("static_uniform_control_lanes_v1", "static_integer_lanes_v1")
_FULL_TILE_LOWERINGS = ("rank3_full_tile_batch_v1", "rank3_full_tile_batch_v2")
_BATCH = ("batched_matmul", *CV_MASKED_BATCH_LOWERINGS)
_CV_LOWERINGS = {
    "independent_batch_v1": (*_BATCH, *_STATIC, "static_masked_lanes_v1", *_FULL_TILE_LOWERINGS),
    "spatial_concat_v1": CV_SPATIAL_LOWERINGS,
}
_UNIFORM = {
    "static_uniform_control_lanes_v1": ("original_program_clone", 2),
    "rank3_uniform_control_batch_v1": ("independent_batch", 3),
    **dict.fromkeys(_SPATIAL_CONTROL, ("spatial_concatenation", 2)),
}
# AutoBlockify iterates over the transformed grid with hidden original extents.
CV_AUTO_BLOCKIFY_LOWERINGS = (*_BATCH, *CV_SPATIAL_LOWERINGS, *_STATIC)


def _has_dot(mod):
    """Classify actual IR operations, including dots inside nested regions."""
    found = False

    def visit(op):
        nonlocal found
        if op.get_name() == "tt.dot":
            found = True

    mod.walk(visit)
    return found


def admit_batch_rewrite(report, opt, layout_policy, batch_source):
    return _admit_rewrite(report, opt, layout_policy, batch_source)


def _admit_rewrite(report, opt, layout_policy, batch_source, *, native=None):
    """Decode native proofs and record admission only after both TTIR checks pass."""
    if native is not None and (len(native) != 2 or report.get("layout_json") is not native[0]
                               or report.get("guard_json") is not native[1]):
        raise BatchCompileError("CANDIDATE_LAYOUT_MISMATCH", kind="InvalidArtifact", stage="ttir")
    try:
        return _admit_batch_rewrite(report, opt, layout_policy, batch_source, native is not None)
    except RecursionError:
        # Older native proofs can exceed either the decoder or the signer stack.
        return BatchDecline("ANALYSIS_BUDGET_EXCEEDED", "ttir")


def _matches_implementation(report, version):
    if _is_cv_report(report):
        return report.get("implementation_version") == version
    return _matches_int(report, "implementation_version", version)


def _admit_batch_rewrite(report, opt, layout_policy, batch_source, verified):
    import json
    if not _matches_implementation(report, opt.block_batching_implementation):
        raise BatchCompileError("REWRITER_IMPLEMENTATION_MISMATCH", stage="ttir")
    if report["compile_status"] == "REWRITTEN" and not _matches_int(report, "lane_width", opt.block_batching_factor):
        raise BatchCompileError("CANDIDATE_LAYOUT_MISMATCH", stage="ttir")
    # Retain native evidence even when admission fails before layout.
    report["computation"] = json.loads(report.pop("computation_json", "") or "{}")
    if report["compile_status"] not in ("REWRITTEN", "REJECTED"):
        raise BatchCompileError("unknown rewrite status", stage="ttir")
    if report["compile_status"] == "REJECTED":
        analysis = {
            key: report[key]
            for key in ("selected_axis", "operations", "computation", "operation", "context", "location")
        }
        return BatchDecline(report["reason"], "ttir", analysis={"stage": "source", **analysis})
    report["layout"] = json.loads(report.pop("layout_json"))
    if type(report["layout"]) is not dict:
        raise BatchCompileError("CANDIDATE_LAYOUT_MISMATCH", kind="InvalidArtifact", stage="ttir")
    report["layout"].update(requested_policy=opt.block_batching_layout, selected_policy=layout_policy)
    report["guard"] = json.loads(report.pop("guard_json"))
    # Check the native mapping before signing it, without overwriting its axis.
    from .block_batching_guard import bind_plan, static_cv_mask_refusal, valid_plan_header
    if (not valid_plan_header(report["guard"], opt.block_batching_factor) or type(report["selected_axis"]) is not int
            or report["guard"]["axis"] != report["selected_axis"]):
        raise BatchCompileError("CANDIDATE_LAYOUT_MISMATCH", kind="InvalidArtifact", stage="ttir")
    if report.get("cv_lowering") in CV_MASKED_BATCH_LOWERINGS:
        report["guard"]["require_same_fractal_bounds"] = True
        reason = static_cv_mask_refusal(report["guard"])
        if reason == "CV_BATCH_DOT_CONTRACT_NOT_PROVEN":
            raise BatchCompileError("CV_MASKED_BATCH_DOT_CONTRACT_MISSING", kind="InvalidArtifact", stage="ttir")
        if reason:
            return BatchDecline(reason, "ttir")
    report["owner"] = "block_batching"
    refusal = vv_computation_refusal(report)
    if refusal:
        analysis = dict(stage="source", computation=report["computation"], operations=report["operations"])
        return BatchDecline(refusal, "ttir", analysis=analysis)
    # Only the compiler receives both strings directly from the emitting call.
    # Standalone reports and older bindings still need the full physical join.
    refusal = vv_layout_refusal(report, current=not verified)
    if refusal:
        analysis = {key: report[key] for key in ("selected_axis", "operations", "layout", "computation")}
        return BatchDecline(refusal, "ttir", analysis=analysis)
    bind_plan(report["guard"], batch_source)
    report["admission"] = {"version": 1, "source": "proven", "layout": "proven", "memory_lowering": "pending"}


def _skip_vv_checks(report):
    return (report.get("owner") != "block_batching" or report.get("cv_mode") != "disabled"
            or report.get("lane_width", 1) <= 1)


def _native_endpoints(check):
    # Only the native producer has positional base and tensor offsets. An
    # older standalone v3 guard can have a different number of checks.
    steps = check["checks"]
    if len(steps) not in (6, 7):
        return False
    base, offset = steps[4:6]
    width = ["const", check["bytes"], 64]
    return _same_expression(check["pointer_checks"], [
        ["muli", 64, base, width], ["muli", 64, ["addi", 64, base, offset], width]])


def _layout_policy(report, current=False):
    """Classify source rows once per observation of the mutable public report."""
    layout, guard = report.get("layout", {}), report.get("guard", {})
    accesses = layout.get("accesses", [])
    mismatch = "CANDIDATE_LAYOUT_MISMATCH"
    if current:
        grouped = report.get("vv_lowering") == "sequential_iterations_v1"
        checks = _layout_proofs(guard, report["lane_width"])
        if (not _matches_int(layout, "planner_version", 3) or not isinstance(layout.get("accesses"), list)
                or grouped != ("loop_schedule" in guard)
                or not isinstance(guard.get("accesses"), list)
                or len(accesses) != (0 if grouped else len(guard["accesses"])) or (not grouped and not accesses)):
            return False, mismatch
    operations = report.get("operations", {})
    control = operations.get("scf.for") or operations.get("scf.if")
    structured = bool(accesses) and not control
    pointwise = (operations.get("tt.load") and operations.get("tt.store")
                 and not any(operations.get(k) for k in ("tt.reduce", "tt.scan", "tt.dot")))
    modern = layout.get("planner_version", 2) >= 3
    independent = unsupported = invalid = False
    for i, a in enumerate(accesses):
        unsupported |= (a.get("symbolic_bridge") not in ("not_required", "proven") if modern
                        else a.get("reason") == "SYMBOLIC_LAYOUT_BRIDGE_UNSUPPORTED")
        if current:
            if (type(a) is not dict or not _matches_int(a, "access_id", i) or type(a.get("rewritten")) is not bool
                    or not _matches_int(a, "selected_grid_axis", guard["axis"])):
                return False, mismatch
            # A planned view may stay semantic. Only the emitted bridge consumes a physical proof.
            if a["rewritten"]:
                # Only materialized slots have a physical shape. Scalar joint
                # stores retain their separate source rows and alias hull.
                check = next(checks, {})
                shape, axes = a["original_shape"], a["local_axes"]
                if (not _valid_shape(shape) or not shape or not _same_expression(shape, guard["accesses"][i]["shape"])
                        or not isinstance(axes, list) or not axes or len(axes) > len(shape)
                        or not (_same_expression(axes, list(range(len(axes))))
                                or (len(shape) == 2 and _same_expression(axes, [1])))):
                    return False, mismatch
                target = shape[len(axes) - 1:]
                tile = prod(shape[j] for j in axes)
                target[axes[0]] = tile * report["lane_width"]
                # Standalone v3 proofs need not carry native layout diagnostics.
                if report.get("compile_status") == "REWRITTEN" and (
                        not _matches_int(a, "tile_extent", tile)
                        or not _same_expression(a["element_stride"], check["positive"][0])
                        or not _matches_int(guard["accesses"][i], "bytes", check["bytes"])
                        or not _native_endpoints(check)):
                    return False, mismatch
                if ((a.get("action"), a.get("bridge")) not in (("MemoryView", "ordered_view"),
                                                               ("PointwiseRegion", "direct_pointwise"))
                        or a.get("proof_scope") != "original_and_layout_runtime_guard"
                        or a.get("expected_memory_form") != "strided_block_candidate"
                        or a.get("requires_layout_guard") is not True or check.get("access_id") != i
                        or not _same_expression(check["shape"], target)):
                    return False, mismatch
            elif (a.get("bridge") != "not_applied" or a.get("proof_scope") != "existing_guard_no_wrap"
                  or a.get("expected_memory_form") != "semantic"):
                return False, mismatch
        shape = a.get("original_shape")
        if not (current and a["rewritten"]) and not _valid_shape(shape):
            invalid = True
            continue
        if a.get("rewritten") is True:
            structured = pointwise = False
            continue
        # A scalar can be shared, but cannot establish an independent row.
        row = sum(d != 1 for d in shape) <= 1
        own = row and bool(shape) and a.get("mask_class") == "independent_axes"
        independent |= own
        keep = row and a.get("action") == "Keep" and a.get("rewritten") is False
        free = a.get("control_flow_independent") is True
        pointwise = pointwise and keep and (free or not control) and (own or a.get("mask_class") == "shared")
        structured = (structured and own and keep and free and a.get("proof_scope") == "existing_guard_no_wrap"
                      and not a.get("requires_layout_guard") and not a.get("symbolic_layout", a.get("symbolic_stride"))
                      and a.get("reason") == "ALREADY_STRUCTURED")
    if current and next(checks, None) is not None:
        return False, mismatch
    # An unproved bridge may turn a masked store into a full-tile write.
    if unsupported:
        return structured and not invalid, "VV_SYMBOLIC_LAYOUT_NOT_PROVEN"
    if invalid:
        return False, mismatch
    return structured, "VV_POINTWISE_MEMORY_VIEW_REQUIRED" if pointwise and independent and not structured else None


def vv_layout_refusal(report, *, current=False):
    if _skip_vv_checks(report):
        return None
    try:
        _, reason = _layout_policy(report, current)
    except (GuardFailure, KeyError, TypeError, AttributeError):
        reason = "CANDIDATE_LAYOUT_MISMATCH"
    if reason == "CANDIDATE_LAYOUT_MISMATCH":
        raise BatchCompileError(reason, kind="InvalidArtifact", stage="ttir")
    return reason


def vv_computation_refusal(report):
    """Require the native original-domain contract, independently of memory.

    The native verifier checks combiners, effects and loop-carried values.
    This boundary checks that their domain contract reached the compiler;
    neither operation counts nor a successful memory conversion replace it.
    """
    if _skip_vv_checks(report):
        return None
    computation = report.get("computation", {})
    schedule = "sequential_iterations" if report.get("vv_lowering") == "sequential_iterations_v1" else "program_lanes"
    if (not _matches_int(computation, "version", 2) or computation.get("scope") != "normalized_original_program"
            or computation.get("stage") != "semantic_ttir_before_memory_views"
            or computation.get("schedule") != schedule or computation.get("lane_policy") != "separate_original_domains"
            or not isinstance(computation.get("aggregations"), list)):
        return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
    expected = {"reduce": "original_program_reduction", "scan": "independent_row_scan"}
    counts = {kind: 0 for kind in expected}
    target_ids = set()
    for source_id, aggregation in enumerate(computation["aggregations"]):
        if not isinstance(aggregation, dict) or not _matches_int(aggregation, "id", source_id):
            return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
        kind = aggregation.get("kind")
        if kind not in expected or aggregation.get("domain") != expected[kind]:
            return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
        axis = aggregation.get("original_axis")
        shape = aggregation.get("original_shape")
        targets = aggregation.get("mapped_operations")
        if (not _index(axis) or not _valid_shape(shape) or axis >= len(shape) or not isinstance(targets, list)
                or not targets
                or (schedule == "program_lanes" and len(targets) != 1)):
            return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
        for target in targets:
            if not isinstance(target, dict):
                return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
            prefix = target.get("batch_prefix")
            target_id = target.get("id")
            if (type(prefix) is not bool or (schedule == "sequential_iterations" and prefix)
                    or not _index(target_id) or target_id in target_ids
                    or not _matches_int(target, "axis", axis + prefix)
                    or not _matches_int(aggregation, "lifted_axis", target["axis"])
                    or not _valid_shape(target.get("shape"))
                    or target["shape"] != ([report["lane_width"]] + shape if prefix else shape)):
                return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
            target_ids.add(target_id)
        counts[kind] += 1
    if target_ids != set(range(len(target_ids))):
        return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
    operations = report.get("operations", {})
    if type(operations) is not dict or any(not _matches_int(operations, "tt." + kind, count)
                                          for kind, count in counts.items() if count or "tt." + kind in operations):
        return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
    return None


def vv_memory_lowering_refusal(report):
    """Keep VV candidates on supported memory paths after layout lowering.

    Independent row reductions and scans remain supported. Their presence
    does not prove that a batched access became a structured memory view:
    reject residual indirect GM helpers regardless of the compute body.
    Internal tensor gathers and SIMT arithmetic are not memory refusals.
    """
    if not _skip_vv_checks(report):
        return _memory_refusal(report.get("layout", {}).get("lowering_observation"))


def _memory_refusal(observation):
    if (not isinstance(observation, dict) or observation.get("stage") != "ttadapter"
            or observation.get("scope") != "module" or any(
                not _index(observation.get(key))
                for key in ("indirect_load_ops", "indirect_store_ops"))):
        return "VV_MEMORY_LOWERING_NOT_PROVEN"
    if observation.get("indirect_load_ops", 0) or observation.get("indirect_store_ops", 0):
        return "VV_INDIRECT_MEMORY_NOT_SUPPORTED"
    return None


def memory_compile_options(metadata, compiler_path, supports_inlining):
    """Inline contiguous or proved independent-row DMA in VV candidates.

    This is a lowering policy, not a factor selector or a profitability test.
    Unsupported compiler versions retain their normal candidate compilation.
    """
    report = metadata.get("block_batching", {})
    lowering = report.get("memory_lowering", {})
    observation = report.get("layout", {}).get("lowering_observation", {})
    if (metadata.get("block_batching_factor", 1) <= 1 or report.get("owner") != "block_batching"
            or report.get("cv_mode") != "disabled"):
        return []
    row_copy = (_memory_refusal(observation) is None and type(observation.get("memref_copy_ops")) is int
                and observation["memref_copy_ops"] > 0 and _layout_policy(report)[0])
    if (not (lowering.get("dynamic_contiguous_copy") is True or row_copy)
            or not metadata["target"].arch.startswith("Ascend950") or metadata.get("mix_mode") != "aiv"
            or metadata.get("parallel_mode") != "simd"):
        return []
    lowering["structured_row_copy"] = row_copy
    lowering["libcall_inlining"] = bool(supports_inlining(compiler_path))
    return ["--enable-lib-call-no-inline=false"] if lowering["libcall_inlining"] else []


def _require(condition, reason):
    if not condition:
        raise BatchCompileError(reason, kind="InvalidArtifact", stage="validate")


def _batch_grid_flags(metadata, mapped):
    # The launcher requires explicit booleans and no residual row coalescing.
    factor, axis = metadata.get("coalesce_factor", 1), metadata.get("coalesce_axis", -1)
    return (metadata.get("program_grid_mapping_applied") is mapped and metadata.get("row_coalescing_applied") is False
            and metadata.get("ptsm_cap_authorized") is False and type(metadata.get("auto_blockify_enabled")) is bool
            and type(factor) is int and factor == 1 and type(axis) is int and axis == -1
            and metadata.get("coalesce_grid_ceil_div", False) is False)


def validate_vv_loop_contract(metadata):
    report = metadata.get('block_batching', {})
    guard = report.get('guard', {})
    grouped = report.get('vv_lowering') == 'sequential_iterations_v1'
    if not grouped and 'loop_schedule' not in guard:
        return False
    from .block_batching_guard import GuardFailure, iteration_schedule
    try:
        loop = iteration_schedule(guard, report['lane_width'])
    except (GuardFailure, KeyError, TypeError) as error:
        raise BatchCompileError('VV_LOOP_SCHEDULE_MISMATCH', kind='InvalidArtifact', stage='validate') from error
    _require(grouped and loop is not None and report.get("cv_mode") == "disabled"
             and metadata.get("program_grid_transforms") is None and _batch_grid_flags(metadata, mapped=False),
             "VV_LOOP_GRID_CONTRACT_MISMATCH")
    return True


def _validate_batch_grid(metadata, cv):
    """Check the exported launch mapping both at compilation and after cache lookup."""
    from .program_grid import ProgramGridContractError, normalize_program_grid_transforms
    report = metadata["block_batching"]
    guard = report.get("guard", {})
    axis, requested = report.get("selected_axis"), report.get("requested_axis")
    width = report.get("lane_width")
    _require(_valid_request(axis, width, unified=True) and _matches_int(guard, "axis", axis)
             and type(requested) is int and requested in (-1, axis)
             and _matches_int(metadata, "block_batching_axis", requested)
             and _matches_int(metadata, "block_batching_factor", width) and _matches_int(guard, "factor", width)
             and _matches_int(report, "requested_factor", width) and _matches_int(report, "candidate_factor", width),
             "CANDIDATE_LAYOUT_MISMATCH")
    if validate_vv_loop_contract(metadata):
        return
    mismatch = "CV_GRID_CONTRACT_MISMATCH" if cv else "VV_GRID_CONTRACT_MISMATCH"
    try:
        contract = normalize_program_grid_transforms(metadata.get("program_grid_transforms"))
    except ProgramGridContractError as error:
        raise BatchCompileError(mismatch, kind="InvalidArtifact", stage="validate") from error
    # The v3 parser guarantees three original extents and a single ceil-div.
    transform = contract["transforms"][0]
    _require(contract["version"] == 3 and transform["axis"] == axis and transform["factor"] == width, mismatch)
    _require(_batch_grid_flags(metadata, mapped=True), "CV_MAPPING_CONFLICT" if cv else "VV_MAPPING_CONFLICT")


def _validate_execution(metadata, cv):
    """A known lowering name is insufficient without the corresponding signed proofs."""
    report = metadata["block_batching"]
    lowering = report.get("cv_lowering", "")
    if not cv:
        _require(report.get("cv_mode") == "disabled" and lowering in ("", "disabled")
                 and report.get("vv_lowering") in ("vector_lanes_v1", "sequential_iterations_v1"),
                 "VV_LOWERING_CONTRACT_MISSING")
        return _validate_batch_grid(metadata, cv=False)
    guard = report["guard"]
    _require(lowering in _CV_LOWERINGS[report["cv_mode"]] and report.get("vv_lowering", "") in ("", "disabled"),
             "CV_LOWERING_CONTRACT_MISSING")
    if lowering == "static_integer_lanes_v1":
        expected = dict(version=1, input_bits=8, accumulator_bits=32, dot_rank=2,
                        lane_semantics="original_program_clone")
        _require(_same_expression(guard.get("cv_integer_contract"), expected), "CV_INTEGER_LANE_CONTRACT_MISSING")
    if lowering in _UNIFORM:
        semantics, rank = _UNIFORM[lowering]
        proof, ops = guard.get("cv_control_flow_contract"), report.get("operations")
        _require(type(proof) is dict and _matches_int(proof, "version", 1) and proof.get("lane_semantics") == semantics
                 and proof.get("uniform_bounds") is True and _matches_int(proof, "dot_rank", rank)
                 and type(ops) is dict and all(_index(proof.get(op + "_count"))
                                               and _matches_int(ops, "scf." + op, proof[op + "_count"])
                                               for op in ("for", "if")) and (proof["for_count"] or proof["if_count"]),
                 "CV_UNIFORM_CONTROL_CONTRACT_MISSING")
    batch_mma = metadata.get("enable_hivm_batch_matmul") is True
    if lowering in _FULL_TILE_LOWERINGS:
        _require(batch_mma and guard.get("require_full_masks") is True, "CV_FULL_TILE_BATCH_CONTRACT_MISSING")
    if lowering in CV_MASKED_BATCH_LOWERINGS:
        _require(batch_mma and "require_full_masks" not in guard, "CV_MASKED_BATCH_CONTRACT_MISSING")
        _require(report.get("cv_memory_lowering") == "full_reduction_guard_v3"
                 and guard.get("require_same_fractal_bounds") is True, "CV_MASKED_BATCH_MEMORY_CONTRACT_MISSING")
        _require(cv_reduction_axes(guard) is not None, "CV_MASKED_BATCH_DOT_CONTRACT_MISSING")
    _require(("cv_integer_contract" not in guard or lowering == "static_integer_lanes_v1")
             and ("cv_control_flow_contract" not in guard or lowering in _UNIFORM)
             and ("cv_mask_contract" not in guard or lowering in CV_MASKED_BATCH_LOWERINGS),
             "CV_LOWERING_CONTRACT_MISSING")
    _require(report.get("tail_policy") == "full_groups_only", "CV_TAIL_CONTRACT_MISSING")
    _validate_batch_grid(metadata, cv=True)


def _validate_cv_backend(metadata):
    lowering = metadata["block_batching"]["cv_lowering"]
    if metadata["auto_blockify_enabled"] and (lowering not in CV_AUTO_BLOCKIFY_LOWERINGS
                                              or metadata.get("mix_mode") != "mix"
                                              or metadata.get("has_auto_blockify_blacklist_op") is not False):
        return BatchDecline("CV_AUTO_BLOCKIFY_NOT_PROVEN", 'npubin')
    # v1 validates independent programs, not cross-program synchronization.
    # Standard MIX/AIC workspace and per-core CV synchronization are retained.
    locks = metadata.get("sync_block_lock_layout", 0)
    if type(locks) is not int or locks != 0:
        return BatchDecline("CV_GLOBAL_SYNC_NOT_SUPPORTED", 'npubin')
    task = metadata.get("bs_task_type", 0)
    _require(type(task) is int and (task == 0 or 1 <= task // 10 <= 4), "CV_INVALID_TASK_TYPE")


def _execution_resources(metadata, cv):
    # A missing workspace callback differs from an explicit zero.
    workspace = metadata.get("workspace_size", 0)
    _require(_index(workspace), "INVALID_WORKSPACE_SIZE")
    source = "callback" if "workspace_size" in metadata else "standard_backend_default"
    supported = not metadata.get("is_pure_simt") and metadata.get("mix_mode") in (("mix", "aic") if cv else ("aiv", ))
    return workspace, source, supported


def validate_compilation_result(metadata):
    cv = _is_cv_report(metadata["block_batching"])
    workspace, source, supported = _execution_resources(metadata, cv)
    if not supported:
        return BatchDecline("UNSUPPORTED_FINAL_EXECUTION_MODE", 'npubin')
    _validate_execution(metadata, cv)
    if cv and (decline := _validate_cv_backend(metadata)) is not None:
        return decline
    metadata["block_batching"].update(
        compile_status="COMPILED_GUARDED",
        owner="block_batching",
        validation_policy=CV_VALIDATION_POLICY if cv else VALIDATION_POLICY,
        resource_validation="backend_compile_success",
        execution_mode_validation="standard_backend_metadata",
        internal_simt="not_inspected",
        workspace_bytes=workspace,
        workspace_source=source,
    )


def validated_candidate_report(candidate, request, implementation_version):
    """Check the complete compiled candidate before publishing its report.

    Preserve the existing check order and shallow report-copy semantics.
    Runtime proof, lazy handle initialization and variant selection are separate.
    """
    import hashlib
    metadata = candidate.metadata
    report = getattr(metadata, "block_batching", {})
    cv = _is_cv_report(report)
    _require((cv or report.get("cv_mode") == "disabled") and report.get("compile_status") == "COMPILED_GUARDED"
             and report.get("validation_policy") == (CV_VALIDATION_POLICY if cv else VALIDATION_POLICY),
             "CANDIDATE_VALIDATION_MISSING")
    _require(_matches_implementation(report, implementation_version)
             and report.get("lane_width") == request.factor and report.get("requested_axis") == request.axis,
             "CANDIDATE_LAYOUT_MISMATCH")
    _require(not cv or report.get("tail_policy") == "full_groups_only", "CV_CONTRACT_MISMATCH")
    _require(getattr(metadata, "block_batching_binary_sha256", None) == hashlib.sha256(candidate.kernel).hexdigest(),
             "CANDIDATE_BINARY_CHANGED")
    guard = report.get("guard", {})
    expected = getattr(metadata, "block_batching_plan_sha256", None)
    _require(validate_plan_binding(guard) and expected == guard.get("plan_fingerprint"), "CANDIDATE_PLAN_CHANGED")
    fields = metadata._asdict()
    if not cv:
        workspace, source, supported = _execution_resources(fields, False)
        _require(supported, "UNSUPPORTED_FINAL_EXECUTION_MODE")
        _require(_matches_int(report, "workspace_bytes", workspace) and report.get("workspace_source") == source,
                 "CANDIDATE_WORKSPACE_MISMATCH")
    _validate_execution(fields, cv)
    return dict(report)
