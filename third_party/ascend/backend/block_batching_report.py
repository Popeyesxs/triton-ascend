# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compile-time admission, memory lowering policy and final artifact checks.

Source/layout checks precede backend code generation. Final contract checks
follow successful compilation and verification of the output binary.
UB numbers are optional diagnostics, not another resource admission gate.
"""
from .block_batching import _is_cv_report
from .block_batching_guard import _matches_int
from .block_batching_worker import BatchCompileError, BatchDecline

VALIDATION_POLICY = "ta_only_v1"
CV_VALIDATION_POLICY = "ta_cv_integer_rank_two_v23"

CV_MASKED_BATCH_LOWERINGS = ("rank3_masked_batch_v1", "rank3_uniform_control_batch_v1")
CV_SPATIAL_LOWERINGS = (
    "m_concat_matmul",
    "n_concat_matmul",
    "m_concat_matmul_uniform_control",
    "n_concat_matmul_uniform_control",
)

# Both launch-policy selection and final validation must use the same set.
# These lowerings retain the hidden ORIGINAL grid while AutoBlockify iterates
# over the transformed grid. Eligibility still requires MIX, no blacklist,
# no persistent cap, and the owned v3 grid/effect contract below.
CV_AUTO_BLOCKIFY_LOWERINGS = (
    "batched_matmul",
    *CV_MASKED_BATCH_LOWERINGS,
    *CV_SPATIAL_LOWERINGS,
    "static_uniform_control_lanes_v1",
    "static_integer_lanes_v1",
)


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
    """Decode native proofs and record admission only after both TTIR checks pass."""
    try:
        return _admit_batch_rewrite(report, opt, layout_policy, batch_source)
    except RecursionError:
        # Older native proofs can exceed either the decoder or the signer stack.
        return BatchDecline("ANALYSIS_BUDGET_EXCEEDED", "ttir")


def _admit_batch_rewrite(report, opt, layout_policy, batch_source):
    import json
    if report.get("implementation_version") != opt.block_batching_implementation:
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
    refusal = vv_layout_refusal(report, current=True)
    if refusal:
        analysis = {key: report[key] for key in ("selected_axis", "operations", "layout", "computation")}
        return BatchDecline(refusal, "ttir", analysis=analysis)
    bind_plan(report["guard"], batch_source)
    report["admission"] = {"version": 1, "source": "proven", "layout": "proven", "memory_lowering": "pending"}


def _skip_vv_checks(report):
    return (report.get("owner") != "block_batching" or report.get("cv_mode") != "disabled"
            or report.get("lane_width", 1) <= 1)


def _row_rank(access):
    shape = access.get("original_shape")
    if not isinstance(shape, list) or any(type(d) is not int or d <= 0 for d in shape):
        return None
    # Distinguish scalar accesses from one-element rows.
    return max(1, sum(d != 1 for d in shape)) if shape else 0


def _independent_rows(rows, operations):
    """Source proof only. The memory lowering and runtime guard are checked separately."""
    return bool(rows) and not (operations.get("scf.for") or operations.get("scf.if")) and all(
        rank == 1 and a.get("control_flow_independent") is True and a.get("proof_scope") == "existing_guard_no_wrap"
        and not a.get("requires_layout_guard") and not a.get("symbolic_layout", a.get("symbolic_stride"))
        and a.get("action") == "Keep" and a.get("rewritten") is False and a.get("reason") == "ALREADY_STRUCTURED"
        and a.get("mask_class") == "independent_axes" for a, rank in rows)


def vv_layout_refusal(report, *, current=False):
    """Conservative structural matching for independent row pointwise bodies.

    Proven top-level rows may use the structured backend path. Incomplete
    layout evidence, shared accesses and control-flow bodies retain the
    existing refusal. No kernel names or measured timings enter this policy.
    """
    if _skip_vv_checks(report):
        return None
    # An unsupported symbolic bridge leaves coupled lane/local tail masks.
    # Structured lowering can implement their store as a full-tile read/select/
    # write, touching bytes owned by another program even when the source mask
    # proves disjoint writes. Require the layout proof before backend lowering.
    layout = report.get("layout", {})
    accesses = layout.get("accesses", [])
    if current:
        guard = report["guard"]
        grouped = report.get("vv_lowering") == "sequential_iterations_v1"
        checks = guard.get("layout_checks", [])
        if (not _matches_int(layout, "planner_version", 3) or not isinstance(layout.get("accesses"), list)
                or not isinstance(checks, list) or grouped != ("loop_schedule" in guard)
                or not isinstance(guard.get("accesses"), list)
                or len(accesses) != (0 if grouped else len(guard["accesses"])) or (not grouped and not accesses)):
            raise BatchCompileError("CANDIDATE_LAYOUT_MISMATCH", kind="InvalidArtifact", stage="ttir")
        pos = 0
        for i, a in enumerate(accesses):
            if (type(a) is not dict or not _matches_int(a, "access_id", i) or type(a.get("rewritten")) is not bool
                    or not _matches_int(a, "selected_grid_axis", guard["axis"])):
                raise BatchCompileError("CANDIDATE_LAYOUT_MISMATCH", kind="InvalidArtifact", stage="ttir")
            if a["rewritten"]:
                if pos >= len(checks) or type(checks[pos]) is not dict or not _matches_int(checks[pos], "access_id", i):
                    raise BatchCompileError("CANDIDATE_LAYOUT_MISMATCH", kind="InvalidArtifact", stage="ttir")
                pos += 1
        if pos != len(checks):
            raise BatchCompileError("CANDIDATE_LAYOUT_MISMATCH", kind="InvalidArtifact", stage="ttir")
    if layout.get("planner_version", 2) >= 3:
        if any(a.get("symbolic_bridge") not in ("not_required", "proven") for a in accesses):
            return "VV_SYMBOLIC_LAYOUT_NOT_PROVEN"
    elif any(a.get("reason") == "SYMBOLIC_LAYOUT_BRIDGE_UNSUPPORTED" for a in accesses):
        return "VV_SYMBOLIC_LAYOUT_NOT_PROVEN"
    rows = [(a, _row_rank(a)) for a in accesses]
    if any(rank is None for _, rank in rows):
        raise BatchCompileError("CANDIDATE_LAYOUT_MISMATCH", kind="InvalidArtifact", stage="ttir")
    operations = report.get("operations", {})
    if _independent_rows(rows, operations):
        return None
    if (not operations.get("tt.load") or not operations.get("tt.store")
            or any(operations.get(name) for name in ("tt.reduce", "tt.scan", "tt.dot"))):
        return None
    if (any(operations.get(name) for name in ("scf.for", "scf.if"))
            and not all(access.get("control_flow_independent") is True for access in accesses)):
        return None

    independent = any(access.get("mask_class") == "independent_axes" for access in accesses)
    if independent and all(
            access.get("action") == "Keep" and access.get("rewritten") is False and (
                (access.get("mask_class") == "independent_axes" and rank == 1) or
                (access.get("mask_class") == "shared" and rank in (0, 1))) for access, rank in rows):
        return "VV_POINTWISE_MEMORY_VIEW_REQUIRED"
    return None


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
        if (not isinstance(aggregation, dict) or type(aggregation.get("id")) is not int
                or aggregation["id"] != source_id):
            return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
        kind = aggregation.get("kind")
        if kind not in expected or aggregation.get("domain") != expected[kind]:
            return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
        axis = aggregation.get("original_axis")
        shape = aggregation.get("original_shape")
        targets = aggregation.get("mapped_operations")
        if (type(axis) is not int or not isinstance(shape, list) or not 0 <= axis < len(shape)
                or any(type(d) is not int or d <= 0 for d in shape) or not isinstance(targets, list) or not targets
                or (schedule == "program_lanes" and len(targets) != 1)):
            return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
        for target in targets:
            if not isinstance(target, dict):
                return "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
            prefix = target.get("batch_prefix")
            target_id = target.get("id")
            if (type(prefix) is not bool or (schedule == "sequential_iterations" and prefix)
                    or type(target_id) is not int or target_id < 0 or target_id in target_ids
                    or type(target.get("axis")) is not int or type(aggregation.get("lifted_axis")) is not int
                    or target.get("axis") != axis + int(prefix) or aggregation.get("lifted_axis") != target.get("axis")
                    or target.get("shape") != ([report["lane_width"]] + shape if prefix else shape)
                    or any(type(d) is not int for d in target["shape"])):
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
    if _skip_vv_checks(report):
        return None
    observation = report.get("layout", {}).get("lowering_observation")
    if (not isinstance(observation, dict) or observation.get("stage") != "ttadapter"
            or observation.get("scope") != "module" or any(
                type(observation.get(key)) is not int or observation[key] < 0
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
    layout = report.get("layout", {})
    observation = layout.get("lowering_observation", {})
    rows = [(a, _row_rank(a)) for a in layout.get("accesses", [])]
    row_copy = (_independent_rows(rows, report.get("operations", {})) and observation.get("stage") == "ttadapter"
                and observation.get("scope") == "module" and observation.get("indirect_load_ops") == 0
                and observation.get("indirect_store_ops") == 0 and type(observation.get("memref_copy_ops")) is int
                and observation["memref_copy_ops"] > 0)
    if (metadata.get("block_batching_factor", 1) <= 1 or report.get("owner") != "block_batching"
            or report.get("cv_mode") != "disabled" or not (lowering.get("dynamic_contiguous_copy") is True or row_copy)
            or not metadata["target"].arch.startswith("Ascend950") or metadata.get("mix_mode") != "aiv"
            or metadata.get("parallel_mode") != "simd"):
        return []
    lowering["structured_row_copy"] = row_copy
    lowering["libcall_inlining"] = bool(supports_inlining(compiler_path))
    return ["--enable-lib-call-no-inline=false"] if lowering["libcall_inlining"] else []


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
    if (not grouped or loop is None or report.get('cv_mode') != 'disabled'
            or metadata.get('program_grid_transforms') is not None or not _batch_grid_flags(metadata, mapped=False)):
        raise BatchCompileError('VV_LOOP_GRID_CONTRACT_MISMATCH', kind='InvalidArtifact', stage='validate')
    return True


def _validate_batch_grid(metadata, cv):
    """Check the exported launch mapping both at compilation and after cache lookup."""
    from .program_grid import ProgramGridContractError, normalize_program_grid_transforms
    report = metadata["block_batching"]
    guard = report.get("guard", {})
    axis, requested = report.get("selected_axis"), report.get("requested_axis")
    width = report.get("lane_width")
    axes = (axis, requested, metadata.get("block_batching_axis"), guard.get("axis"))
    factors = (width, report.get("requested_factor"), report.get("candidate_factor"),
               metadata.get("block_batching_factor"), guard.get("factor"))
    if (any(type(n) is not int for n in axes + factors) or axis not in (0, 1, 2) or axis != guard["axis"]
            or requested not in (-1, axis) or requested != metadata["block_batching_axis"] or not 2 <= width <= 64
            or any(n != width for n in factors)):
        raise BatchCompileError("CANDIDATE_LAYOUT_MISMATCH", kind="InvalidArtifact", stage="validate")
    if validate_vv_loop_contract(metadata):
        return
    mismatch = "CV_GRID_CONTRACT_MISMATCH" if cv else "VV_GRID_CONTRACT_MISMATCH"
    try:
        contract = normalize_program_grid_transforms(metadata.get("program_grid_transforms"))
    except ProgramGridContractError as error:
        raise BatchCompileError(mismatch, kind="InvalidArtifact", stage="validate") from error
    # The v3 parser guarantees three original extents and a single ceil-div.
    transform = contract["transforms"][0]
    if contract["version"] != 3 or transform["axis"] != axis or transform["factor"] != width:
        raise BatchCompileError(mismatch, kind="InvalidArtifact", stage="validate")
    if not _batch_grid_flags(metadata, mapped=True):
        raise BatchCompileError("CV_MAPPING_CONFLICT" if cv else "VV_MAPPING_CONFLICT", kind="InvalidArtifact",
                                stage="validate")


_FULL_TILE_LOWERINGS = ("rank3_full_tile_batch_v1", "rank3_full_tile_batch_v2")
_CV_LOWERINGS = {
    "independent_batch_v1": ("batched_matmul", "static_masked_lanes_v1", "static_uniform_control_lanes_v1",
                             "static_integer_lanes_v1", *CV_MASKED_BATCH_LOWERINGS, *_FULL_TILE_LOWERINGS),
    "spatial_concat_v1":
    CV_SPATIAL_LOWERINGS,
}


def _validate_lowering(report, cv):
    if cv:
        if (report.get("cv_lowering") not in _CV_LOWERINGS[report["cv_mode"]]
                or report.get("vv_lowering", "") not in ("", "disabled")):
            raise BatchCompileError("CV_LOWERING_CONTRACT_MISSING", kind="InvalidArtifact", stage="validate")
    elif (report.get("cv_mode") != "disabled" or report.get("cv_lowering", "") not in ("", "disabled")
          or report.get("vv_lowering") not in ("vector_lanes_v1", "sequential_iterations_v1")):
        raise BatchCompileError("VV_LOWERING_CONTRACT_MISSING", kind="InvalidArtifact", stage="validate")


def _validate_cv_contract(metadata):
    report = metadata["block_batching"]
    if report.get("cv_lowering") == "static_integer_lanes_v1":
        expected = dict(version=1, input_bits=8, accumulator_bits=32, lane_semantics="original_program_clone",
                        dot_rank=2)
        proof = report.get("guard", {}).get("cv_integer_contract")
        if type(proof) is not dict or proof != expected or any(
                type(proof.get(k)) is not int for k in ('version', 'input_bits', 'accumulator_bits', 'dot_rank')):
            raise BatchCompileError("CV_INTEGER_LANE_CONTRACT_MISSING", kind='InvalidArtifact', stage='validate')
    uniform_contracts = {
        "static_uniform_control_lanes_v1": ("original_program_clone", 2),
        "m_concat_matmul_uniform_control": ("spatial_concatenation", 2),
        "n_concat_matmul_uniform_control": ("spatial_concatenation", 2),
        "rank3_uniform_control_batch_v1": ("independent_batch", 3),
    }
    if report.get("cv_lowering") in uniform_contracts:
        semantics, rank = uniform_contracts[report["cv_lowering"]]
        proof = report.get("guard", {}).get("cv_control_flow_contract", {})
        if (type(proof) is not dict or not _matches_int(proof, "version", 1) or proof.get("lane_semantics") != semantics
                or proof.get("uniform_bounds") is not True or not _matches_int(proof, "dot_rank", rank)
                or type(proof.get("for_count")) is not int or proof["for_count"] < 0
                or type(proof.get("if_count")) is not int or proof["if_count"] < 0
                or proof["for_count"] + proof["if_count"] == 0 or type(report.get("operations")) is not dict
                or any(not _matches_int(report["operations"], "scf." + op, proof[op + "_count"])
                       for op in ("for", "if"))):
            raise BatchCompileError("CV_UNIFORM_CONTROL_CONTRACT_MISSING", kind='InvalidArtifact', stage='validate')
    if report.get("cv_lowering") in _FULL_TILE_LOWERINGS:
        if (metadata.get("enable_hivm_batch_matmul") is not True
                or report.get("guard", {}).get("require_full_masks") is not True):
            raise BatchCompileError("CV_FULL_TILE_BATCH_CONTRACT_MISSING", kind='InvalidArtifact', stage='validate')
    if report.get("cv_lowering") in CV_MASKED_BATCH_LOWERINGS:
        if (metadata.get("enable_hivm_batch_matmul") is not True or "require_full_masks" in report.get("guard", {})):
            raise BatchCompileError("CV_MASKED_BATCH_CONTRACT_MISSING", kind='InvalidArtifact', stage='validate')
        if (report.get("cv_memory_lowering") != "full_reduction_guard_v3"
                or report.get("guard", {}).get("require_same_fractal_bounds") is not True):
            raise BatchCompileError("CV_MASKED_BATCH_MEMORY_CONTRACT_MISSING", kind='InvalidArtifact', stage='validate')
        from .block_batching_guard import cv_reduction_axes
        if cv_reduction_axes(report["guard"]) is None:
            raise BatchCompileError("CV_MASKED_BATCH_DOT_CONTRACT_MISSING", kind='InvalidArtifact', stage='validate')
    if report.get("tail_policy") != "full_groups_only":
        raise BatchCompileError("CV_TAIL_CONTRACT_MISSING", kind='InvalidArtifact', stage='validate')
    _validate_batch_grid(metadata, cv=True)
    if metadata["auto_blockify_enabled"] and (report.get("cv_lowering") not in CV_AUTO_BLOCKIFY_LOWERINGS
                                              or metadata.get("mix_mode") != "mix"
                                              or metadata.get("has_auto_blockify_blacklist_op") is not False):
        return BatchDecline("CV_AUTO_BLOCKIFY_NOT_PROVEN", 'npubin')
    # v1 validates independent programs, not cross-program synchronization.
    # Standard MIX/AIC workspace and per-core CV synchronization are retained.
    locks = metadata.get("sync_block_lock_layout", 0)
    if type(locks) is not int or locks != 0:
        return BatchDecline("CV_GLOBAL_SYNC_NOT_SUPPORTED", 'npubin')
    task = metadata.get("bs_task_type", 0)
    if type(task) is not int or (task != 0 and task // 10 not in (1, 2, 3, 4)):
        raise BatchCompileError("CV_INVALID_TASK_TYPE", kind='InvalidArtifact', stage='validate')


def validate_compilation_result(metadata):
    # Reuse the normal launcher's callback/default-zero workspace contract.
    # Explicit invalid values must not silently become the default.
    workspace = metadata.get("workspace_size", 0)
    if type(workspace) is not int or workspace < 0:
        raise BatchCompileError("INVALID_WORKSPACE_SIZE", kind='InvalidArtifact', stage='validate')
    cv = _is_cv_report(metadata["block_batching"])
    if metadata.get("is_pure_simt") or metadata.get("mix_mode") not in (("mix", "aic") if cv else ("aiv", )):
        return BatchDecline("UNSUPPORTED_FINAL_EXECUTION_MODE", 'npubin')
    _validate_lowering(metadata["block_batching"], cv)
    if cv:
        decline = _validate_cv_contract(metadata)
        if decline is not None:
            return decline
    else:
        _validate_batch_grid(metadata, cv=False)
    metadata["block_batching"].update(
        compile_status="COMPILED_GUARDED",
        owner="block_batching",
        validation_policy=CV_VALIDATION_POLICY if cv else VALIDATION_POLICY,
        resource_validation="backend_compile_success",
        execution_mode_validation="standard_backend_metadata",
        internal_simt="not_inspected",
        workspace_bytes=workspace,
        workspace_source="callback" if "workspace_size" in metadata else "standard_backend_default",
    )


def validated_candidate_report(candidate, request, implementation_version):
    """Check the complete compiled candidate before publishing its report.

    Preserve the existing check order and shallow report-copy semantics.
    Runtime proof, lazy handle initialization and variant selection are separate.
    """
    import hashlib
    native_report = getattr(candidate.metadata, "block_batching", {})
    cv = _is_cv_report(native_report)
    if ((not cv and native_report.get("cv_mode") != "disabled")
            or native_report.get("compile_status") != "COMPILED_GUARDED"
            or native_report.get("validation_policy") != (CV_VALIDATION_POLICY if cv else VALIDATION_POLICY)):
        raise BatchCompileError("CANDIDATE_VALIDATION_MISSING", kind='InvalidArtifact', stage='validate')
    if (native_report.get("implementation_version") != implementation_version
            or native_report.get("lane_width") != request.factor
            or native_report.get("requested_axis") != request.axis):
        raise BatchCompileError("CANDIDATE_LAYOUT_MISMATCH", kind='InvalidArtifact', stage='validate')
    if cv and native_report.get("tail_policy") != "full_groups_only":
        raise BatchCompileError("CV_CONTRACT_MISMATCH", kind='InvalidArtifact', stage='validate')
    expected = getattr(candidate.metadata, "block_batching_binary_sha256", None)
    if expected != hashlib.sha256(candidate.kernel).hexdigest():
        raise BatchCompileError("CANDIDATE_BINARY_CHANGED", kind='InvalidArtifact', stage='validate')
    from .block_batching_guard import validate_plan_binding
    guard = native_report.get("guard", {})
    if (not validate_plan_binding(guard)
            or getattr(candidate.metadata, "block_batching_plan_sha256", None) != guard.get("plan_fingerprint")):
        raise BatchCompileError("CANDIDATE_PLAN_CHANGED", kind='InvalidArtifact', stage='validate')
    _validate_lowering(native_report, cv)
    _validate_batch_grid(candidate.metadata._asdict(), cv)
    return dict(native_report)
