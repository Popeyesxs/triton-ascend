# BlockBatching VV 合并中的 MLIR 算子接口复用方案

**评审稿 · 基线 `main-dev@92d724b32` · 只涉及 TTIR 编译期**

建议从 **VV 归约的跨区域传值** 开始。第一批建议只改 [ReductionModels.cpp](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ReductionModels.cpp#L34) 中的 `BatchAnalyzer::analyzeAggregation()` 和对应测试。用 `OpOperand` 定位一次使用，用 `scf::ForOp`、`scf::YieldOp` 和 `scf::IfOp` 取得该槽位的目标。保留现有行域传播、候选选择和改写。这样可以先验证遇到重复输入、多个结果和循环回边时，VV 的结论与基线逐项一致。

首批通过后，再分别评审逐元素算子的生成和连续列布局的闭包检查。每一步独立可撤销。**验收目标是减少手写 IR 解释，维持 VV 的支持范围、诊断、生成代码和启动行为。** 对可能改变结果或候选选择的修复另开变更。

## 1. 从原设计保留什么

原工作区的 `docs/ascend/triton_to_graph_foundation.md` 第 2、3、5 节提出按使用槽区分边、按控制流转发实参、隔离私有克隆。该草案未纳入基线。参考实现取自 `refactor/ttir-graph-foundation@1b15c8853`，下表中的路径相对该提交的 `third_party/ascend/lib/TritonToGraph/`。无需合并旧分支即可复核。

| 参考实现 | VV 中的具体用法 | 保留的边界 |
| --- | --- | --- |
| `README.md`、`GraphBase/ModuleGraphIndex.cpp` | TTIR 自身持有结构和 SSA。单跳定义用 `getDefiningOp<T>()`，块参数用 `BlockArgument`，遍历使用点用 `getUses()` | 不建第二份节点、边或模块索引。仍用 VV 现有的 access、loop、aggregation 编号 |
| `utils/ValueConsumers.cpp` 的 `ConsumerWalk::follow` | 由 `getInitArgs()` 的起始槽和当前 `OpOperand` 算出循环携带变量编号 | 不带入静态路径剪枝、穿透 `select` 和跨任意 region 的遍历。VV 仍保守合并可能的输入 |
| `Transforms/ReusePrograms.cpp` 的 `ProgramGroup::emit` | 先处理有专属语义的算子。普通叶子复用 typed op、trait、effect 查询和 MLIR clone | 不导入新的 program 映射、轴限制、准入规则或候选调度 |
| `utils/MemoryAnalysis.cpp` 的 `appendLocalAccesses` | 可参考如何读访存种类和副作用 | 不移植过滤恒假 mask 的行为。现有 VV 为每个通过分析的静态 load/store 保留身份 |

旧分支从 `0ec1efb87` 到 `1b15c8853` 移除了原 BlockBatching 头文件与实现共 50 个文件。此次仅复用相应的 MLIR 调用方式，保留 `main-dev` 的 `TritonToGraph` 构建目标和 `mlir::triton::cfg` 命名空间。不开新 pass，不修改 `GraphOptimizationPass`、CFG、DFG、MemorySSA、BlockAuto、Python worker、launcher 或 CV 策略。

## 2. 哪些地方可以动

VV 通过 [原生绑定](../../third_party/ascend/triton_ascend.cc#L127) 进入 [rewriteInSandbox](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.cpp#L2235)。`probeBlockBatching` 和 `rewriteBlockBatching` 都在克隆上调用 `rewriteImpl`。后者只有在成功且状态为 `REWRITTEN` 时才转移属性和模块体。`analyzeBlockBatching` 另有前置检查，按原模块统计操作，并强制 `semanticOnly=true` 后调用 probe。

```mermaid
flowchart TD
    A["原始 TTIR"] --> B["私有克隆 · 归一化 · 源算子校验"]
    B -->|VV| C["① analyzeAggregation · 按槽传播行域"]
    B -->|CV| D["初选轴 · analyzer.collect"]
    C --> D
    D -->|VV 自动选轴且允许布局优化| Q["③ probeColumnRegion · 闭包检查"]
    Q --> V["正式 analyzeVariation"]
    D -->|其余请求| V
    V --> D2["循环合法性 · 效果证明 · 选择策略"]
    D2 -->|VV SequentialLoop| E["按迭代分组 · 原 grid"]
    D2 -->|VV VectorLanes| F["rewriteBody · ② 逐元素叶子"]
    D2 -->|CV| G["矩阵策略 · 保持原路径"]
    F --> H["聚合对应 · grid ABI · 生成算子校验"]
    H -->|auto| I["③ rewriteViews · 独立布局克隆"]
    H -->|semantic_only| J["VV finalizer"]
    I --> J
    E --> J
    J --> K["发布 guard 和报告 · 仅成功的 rewrite 提交"]
```

图中序号表示建议的实施顺序。列探测内部用独立的 workspace 检查候选轴的变化性。确定轴后，正式分析还会考虑必须复制的 load。矩阵策略中的 `MatrixBatch` 也经过 `rewriteBody`，必须显式隔离。

| 位置 | 所有者及不变量 | 方案 |
| --- | --- | --- |
| [源校验](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.cpp#L870) | `collect` 递归收集 `scf.if/for`。reduce/scan 的 combiner 单独验证、计数。操作数类型、属性、字节类型、shape 预算、首拒原因有既定顺序 | 不替换成一次无条件 `module.walk`。不得把 combiner 当成普通逐元素代码 |
| [归约行域](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.cpp#L994) | 唯一调用点在 `!request.cv` 下，早于轴选择和调度选择 | 首批只读查询，同时覆盖两种 VV 调度的前置分析 |
| [变化性](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ControlFlowModels.cpp#L36) | 随轴变化的值、循环不动点、volatile 和需复制的 load，由现有 `BatchRewriteWorkspace` 保存 | 保留 `Unknown/Uniform/Varying`。行域和变化性分别维护，不互推 |
| [访问事实](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchAccessAnalysis.cpp#L511)、[效果证明](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.cpp#L690) | 原始坐标、整数位宽、地址根、mask、循环 ID、读写顺序和动态实参约束 | `isMemoryEffectFree` 仅辅助判定计算链。它无法证明跨 program 的无别名、访问范围或 lane 对应 |
| [计划及生成](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.cpp#L1211) | `SequentialLoop` 单独返回。`VectorLanes` 与 `MatrixBatch` 共用部分代码 | 第二批只在 `!request.cv && plan->strategy() == BatchStrategy::VectorLanes` 内处理普通单结果叶子 |
| [列布局](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchMemoryView.cpp#L385) | 源图探测可能改变自动选轴，生成图的闭包检查决定物理布局 | 第三批分别验证两个调用点，绝不跨克隆复用查询结果 |

## 3. 第一批实现细节 · 同槽转发行域

### 3.1 现有问题与接口

对于 `tt.reduce`，行域是第一次归约后仍需彼此独立的维度集合。若后续归约又合并了其中的非单例维度，当前 VV 无法保证等价。`analyzeAggregation` 已按 `Value::getUses()` 前向遍历，但用 `operandNumber - 3` 解释 `scf.for` 的初值，并在 init 和 yield 两处分开实现相同的目标选择。硬编码恰好符合当前布局，迁移无需改变任何合法输入的结论。

在 `ReductionModels.cpp` 的匿名命名空间内增加一个文件私有查询。输入是一次使用，输出最多两个借用的 `Value`。无堆分配、无递归、不存储边。按现有 for/yield 分支调用，其他 op 沿用原路径。下列代码展示完整的单步契约。

```cpp
struct RowTargets {
  Value iterArg;
  Value result;
};

static FailureOr<RowTargets> getRowTargets(OpOperand &use) {
  Operation *owner = use.getOwner();
  unsigned slot = use.getOperandNumber();
  auto loop = dyn_cast<scf::ForOp>(owner);
  if (loop) {
    auto inits = loop.getInitArgs();
    if (inits.empty() || slot < inits.getBeginOperandIndex())
      return RowTargets{};  // 循环上下界和步长
    slot -= inits.getBeginOperandIndex();
    if (slot >= inits.size())
      return failure();
  } else {
    auto yield = cast<scf::YieldOp>(owner);
    Operation *parent = yield->getParentOp();
    if (auto branch = dyn_cast<scf::IfOp>(parent)) {
      if (slot >= branch.getNumResults())
        return failure();
      return RowTargets{Value{}, branch.getResult(slot)};
    }
    loop = dyn_cast<scf::ForOp>(parent);
    if (!loop)
      return RowTargets{};  // 维持旧分支对其他父操作的处理
  }
  auto args = loop.getRegionIterArgs();
  if (slot >= args.size() || slot >= loop.getNumResults())
    return failure();
  return RowTargets{args[slot], loop.getResult(slot)};
}
```

调用放在原 `if (!budget--)` 之后和 `tt.reduce` 分支之前，替换原来的两个控制流分支。保留 `inconsistent()` 与 `reject(...)` 的区别。`getBeginOperandIndex()` 只在非空区间上调用，先判断下界再做无符号减法。仓内 [InterCoreTransferAndSync.cpp](../../third_party/ascend/lib/DynamicCVPipeline/SplitDataflow/InterCoreTransferAndSync.cpp#L1714) 也使用了该区间接口。

```cpp
if (isa<scf::ForOp, scf::YieldOp>(op)) {
  auto targets = getRowTargets(use);
  if (failed(targets))
    return inconsistent();
  if (targets->iterArg)
    merge(targets->iterArg, inputRows, inputUnknown);
  if (targets->result)
    merge(targets->result, inputRows, inputUnknown);
  continue;
}
```

| 使用点 | 传播目标与顺序 |
| --- | --- |
| `for` 的上下界、步长或空 init 区间 | 无。归纳变量不进入携带槽 |
| `for.init[i]` | `iterArg[i]`，再到 `result[i]`。保留零次迭代直接传递初值的可能 |
| 循环体 `yield[i]` | `iterArg[i]`，再到 `result[i]`。回边按 yield 的目标槽，允许来源换序 |
| `if` 任一分支 `yield[i]` | 只到对应 `if.result[i]`。不把某一槽的行域扩散给所有结果 |
| `tt.load/store` | 终止计算行域传播，访存关系由独立分析负责 |
| 其余 op | 保留 reduce、形状、同 rank 广播、Elementwise 和 IndexCast 的现有规则。未知坐标保持 unknown |

### 3.2 必须维持的不动点

1. 保留 `function->walk` 中的 reduce 种子与顺序。非单例归约后，在每个输出上标记仍然非单例的维度。scan 不新建归约种子。
2. 仍用 [mergeRows](../../third_party/ascend/include/TritonToGraph/BlockBatching/BatchRewriteWorkspace.h#L76) 做位集合并，unknown 只能从假变真。状态增长才重新入栈，不能靠全局 `visited<Value>` 跳过回边。保留 `pop_back_val()`、原生 use 顺序和先参数后结果的入栈顺序。
3. 每个被检查的 `OpOperand` 扣一次预算，即使同一用户重复使用同一个值。维持 65,536 次上限和触发点。每次槽查询只按下标取值，不扫描全部 init，不额外遍历函数。
4. `VV_MULTI_AXIS_REDUCTION_NOT_SUPPORTED`、`VV_AGGREGATION_DOMAIN_NOT_PROVEN`、`VV_AGGREGATION_ANALYSIS_BUDGET_EXCEEDED` 仍是有定位的正常拒绝。槽位不一致走 `INVALID_BATCH_AGGREGATION_STATE` 内部错误，禁止把损坏状态解释成无依赖。不要增加对 `scf.while` 或多块入口的支持。

### 3.3 用两个槽说明为什么要保留每条边

取现有 [tile_reduction_ir](../../third_party/ascend/unittest/pytest_ut/test_block_batching_compiler.py#L239) 的 `4×4` tile。沿轴 1 归约得到 `%r : tensor<4xf32>`，行域为 `{0}`。`%z` 是同类型零常量。将第二次归约的输入改成下列循环的 `%pair#1`。

```mlir
%pair:2 = scf.for %i = %lo to %n step %one
    iter_args(%a = %r, %b = %z) -> (tensor<4xf32>, tensor<4xf32>) : i32 {
  scf.yield %b, %a : tensor<4xf32>, tensor<4xf32>
}
```

- 初值槽 0 将行域传给 `%a` 和 `%pair#0`。`%a` 在 `yield` 的槽 1 被使用，继续传给 `%b` 和 `%pair#1`。再次沿槽 0 回传时集合不再增长，求解停止。随后沿轴 0 归约 `%pair#1` 必须报 `VV_MULTI_AXIS_REDUCTION_NOT_SUPPORTED`。
- 若 `yield %a, %b`，槽 1 只携带零值，不能因槽 0 有行域而触发上述拒绝。后续合法性仍由原有流程决定。
- 若 `%a = %r, %b = %r`，两条 init 边必须都处理。只取第一个匹配 `%r` 的位置会漏掉槽 1。
- 保留动态次数、零次和一次循环的保守合并行为。即使能够静态证明不执行，也不在这次迁移中增加剪枝。

建议把下面的用例附在现有 `tile_reduction_ir` 后。它直接使用项目的解析器和原生绑定，先在基线验证，再用于候选分支。代码为拟议测试，未写入测试目录。

```python
@pytest.mark.parametrize("second,backedge", [("z", "%b, %a"), ("r", "%a, %b")])
@pytest.mark.parametrize("policy", ["semantic_only", "auto"])
def test_vv_aggregation_keeps_each_loop_slot(tmp_path, second, backedge, policy):
    text = tile_reduction_ir("direct")
    marker = '    %last = "tt.reduce"(%r)'
    assert text.count(marker) == 1
    text = text.replace(marker, f"""    %lo = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %z = arith.constant dense<0.0> : tensor<4xf32>
    %pair:2 = scf.for %i = %lo to %n step %one iter_args(%a = %r, %b = %{second}) -> (tensor<4xf32>, tensor<4xf32>) : i32 {{
      scf.yield {backedge} : tensor<4xf32>, tensor<4xf32>
    }}
    %last = "tt.reduce"(%pair#1)""")
    module = parse(tmp_path, text)
    assert module.verify()
    before = str(module)
    report = ascend.passes.ttir.rewrite_block_batching(module, 3, 1, policy)
    assert report["compile_status"] == "REJECTED"
    assert report["reason"] == "VV_MULTI_AXIS_REDUCTION_NOT_SUPPORTED"
    assert report["operation"] == "tt.reduce"
    assert str(module) == before
```

**本次设计验证范围。** 用临时 C++ 模型分别运行基线的 for/yield 分支和文中的查询、调用片段。模型用整数标识目标值，模拟当前 SCF 的三个控制操作数、连续初值区间和两类 yield。令携带槽数从 0 到 128，枚举每个控制槽、初值槽、for 回边及 if 两个分支的 yield，共 33,411 次，返回的目标及顺序相同。另将每个非空例子的结果数减一，检查最后一个槽的 512 种不一致情况，均触发内部错误。已用现有 fixture 生成上述两组输入文本。模型只检查单步映射，尚未用真实 MLIR 构建、解析、运行完整不动点或进行设备测试。

## 4. 第二批 · 逐元素算子如何复用 MLIR

### 4.1 准入、结构和生成分别由谁决定

[BatchOps.def](../../third_party/ascend/include/TritonToGraph/BlockBatching/BatchOps.def) 含 185 项，B/E/R/S 分别为 87/66/20/12。95 项标为 implemented，其中 65 项归入 Elementwise。此数包含不同上下文可用的算子，不能推导出 95 项都能用于 VV。65 项的 inactive 策略为 Preserve 40、IEEE 10、Divide 8、Shift 3、FloatToInt 2、Positive 1、Zero 1。

| 需要回答的问题 | 复用接口 | VV 仍要检查的事项 |
| --- | --- | --- |
| 该操作是否已开放 | [lookupBatchOp、verifyBatchAttributes](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchOpRegistry.cpp#L65) | 保留 implementation、model、属性、类型、上下文和原拒绝优先级。未登记、Deferred、Rejected 均不能由 trait 放行 |
| 输入与结果如何连接 | `getOpOperands()`、`getOperandNumber()`、`getResults()`、typed getter | 保留每个输入槽、结果槽及原始位置。零结果写和多结果算子各走专用路径 |
| 是否可走普通逐元素生成 | `hasTrait<OpTrait::Elementwise>()`、`isMemoryEffectFree`、`isSpeculatable`、region/result 数 | 只在已开放的子集选择更简单的生成方法。任何一项无法确认都走原实现。副作用、推测执行安全和失活输入安全是三项独立判定 |
| 新结果类型是什么 | `RankedTensorType`、typed result、已有 `liftedType/lift` | 由 VV 决定新前缀 `F` 和广播方向。比较结果为 i1，转换结果保留目标元素类型。不能照抄首个输入类型 |
| 生成后是否可发布 | `IRRewriter`、`IRMapping`、`verify(module)` | 仍做生成算子闭包检查、绑定类型检查、聚合及效果对应、grid 和 ABI 复核 |

具体反例可从 [TritonOps.td](../../include/triton/Dialect/Triton/IR/TritonOps.td#L193) 和 [TritonAscendOps.td](../../third_party/ascend/include/Dialect/TritonAscend/IR/TritonAscendOps.td#L68) 复核。`tt.addptr`、`tt.ptr_to_int`、`tt.int_to_ptr` 声明了 Elementwise 和 Pure，注册表却归入 Memory，指针往返还有专用验证。`ascend.mod` 声明 Pure，未声明 Elementwise，仍由 VV 的 Divide 策略支持。即使是 `arith.addi`，非默认 overflow flags 也必须按原策略拒绝。

### 4.2 最小生成路径

在 [rewriteBody 末端](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.cpp#L2101) 做局部分流。优先保留 PID、grid、SCF、指针往返、uniform clone、形状、归约、dot 和 load/store 专用处理。建议分两次提交。

1. **先只做对照。** 用测试构建在该位置记录原 descriptor、算子 trait、effect、是否可推测、结果数量和每个输入槽是否需要保护。仅统计已到达此分支的真实操作实例。现有模型照常生成。无须增设前端参数、报告字段或运行时开关。
2. **验证后再替换普通叶子生成。** 首选已通过校验、模型为 Elementwise、策略为 Preserve、arith/math 方言、无 region、单结果且上述三项 MLIR 查询均肯定的操作。以 `arith.addf`、`arith.cmpi`、`arith.select` 和 `math.fma` 为测试锚点。只复用本次查到的 descriptor。缺条件时调用已有 [ElementwiseModels](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ElementwiseModels.cpp#L44)。若新分流没有消除重复代码或增加编译开销，保留原 clone 路径，停止此步。

```text
原 descriptor 和结果 schema 检查
  → 目标 shape = [F] + 原结果 shape
  → 按原槽遍历，每个 operand 使用自己的元素类型做 lift
  → 沿用 needsBatchActiveMask / liveFor / prepareBatchElementwiseOperands
  → 普通叶子按有序 operands 构造，专用算子仍走原模型
  → 校验结果类型并逐结果 bindGenerated
```

普通叶子可参考 [BatchLoopTransform.cpp](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchLoopTransform.cpp#L108) 的 clone 和 `setOperands`。生成前验证槽数、非空绑定和类型，生成后保留位置、属性和操作属性存储。只修改新副本，避免以源值做全局替换。直接使用有序输入时，不再为同一个叶子逐项建立 `Value → Value` 哈希表。涉及 region 或捕获值仍用现有 `cloneOperands` 完整重绑，禁止把源 IR 中的值遗留到副本。沿用当前插入块内的 lift、mask 缓存，兄弟分支不能互借定义。

**第一个正例。** 对 `vv-lanes.mlir` 的 `%result = arith.addf %v, %gv`，`F=3`，`%v` 已经随 program 变化，`%gv` 是原 grid 派生的共享张量。前者形状为 `[3,4]`，后者从 `[4]` 经 `[1,4]` 广播至 `[3,4]`。新 addf 仍保留两个槽，返回 `tensor<3x4xf32>`。若原 grid 为 5，第二组的逻辑 PID 是 3、4、5，最后一条 lane 失活，写入掩码仍为原 mask 与 live 的交集。归约案例中，随 lane 变化的 `[4,4]` 沿轴 1 归约要变成 `[3,4,4]` 沿轴 2 归约，得到 `[3,4]`。共享归约保持原轴。不能沿新增的轴 0 归约。

### 4.3 两类需要独立验证的行为变化

**同值占两个输入槽。** `prepareBatchElementwiseOperands` 对 `arith.divsi %x, %x` 的失活输入分别构造 `select(live, x, 0)` 与 `select(live, x, 1)`。[现有 clone](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ElementwiseModels.cpp#L110) 逐次执行 `mapping.map(original, value)`，相同 key 最后只有一个映射。这里存在丢失槽位差异的风险。它不等于已证实有效 lane 计算错误。单独测试生成 IR 中的两条边、标记、尾部无越界和有效输出。若重现，独立提交按槽位绑定的修复，并明确记录允许的 IR 差异。`pow(x,x)` 的底数和动态指数也需要分开检查。

**扩大执行域。** 不能把危险运算的结果再做一次 select 当作保护。整数除余先保护分母，移位及 float-to-int 先保护输入。`arith.ceildivui` 保留 `divui + remui + cmpi + extui + addi` 的精确展开。`tt.extern_elementwise` 保留纯函数、空库名和路径、符号、参数个数、f32 及指数常量范围检查。`tt.bitcast`、指针、IEEE 类和 combiner 暂不进入简化生成。

## 5. 第三批 · 按使用槽检查列布局的闭包

[BatchMemoryRewriter::closedUsers](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchMemoryView.cpp#L424) 当前遍历 `getUsers()`，判断某个 store 的 value 是否等于正在跟踪的值。若同一个值同时出现在数据槽和 mask 槽，单看使用者无法识别这两条边的职责。仓内 [blockDataOnlyArguments](../../third_party/ascend/lib/BlockAuto/Analysis.cpp#L800) 已有按使用槽比较的做法。

- 首次改动仅把循环改为 `for (OpOperand &use : value.getUses())`，以 `use.getOwner()` 取用户，保留原判断。测试中并行记录 `&use == &store.getValueMutable()` 是否与旧判定相同。该 getter 只用于比较槽位身份，不改写 operand。
- `supports` 继续从定义反查，要求同块、预期形状、受支持的单结果无区域操作。`closedUsers` 继续正向检查所有用户。每个加载的 visited、当前编辑对象的 checked、4,096 预算和常量/标量最多 64 层追溯保持原样。不把某一分支成功当成整个子图闭合。
- `probeColumnRegion` 面向源 TTIR，要求证明整列可用、共享标量不随候选轴变化且无待引入的危险输入保护。显式 axis、`semantic_only` 和 CV 不进入自动列探测。探测失败保留原有选轴逻辑。
- `rewriteViews` 对生成 TTIR 的独立克隆重新证明闭包。原有 PointwiseRegion 不兼容时保持 `Keep / EXPENSIVE_LAYOUT_BRIDGE`。通过证明的 `materializeRegion` 只消费已绑定的 load，禁止复制读效果。结构错误仍返回失败。
- 在真实可达的 IR 上若出现旧判断与精确槽位判定差异，先保存前后 TTIR 和 axis/layout 报告，再单独评审是否收紧。若前置类型或 mask 规则已排除了情况，记录拒绝位置，用局部测试覆盖槽位语义。不得通过放宽源校验来制造覆盖率。

### 暂缓的复用

| 候选 | 暂缓原因 |
| --- | --- |
| 统一 `tt.trans`、`tt.expand_dims`、`tt.reshape` 的处理 | 可以共享 `getOrder()/getAxis()` 等读取。`trans` 地址反推为 `in[order[j]]=out[j]`，行域正推为 `rowsOut[j]=rowsIn[order[j]]`，生成时为 `[0, order+1]`。三个问题的方向和失败条件各异。`sourceAxes` 和 `rewriteBatchShape` 还服务 CV |
| 用 `getUsedValuesDefinedAbove` 提取 combiner 捕获 | 先核对首次出现顺序、去重、内部块参数和返回捕获。`getBatchCombinerCaptures` 也用于 CV，首批不修改 |
| 用通用依赖查询替换 `hasPureDataDependency` | 现有查询从唯一末端 store 的 **value** 反查指定 load，只经过无 region 且无内存效果的生产者，预算为 8,192 次出栈。共享地址、仅经 store mask 或另一条 load 的路径都不能替代这项证明 |
| 新建 TableGen `OpInterface`、全局外部模型、跨 pass 缓存 | 当前只需已有 typed getter、原生 SSA 和少量局部语义。若后续有两个独立消费者需要完全相同的查询，先在 BlockBatching 私有范围合并，再依据重复次数和实测开销决定是否扩大范围 |

## 6. 状态寿命、失败与回滚

`Operation *`、`Value`、`OpOperand &` 只在所属克隆和当前读写阶段使用。一个查询结束后不缓存 `OpOperand *`。第一批的 `RowTargets` 在单次循环内消费。无新增的 `AnalysisManager`、模块状态、TLS、持久缓存或 IR 标记。

| 边界 | 必须保留的现有行为 |
| --- | --- |
| 归一化 → 源校验 | `normalizeBatchMemory` 和 identity reshape 清理可能替换 op。所有新查询读取清理后的 IR。不得把源 IR 自带的 `__vv_aggregation_id` 或 `__vv_effect_id` 当作内部证明 |
| 校验 → 发布计划 | `BatchFacts` 持有值事实，`BatchPlan::createChecked` 负责 axis、factor、strategy、layout、effect 及 terminal read ID 一致性。`BatchRewriteWorkspace` 持有临时绑定。`markVvAggregations` 在源校验后执行，不对带私有标记的源 op 重新跑属性白名单 |
| 源 IR → 语义 IR | `VectorLanes` 在删源前比较源与生成访存，调用 `invalidateSource()`。`SequentialLoop` 在分组前标记效果并清空源引用。聚合对应按实际生成轴、形状和数量检查 |
| 语义 IR → 布局 IR | 布局克隆用自身 `IRMapping` 定位操作。`rewriteViews` 可能整体替换模块体，返回后 `invalidateGenerated()`。只让拥有自身数据的计划和最终布局结果跨越这个边界 |
| [最终检查](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewriteFinalizer.cpp#L56) → 提交 | `VectorLanes` 每个源效果恰有一个目标，grid v3 只有一个 transform，附加三个原 grid 范围参数。`SequentialLoop` 保持 grid 与签名，分组循环内的每个源效果对应 `F` 或 `F+1` 个静态目标，循环外仍为一个。检查读写种类、volatile、cache、evict，清除私有标记并验证模块 |
| 未命中、正常拒绝、内部错误 | 可选简化不适用时沿用旧实现。VV 无法证明合法时保留原拒绝报告和未修改的调用者 IR。已有的待定 guard 仅用于诊断。内部映射或 verifier 错误原样报错，不降级为正常拒绝。只有 finalizer 成功后才允许 `publishBatchAppliedRewrite` 发布可执行 guard |

## 7. 差分验收与提交拆分

### 7.1 逐入口比较

固定 A 为 `92d724b32`，B 为在 A 上增加当前一批改动的版本。仓库记录的 `upstream/main-dev@6245fc7e5` 领先 56 个提交，两个版本的 TritonToGraph 头文件、实现、绑定和 BlockBatching 原生测试一致。若先更新主线，则 A、B 同步重建，避免混入选择策略或缓存变化。两套产物用独立进程，记录源码提交、`libtriton` 加载路径、LLVM、CANN、SoC 和构建选项。固定源文件内容、路径和请求，每次重新解析，避免成功改写污染下个样本。先固定 factor，随后单独覆盖自动选择。

| 对照 | 判定 |
| --- | --- |
| `ascend.passes.ttir.block_batching_registry()` | 全部行、字段和顺序一致，含策略、类型范围和实现版本。纯等价迁移保持 C++ 和 Python 的版本 56 |
| `analyze_block_batching` | 对比 A/B 的完整报告，确认输入 IR 不变、`applied_factor=1`、`owner=none`。其 `operations` 来自原模块，不能直接与归一化后 rewrite 的统计比较 |
| C++ `probeBlockBatching` | 同请求 A/B 对照。独立验证 probe 不提交。可额外对照相同 `BatchRequest` 的 rewrite 报告，不能要求强制 `semantic_only` 与 `auto` 选到同一调度 |
| `rewrite_block_batching` | 对每种策略分别比对 `compile_status`、首拒原因及定位、操作计数、selected axis、lane width、VV/CV lowering、tail policy、structured masks。解析非空 `guard_json/layout_json/computation_json` 后逐字段比对，数组顺序和 ID 不可重排。分别保留空串与空对象 |
| 模块及执行 | 分析、拒绝、禁用均要求本次调用前后 `str(module)` 完全相同。成功路径先检查 `module.verify()`，再比较同一打印配置的 TTIR、入口签名、grid、效果、聚合和标记。实卡核对实际是否应用、物理 grid、有效输出与未写入哨兵区，防止两边都回退造成假通过 |

### 7.2 测试矩阵

| 组别 | 输入 | 预期或核对点 |
| --- | --- | --- |
| 首批正反例 | `tile_reduction_ir` 的 direct、elementwise、singleton、transpose、loop、branch、row、loop_row | 前六类拒绝跨行归约，后两类保留独立行。另测单例源维度、展平后未证实的行域，区分两种拒绝原因 |
| 首批新增 | 双初值重复、双槽交换/不交换、if 两结果只有一槽带行域、嵌套 if/for、零次及一次循环 | 按槽对应，无跨槽误传，无静态剪枝。正例要验证未携带行域的另一结果。用两条不同失败路径核对首拒位置 |
| 首批边界 | 空 init、首尾槽、128 个 iter_args、重复 use、回边二次增长、预算边界 | 单步测试检查目标和顺序。通过局部分析测试覆盖 65,536 与 65,537 次 use，避免先被入口或变化性预算截断 |
| 逐元素 | 同值加法、比较、标量条件 select、fma、移位、float-to-int、同值除法、ceildivui、合法/非法 extern | 生成槽位和类型完整，安全 select 位于运算之前。非默认 fastmath、overflow、未知属性不得放行。重复输入的潜在行为修复独立验收 |
| 布局与副作用 | 同块菱形图、一个逃逸用户、同值多槽、列布局源探测与生成图、恒假 mask、volatile、间接读、联合标量写 | 轴选择和布局报告不漂移。access ID、terminal read、效果证明、拒绝和回退保持一致 |
| 调度与 ABI | `factor=1,2,3,8,64,65`，`axis=-1,0,1,2`，自动和语义两策略，空 grid、`G<F`、余组、完整组、循环余数 | 1 禁用，65 超过 lane 上限，其余按合法请求逐入口比较。非二次幂保持真实 F。覆盖保留 grid 的迭代分组与新增隐藏参数的 lane 分组 |
| 负向隔离 | 关闭 CV 时出现 dot、显式 CV 的三种矩阵策略、动态 guard 别名/溢出/恢复、普通图优化用例 | CV 路径不调用新查询或生成逻辑。比较不支持原因、原 grid、候选和实际启动。检查 warm launch 没有新增图查询 |

用已有的 [compiler](../../third_party/ascend/unittest/pytest_ut/test_block_batching_compiler.py#L239)、[memory](../../third_party/ascend/unittest/pytest_ut/test_block_batching_memory.py#L163)、[runtime](../../third_party/ascend/unittest/pytest_ut/test_block_batching_runtime.py#L268)、[e2e](../../third_party/ascend/unittest/pytest_ut/test_block_batching_e2e.py#L252) 测试承载回归。lit 入口是 [Inputs/rewrite.py](../../third_party/ascend/unittest/Conversion/General/BlockBatching/Inputs/rewrite.py)，它调用生产绑定。不要假设存在独立的 `triton-opt -block-batching` pass。

以下命令从仓库根目录运行。前提是对应版本的 Ascend Python 包和原生扩展已构建并加载，CMake 已配置 `TRITON_BUILD_UT=ON`，配套 LLVM 工具可用。最后一组需要支持的 NPU。

```sh
T=third_party/ascend/unittest
BUILD=$(python -c 'from python.build_helpers import get_cmake_dir; print(get_cmake_dir())')
D="$BUILD/$T"
python -c 'from triton._C import libtriton; print(libtriton.__file__)'

python -m pytest -q "$T/pytest_ut/test_block_batching_compiler.py" \
  -k 'aggregation or reduction or flattened or provenance or effect_markers'

cmake --build "$BUILD" --target triton-opt TestAscendBatchRewriteWorkspace \
  TestAscendBatchEffectProjection TestAscendBatchAffineProfiles
ctest --test-dir "$D" --output-on-failure --no-tests=error \
  -R '^TestAscendBatch(RewriteWorkspace|EffectProjection|AffineProfiles)$'
lit -sv "$D" --filter='BlockBatching/|block_batching_safe_select|TritonToGraph/'
python -m pytest -q "$T/pytest_ut/test_block_batching_compiler.py" \
  "$T/pytest_ut/test_block_batching_memory.py" \
  "$T/pytest_ut/test_block_batching_runtime.py"

python -m pytest -q "$T/pytest_ut/test_block_batching_e2e.py::TestVV" \
  "$T/pytest_ut/test_block_batching_e2e.py::TestMemoryViews" \
  "$T/pytest_ut/test_block_batching_e2e.py::TestCV"
```

### 7.3 提交顺序和停止条件

| 顺序 | 文件范围 | 合入依据 |
| --- | --- | --- |
| 0 · 基线 | `test_block_batching_compiler.py` 新增多槽正反例，保存同输入、同请求的 A 版结果 | 先确认基线本身的行为。若新用例发现基线缺陷，单独记录，不让等价重构承担修复 |
| 1 · 行域 | `ReductionModels.cpp` 私有查询和 `analyzeAggregation` 调用点 | 原诊断、逐槽传播、调度、IR 和报告无差异。可在此结束首轮，保留所有后续步骤为可选项 |
| 2 · 普通逐元素 | `BatchRewrite.cpp`，必要时 `ElementwiseModels.cpp` 及其局部声明，补充 lit | 先做测试对照，证明能消除重复构造且保持生成结果。CV、特殊策略及未知算子均未被重新解释 |
| 3 · 列布局 | `BatchMemoryView.cpp` 和 `test_block_batching_memory.py` | 按源探测、生成图分别核对闭包、自动选轴和布局回退。任何行为改变移出本批 |
| 独立修复 | 仅在复现后处理重复输入安全值、数据槽与 mask 混用等问题 | 单独提供最小复现、基线风险、预期差异及设备结果，重新评估缓存版本。不得混入等价重构 |

**成本检查。** 对没有归约的逐元素算子、单个归约、多槽循环和多次共享使用分别计时。先在相同版本做 A/A，随后固定 CPU、编译参数和缓存条件交错运行 A/B。单列已解析 TTIR 上的分析与改写、冷编译、预热 host 提交和设备时间，报告样本数、P50、P95 及波动范围。计数轮和计时轮分开。首批要求新增全函数遍历、模块克隆、持久索引和 launch 查询次数都为零。若出现超过基线噪声的可重复回退，定位到具体步骤后撤回该步。这里不预设加速比例。

**回滚。** 每批只替换一个调用点或一组紧密相关的操作。回退对应提交即可恢复旧路径，保留新增的基线测试。若出现访问 ID 漂移、首次诊断变化、ABI 变化、CV 命中新路径或编译结果不一致，应停止扩大迁移范围。无需为过渡期引入用户可见的版本开关。
