# BlockBatching VV 合并中的 MLIR 算子接口复用方案

**基线 `main-dev@92d724b32`，工作分支 `codex/vv-mlir-reuse`。** 本文记录第二版方案和后续整条 VV 合并路径的实现。第 8.1 节的 Ascend 950 结果只覆盖第一阶段。第 9 节记录首轮完整重构。第 10 节说明 R47 至 R60 的证明、运行时协议和接口迁移。

| 环节 | 当前实现及边界 |
| --- | --- |
| 候选与启动 | [block_auto.py](../../third_party/ascend/backend/block_auto.py) 统一候选选项和拒绝缓存。[block_batching_report.py](../../third_party/ascend/backend/block_batching_report.py) 消费原生证明。[ExecutionContract](../../third_party/ascend/backend/block_batching.py) 检查网格、核数、捕获状态与运行时 guard |
| 通用分析 | [SCFValueFlow.h](../../third_party/ascend/include/TritonToGraph/Analysis/SCFValueFlow.h) 处理传值槽和单调布尔属性的循环不动点。[AffineCoefficient.h](../../third_party/ascend/include/TritonToGraph/Analysis/AffineCoefficient.h) 用 MLIR 提取常量与动态系数。两者均不依赖 BlockBatching |
| 计划 | 通过请求预检后，[BatchRewrite](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.h) 创建私有克隆，保存分析、效果证明、计划和报告。变化性、步长准入、地址规则、调度和拒绝原因由优化侧决定。保留 `batchLoopCarriesValues` 及现有循环辅助接口 |
| 生成 | [rewriteVV](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.cpp) 选择按迭代分组或按 program 扩展。[LaneEmitter](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchLaneRewrite.cpp) 消费已接受的计划。[rewriteCV](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchMatrixRewrite.cpp) 单独选择矩阵策略。只有矩阵批处理与 VV 的向量路径共用 lane 生成器 |
| 物理布局与发布 | [内存视图](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchMemoryView.cpp) 先证明子图闭合，再构造掩码、指针和访存。归约对应关系保留为对象，退出时序列化一次。只有已验证的重写能发布可执行 guard |

第 9 节对应的首轮完整改写生产代码净减 **346 行**，含测试及测试配置净减 **17 行**，文档另计。R36 至 R46a 在 R35 的基础上再净减 **202 行**生产代码，累计比上述主干基线少 **771 行**。保留 TTIR 入口，报告版本变化见第 10 节。第 1 至 8 节的分批计划用于追溯原始约束。

## 1. 从原设计保留什么

原工作区的 `docs/ascend/triton_to_graph_foundation.md` 第 2、3、5 节提出按使用槽区分边、按控制流转发实参、隔离私有克隆。该草案未纳入基线。参考实现取自 `refactor/ttir-graph-foundation@1b15c8853`，下表中的路径相对该提交的 `third_party/ascend/lib/TritonToGraph/`。无需合并旧分支即可复核。

| 参考实现 | VV 中的具体用法 | 保留的边界 |
| --- | --- | --- |
| `README.md`、`GraphBase/ModuleGraphIndex.cpp` | TTIR 自身持有结构和 SSA。单跳定义用 `getDefiningOp<T>()`，块参数用 `BlockArgument`，遍历使用点用 `getUses()` | 不建第二份节点、边或模块索引。仍用 VV 现有的 access、loop、aggregation 编号 |
| `utils/ValueConsumers.cpp` 的 `ConsumerWalk::follow` | 由 `scf::ForOp::getNumControlOperands()` 和当前 `OpOperand` 算出循环携带变量编号 | 不带入静态路径剪枝、穿透 `select` 和跨任意 region 的遍历。VV 仍保守合并可能的输入 |
| `Transforms/ReusePrograms.cpp` 的 `ProgramGroup::emit` | 先处理有专属语义的算子。普通叶子复用 typed op、trait、effect 查询和 MLIR clone | 不导入新的 program 映射、轴限制、准入规则或候选调度 |
| `utils/MemoryAnalysis.cpp` 的 `appendLocalAccesses` | 可参考如何读访存种类和副作用 | 不移植过滤恒假 mask 的行为。现有 VV 为每个通过分析的静态 load/store 保留身份 |

旧分支从 `0ec1efb87` 到 `1b15c8853` 移除了原 BlockBatching 头文件与实现共 50 个文件。此次仅复用相应的 MLIR 调用方式，保留 `main-dev` 的 `TritonToGraph` 构建目标，现有特性代码仍在 `mlir::triton::cfg` 中。通用分析不引入新 pass，也不依赖候选调度。VV 和 CV 共用访问事实，各自决定何时应用优化。

### 1.1 依赖方向与代码归属

下图的箭头表示编译期依赖。公共能力彼此独立，不引入统一的图对象、分析管理器或接口注册框架。可复用的查询与改写分别位于 `TritonToGraph/Analysis` 和 `TritonToGraph/Transforms`，使用 `mlir::triton::graph`。它们只由使用者按需包含，不要求其他图优化迁移。

```mermaid
flowchart TD
    VV["VV 合法性、调度、改写"] --> R["行域与变化性分析"]
    VV --> L["循环与布局策略"]
    R --> S["Analysis/SCFValueFlow.h"]
    R --> M["MLIR · SCF / SSA / RegionUtils"]
    S --> M
    L --> E["BatchAffine · 受检系数"]
    E --> P["BatchProjection · 有序的 arith SSA"]
    P --> B["Transforms/BlockValueBuilder.h"]
    B --> M
    J["BatchFactsJSON · 协议输出"] --> P
    E --> F["Analysis/AffineCoefficient.h"]
    F --> A["MLIR AffineExpr、AffineMap 和 LLVM Support"]
    E --> A
```

| 边界 | 输入与输出 | 禁止引入的依赖 |
| --- | --- | --- |
| SCF 值转发 | 一次 `OpOperand` 使用 → 按顺序给出直接目标 `Value`，或报告无法解释 | 行域、变化性、轴、factor、TTIR 访存、CV/VV 开关、诊断字符串、IR 修改 |
| 仿射系数算术 | 受检的 MLIR 仿射表达式、维度与符号数 → 偏置和逐维系数或失败 | PID、grid、布局、guard、调度 |
| BlockBatching 的表达式适配 | 将坐标、循环变量、标量参数和位宽映射成符号。按调用方的叶子集合和 profile 选取允许的表达式 | 反向依赖 `BatchPlan`、Python、代码生成器或 launcher |
| VV 合法性与调度 | 行域、访问事实、变化性和算术证明 → 接受、拒绝或需要运行时检查 | 在基础查询中回调批处理策略、读取 workspace 或写入候选计划 |
| 生成与最终检查 | 消费已验证的计划、原值和新值绑定，生成并验证 IR | 反过来影响已完成的基础分析，跨克隆使用借用值 |

验收时单独编译两个基础头文件。SCF 用只含 `func/scf/arith` 的例子验证，不加载 Triton 或 Ascend 方言。仿射系数测试只需通用 MLIR 上下文和数学表达式。两者均不得包含 `BlockBatching/`、`Passes.h`、BlockAuto 或 backend 头文件，也不通过模板参数或回调传入整个优化对象。变更因子策略不改基础文件，改变 SCF 槽位解释不改 VV 的行域合并规则。

### 1.2 循环、仿射和复杂控制流的分界

**循环结构。** 直接用 `getLowerBound()`、`getUpperBound()`、`getStep()`、`getInitArgs()`、`getRegionIterArgs()`、`getYieldedValues()`、`thenYield()` 与 `elseYield()`。用原生 getter 取事实无需新建循环描述类。`!loop.getInitArgs().empty()` 只说明有携带槽，不能据此推断发生了跨行归约。某个值定义在循环之外与其表达式在迭代间恒定也是两项不同证明。

**复杂控制流。** 首轮只提取 for 和 if 的一跳结构转发。循环不动点的状态、预算和拒绝语义由各分析持有。将来需要 `scf.while`、多块 CFG 或其他 region 时，在基础分析中分别通过 `RegionBranchOpInterface`、`RegionBranchTerminatorOpInterface`、`BranchOpInterface` 读取真实实参和目标。while 的 before、after、condition 和 result 可能换序或数量不同。对同一目标块的两条不同边分别记录操作数。缺失映射要显式返回不完整，不能当作无依赖。VV 是否允许这些结构单独评审。当前的源校验继续拒绝不支持的结构。

将结构转发、路径可达性和特性语义分别测试。例如嵌套 if 的两条分支将同一个 SSA 值传给两个不同结果时，基础查询按每条 use 给出相应目标。即使条件为常真，结构边仍然存在。是否剪掉不可达路径要由独立的可达性分析证明，VV 本次沿用保守合并。没有 else 且没有结果的 if 仍需检查分支内的效果。循环边的迭代次数、行域和变化性各有自己的状态，不能复用某一分析的 visited 集合来判断另一分析已收敛。

**仿射算术与地址证明。** 数学等价、原位宽求值和实际发射的地址分开验证。三者共用同一候选的投影值。

1. [源访问分析](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchAccessAnalysis.cpp) 读取类型化 TTIR 算子，记录指针根和有序字节增量。[BatchProjection](../../third_party/ascend/include/TritonToGraph/BlockBatching/BatchProjection.h) 在独立的 MLIR 块中保存标量 SSA。只有块参数需要语义绑定。源 IR 销毁之后，事实所持的投影仍然有效。
2. [BatchAffine.cpp](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchAffine.cpp) 从投影值直接读取整数、参数和 CV 坐标三种形式。符号项按首次出现顺序编号。纯数学投影可以合并或抵消同类项。涉及大系数时先做有界检查，无法证明就拒绝。地址原位宽检查保留运算顺序。
3. [extractLinearCoefficients](../../third_party/ascend/include/TritonToGraph/Analysis/AffineCoefficient.h) 对纯仿射表达式直接调用 `getFlattenedAffineExpr`。对于已证明分别关于坐标和符号线性的表达式，用 `replaceDims` 求零点和各单位向量上的值，再用 `getFlattenedAffineExprs` 提取偏置与系数。该接口不决定调度、候选轴或失败原因。取样的前提由调用方证明。
4. [布局规划](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchLayoutAnalysis.cpp) 通过 `IRMapping` 代换嵌套循环的逻辑 IV。同一几何条件的访问共享方向、步长和掩码证明。每个访问单独保留定位、效果和是否生成的结果。[内存视图](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchMemoryView.cpp) 绑定实际的分组起点、坐标和循环变量，按发射的两次指针加法记录字节证明。
5. [范围查询](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRangeAnalysis.cpp) 按投影值缓存常量、区间和整除性。可支持的整数算术用 `InferIntRangeInterface` 在 128 位区间上推导。循环边界差、迭代次数和分组仍做宽整数检查。[循环调度](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchLoopSchedule.cpp) 独立判断正步长、上界和 Cyclic 或 Blocked 分布。
6. [运行时 guard](../../third_party/ascend/backend/block_batching_guard.py) 在私有绑定中准备结构和依赖。每次启动都使用当前网格和指针。字节域内只复用成功的算术结果，保留原始预算、首错和指针逐步检查。v1 保留元素单位，v2、v3 使用字节单位。实现版本升至 65。

### 1.3 优先删除哪些重复代码

| 位置 | 直接复用 | 保留的语义 |
| --- | --- | --- |
| [ControlFlowModels.cpp](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ControlFlowModels.cpp) | 用 `thenYield()/elseYield()` 与 `getYieldedValues()` 替代找末尾操作再强转 | 先校验 region 形状，仅对有结果的 if 读取 else 的 yield。原深度、预算、正步长校验、不动点和首拒顺序不变 |
| [verifyBatchReduction](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ReductionModels.cpp) | 元组归约的返回值用 `value.getParentBlock() != &body` 判断是否来自外部 | 兼顾块参数与操作结果。只检查原有的多结果 reduce 返回值，保留 `UNSUPPORTED_REDUCTION_RETURN_CAPTURE` 的定位 |
| [combinerCaptures](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ReductionModels.cpp) | `llvm::SetVector<Value>` 和 `getUsedValuesDefinedAbove(op->getRegions(), captures)`，按源算子保存有序结果 | 前置条件为已校验的单 region、单块、无嵌套 region 的 combiner。包括 terminator，去重并保持首次出现顺序。捕获值是否随轴变化、有没有生成绑定仍由调用者判断 |
| [BatchLoopSchedule.cpp](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchLoopSchedule.cpp) | 单值直接用 `BatchProjection::isLaneUniform`，上下界与步长的联合判断复用 `batchLoopBoundsAreLaneUniform` | [现有实现](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRangeAnalysis.cpp) 已处理空值。保留短路顺序、正步长、分段匹配和分组前的溢出判断 |
| [BatchLoopForm.h](../../third_party/ascend/include/TritonToGraph/BlockBatching/BatchLoopForm.h) | 保留 `batchLoopCarriesValues`，内部只读 `!loop.getInitArgs().empty()` | 不根据携带槽猜测归约类型或调度方式 |

归约行域的传值查询只在 VV 调用。变化性、归约校验、捕获、仿射与循环事实存在共享调用点。比如 [生成时重绑捕获](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchLaneRewrite.cpp) 还存在 `op->getNumRegions()` 分支，要验证它可达的 region 都满足上述前提。对这些共用实现做 VV 和 CV 双向回归，禁止改变 CV 的准入、策略和专用生成。若某个替换不能维持原语义，撤回该项并重新测量整批净变化。

## 2. 哪些地方可以动

VV 通过 [原生绑定](../../third_party/ascend/triton_ascend.cc) 进入 [rewriteInSandbox](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.cpp)。`probeBlockBatching` 和 `rewriteBlockBatching` 共用 `BatchRewrite::rewriteInSandbox`。禁用、因子超限和 CV 非二次幂等请求在克隆前处理。只有改写入口在状态为 `REWRITTEN` 时才转移属性和模块体。`analyzeBlockBatching` 另有前置检查，按原模块统计操作，并强制 `semanticOnly=true` 后调用 probe。

```mermaid
flowchart TD
    A["原始 TTIR"] --> B["私有克隆 · 归一化 · 源算子校验"]
    B -->|VV| C["① analyzeAggregation · 按槽传播行域"]
    B -->|CV| D["初选轴 · collectBatchFacts"]
    C --> D
    D -->|VV 可选多个轴且允许列探测| Q["③ probeColumnRegion · 闭包检查"]
    Q --> V["按候选轴分析变化性"]
    D -->|其余请求| V
    V --> D2["循环合法性 · 效果证明 · 选择策略"]
    D2 -->|VV SequentialLoop| E["按迭代分组 · 原 grid"]
    D2 -->|VV VectorLanes| F["LaneEmitter · ② 逐元素叶子"]
    D2 -->|CV| G["矩阵策略 · 独立选择生成方式"]
    F --> H["聚合对应 · grid ABI · 生成算子校验"]
    H -->|auto| I["③ rewriteViews · 同一候选内改写"]
    H -->|semantic_only| J["publish · 校验效果与布局"]
    I --> J
    E --> J
    J --> K["发布 guard 和报告 · 仅成功的 rewrite 提交"]
```

图中序号表示建议的实施顺序。先按静态网格和完整分组选出可用轴。只有存在替代轴、无设备地址及循环内访存时才需要列探测。列探测保留当前轴的变化性和布局结果。若最终选择该轴，直接使用已完成的分析。更换轴时重算变化性。矩阵策略中的 `MatrixBatch` 也经过 `LaneEmitter`，必须显式隔离。

| 位置 | 所有者及不变量 | 方案 |
| --- | --- | --- |
| [源校验](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.cpp) | `collect` 用 `WalkStage` 同时收集前序的 `scf.if/for` 和后序的访问及循环编号。reduce/scan 的 combiner 单独验证、计数。操作数类型、属性、字节类型、shape 预算、首拒原因有既定顺序 | 不替换成一次无条件 `module.walk`。不得把 combiner 当成普通逐元素代码 |
| [归约行域](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ReductionModels.cpp) | 唯一调用点在 `!request.cv` 下，早于轴选择和调度选择 | 首批只读查询，同时覆盖两种 VV 调度的前置分析 |
| [变化性](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ControlFlowModels.cpp) | 随轴变化的值、循环不动点、volatile 和需复制的 load，由现有 `BatchRewriteWorkspace` 保存 | 只替换取 yield 的方式。保留 `Unknown/Uniform/Varying`。行域和变化性分别维护，不互推 |
| [访问事实](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchAccessAnalysis.cpp)、[效果证明](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.cpp) | 原始坐标、整数位宽、地址根、mask、循环 ID、读写顺序和动态实参约束 | `isMemoryEffectFree` 仅辅助判定计算链。它无法证明跨 program 的无别名、访问范围或 lane 对应 |
| [计划及生成](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.cpp) | `SequentialLoop` 单独返回。`VectorLanes` 与 `MatrixBatch` 共用部分代码 | 共享生成只处理已通过策略检查的操作。矩阵约束和 VV 布局要求在各自入口验证 |
| [列布局](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchMemoryView.cpp) | 源图探测可能改变自动选轴，生成图的闭包检查决定物理布局 | 第三批分别验证两个调用点，不跨源 IR 和生成 IR 复用闭包结果 |

## 3. 首轮 VV 接入 · 同槽转发行域

### 3.1 现有问题与接口

对于 `tt.reduce`，行域是第一次归约后仍需彼此独立的维度集合。若后续归约又合并了其中的非单例维度，当前 VV 无法保证等价。基线 `analyzeAggregation` 已按 `Value::getUses()` 前向遍历，但用 `operandNumber - 3` 解释 `scf.for` 的初值，并在 init 和 yield 两处分开实现相同的目标选择。硬编码恰好符合当前布局，迁移无需改变任何合法输入的结论。

在 `Analysis/SCFValueFlow.h` 的 `mlir::triton::graph` 中实现一次只读查询。输入为一条使用边，输出为有序的 0 至 2 个借用值，失败表示该边无法解释。只对经过结构校验的 IR 调用，不存边、不遍历 region、不做可达性判断。先检查控制操作数的范围，再做无符号减法。仓内 [PartitionScheduling.cpp](../../lib/Dialect/TritonGPU/Transforms/WarpSpecialization/PartitionScheduling.cpp) 已使用这组循环接口。

[基础查询实现](../../third_party/ascend/include/TritonToGraph/Analysis/SCFValueFlow.h) 对循环控制操作数返回空列表。循环携带值先返回块参数，再返回同槽结果。分支 yield 只返回对应结果。未支持的边或非法槽位返回失败。

[analyzeAggregation](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ReductionModels.cpp) 在 `if (!budget--)` 之后、`tt.reduce` 分支之前消费一次查询结果。行域、unknown 和错误归类只在调用方出现。

**失败契约。** 以上调用点依赖源校验已将可达的 `scf.yield` 父操作限定为 for 与 if。基线对其他父操作直接跳过，新的基础查询显式返回失败。必须用入口负例证明不支持的合法结构在源校验处按原原因被拒绝。若另有已支持的父操作能到达此处，先在调用方保留原分派并修订测试。只有已验证子集内部的映射不一致才走 `inconsistent()`，不能把未来新增控制流一律归为内部错误。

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
2. 仍用 [mergeRows](../../third_party/ascend/include/TritonToGraph/BlockBatching/BatchRewriteWorkspace.h) 做位集合并，unknown 只能从假变真。状态增长才重新入栈，不能靠全局 `visited<Value>` 跳过回边。保留 `pop_back_val()`、原生 use 顺序和先参数后结果的入栈顺序。
3. 每个被检查的 `OpOperand` 扣一次预算，即使同一用户重复使用同一个值。维持 65,536 次上限和触发点。每次槽查询只按下标取值，不扫描全部 init，不额外遍历函数。
4. `VV_MULTI_AXIS_REDUCTION_NOT_SUPPORTED`、`VV_AGGREGATION_DOMAIN_NOT_PROVEN`、`VV_AGGREGATION_ANALYSIS_BUDGET_EXCEEDED` 仍是有定位的正常拒绝。槽位不一致走 `INVALID_BATCH_AGGREGATION_STATE` 内部错误，禁止把损坏状态解释成无依赖。不要增加对 `scf.while` 或多块入口的支持。

### 3.3 用两个槽说明为什么要保留每条边

取现有 [tile_reduction_ir](../../third_party/ascend/unittest/pytest_ut/test_block_batching_compiler.py) 的 `4×4` tile。沿轴 1 归约得到 `%r : tensor<4xf32>`，行域为 `{0}`。`%z` 是同类型零常量。将第二次归约的输入改成下列循环的 `%pair#1`。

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

[独立 SCF 测试](../../third_party/ascend/unittest/Analysis/SCFValueFlowTest.cpp) 在真实 MLIR 上对照每个输入及输出槽位，覆盖控制操作数、重复初值、回边交换、嵌套 if 的两条分支以及不支持的 `scf.execute_region` 父操作。空目标和未知映射有不同的断言。

[生产绑定回归](../../third_party/ascend/unittest/pytest_ut/test_block_batching_compiler.py) 用嵌套 if/for 验证两种结果槽位，另外覆盖 scan 的重复捕获、仅从返回处捕获和多结果 reduce 的外部返回值。11 个用例先在基线运行，再随候选全套主机回归运行。

## 4. 逐元素算子如何复用 MLIR

### 4.1 准入、结构和生成分别由谁决定

[BatchOps.def](../../third_party/ascend/include/TritonToGraph/BlockBatching/BatchOps.def) 含 185 项，B/E/R/S 分别为 87/66/20/12。95 项标为 implemented，其中 65 项归入 Elementwise。此数包含不同上下文可用的算子，不能推导出 95 项都能用于 VV。65 项的 inactive 策略为 Preserve 40、IEEE 10、Divide 8、Shift 3、FloatToInt 2、Positive 1、Zero 1。

| 需要回答的问题 | 复用接口 | VV 仍要检查的事项 |
| --- | --- | --- |
| 该操作是否已开放 | [lookupBatchOp、verifyBatchAttributes](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchOpRegistry.cpp) | 保留 implementation、model、属性、类型、上下文和原拒绝优先级。未登记、Deferred、Rejected 均不能由 trait 放行 |
| 输入与结果如何连接 | `getOpOperands()`、`getOperandNumber()`、`getResults()`、typed getter | 保留每个输入槽、结果槽及原始位置。零结果写和多结果算子各走专用路径 |
| 是否符合现有普通叶子条件 | `hasTrait<OpTrait::Elementwise>()`、`isMemoryEffectFree`、`isSpeculatable`、region/result 数 | 在测试中对照已有准入条件。禁止以 trait 取代特性白名单。副作用、推测执行安全和失活输入安全是三项独立判定 |
| 新结果类型是什么 | `RankedTensorType`、typed result、已有 `liftedType/lift` | 由 VV 决定新前缀 `F` 和广播方向。比较结果为 i1，转换结果保留目标元素类型。不能照抄首个输入类型 |
| 生成后是否可发布 | `IRRewriter`、`IRMapping`、`verify(module)` | 仍做生成算子闭包检查、绑定类型检查、聚合及效果对应、grid 和 ABI 复核 |

具体反例可从 [TritonOps.td](../../include/triton/Dialect/Triton/IR/TritonOps.td) 和 [TritonAscendOps.td](../../third_party/ascend/include/Dialect/TritonAscend/IR/TritonAscendOps.td) 复核。`tt.addptr`、`tt.ptr_to_int`、`tt.int_to_ptr` 声明了 Elementwise 和 Pure，注册表却归入 Memory，指针往返还有专用验证。`ascend.mod` 声明 Pure，未声明 Elementwise，仍由 VV 的 Divide 策略支持。即使是 `arith.addi`，非默认 overflow flags 也必须按原策略拒绝。

### 4.2 只保留一条生成路径

[emitComputation](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchLaneRewrite.cpp) 按模型分发。形状、归约、扫描和 dot 使用 [cloneWithLaneAxis](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ShapeModels.cpp) 复用原算子及其属性。输入按各自的定义域扩展，只有原操作带有轴或排列时才调整对应属性。组合区域的外部捕获必须先通过完整映射检查。

[rewriteBatchElementwise](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ElementwiseModels.cpp) 取得按槽提升的操作数，在原数组内保护失活输入。普通叶子用 `cloneBatchLeaf` 克隆无区域算子，按输入槽设置操作数并检查结果类型。广播和掩码缓存按插入块隔离，避免兄弟分支之间引用不支配的值。

**第一个正例。** 对 `vv-lanes.mlir` 的 `%result = arith.addf %v, %gv`，`F=3`，`%v` 已经随 program 变化，`%gv` 是原 grid 派生的共享张量。前者形状为 `[3,4]`，后者从 `[4]` 经 `[1,4]` 广播至 `[3,4]`。新 addf 仍保留两个槽，返回 `tensor<3x4xf32>`。若原 grid 为 5，第二组的逻辑 PID 是 3、4、5，最后一条 lane 失活，写入掩码仍为原 mask 与 live 的交集。归约案例中，随 lane 变化的 `[4,4]` 沿轴 1 归约要变成 `[3,4,4]` 沿轴 2 归约，得到 `[3,4]`。共享归约保持原轴。不能沿新增的轴 0 归约。

### 4.3 两类需要独立验证的行为变化

**同值占两个输入槽。** `rewriteBatchElementwise` 对 `arith.divsi %x, %x` 的失活输入分别构造 `select(live, x, 0)` 与 `select(live, x, 1)`。[cloneBatchLeaf](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ShapeModels.cpp) 通过 `setOperands` 一次写回有序操作数，确保相同 SSA 值占用的两个槽可以分别保护。测试应覆盖生成 IR 中的两条边、尾部无越界和有效输出。

**扩大执行域。** 不能把危险运算的结果再做一次 select 当作保护。整数除余先保护分母，移位及 float-to-int 先保护输入。`arith.ceildivui` 保留 `divui + remui + cmpi + extui + addi` 的精确展开。`tt.extern_elementwise` 保留纯函数、空库名和路径、符号、参数个数、f32 及指数常量范围检查。`tt.bitcast`、指针、IEEE 类和 combiner 暂不进入简化生成。

## 5. 按使用槽检查列布局的闭包

[proveClosedRegion](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchMemoryView.cpp) 从所有 load 根经 `getUses()` 检查每条 SSA 边。一次证明内共享已访问值集合，覆盖多个根汇合的菱形子图。保留原来的 store 数据值判定，同一个 SSA 值兼任其他槽位时仍按原规则处理。

- `supports` 从定义反查同块、预期形状和受支持的单结果无区域操作。标量和常量在本次检查中缓存，保留 4,096 预算。源图和生成图各自维护缓存。
- `probeColumnRegion` 面向源 TTIR，要求证明整列可用、共享标量不随候选轴变化且无待引入的危险输入保护。显式 axis、`semantic_only` 和 CV 不进入自动列探测。探测失败保留原有选轴逻辑。
- `rewriteViews` 在同一候选的生成 TTIR 上重新证明闭包。原有 PointwiseRegion 不兼容时保持 `Keep / EXPENSIVE_LAYOUT_BRIDGE`。通过证明的 `materializeRegion` 只消费已绑定的 load，禁止复制读效果。结构错误仍返回失败。
- 在真实可达的 IR 上若出现旧判断与精确槽位判定差异，先保存前后 TTIR 和 axis/layout 报告，再单独评审是否收紧。若前置类型或 mask 规则已排除了情况，记录拒绝位置，用局部测试覆盖槽位语义。不得通过放宽源校验来制造覆盖率。

### 暂缓的复用

| 候选 | 暂缓原因 |
| --- | --- |
| 统一 `tt.trans`、`tt.expand_dims`、`tt.reshape` 的处理 | 可以共享 `getOrder()/getAxis()` 等读取。`trans` 地址反推为 `in[order[j]]=out[j]`，行域正推为 `rowsOut[j]=rowsIn[order[j]]`，生成时为 `[0, order+1]`。三个问题的方向和失败条件各异。`sourceAxes` 和 `cloneWithLaneAxis` 还服务 CV |
| 用通用依赖查询替换 `proveTerminalReads` | 现有查询从唯一末端 store 的 **value** 反查指定 load，只经过无 region 且无内存效果的生产者，预算为 8,192 次出栈。共享地址、仅经 store mask 或另一条 load 的路径都不能替代这项证明 |
| 新建 TableGen `OpInterface`、全局外部模型、跨 pass 缓存 | 当前只需已有 typed getter、原生 SSA 和少量局部语义。同一特性的规则放回对应分析文件，跨特性结构查询遵循第 1.1 节的依赖方向 |

## 6. 状态寿命、失败与回滚

源 `Operation *`、`Value`、`OpOperand &` 只在所属克隆和相应读写阶段使用。脱离源模块的标量投影与 `BatchFacts` 一起存活。一个查询结束后不缓存 `OpOperand *`。槽位目标列表在单次循环内消费。无新增的 `AnalysisManager`、模块状态、TLS、持久缓存或 IR 标记。

| 边界 | 必须保留的现有行为 |
| --- | --- |
| 归一化 → 源校验 | `normalizeBatchMemory` 和 identity reshape 清理可能替换 op。所有新查询读取清理后的 IR。不得把源 IR 自带的 `__vv_aggregation_id` 或 `__vv_effect_id` 当作内部证明 |
| 校验 → 发布计划 | `BatchFacts` 持有值事实，`BatchPlan::createChecked` 负责 axis、factor、strategy、layout、effect 及 terminal read ID 一致性。`BatchRewriteWorkspace` 持有临时绑定。`markAggregations` 在源校验后执行，不对带私有标记的源 op 重新跑属性白名单 |
| 源 IR → 语义 IR | `VectorLanes` 在删源前比较源与生成访存，调用 `invalidateSource()`。`SequentialLoop` 在分组前标记效果并清空源引用。聚合对应按实际生成轴、形状和数量检查 |
| 语义 IR → 布局 IR | `verifyEmission` 先核对每个效果的来源。`rewriteViews` 在同一候选中按已验证的槽位改写。单项回退限于首次插入前，后续失败丢弃整个候选。完成后 `invalidateGenerated()` |
| [最终检查](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewriteFinalizer.cpp) → 提交 | `VectorLanes` 每个源效果恰有一个目标，grid v3 只有一个 transform，附加三个原 grid 范围参数。`SequentialLoop` 保持 grid 与签名，分组循环内的每个源效果对应 `F` 或 `F+1` 个静态目标，循环外仍为一个。检查读写种类、volatile、cache、evict，清除私有标记并验证模块 |
| 未命中、正常拒绝、内部错误 | VV 无法证明合法时保留原拒绝报告和未修改的调用者 IR。已有的待定 guard 仅用于诊断。内部映射或 verifier 错误原样报错，不降级为正常拒绝。`BatchRewrite::publish` 在最终校验通过后才发布可执行 guard |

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
| 独立 SCF | `func/scf/arith`，无 else 的零结果 if、双结果 if、for 初值/回边同值、不同父操作 | 不用 BlockBatching 构建器。区分空目标和无法解释的边，单验目标、顺序与前提 |
| 独立算术与特性适配 | 常量、消零、非整除、符号乘积、32/33 参数、i64 上下界。另测 Integer/Parameter、异轴商余、预算与位宽 | 独立算术不传轴和 factor。特性侧对比 DAG 还原、区间、动态与已溢出的区分，验证 Cyclic 的 R 相等与不相等两例 |
| 变化性与捕获 | 嵌套深度 8/9、8,192 次操作预算、128/129 携带槽。单块 combiner 内外定义、重复捕获、返回处捕获、嵌套 region | 按实际访问次数扣预算。检查 `verifyBatchReduction` 的原失败原因、捕获顺序、去重、varying 拒绝与生成绑定，覆盖 VV 和 CV |
| 首批正反例 | `tile_reduction_ir` 的 direct、elementwise、singleton、transpose、loop、branch、row、loop_row | 前六类拒绝跨行归约，后两类保留独立行。另测单例源维度、展平后未证实的行域，区分两种拒绝原因 |
| 首批新增 | 双初值重复、双槽交换/不交换、if 两结果只有一槽带行域、嵌套 if/for、零次及一次循环 | 按槽对应，无跨槽误传，无静态剪枝。正例要验证未携带行域的另一结果。用两条不同失败路径核对首拒位置 |
| 首批边界 | 空 init、首尾槽、128 个 iter_args、重复 use、回边二次增长、预算边界 | 单步测试检查目标和顺序。通过局部分析测试覆盖 65,536 与 65,537 次 use，避免先被入口或变化性预算截断 |
| 逐元素 | 同值加法、比较、标量条件 select、fma、移位、float-to-int、同值除法、ceildivui、合法/非法 extern | 生成槽位和类型完整，安全 select 位于运算之前。非默认 fastmath、overflow、未知属性不得放行。重复输入的潜在行为修复独立验收 |
| 布局与副作用 | 同块菱形图、一个逃逸用户、同值多槽、列布局源探测与生成图、恒假 mask、volatile、间接读、联合标量写 | 轴选择和布局报告不漂移。access ID、terminal read、效果证明、拒绝和回退保持一致 |
| 调度与 ABI | `factor=1,2,3,8,64,65`，`axis=-1,0,1,2`，自动和语义两策略，空 grid、`G<F`、余组、完整组、循环余数 | 1 禁用，65 超过 lane 上限，其余按合法请求逐入口比较。非二次幂保持真实 F。覆盖保留 grid 的迭代分组与新增隐藏参数的 lane 分组 |
| 负向隔离 | 关闭 CV 时出现 dot、显式 CV 的三种矩阵策略、动态 guard 别名/溢出/恢复、普通图优化用例 | CV 不进入 VV 行域和专属生成。共用查询需对比 CV 基线。比较不支持原因、原 grid、候选和实际启动。检查 warm launch 没有新增图查询 |

用已有的 [compiler](../../third_party/ascend/unittest/pytest_ut/test_block_batching_compiler.py)、[memory](../../third_party/ascend/unittest/pytest_ut/test_block_batching_memory.py)、[runtime](../../third_party/ascend/unittest/pytest_ut/test_block_batching_runtime.py)、[e2e](../../third_party/ascend/unittest/pytest_ut/test_block_batching_e2e.py) 测试承载回归。lit 入口是 [Inputs/rewrite.py](../../third_party/ascend/unittest/Conversion/General/BlockBatching/Inputs/rewrite.py)，它调用生产绑定。不要假设存在独立的 `triton-opt -block-batching` pass。

以下命令从仓库根目录运行。前提是对应版本的 Ascend Python 包和原生扩展已构建并加载，CMake 已配置 `TRITON_BUILD_UT=ON`，配套 LLVM 工具可用。最后一组需要支持的 NPU。

```sh
T=third_party/ascend/unittest
BUILD=$(python -c 'from python.build_helpers import get_cmake_dir; print(get_cmake_dir())')
D="$BUILD/$T"
python -c 'from triton._C import libtriton; print(libtriton.__file__)'

python -m pytest -q "$T/pytest_ut/test_block_batching_compiler.py" \
  -k 'aggregation or reduction or flattened or provenance or effect_markers'

cmake --build "$BUILD" --target triton triton-opt TestAscendSCFValueFlow TestAscendBatchRewriteWorkspace \
  TestAscendBatchEffectProjection TestAscendBatchAffineProfiles
ctest --test-dir "$D" --output-on-failure --no-tests=error \
  -R '^TestAscend(SCFValueFlow|Batch(RewriteWorkspace|EffectProjection|AffineProfiles))$'
lit -sv "$D" --filter='BlockBatching/|block_batching_safe_select|TritonToGraph/'
python -m pytest -q "$T/pytest_ut/test_block_batching_compiler.py" \
  "$T/pytest_ut/test_block_batching_memory.py" \
  "$T/pytest_ut/test_block_batching_runtime.py"

python -m pytest -q "$T/pytest_ut/test_block_batching_e2e.py::TestVV" \
  "$T/pytest_ut/test_block_batching_e2e.py::TestMemoryViews" \
  "$T/pytest_ut/test_block_batching_e2e.py::TestCV"
```

### 7.3 提交顺序和停止条件

首轮按一个可整体回退的 PR 设计，按下表拆成便于评审的提交。先消除重复，再提取已有逻辑。每个提交能独立构建和验证。每项记录自身增减，整轮按相同基线计算净额。第 2、3 批为独立候选，每批也要单独满足减量要求。

| 顺序 | 文件范围 | 合入依据 |
| --- | --- | --- |
| 0 · 基线 | 在现有测试中补齐对照，保存 A 版结果 | 先确认基线行为。发现已有问题时分别记录复现与影响 |
| 1a · 复用原生查询 | 第 1.3 节前四项，涉及 `ControlFlowModels.cpp`、`ReductionModels.cpp`、`BatchLoopSchedule.cpp` | 上下界、捕获顺序和拒绝定位相同。确认 [TritonToGraph 目标](../../third_party/ascend/lib/TritonToGraph/CMakeLists.txt) 满足 RegionUtils 的链接需求。必要的构建修改计入净额 |
| 1b · SCF 传值 | `Analysis/SCFValueFlow.h` 和 `ReductionModels.cpp` 的 VV 调用点 | 基础测试只依赖 MLIR。删除旧 for/yield 两段解释，逐槽传播、诊断、调度、IR 和报告相同 |
| 1c · 仿射系数 | `Analysis/AffineCoefficient.h`、`BatchAffine.h/.cpp`、`BatchLayoutAnalysis.cpp` | 验证位宽、预算、零项和动态检查。R44 增加 CV 坐标投影用例 |
| 1d · 可选清理 | `BatchLoopForm.h/.cpp` 与 `BatchAccessAnalysis.cpp` | 第 1.3 节末项满足兼容性要求后才执行。保留独立 SCF 测试能力。首轮可以在 1c 结束 |
| 2 · 可选逐元素 | `BatchRewrite.cpp` 和 `ElementwiseModels.cpp` 的普通叶子及 lit | 能删掉现有重复构造，属性、保护输入、绑定和生成结果保持一致。无法隔离 CV 时停在测试对照 |
| 3 · 可选列布局 | `BatchMemoryView.cpp` 和 `test_block_batching_memory.py` | 源探测和生成图分别核对闭包、自动选轴和布局回退。只有判定等价且确有减量才迁移 |
| 独立修复 | 复现后再处理同值多槽的保护值、数据与 mask 混用 | 单独给出最小复现、基线风险、预期差异和设备结果，重新评估缓存版本 |

**成本检查。** 对无归约、单个归约、多槽循环、多次共享使用分别计时。相同版本先做 A/A，再固定 CPU、编译参数和缓存条件交错运行 A/B。单列已解析 TTIR 上的分析与改写、冷编译、预热 host 提交和设备时间，报告样本数、P50、P95 及波动范围。计数轮和计时轮分开。首轮新增全函数遍历、模块克隆、持久索引和 launch 查询次数应为零。对大量捕获额外比较 `SetVector` 的分配成本。若出现超过基线噪声的可重复回退，定位后撤回该步。

**回滚。** 访问 ID 漂移、首次诊断变化、ABI 变化、CV 进入 VV 专用分支、编译结果不一致，均停止迁移。先撤销依赖该变更的调用点，再撤销基础实现。重新核算缩小后的范围，仍不达标时整批回退并保留基线测试。无需迁移开关或长期双实现。

## 8. 减量与代码规范

### 8.1 第一阶段实测

比较设计稿 `838aa2f9f` 到实现 `7fa797be3`。设计稿仅新增文档，生产和测试源码与 `92d724b32` 一致。生产文件计入两个新头文件及所有调用点。测试配置仅含 `unittest/CMakeLists.txt`。以下统计不含本文档。

| 内容 | 文件数 | 新增 | 删除 | 净变化 |
| --- | ---: | ---: | ---: | ---: |
| 1a · 共用控制流、捕获和循环查询 | 4 | 24 | 54 | −30 |
| 1b · SCF 传值与 VV 行域调用 | 2 | 44 | 26 | +18 |
| 1c · 仿射系数与布局适配 | 4 | 83 | 73 | +10 |
| 生产代码合计 | 9 | 151 | 153 | **−2** |
| 原生测试、Python 测试和测试配置 | 4 | 185 | 0 | +185 |
| 生产与测试合计 | 13 | 336 | 153 | **+183** |

`ReductionModels.cpp` 同时出现在 1a 和 1b。所有 13 个实现及测试文件的 SHA-256 均与独立编译目录一致。生产文件物理行从 3,737 降至 3,735，去空行与整行注释后从 3,285 降至 3,276。与保留接口的临时试改预计净减 5 行相比，正式版补了自引用保护、失败契约、符号别名和控制操作数数量的局部变量，并在 [emitLeaf](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchLaneRewrite.cpp) 中复用一次捕获结果，减少对同一 combiner 的遍历。

**接口影响。** 保留循环辅助接口。第一阶段的私有表达式与系数转换接口在 R40 至 R44 已移除。仓外直接使用内部类型的 C++ 代码需要适配并重新编译。

**实测环境。** Ascend 950、CANN 9.2.0、Python 3.11.15、Clang 15.0.7、LLVM 22.0.0git，开启 `TRITON_BUILD_UT` 和断言。重新构建 `libtriton.so`、`triton-opt` 和原生测试。独立编译两个新头文件并检查实际包含树，SCF 只依赖 MLIR、LLVM 和标准库，仿射系数不引入 MLIR。两版分别用独立 Python 环境和缓存。设备编译采用基线包的 `bishengir-compile@945424108c74` 与 CANN 的 `ld.lld`。默认毕昇不接受 `Ascend950` 目标，主机 LLVM 链接器不支持 `aicorelinux`。

| 验证 | 结果 |
| --- | --- |
| 原生 CTest | 4 个目标通过。SCF、workspace、effect、affine 各计一个，排除 GTest 发现的重复入口 |
| 主机 pytest | 8 个文件，基线和候选各 633 个通过。含新增的 11 个正反例，子进程使用对应虚拟环境 |
| lit | 23 个选中测试通过，覆盖 BlockBatching、safe select 和 TritonToGraph。测试配置副本指定候选 Python 与 LLVM 构建目录下的 `split-file` |
| 原生绑定差分 | 27 个样例 × 4 个轴 × 6 个 factor × 3 个入口或策略，共 1,944 组。注册表、完整报告与输出 TTIR 摘要逐项一致。成功改写中 VV 232 组、CV 48 组 |
| 循环差分 | 使用真实 LLVM 与 UBSan 独立编译两版循环分析，14,336 组的分布、chunk、调度或拒绝原因完全一致 |
| NPU 端到端 | 候选完整运行 `test_block_batching_e2e.py`，123 个通过。VV 65 个、CV 26 个、内存视图 31 个、静态拒绝复用 1 个，无失败、无跳过。 |

本轮仅验证功能正确性。未评估性能收益、跨版本二进制兼容性或其他硬件。

### 8.2 合入检查

1. **生产代码两项净差都要小于零。** 从 PR 基线到最终提交统计全部受影响的生产源码，包含移到公共目录的头文件、模板、实现、注册表、生成器输入、Python 和构建文件。对每个路径比较两端的完整文件，新增和删除的一端按零计。物理行按行数统计，第二项排除空行和整行注释，本轮整行注释均以 `//` 开头。另列测试、文档和全部文件总增删。不得靠移目录、删除有效注释、压缩多条语句、删除测试或无关 API 来凑数。
2. **依赖可验证。** 分别编译只包含一个新头文件的最小翻译单元，检查包含树和链接库。通用系数只依赖 C++ 与 LLVM，SCF 结构查询只依赖 LLVM 与 MLIR。两个基础文件互不包含。测试中切换轴、factor、VV/CV 策略时，同一 IR 和符号的结构查询与纯算术结果应保持相同。
3. **符合仓库规范。** 遵循[贡献指南](../zh/community/CONTRIBUTING_zh.md)、[.editorconfig](../../.editorconfig)、[.clang-format](../../.clang-format) 和 [.pre-commit-config.yaml](../../.pre-commit-config.yaml)。C++ 采用 LLVM 风格。新测试优先遵循仓内 GoogleTest 规范，现有 `AffineProfilesTest` 保留启用断言的可执行测试形式。Python 采用 PEP 8、仓库 YAPF 0.43.0 与 pytest。对外接口写明输入前提、结果寿命和失败后的状态。文件私有函数置于匿名命名空间，显式包含直接依赖，避免顺手格式化无关文件。
4. **从干净的候选工作树复核。** 将下面的基线替换为实际 PR 基线。先核对全部文件，再分类计量。执行钩子后检查是否产生额外改动，最后完成第 7 节的真实编译与差分测试。

```sh
BASE=92d724b32
git diff --check "$BASE" HEAD
git diff --find-renames --numstat "$BASE" HEAD
git diff --find-renames --stat "$BASE" HEAD
pre-commit run --from-ref "$BASE" --to-ref HEAD
git status --short
```

## 9. 完整 VV 路径的实现与验收记录

拆分提交依次为基础分析 `ebcc0cae0`、列布局 `cded146b1`、重写与生成 `3f585d8c9`、Python 候选和启动 `9d2750f03`。旧的 `rewriteImpl` 已删除。重写失败时丢弃私有克隆，probe 始终保持输入模块不变。外部直接使用旧 C++ 内部接口的代码需要适配，归约描述和标记移入候选对象，形状与归约生成共用 `cloneWithLaneAxis`，逐元素的输入保护合并到生成函数。没有改动整个 TritonToGraph 的图结构。

| 对比范围 | 生产增加 | 生产删除 | 生产净变化 | 测试及测试配置 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 相对第一阶段 `2f26002bb` | 2,847 | 3,191 | −344 | +144 | −200 |
| 相对 `main-dev@92d724b32` | 2,977 | 3,323 | −346 | +329 | −17 |

按 `git diff --numstat 92d724b32 589948f4b -- third_party/ascend` 统计。31 个生产文件从 10,193 行降至 9,847 行，扣除空行和整行注释后从 8,656 行降至 8,361 行。8 个测试及测试配置文件新增 336 行、删除 7 行。源码和测试共新增 3,313 行、删除 3,330 行。设计文档另增 396 行，含文档合计净增 379 行。

| 本机检查 | 结果 |
| --- | --- |
| 编译与依赖 | 使用独立构建的 LLVM、MLIR 和 Triton 生成头，24 个模块源文件、ProgramGridTransform 和 4 个测试源文件均能生成目标文件。生产对象通过可重定位链接。两个基础头可独立编译，包含树没有 BlockBatching 或 Triton 方言依赖 |
| UBSan | 仿射测试和效果投影测试通过。14,336 组循环结果与基线文件逐字节相同。效果投影按 Release 编译，未完成 Debug 链接 |
| Python | 第一阶段与本轮各有 269 项纯主机测试通过。另有相同 22 项依赖本地缺失的 Triton 绑定。回放基线原生报告中适用于重写准入的 920 个 VV 和 160 个 CV 请求，准入结果、拒绝原因及对应证据一致 |
| 格式 | 变更文件通过 clang-format、YAPF、Python 语法检查和 `git diff --check` |

### 9.1 独立编译和回归

2026 年 12 月 18 日，在第 8.1 节的 Ascend 950 环境中，使用独立构建树增量重编并链接 `libtriton.so`、`triton-opt` 和原生测试，随后完成 CMake 的 `all` 目标。启用断言和 `TRITON_BUILD_UT`，关闭 Proton。39 个生产及测试文件逐一通过 SHA-256 校验。再次配置和构建后，库、两处 `triton-opt` 和打包的 4 个 Python 文件校验值均未变化。

| 验证范围 | 结果 |
| --- | --- |
| Ascend CTest | 197 个注册入口全部通过，含单独执行的 SCF、workspace、effect、affine 4 个目标。CTest 也会注册部分 GTest 的细分用例 |
| 主机 pytest | 8 个文件，基线和候选各 635 项通过。两侧分别绑定各自源码、原生库和缓存，使用同一套 Python 测试 |
| Ascend lit | 相关 24 项全部通过。扩展至全部 466 项，463 项通过，3 项 `ProtonToHIVM` 声明需要 Proton，本次配置不支持 |
| 原生 TTIR | 对同一输入重复解析，分析和未改写请求均保持输入不变。两版均通过 MLIR 验证，注册表、完整报告和输出 TTIR 文本逐字节相同 |
| UBSan 循环差分 | 两版分别编译，14,336 组的分布、分块、调度或拒绝原因逐字节相同 |
| Ascend 950 真机 | 候选用新缓存运行完整 `test_block_batching_e2e.py`，124 项通过，0 失败，0 跳过。覆盖 VV、CV、内存视图和静态拒绝复用 |

**差分口径。** 27 个原始样例加上 `vv-lanes`、`vv-pointwise-region` 和 3 个拒绝场景，分别组合 4 个轴（−1、0、1、2）、6 个 factor（1、2、3、8、64、65）和 3 个入口或策略（`analyze`、`semantic_only`、`auto`）。总计 2,304 组，包含首次校验的 1,944 组。两轮使用同一输入文件路径复核，保留 TTIR 中的源位置。

| 类型 | 已改写 | 仅分析 | 拒绝 | 禁用 | 总计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| VV | 288 | 144 | 1,188 | 324 | 1,944 |
| CV | 48 | 24 | 228 | 60 | 360 |

**新增覆盖。** 主机及 IR 测试覆盖 SCF 回边多轮传播、仿射抵消与限额、共享多根菱形、同值双槽、跨分支捕获的列布局回退。[真机循环用例](../../third_party/ascend/unittest/pytest_ut/test_block_batching_e2e.py) 让 7 个 program 以 factor 3 合并，循环归纳变量为 i64，最后一轮仅剩 1 个有效元素。断言合并实际生效、网格变为 3、读写均采用 `MemoryView`、计算结果精确相同且前后保护区不变。

**复测记录。** 上游 CMake 会递归扫描构建目录的 `test/`。Ascend lit 生成的子目录曾导致再次配置时注册重名目标。`ff0337fdc` 将输出独立到 `test-ascend/`，全量 lit 后已重新配置并构建通过。另有 3 个成本模型测试入口因 `CCACHE_BASEDIR` 改写 `__FILE__`，从错误的相对路径读取配置。仅对该测试目标关闭 ccache 重编，校验源码不变后重跑全部 CTest 通过。设备测试前后健康状态均为 OK，同时保留了已有的 HBMA RAS 事件 `80F38003`。本次只验证功能和等价性，未测性能和其他硬件。

## 10. R47 至 R60 的实现边界

### 10.1 一次投影的三个使用者

以 `pid * stride + range` 为例，坐标、程序号和参数由块参数表示，乘加是有序的 `arith.muli` 和 `arith.addi`。不同位宽、形状或候选不能共用同一个绑定。`BatchUses` 记录代数消去前的语法事实，避免把含商余、混合 range 或窄化的地址误判为合法。

| 使用者 | 可复用的结果 | 仍须独立核对的内容 |
| --- | --- | --- |
| 布局证明 | 相同投影、形状、元素宽度和循环环境的几何计算 | 选轴、访问身份、源位置、控制流独立性和每个访问的实际结果 |
| 地址与视图 | 指针无根及低零位摘要、逻辑 IV 代换、相同作用域内的视图 | 混合布尔根按步进所需的指针类型生成，随后按访问类型重解释。别名、填充、溢出、基址和两步增量分别检查 |
| 运行时 | [BatchFactsJSON.cpp](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchFactsJSON.cpp) 从投影直接输出有序协议。Python 共享私有结构、域内算术和已证明无商余的查询 | 不跨域共享数值。指针、网格、步长和实参变更会影响证明。公开报告与绑定快照分开持有 |

[BlockValueBuilder](../../third_party/ascend/include/TritonToGraph/Transforms/BlockValueBuilder.h) 仅在同一块中复用先于插入点的等价值。限制为新建、单结果、无区域、无内存效果的计算。`OperationEquivalence` 按操作数顺序和 SSA 身份比较。登记表在旧定义销毁前失效。没有新增全局 CSE pass。

### 10.2 接口和报告

- [循环改写](../../third_party/ascend/include/TritonToGraph/BlockBatching/BatchLoopTransform.h) 的两个 `retileBatchLoopBounds` 重载、`batchLoopCarriesValues`、SCF 重建和同槽转发接口保留。[逻辑轴代换](../../third_party/ascend/include/TritonToGraph/BlockBatching/BatchLoopSchedule.h) 仍有单值与地址掩码双值形式，参数及返回值由 R46 的 `ArrayAttr` 迁为 `Value`。`BatchLoopFact` 也持有原生值和投影所有权。仓外直接构造旧表达式的 C++ 调用者需要适配。
- 删除 `BatchGuard.h` 及其自定义树读写器。`ArrayAttr` 仍用于读取网格提示，`DenseI32ArrayAttr` 仍用于转置顺序。运行时的 JSON 是兼容输出，编译器内部不再从协议反读表达式。原 `guard::constant`、`rangeOf`、`largestKnownDivisor` 由 `BatchProjection::integerFacts` 提供，轴一致性由 `BatchProjection::isLaneUniform` 判断。循环辅助查询在缺失所有者或混用投影时保守失败。
- 单一使用者的视图、矩阵空间生成、结果校验和发布收回候选内部。`BatchRewriteWorkspace::collectBatchFacts` 负责源访问收集。首次遇到标量 index 时，使用 `llvm::DataLayout` 核实地址空间 0 的索引宽度为 64 位。源失效时同时清除位宽和反向索引。VV 与 CV 仅为访存操作查询访问 ID，转置加载沿用原 ID。注册表的模型、属性策略和失活输入策略名称从描述符读取。内部 C++ 头文件有变动，Python 的三个编译入口保持原有职责。
- 布局分析不再依赖报告生成。`BatchFactsJSON.cpp` 按访问顺序一起构建布局行和 guard，每条访问的步长只编码一次。未发布的候选和已经验证但没有布局结果的调度分别处理。布局报告版本升至 3。`symbolic_stride` 表示步长本身含参，`symbolic_layout` 覆盖布局内其他符号依赖。`symbolic_bridge` 单独表示桥接能力。`requires_layout_guard` 描述计划需求，`proof_scope` 只对实际落地的视图声明额外保护。
- 按 `git diff --numstat --no-renames 7f442b41d f3057bd16`，生产代码新增 3,543 行、删除 3,793 行，净减 250 行。相对 `main-dev@92d724b32` 净减 1,021 行。测试与文档单列。原复审文件加本轮全部新增生产文件净增 244 行，主要来自独立投影、受检系数与运行时绑定。整体减量还包括删除的内部头文件、状态和重复遍历。

## 11. R61 至 R74 的原始 SSA 与证明复用

### 11.1 值的所有权和证明边界

[改写入口](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.cpp) 在原有的一次沙箱克隆中取得 `IRMapping`，为整数标量建立从副本到源值的反向索引。事实收集结束即清空索引。发布时先让旧的函数体进入临时保有的区域，确保投影及其使用者先于源定义销毁。拒绝路径保持原模块不变。独立循环查询仍可独立拥有轴、参数和派生值。

| 步骤 | 共享的事实 | 仍需分别处理的语义 |
| --- | --- | --- |
| [地址读取](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchAccessAnalysis.cpp) | 轴和标量上界模式相同的非掩码已知数值可跨设备地址策略复用，命中仍扣展开成本 | 未知值、掩码、指针根和设备读取保留原策略。预算不足按原顺序定位失败 |
| [标量投影](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchProjection.cpp) | 可直接借用的整数参数、程序号、网格、常量和匹配的算术结果沿用源 SSA | 张量标量化、隐式位宽转换、形状坐标、逻辑 IV 及需要去除溢出标志的运算仍构造派生值。语法依赖保留到代数抵消之后 |
| [布局证明](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchAffine.cpp) | 有界纯仿射因子在同一列空间调用 `getFlattenedAffineExprs`。常量循环起点直接参与仿射投影。候选接受后按几何对象生成一次元素步长 | 半仿射动态步长仍做受检整除。动态下界和移动掩码保留显式代换。每次访问分别记录位置和控制流 |
| [视图发射](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchMemoryView.cpp) | 用 `OpFoldResult` 区分字面量和均匀值，用 `IRMapping` 和 `cloneWithoutRegions` 处理已验证的无区域操作。视图和证明使用相同的选中根 | 扁平和广播坐标、实际发射位置、前缀地址、列区域闭包、残余掩码和写入安全仍需验证 |
| [协议输出](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchFactsJSON.cpp) | 待验证和已验证效果复用有界写入器。预留数组空间并移动嵌套 JSON 值，保持 v3 字段和顺序 | 导出深度达到 768 或耗尽展开预算时，放弃发布。旧报告在 Python 准入时触发递归上限也按分析预算拒绝 |
| [运行时检查](../../third_party/ascend/backend/block_batching_guard.py) | 私有快照按访问 ID 记住已验证的结构关系。一次调用内，已验证算术可用于相同投影方式、形状、完整域、IV 映射、吸收轴和商余划分 | 不向 CV 借用 VV 的算术结果。指针、实参、网格和别名按本次输入检查。预读错误在首次实际使用时报告，失败读取绕开结果缓存 |

[循环变换](../../third_party/ascend/include/TritonToGraph/BlockBatching/BatchLoopTransform.h) 和 [调度](../../third_party/ascend/include/TritonToGraph/BlockBatching/BatchLoopSchedule.h) 的接口相对 R60 保持不变。调度实现通过投影查询识别程序轴，兼容原始 SSA 和独立块参数。通用构造器、SCF 辅助接口无需了解 VV 的候选、布局或 guard。

### 11.2 代码量和验证

以 R60 的 `42c24c097` 到 `4178b4580` 为端点，按 `git diff --numstat --no-renames` 统计，测试和文档单列。固定生产范围从 14,900 行降至 14,870 行，新增 847 行，删除 877 行。原复审专项从 3,691 行降至 3,627 行，新增 777 行，删除 841 行。纳入事实、调度、重写等相关文件的扩展范围从 5,543 行降至 5,484 行。测试净增 211 行。R61 和 R62 的正确性修复合计增加 44 行生产代码，其后净减 74 行。专项仍高于 R46 的 3,447 行。

相对 `main-dev@92d724b32`，生产净减 1,051 行，专项净减 147 行，扩展范围净增 27 行。下表按实际提交列出各阶段的净变化，专项和扩展范围均属于生产代码。R74 仅更新文档。

| 阶段 | 提交 | 生产增删 | 生产净值 | 专项净值 | 扩展净值 | 测试净值 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| R61 | `35e8b16b9` | +87 / −48 | +39 | +26 | +26 | +31 |
| R62 | `96eae7399` | +13 / −8 | +5 | +5 | +5 | +34 |
| R63 | `2f805f872` | 0 | 0 | 0 | 0 | +66 |
| R64 | `0d810144b` | +5 / −1 | +4 | +4 | +4 | 0 |
| R65 | `9f8f5091c` | +30 / −17 | +13 | +13 | +13 | 0 |
| R66 | `fa5582a46` | +14 / −0 | +14 | +14 | +14 | +36 |
| R67 | `b39fea878` | +26 / −22 | +4 | +2 | +4 | 0 |
| R68 | `b48e88b77` | +27 / −20 | +7 | +7 | +7 | 0 |
| R69 | `2b98b9ecf` | +39 / −11 | +28 | +27 | +28 | +10 |
| R70 | `7fc245f82` | +33 / −30 | +3 | 0 | +3 | +2 |
| R70a | `6d6d535dd` | +15 / −7 | +8 | +1 | -1 | 0 |
| R71 | `6c3cc47b0` | +64 / −28 | +36 | +25 | +27 | 0 |
| R71a | `21dad9c6d` | +134 / −169 | -35 | -38 | -35 | 0 |
| R72 | `b525c64db` | +113 / −135 | -22 | -22 | -22 | 0 |
| R72a | `c9604dfee` | +93 / −125 | -32 | -26 | -30 | 0 |
| R73 | `e965df307` | +72 / −63 | +9 | +9 | +9 | +30 |
| R73a | `c47923c83` | +110 / −173 | -63 | -63 | -63 | 0 |
| R73b | `32d5141c6` | +54 / −72 | -18 | -18 | -18 | 0 |
| R73fix | `6e6976622` | +4 / −2 | +2 | +2 | +2 | 0 |
| R73c | `74ad3dae7` | +87 / −119 | -32 | -32 | -32 | 0 |
| R73d | `4178b4580` | 0 | 0 | 0 | 0 | +2 |
| R74 | 本节 | 0 | 0 | 0 | 0 | 0 |

- 全量构建启用断言及 UT，关闭 ccache 和 Proton，完成 1,083 步。CTest 202 项、主机 pytest 855 项通过，包含两项 UBSan。Ascend lit 463 项通过，3 项 ProtonToHIVM 依赖未启用的 Proton。
- [回放工具](../../third_party/ascend/unittest/pytest_ut/block_batching_matrix.py) 的标准矩阵覆盖 2,688 项，另测 24 项固定步长。与 R60 比较时只统一样例目录。输出 TTIR、原始报告字段和解析后的报告均无新增差异。标准矩阵有 360 项 VV 和 64 项 CV 改写。相对主干，350 项标准和 24 项固定步长的 TTIR 有历史差异，状态、原因和选轴保持一致。
- Ascend 950 真机通过 150 项端到端测试，另有 69 组循环和尾块、228 组布尔地址与偏移补测。补测包含预期的回退和未启用批处理的对照，按决策和数值分别验收。
- 360 个 VV 成功项的临时插桩显示，实际进入地址读取路径的次数从 11,850 降至 8,420。派生操作创建从 12,702 降至 9,922，其中创建后去重从 4,460 降至 2,645。仍有不同来源生成相同派生值。正式构建不包含计数器。
- 64 轮交叉运行中，按每轮候选与基线时间比的中位数计算，原生改写下降 6.18%，独立主机上的 Python 绑定调用下降 2.56%。另外 16 组启用批处理的编译输入在 `make_ttir` 与 `ttir_to_linalg` 两段合计变化 +0.13%，区间跨零。三种测量覆盖的代码和输入不同，不能据此推算端到端编译或内核运行收益。

## 12. R75 至 R84 的报告输出与 v3 兼容性

### R82 跨语言输出试验

在临时 CPython 扩展中重放 R74 的真实字段序列。每个报告先在计时外生成只读事件序列，两种写入器接收相同的键、数组边界和标量。一种用 LLVM 流写出字符串，再在 Python 中解码。另一种在持有 GIL 时直接构造字典和列表。对 360 项 VV、64 项 CV 和 24 项固定步长请求，三类报告共 1,344 份，按原顺序重新编码后字节全部一致。

仅测 360 项 VV 的 1,080 份报告，48 轮按相同顺序交替执行。两条路径线程 CPU 时间中位数分别为 54.66 ms 和 10.80 ms。计时包含生成 Python 对象，排除事件提取、SSA 遍历、结果析构和后续签名。这项试验没有模拟实际写入器对循环和步长片段的复用，不能据此推断编译提速。

保留现有字符串绑定。直接写入 Python 容器需要在 SSA 的有效期内回调绑定层，或保留独立快照。独立 C++ 查询、拒绝诊断、元数据存储仍需要原有接口。试验中的事件序列仅用于比较输出成本，未引入生产路径。

### R83 紧凑传输试验

只在离线试验中为每份 guard 建立后序表。索引仅代表相同语法，域、参数值和证明结果都不共享。输入与输出的对应关系按访问顺序保留。解码时限制引用只能指向更早的表项，并检查索引类型、深度和展开预算。恢复独立的嵌套容器后再使用 v3 的摘要和运行时验证。

| 样本 | 份数 | v3 字节 | 临时格式字节 | 变化 |
| --- | ---: | ---: | ---: | ---: |
| VV | 360 | 947,264 | 434,732 | −54.11% |
| CV | 64 | 141,696 | 84,896 | −40.09% |
| 固定步长 | 24 | 44,983 | 28,998 | −35.54% |

448 份恢复结果与原始字节、摘要和样例启动判定一致。8 个非法版本、索引和自引用变体均被拒绝。360 份 VV 报告的 48 轮解码中位数由 16.03 ms 升至 39.51 ms，后者包含展开。这个成本与直接让解释器消费索引的设计不同。

当前仍读写 v3。保持旧缓存、签名输入、独立查询和拒绝诊断的约定。生产代码没有新增表格式、双读逻辑或另一份表达式树。

### R84 验收

[报告写入器](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchFactsJSON.cpp) 直接消费 MLIR SSA 和已验证的访问、布局、循环事实。通过 `getOperands()`、操作名、比较谓词和整数匹配读取原运算。只有输出边界使用 `llvm::json::OStream` 写入 JSON。复用完整的循环数组和步长片段，来源字符串仍由 LLVM 转义。任一证明超出深度或展开预算时，撤销整份可执行输出。计算报告从原始和实际映射的张量类型读取形状，矩阵扩展只记录类型明确的控制流、坐标和回退信息。

循环保留独立查询。兼容入口 `batchLoopJSON` 和 `batchEffectsJSON` 仅在调用者显式请求 LLVM JSON 返回值时解析最终字符串。编译改写、布局分析和运行时 guard 生产路径不构造 LLVM JSON 中间对象树。原有 `retileBatchLoopBounds` 两个重载保持不变。运行时的静态 CV 筛选和动态前缀检查共用掩码遍历与仿射投影，静态未知条件留给运行时，动态失败仍按源顺序返回。

以 `2d84acc1a` 和 `43826b481` 为端点，沿用第 11 节固定范围，生产新增 582 行、删除 584 行，专项新增 429 行、删除 432 行。生产净减 2 行，专项净减 3 行，扩展范围净增 12 行。**本轮未达到明显减量目标。** C++ 合计增加 42 行，Python guard 减少 44 行。专项中的写入器增加 41 行，其中包括从矩阵改写迁入的编码。测试净增 68 行。文档单列，本节只补充验收记录。

| 阶段 | 提交 | 生产增删 | 生产净值 | 专项增删 | 专项净值 | 测试净值 | 文档净值 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R75 | `25a16e8cf` | 0 | 0 | 0 | 0 | +36 | 0 |
| R76 | `7856b8b87` | +252 / −208 | +44 | +240 / −204 | +36 | 0 | 0 |
| R77 | `829964494` | +36 / −24 | +12 | +36 / −24 | +12 | 0 | 0 |
| R78 | `d8a5ae150` | +51 / −50 | +1 | +51 / −50 | +1 | 0 | 0 |
| R79 | `adccee94c` | +68 / −51 | +17 | 0 | 0 | 0 | 0 |
| R80 | `8eac88a69` | +89 / −70 | +19 | +41 / −11 | +30 | 0 | 0 |
| R81 | `996b265b6` | +115 / −124 | -9 | +15 / −17 | -2 | 0 | 0 |
| R81a | `a79aab5ef` | +128 / −170 | -42 | +115 / −151 | -36 | 0 | 0 |
| R81b | `caefdc585` | +177 / −221 | -44 | +177 / −221 | -44 | 0 | 0 |
| R82 | `fecd693fb` | 0 | 0 | 0 | 0 | 0 | +10 |
| R83 | `8762d8a9f` | 0 | 0 | 0 | 0 | 0 | +14 |
| R84 | `43826b481` | 0 | 0 | 0 | 0 | +32 | 0 |

- LLVM 22 独立全量构建启用断言和 UT，关闭 ccache 及 Proton。最终主机 pytest 857 项、CTest 202 项通过。Ascend lit 通过 463 项，3 项依赖 Proton 的测试未启用。
- 与 R74 对比，2,688 项标准和 24 项固定步长请求的 TTIR、原始报告和注册表均一致。只统一样例路径。标准矩阵有 360 项 VV、64 项 CV 成功改写。新增独立测试覆盖有符号整数边界、深度、共享 SSA 展开预算和跨来源引用。
- Ascend 950 通过 150 项端到端测试，69 组循环与尾块、228 组布尔地址与偏移补测均符合 R74 的执行判定和数值预期。生产提交为 `caefdc585`，后续只有测试和文档变动。
- 本地原生改写按轮随机排列输入，交替运行 64 对。360 项成功 VV 的配对 CPU 时间变化中位数为 −11.35%，相邻两轮分块重采样的 95% 区间为 [−12.03%, −10.87%]。独立计数构建测得普通 C++ `operator new` 请求从 155,735 次降至 70,475 次，字节从 17,071,608 降至 7,407,488。64 项 CV 从 19,504 次降至 10,016 次，字节从 1,775,040 降至 741,696。计数只覆盖改写入口，不能推断峰值内存。
- 两次独立主机绑定计时的 VV 配对变化分别为 −9.21% 和 −7.48%。同版本对照分别偏移 −1.73% 和 −3.00%。16 组启用批处理的输入上，`make_ttir` 和 `ttir_to_linalg` 合计的配对变化为 −1.66%，区间 [−6.85%, +1.01%]。整体编译收益仍不确定。

## 13. R85 至 R99 的报告、证明和执行契约

### 正确性与复用边界

- 当前 VV 报告在签发 guard 前按源访问顺序核对布局行、选轴和改写检查槽。顺序迭代保留独立的空布局语义。维度、版本、操作计数和 CV 控制流计数按精确类型校验。终检与缓存重绑定共同检查实际 lowering 及对应的证明，TTAdapter 转换后的内存访问仍单独检查。
- 复用 MLIR 的 `WalkStage` 同时收集前序验证信息、后序聚合编号和控制深度。计划提供成功报告的映射与调度。CV 只保留无法从 lowering 推出的掩码来源和排列等事实。计算、布局和 guard 共用流式字段输出，保留 v3、语义版本 4、实现版本 65 和旧查询入口。
- 布局接受时只为已选轴的首个同几何访问物化步长。读取、视图构建和最终效果核验复用同一套 TTIR 访问读取逻辑。轴变换复用 `dropDims`、`applyPermutation` 和类型克隆。基础循环与仿射接口不承担发布或缓存策略，两个 `retileBatchLoopBounds` 重载均保留。
- Python 只在私有快照上复用已验证的结构事实。直接调用仍处理可变输入。R98f 移除了分裂坐标扫描中的逐节点生成器，修复了直接调用的耗时回退。

### 变更量

基准为 R84a `10a058a2d`，最后一次生产变更为 `12c6b0c50`。R99 只追加本节。使用 `git diff --numstat --no-renames` 比较端点，沿用 71 个生产路径、15 个专项路径与 35 个扩展路径。三个范围有重叠，已删除路径按零计。各列给出新增、删除和括号内的净值。逐提交的新增和删除包含中间修改。

| 阶段 | 提交 | 生产 | 专项 | 扩展 | 测试 |
|---|---|---:|---:|---:|---:|
| R85 | `45a526ac2` | 0 | 0 | 0 | +49 / −5 (+44) |
| R86 | `c57646572` | +26 / −3 (+23) | 0 | 0 | +39 / 0 (+39) |
| R87 | `f0cc10243` | +12 / −7 (+5) | 0 | 0 | +27 / −2 (+25) |
| R88 | `fc92caaa7` | +22 / −10 (+12) | 0 | 0 | +10 / 0 (+10) |
| R89 | `7fbc684bb` | +20 / −19 (+1) | 0 | +1 / −2 (−1) | 0 |
| R90 | `ca114a482` | +40 / −44 (−4) | +1 / −3 (−2) | +3 / −4 (−1) | 0 |
| R91 | `759c22c33` | +24 / −26 (−2) | +10 / −6 (+4) | +11 / −11 (0) | 0 |
| R92 | `fb5da8979` | +62 / −47 (+15) | +9 / −8 (+1) | +36 / −36 (0) | 0 |
| R93 | `a990aa653` | +140 / −148 (−8) | +87 / −117 (−30) | +125 / −117 (+8) | 0 |
| R94 | `00a877573` | +86 / −122 (−36) | 0 | 0 | 0 |
| R94a | `c256cade1` | +6 / −4 (+2) | 0 | 0 | 0 |
| R95 | `334265acc` | +37 / −38 (−1) | +37 / −38 (−1) | +37 / −38 (−1) | 0 |
| R96 | `7f9c31633` | +50 / −57 (−7) | +39 / −44 (−5) | +39 / −44 (−5) | 0 |
| R96a | `88694a210` | +19 / −8 (+11) | +19 / −8 (+11) | +19 / −8 (+11) | 0 |
| R97 | `da635f4e0` | +8 / −9 (−1) | +2 / −1 (+1) | +3 / −1 (+2) | +3 / −1 (+2) |
| R98 | `406a5b4a9` | +140 / −136 (+4) | +77 / −86 (−9) | +98 / −106 (−8) | 0 |
| R98a | `7e8324a01` | +23 / −21 (+2) | 0 | 0 | +8 / 0 (+8) |
| R98b | `88b3f8407` | +39 / −49 (−10) | +39 / −49 (−10) | +39 / −49 (−10) | 0 |
| R98c | `0df85c88c` | +63 / −76 (−13) | 0 | 0 | 0 |
| R98d | `365ac3767` | +43 / −52 (−9) | +43 / −52 (−9) | +43 / −52 (−9) | 0 |
| R98e | `f2360e38e` | +61 / −77 (−16) | 0 | 0 | 0 |
| R98f | `12c6b0c50` | +3 / −1 (+2) | +3 / −1 (+2) | +3 / −1 (+2) | 0 |

生产 +826 / −856，14,868 → 14,838，净减 30 行。专项 +333 / −380，3,624 → 3,577，净减 47 行。扩展 +423 / −435，5,496 → 5,484，净减 12 行。测试 +136 / −8，净增 128 行。扣除空行和整行注释后三个生产范围分别净减 24、41、9 行。相对 `main-dev@92d724b32` 的生产、专项和扩展分别为 −1,083、−197、+27 行。

三项均未达到先前估算的净减 120、70、40 行。R85 至 R88 的校验增加 40 行，R92 至 R93 专项减少 29 行但生产增加 7 行，原因之一是共享字段模板进入头文件。全部实现文件 `.cpp` 减少 88 行，头文件增加 68 行，生产 Python 减少 10 行。

### 验证与测量

- LLVM 22、断言和单元测试开启，ccache、Proton 关闭。`f2360e38e` 全量构建成功。最后一次变更只影响 Python，增量构建无待编译目标，`libtriton.so`、`triton-opt` 摘要不变。最终 CTest 202 项和主机 pytest 889 项通过，其中含 2 项 UBSan。Ascend lit 通过 463 项，3 项 ProtonToHIVM 未启用。
- 与 R84 对比，仅统一输入文件路径。2,688 个标准请求、24 个补充请求的 TTIR、报告和三段 JSON 均一致。标准请求含 360 个 VV 和 64 个 CV 成功改写。另对比 8 个 CV 用例和 7 个表达式深度用例。448 个成功报告的准入、终检和重绑定结果相同。
- 最终版首次运行结束时，0 号卡有温度告警，该轮未计入验收。使用同一构建和独立冷缓存在 Ascend 950 的 1 号卡复跑，150 项端到端测试全部通过，设备健康记录前后一致。69 组循环与尾块及 228 组布尔地址与偏移补测分别有 17 组、54 组实际采用候选，执行决策与 R84 一致，数值无误。R84 和本轮各 141 个真实缓存候选均能重新绑定，两组各 711 个损坏样本全部被拒绝。
- 相对 R84 的时间变化采用配对 CPU 耗时变化中位数。成功改写按六种进程启动顺序测量 144 对。对相邻两轮分块重采样 12,000 次。本地原生 VV 为 +0.55%（95% 区间 [+0.26%, +1.06%]），CV 为 +0.04%（[−0.47%, +0.69%]）。远端 Python 绑定入口 VV 为 +1.31%（[+0.93%, +2.005%]），CV 为 +1.12%（[+0.83%, +1.61%]）。16 个启用批处理的请求上，`make_ttir` 与 `ttir_to_linalg` 合计为 −0.47%（[−4.85%, +2.14%]）。分阶段结果无法确认整体编译加速。
- 48 对直接 guard 调用的 VV、CV 变化分别为 −0.87%、−0.22%。绑定后首次、换地址、缓存命中的 VV 分别为 −2.24%、−4.34%、−7.64%。独立计数构建中，360 个 VV 的普通 C++ `operator new` 保持 70,475 次和 7,407,488 字节，64 个 CV 从 10,016 次和 741,696 字节降至 9,472 次和 706,880 字节。此口径只覆盖原生改写入口。
- R74、R84 和最终版同场再跑 144 对，最终版原生 VV 和 CV 相对 R74 为 −10.19% 和 −7.46%，相对 R84 为 +0.94% 和 +0.34%。按 `size` 的 `text` 列，报告与终检两个生产目标文件合计增加 15,076 字节。25 个 BlockBatching 生产目标文件合计增加 21,220 字节，链接后的 `libtriton.so` 增加 9,142 字节。

## R114　换址相对证明独立评估

**保留 R113d 的生产路径。** 现有 guard 以网格、地址和标量为完整缓存键。实验只在上次证明成功且网格和标量相同时，复用相对于根指针的端点与读写区间。换址后仍逐个检查原始指针、物理末字节、64 位范围和写别名。失败时回到完整证明，以保留原拒绝顺序。该原型不进入 CV 或生产 guard，也不改变 v3 数据格式。

- 从 R99 真机缓存提取的 79 份脱敏 VV 计划含 233 个访问、202 个物理检查和 17 份带循环的计划。缓存没有保存连续启动的参数序列，无法由计划数推断真实换址命中比例。
- 每份缓存计划及 384 份标准和补充计划各重放 26 组输入。12,038 次判定与 R113d 的通过状态和首个拒绝原因一致。包含零指针、越界、别名、无效标量、空网格、分裂坐标和循环。
- 79 份计划、合成地址与形状参数、48 组交替 CPU 测量。只换地址时两组耗时中位数从 27.234 ms 降到 1.610 ms，配对变化中位数 −94.07%。首次证明、绑定及换网格分别为 +1.64%、+1.09%、+4.54%。换网格场景同时改变地址。结果仅反映主机证明开销。
- 原型增加 33 行。首次证明后，tracemalloc 统计的存活内存从 1,359,668 增至 1,436,276 字节。缺少连续启动频率和整体收益证据，暂不引入第二层缓存。

## R100 至 R115　VV 证明复用与报告发布

基线为 R99 `92b769064`，生产实现截至 `a871af461`，测试截至 `79863a099`。R114 只记录独立实验，R115a 至 R115c 是验收中追加并复测的三次精简，R115 汇总验收。CV 专用的矩阵和空间改写、`writeMatrix` 及两个 `retileBatchLoopBounds` 接口不变。共享基础层及混合入口的变更由 VV、CV 差分覆盖。

### 各阶段的实际改动

- R100、R101、R102 分别修复物理槽与布局声明不一致、缓存重绑漏验 workspace 与执行模式、VV 实现版本接收浮点数的问题。R113b 补上原形状、融合轴、物理形状的强类型交叉检查。合法的物理末字节溢出仍报告 `INDEX_OVERFLOW`。
- R103 至 R105 从已选计划派生 VV 映射。沙箱通过验证后还要完成编码预算检查才能发布。分析模式通过空输出流执行相同检查，探测保留报告。原始操作计数、拒绝时的 v2 诊断和 v3 线格式保持不变。
- R106 将 SSA 字段编码收在写出单元内。终检通过 `llvm::json::OStream` 输出计算域，未构造 JSON 对象树。R107 将块内复用实现改为公共层单定义，依靠 MLIR 操作等价、块内顺序与副作用接口，公共层没有 VV 调度或协议逻辑。
- R108 把同一代 IR 的效果检查合入闭包遍历。候选可能改写物理视图时保留末次检查。R109 复用原始 SSA 的地址来源和投影成本，对选中的字节增量独立计算对齐深度。R110 至 R111a 让同一几何共享步长和物理证明，使用 `OpFoldResult`、`IRMapping` 和现有叶操作克隆。每个访存操作仍有自己的根、位置和效果身份。R113c 直接消费已分配结果槽。
- R112 至 R113d 只在私有快照中复用首次已验证的请求、形状和分裂信息。同一启动只对相同循环 ID 和三个相同的有类型操作数复用边界。实际网格、步长、迭代域和别名始终按当前参数证明。R113a 修复空域及被吸收循环的计数元组回归。R113d 复用已检查的掩码域，保留原始全域算术校验。
- R115a 删除仿射分析为常量循环起点维护的专用映射和预算分支。偏移与掩码共享现有 SCF 起点替换和 MLIR 的 `IRMapping`。测试通过原循环接口验证负起点和 2 / 3 节点预算边界。
- R115b 在几何证明中直接定型 SSA 步长，去掉可变缓存和另一份系数。探测未选轴时也可能生成步长。R115c 在固定结果槽中保存首份视图的证明，重复访问只借用该证明。仅可能物化视图时才分配结果槽。每个尝试物化的槽就地验证成功证明和拒绝原因恰好出现一个，删除终检的第二次布局遍历。
- R115d 用两个符号步长用例固定同一几何的共享边界。auto 下两个加载与一个存储共用投影，三个物理检查仍按各自的访问编号和根参数写出。semantic_only 保留语义访问。

### 行数核算

按每次提交的 `git diff --numstat --no-renames` 统计，括号为净增减。范围有重叠，不能相加。生产包含原 71 条路径和新增公共实现，原清单已包含生产 CMake 文件。专项、扩展同时计入新增的 `BlockValueBuilder.cpp`。下面列至 R115d，R115 本身只增加这段文档。

| 阶段 | 提交 | 生产 | 专项 | 扩展 | 测试 | 文档 |
|---|---|---:|---:|---:|---:|---:|
| R100 | `0ba40d1b3` | +19 / −9 (+10) | 0 | 0 | +20 / −5 (+15) | 0 |
| R101 | `0052095d3` | +18 / −6 (+12) | 0 | 0 | +30 / −0 (+30) | 0 |
| R102 | `39702f1b9` | +8 / −2 (+6) | 0 | 0 | +7 / −0 (+7) | 0 |
| R103 | `cd19485c9` | +23 / −26 (−3) | 0 | 0 | 0 | 0 |
| R104 | `581d8a641` | +35 / −31 (+4) | +3 / −2 (+1) | +4 / −3 (+1) | 0 | 0 |
| R105 | `ea835271d` | +26 / −24 (+2) | +4 / −2 (+2) | +5 / −2 (+3) | 0 | 0 |
| R106 | `c77cf2f85` | +109 / −110 (−1) | +84 / −59 (+25) | +84 / −97 (−13) | 0 | 0 |
| R107 | `bbebe50eb` | +25 / −19 (+6) | +24 / −19 (+5) | +24 / −19 (+5) | +3 / −1 (+2) | 0 |
| R108 | `76e707248` | +64 / −57 (+7) | 0 | 0 | 0 | 0 |
| R109 | `0913e6b55` | +39 / −52 (−13) | +39 / −52 (−13) | +39 / −52 (−13) | 0 | 0 |
| R110 | `5cb3b58d7` | +20 / −25 (−5) | +13 / −16 (−3) | +17 / −20 (−3) | +2 / −3 (−1) | 0 |
| R111 | `d7f27535d` | +86 / −99 (−13) | +59 / −71 (−12) | +77 / −92 (−15) | 0 | 0 |
| R111a | `ffcdc73e4` | +19 / −12 (+7) | +13 / −9 (+4) | +16 / −12 (+4) | 0 | 0 |
| R112 | `6e761886e` | +17 / −12 (+5) | +17 / −12 (+5) | +17 / −12 (+5) | +25 / −0 (+25) | 0 |
| R113 | `d9a4abad2` | +29 / −24 (+5) | +29 / −24 (+5) | +29 / −24 (+5) | +14 / −0 (+14) | 0 |
| R113a | `b83796668` | +1 / −1 (0) | +1 / −1 (0) | +1 / −1 (0) | 0 | 0 |
| R113b | `e00169fa6` | +15 / −1 (+14) | 0 | 0 | +10 / −3 (+7) | 0 |
| R113c | `a3c47479e` | +54 / −61 (−7) | +45 / −51 (−6) | +45 / −51 (−6) | 0 | 0 |
| R113d | `7f7292247` | +25 / −37 (−12) | +25 / −37 (−12) | +25 / −37 (−12) | 0 | 0 |
| R114 | `b26746bca` | 0 | 0 | 0 | 0 | +9 / −0 (+9) |
| R115a | `94abab16d` | +7 / −30 (−23) | +7 / −29 (−22) | +7 / −30 (−23) | +15 / −7 (+8) | 0 |
| R115b | `935e67553` | +13 / −17 (−4) | +10 / −10 (0) | +13 / −13 (0) | +2 / −3 (−1) | 0 |
| R115c | `a871af461` | +15 / −26 (−11) | +11 / −12 (−1) | +13 / −13 (0) | 0 | 0 |
| R115d | `79863a099` | 0 | 0 | 0 | +34 / −0 (+34) | 0 |

按 R99 到实现端点直接比较，生产 +590 / −604，从 14,838 降到 14,824 行。专项 +335 / −357，从 3,577 降到 3,555 行。扩展 +364 / −426，从 5,484 降到 5,422 行。测试 +159 / −19，净增 140 行。扣除空行和整行注释，三个生产范围分别为 −20、−20、−60 行。源文件字节数分别为 +726、−635、−1,849。相对 `main-dev@92d724b32`，三个范围分别为 −1,097、−219、−35 行。

**本轮净减 14 / 22 / 62 行，未达 120 / 80 / 80 的目标。** R100 至 R102 和 R113b 的新增校验共 +42 行。其余实现合计 −56 行。R113d 时实际为 +24 / +1 / −39 行，验收时进一步减少 38 / 23 / 23 行。只算原清单会漏掉新增的 23 行公共实现。R106 将模板从头文件收进专项文件，专项增 25 行、扩展减 13 行。减少的动态遍历次数不能折算为删行。

原有 71 / 15 / 35 条路径的净变化为 −37 / −45 / −85，按职责补回新文件后才是上面的数值。按提交组分解，R103 至 R105 增加 3 行生产代码，R106 至 R107 增加 5 行。R108 至 R111a 净减 17 / 24 / 27，R112 至 R113d 净变动 +5 / −8 / −8。主要差额来自三个边界。

1. 检查访存的遍历可以合并。统计标记、验证策略和检查展开次数仍然需要执行。改写物理视图的路径还需检查新 IR。
2. 编译期可共享步长与形状。各槽的地址根、访问效果和物理末字节证明必须分开。直接合并这些字段会漏掉 R100 和 R113b 覆盖的错配。
3. 公开报告可被调用方修改，只有绑定后的私有快照可跨调用保存结构事实。循环 ID 相同也可能有不同的界限。各次未命中的动态取值、位宽校验与别名区间只在当次证明内有效。

### 本地检查

- 在 LLVM 22 隔离构建上对比 2,688 个标准请求，其中 VV 2,268 个、CV 420 个。另有 24 个补充请求、7 个表达式深度请求、8 个 CV 请求及 17 个整数地址回转请求。各组相对 R99 的 TTIR 和报告无差异。通过独立 Python 绑定对照 R99 归档时仅归一化输入路径，185 条注册信息及标准请求的三段原始 JSON 均相同。
- 360 个 VV 成功请求中，独立访存遍历从 360 次降至 155 次。闭包仍遍历 360 次，效果检查回调从 33,638 增至 33,843 次，合并遍历时还会看到模块操作。几何构造 435 次、物理视图生成 150 次、`evaluate` 10,440 次均未下降。统一循环替换后，投影观察从 10,802 增至 10,812 次，`remap` 从 1,520 增至 1,560 次。17 个地址请求中，来源递归从 185 增至 361 次，原先的 790 次字节摘要计算变为 259 次按需对齐检查，合计 975 → 620 次。
- 独立插桩测试覆盖语义路径、视图路径、顺序展开。未登记的 load、丢失的标记及错误的 volatile 策略均被拒绝，源 IR 未变。对因子 2 注入计数 1 至 4，仅 2 与 3 通过。两个 UBSan 目标通过。448 个成功报告的准入、终检和重绑与 R99 相同。并发检查 1,040 次，畸形输入 5,949 次，另有 2,688 次启动比较、648 个 CV 组合和 8,960 个变异输入。
- 79 份真实计划配合合成参数重放，首次使用后换址时，调度检查 79 → 0，循环操作数的逐结构比较 43 → 0。保留了 231 个原域、198 个物理域、17 个循环域和 2,236 次当次表达式缓存命中。仅完整缓存键命中时复用上次结论。只要网格、相关指针或标量改变，就基于新参数重做动态证明。

### 时间、体积与内存

以下为本地同机配对的线程 CPU 时间。原生及 Python 绑定分别使用 360 个 VV、64 个 CV 成功请求，按六种进程顺序各跑 24 轮。guard 使用 144 对交替测量。每个数字对应整组请求，变化按每对的比值取中位数，置信区间按相邻两轮分块重采样。Python 绑定只覆盖批处理入口，不含 TTAdapter 和设备编译。

| 路径 | R99 中位数 ms | 本轮中位数 ms | 配对变化中位数 | 95% 区间 |
|---|---:|---:|---:|---:|
| 原生 VV | 179.276 | 180.131 | −0.19% | [−0.44%, +0.22%] |
| 原生 VV 同版对照 | 179.276 | 178.826 | −0.51% | [−0.66%, −0.10%] |
| 原生 CV | 28.963 | 28.983 | +0.13% | [−0.15%, +0.50%] |
| 原生 CV 同版对照 | 28.963 | 28.938 | −0.28% | [−0.55%, +0.13%] |
| Python 绑定 VV | 194.164 | 193.905 | −0.42% | [−0.85%, +0.05%] |
| Python 绑定 VV 同版对照 | 194.164 | 194.467 | −0.05% | [−0.27%, +0.26%] |
| Python 绑定 CV | 31.398 | 31.325 | −0.20% | [−0.65%, +0.05%] |
| Python 绑定 CV 同版对照 | 31.398 | 31.473 | −0.14% | [−0.53%, +0.36%] |
| VV 绑定 | 109.122 | 108.023 | −0.68% | [−1.19%, +0.13%] |
| VV 首次证明 | 65.983 | 64.330 | −2.09% | [−2.73%, −1.24%] |
| VV 换址 | 57.117 | 52.428 | −7.88% | [−8.26%, −7.29%] |
| VV 命中 | 0.842 | 0.812 | −2.23% | [−3.22%, −0.27%] |
| VV 直接检查 | 181.114 | 180.850 | +0.35% | [+0.10%, +0.63%] |
| CV 直接检查 | 25.368 | 25.413 | +0.22% | [−0.11%, +0.54%] |
| CV 绑定 | 14.935 | 14.947 | −0.12% | [−0.45%, +0.36%] |
| CV 首次证明 | 13.191 | 13.172 | −0.85% | [−1.22%, −0.42%] |
| CV 换址 | 11.601 | 10.896 | −4.83% | [−5.20%, −4.42%] |
| CV 命中 | 0.153 | 0.152 | +0.14% | [−0.63%, +0.87%] |

另用 79 份缓存计划和合成启动参数做单变量试验。依次只换地址、只换标量、只换网格、再次使用相同参数。63 份计划读取了标量。每种顺序各 24 轮，共 144 对。记录缓存未命中次数和首个拒绝原因，未把合成输入当成设备调用记录。

| 只改变一项 | 计划数 | R99 中位数 ms | 本轮中位数 ms | 配对变化中位数 | 95% 区间 | 同版对照 |
|---|---:|---:|---:|---:|---:|---:|
| 地址 | 79 | 27.672 | 25.932 | −5.71% | [−6.42%, −5.26%] | −0.63% |
| 标量 | 63 | 25.287 | 23.567 | −6.57% | [−6.96%, −6.34%] | −0.45% |
| 网格 | 79 | 26.639 | 24.872 | −6.09% | [−6.39%, −5.67%] | −0.19% |
| 复用相同参数 | 79 | 0.234 | 0.234 | +1.32% | [−0.16%, +1.78%] | +0.64% |

- 对相同参数命中另做 576 对复测，每轮重复 32 次。配对变化 +0.46% [+0.38%, +0.55%]，同版对照 +0.52%。这组数据不足以支持命中路径加速。
- 另一组同机配对中，原生 VV 相对 R74 和 R84 的耗时变化中位数分别为 −10.72% 和 +0.48%。这些数据仅反映批处理入口。
- 同一套选项、五路并行、四轮交替重编 25 → 26 个生产对象，包含共享的 BlockValueBuilder。墙钟中位数 35.743 → 35.864 秒，CPU 总和中位数 161.022 → 164.763 秒，单个翻译单元最大 RSS 的中位数 618,301,440 → 615,137,280 字节。单独串行编译时，报告与终检的 CPU 合计中位数 9.031 → 8.887 秒，ShapeModels 与公共实现合计 4.229 → 5.855 秒。
- 本机 Mach-O 对象按 llvm-size 的 text 合计 1,064,602 → 1,039,943 字节，磁盘合计 2,164,136 → 2,101,620 字节。写出与终检对象 text 合计 64,724 → 57,079 字节。Clang AST 中终检的 BatchFields 已使用 fields 实例 11 → 0，写出文件仍为 70。
- 热身后计数的普通 C++ operator new 在 VV 上从 70,475 次、7,407,488 字节降至 69,665 次、7,376,808 字节。CV 保持 9,472 次、706,880 字节。该计数不含直接 malloc 和栈内存。360 份已绑定 VV 计划在两组调用后，tracemalloc 记录的存活内存 3,301,288 → 3,353,288 字节。独立绑定进程峰值 RSS 142,704,640 → 143,392,768 字节。分配次数、存活量和进程峰值分开统计。

### Linux 构建、差分与真机回归

- LLVM 22，`TritonRelBuildWithAsserts`，关闭 ccache，干净构建 32 路并发。R99 构建所用 `12c6b0c50` 与 `92b769064` 仅有文档差异。两次 Ninja 日志最晚完成时间为 199.410 和 151.573 秒。两版各一次，运行时段不同，不能据此推断编译提速。末次构建后重跑没有待编译目标。86 份源文件与本地提交逐一核对，8 项产物在设备回归前复核。
- R113 的主机测试有两例失败。R113a 修正空循环和被吸收轴的计数后复测。R113b 另修正可以把原形状 `[4]` 改为 `[27]` 而不被拒绝的问题。本机缺少 `bishengir-compile`，9 个测试文件中 903 项通过、5 项在准备工具链时失败。最终 Linux 实际工具链上 908 项主机 pytest 全部通过，CTest 202 项全部通过，Ascend lit 463 项通过，另有 3 项要求未启用的 Proton。
- 对照 R99，注册表 185 项一致。2,268 个 VV 和 420 个 CV 标准请求只归一化输入文件路径，TTIR、完整报告、状态、首错、映射和 guard、layout、computation 三段 JSON 均为零差异。另 24 个补充请求也无差异。标准请求含 360 个 VV、64 个 CV 成功改写和 180 个 VV、32 个 CV 分析成功样本。
- 用最终代码在 R99 和本次真实设备缓存上分别重绑，每组 141 份均成功，其中 VV 79 份、CV 62 份。每组 1,027 个篡改输入全部拒绝，覆盖二进制、摘要、轴、lowering 和 VV 资源及版本字段。原始缓存留在验证环境。
- Ascend 950 独立缓存，端到端 150 项全部通过，其中 TestVV 86、TestCV 26、TestMemoryViews 31、模块级 7。与 R99 逐个核对测试名。循环和尾块补充 69 项中 17 项实际应用、52 项选择基线。布尔地址、转换、偏移和偏移转换 228 项中 54 项应用、114 项选择基线、60 项禁用。两组补充用例共 297 项，数值错误为零，决策、因子和拒绝原因与 R99 一致。
- 端到端及循环测试使用 2 号卡。3 号卡先完成 132 项，下一组启动前利用率超过预检阈值，余下 96 项改用 1 号卡和全新缓存。各组前后设备健康状态为 OK。偏移转换覆盖成功、写别名拒绝、恢复成功和空网格拒绝的连续调用。

### Linux 编译成本及体积

复用实际编译命令，Clang++ 开启 `-O2 -g -Werror`。按固定文件顺序分配到四个固定 CPU，交替顺序重编四轮。204 个对象的文件大小都与各自全编产物相符。CPU 列是每轮组内求和后取中位数，子组中位数不能直接相加。text 按 GNU size 统计，磁盘大小包含调试信息。

| 范围 | CPU 中位数，秒 | text 字节 | 磁盘字节 |
|---|---:|---:|---:|
| BatchFactsJSON 与 BatchRewriteFinalizer | 6.365 → 6.264 | 64,294 → 45,747 | 2,195,736 → 1,846,320 |
| ShapeModels 与新增 BlockValueBuilder | 2.790 → 4.278 | 24,677 → 25,757 | 680,576 → 845,984 |
| 其余 22 个对象 | 77.007 → 76.219 | 1,108,227 → 1,054,212 | 30,074,528 → 30,125,744 |
| 全部 25 → 26 个对象 | 86.160 → 86.819 | 1,197,198 → 1,125,716 | 32,950,840 → 32,818,048 |
| libtriton.so | — | 182,892,634 → 182,875,434 | 184,643,064 → 184,625,864 |
| triton-opt | — | 150,838,783 → 150,839,151 | 152,576,824 → 152,577,192 |

- 四路重编墙钟中位数 29.251 → 30.500 秒（+4.27%），CPU 总和 +0.76%。单个翻译单元峰值 RSS 的轮内最大值取中位数，735,232 → 733,184 KiB。按文件名轮转分配工作，新增文件会改变各路负载。最慢一路的 CPU 中位数从 29.221 升至 30.470 秒。
- 写出与终检对象 text 低于 56,756 字节目标。`BlockValueBuilder::reuse` 定义由 6 份收为 1 份，增加一个翻译单元后构建成本上升。生产对象 text 减 71,482 字节，磁盘减 132,792 字节。最终库减 17,200 字节，`triton-opt` 增 368 字节。

### Linux 绑定与编译分段

- 真实绑定，固定 CPU，六种顺序各 24 轮。360 个成功 VV 请求，批处理入口组中位数 87.621 → 87.515 ms，配对变化 +0.05% [−0.22%, +0.19%]，同版对照 +0.08%。64 个成功 CV 请求配对变化 +0.26% [+0.04%, +0.40%]。绑定进程峰值 RSS 377,596 → 378,144 KiB，增加 548 KiB。
- 另取 8 个内核，每个跑禁用、auto 和 semantic_only。24 项进入 TTIR，20 项进入 TTAdapter。启用的 16 项中，6 项 auto 成功，6 项 semantic_only 因间接内存拒绝，还有 4 项在 TTIR 因符号布局拒绝。只加总实际到达的阶段，不计设备代码生成。每轮决策均与 R99 一致。
- 常规配对和交叉试验各有 144 对。交叉试验独立选择 Python 代码和原生库，核实实际导入路径，按八种顺序分别测 18 轮。下表为 CPU 配对变化中位数与 95% 区间。各行独立统计。

| 样本 | 段 | 常规配对 | 同版对照 | 交叉试验两端 |
|---|---|---:|---:|---:|
| 成功改写 6 项 | TTIR | +3.56% [+3.18%, +3.82%] | +0.10% [−0.30%, +0.47%] | +1.79% [+1.55%, +2.08%] |
| 成功改写 6 项 | TTAdapter | +0.32% [+0.11%, +0.47%] | +0.17% [−0.14%, +0.33%] | −0.18% [−0.37%, −0.07%] |
| 成功改写 6 项 | 合计 | +0.97% [+0.74%, +1.18%] | +0.03% [−0.28%, +0.32%] | +0.25% [+0.07%, +0.38%] |
| 启用 16 项 | TTIR | +1.55% [+1.22%, +1.79%] | −0.07% [−0.40%, +0.31%] | +0.68% [+0.57%, +0.86%] |
| 启用 16 项 | TTAdapter | +0.06% [−0.16%, +0.25%] | +0.06% [−0.18%, +0.32%] | −0.23% [−0.41%, −0.12%] |
| 启用 16 项 | 合计 | +0.46% [+0.14%, +0.60%] | −0.12% [−0.30%, +0.23%] | +0.04% [−0.14%, +0.11%] |
| 禁用 8 项 | 合计 | +2.40% [+2.18%, +2.58%] | +0.30% [−0.16%, +0.61%] | −0.12% [−0.42%, +0.21%] |
| 全部 24 项 | 合计 | +1.14% [+0.80%, +1.40%] | +0.00% [−0.39%, +0.29%] | −0.09% [−0.44%, +0.12%] |

成功样本的 TTIR 有额外开销。交叉试验固定旧库和新库，只换 Python，分别为 +1.81% 与 +2.33%。固定旧版和新版 Python，只换库，分别为 −0.26% 与 −0.17%。禁用路径在常规配对中的变慢没有在交叉试验中复现。成功样本两阶段合计分别增加 0.97% 和 0.25%，第一组区间上界高于 +1%。原生 VV 和 guard 的主要路径达到 +1% 上界要求，不能外推到所有编译阶段。

本机单独测 360 份已解码报告的布局准入，交替顺序 100 轮。每组中位数从 R99 的 1.919 ms 增到 R100 的 3.716 ms，R113a 为 3.675 ms，R115 为 5.349 ms。135 份有物理检查的报告贡献了主要增量。三个只比较扁平整数列表的试验改变了对列表子类的处理。补回精确类型约束后，12,320 个变体与当前实现的判定一致，同场最快的独立试验为 5.311 → 4.581 ms，平均每请求约省 2 微秒。三个试验分别需额外 2、7、2 行并引入额外的类型比较逻辑，均未合入。物理槽与形状检查继续使用现有的严格类型比较。

**验收结论**　正确性、v3 协议、差分、真机和普通分配预算通过。写出对象与最终库缩小，未达到计划的代码净删除量。构建 CPU、成功编译的 TTIR 段、绑定后存活内存仍有增量。R114 保留为独立实验，未将收益计入生产路径。

## R116–R130　物理布局、地址与 guard v3

### R128　公共构建单元试验

在 LLVM 22 的 Linux 断言构建上，将公共 `BlockValueBuilder.cpp` 和
`GraphOptimizationContext.cpp` 分别编译，再用临时的单个编译单元包含两个实现做对照。
沿用编译数据库的编译器、宏、头文件路径、优化和调试选项，关闭 ccache，
固定同一个 CPU，交替四轮。下表取各对象的 CPU 中位数，磁盘字节含调试信息。
该试验使用 R127 构建，之后的 R127a 没有改这两个实现或其公共头文件。

| 编译内容 | CPU 秒 | text 字节 | 磁盘字节 |
|---|---:|---:|---:|
| 值构造器 | 1.453 | 12,778 | 280,944 |
| 图优化上下文 | 3.367 | 4,159 | 487,960 |
| 两者合编 | 3.503 | 16,398 | 612,408 |

合编时两份实现一起重编可少用约 1.32 CPU 秒。只改值构造器时从 1.45 秒增至
3.50 秒，单个编译进程的峰值 RSS 中位数从 256,000 KiB 增至 495,616 KiB。
公共构造器只处理同块支配、无副作用和操作等价性，图优化上下文另有 CFG、别名和
数据流依赖。保留独立编译单元，避免单独测试构造器时带入这些依赖。
未调整 CV 构建规则。完整的固定分组和 Ninja 调度对照见 R130。

### R129　guard 的存活期与换址试验

保留直接调用时的根表达式复用、现有 LRU 容量和原始错误顺序。R120 将请求拆成
私有副本中的轴和已验证循环调度。只有完整通过 split 扫描的列表形状才能保存结果。
动态 memo 仍区分投影、形状秩、完整域、循环变量、吸收轴和拆分。换址仍校验原指针、
物理指针、全部中间值和写别名。R114 的跨调用相对区间缓存没有进入生产代码。

在同一台主机上对比 R115 和 R127a，144 对交替测量线程 CPU，表中为配对中位数
及 95% 区间。79 份缓存取自设备，地址、标量和网格用合成输入控制。
相同输入一项另用 576 对测量，每对每版连续执行 32 次并确认命中计数。

| 组别 | 360 份 VV | 79 份历史缓存 |
|---|---:|---:|
| 绑定 | +0.08% [−0.45%, +0.74%] | −0.52% [−1.05%, −0.02%] |
| 首次 | −1.27% [−1.79%, −0.40%] | −0.14% [−0.69%, +0.61%] |
| 换址 | −1.07% [−1.86%, +0.07%] | −0.07% [−0.66%, +0.73%] |
| 相同输入 | −0.23% [−0.35%, −0.14%] | −0.13% [−0.89%, +0.46%] |

同版对照的命中变化为 −0.43% 和 −0.20%。命中延迟没有可归因的改善。
历史缓存仅换标量为 +0.36% [−0.11%, +0.98%]，仅换网格为 +0.15% [−0.50%, +0.83%]。
这些结果支持保留当前实现，仍缺少真实连续启动的地址、标量和网格变化分布。

| tracemalloc 显式 GC 后的存活字节 | R115 | R127a | 差值 |
|---|---:|---:|---:|
| 360 份 guard 刚绑定 | 2,421,456 | 2,303,376 | −118,080 |
| 360 份 guard 调用两次 | 2,966,528 | 2,723,904 | −242,624 |
| 79 份 guard 调用两次 | 1,020,368 | 944,520 | −75,848 |
| 360 个 BatchKernel 调用两次 | 12,879,912 | 12,637,288 | −242,624 |

最后一行构造真实的 BatchKernel、公开报告副本和执行契约，用占位内核句柄隔离
设备模块加载和缓存写入，直接调用契约中的 guard。存活量只统计 Python 分配。
直接入口另测 144 对，VV 为 +0.82% [+0.25%, +1.35%]，CV 为 +0.62%
[+0.11%, +0.91%]。这组 VV 数据没有证明区间上界低于 +1%。

### R130　改动与验收

从 R115 的 `b16de8916` 开始，最终生产代码为 `9fee16b19`。
R128 至 R130 仅记录评估与验收。CV 专用实现、CV 决策和现有循环辅助 API 保持不变。
共享的投影、地址分析、构建入口和 Python guard 有变化，CV 参与差分和设备回归。

#### 分工和实际访问

- R116 检查融合轴的顺序、维度、tile 和投影归属。R117 将原生步长、源宽度和目标 tile 与 v3 证明关联。R118 将最终效果槽、真实指针与掩码关联起来。原生编译调用同时返回布局和 guard 的原始字符串引用，交接时检查对象身份。
- R119 和 R127 让编译器直接消费本次原生调用的结果。外部报告和旧绑定仍走严格校验。两个字符串的引用校验只用于进程内交接。独立可变字典若同时删除物理证明、改写全部标签，仅凭字典不能还原已生成的 TTIR。执行前仍验证私有 v3 副本。
- R121、R122、R124 和 R127a 共享轴映射和目标形状。计划不再保留第二份 `BatchAffineForm elements`。有序的非融合地址项和移动掩码项保留为 MLIR Value。实际生成视图时才计算融合 PID 和 lane 坐标。两次 addptr 与 guard 的字节端点使用同一对标量和张量偏移。
- R123 让列闭包按访问顺序记录合法 producer 的后序，物化用 `IRMapping`、`cloneWithoutRegions` 和类型 clone。R125 对同一个原始整数地址只核对一次字节步进，投影仍按轴和预算分别求值。R126 在确有物理替换时复查最终效果，拒绝物化时消费已遍历到的原操作。最终 MLIR verifier 始终执行。

| 360 个成功 VV 请求中的计数 | R115 | R127 | R127a |
|---|---:|---:|---:|
| 几何证明 | 435 | 435 | 435 |
| 列物化函数调用 | 150 | 50 | 50 |
| 物理值 lower 调用 | 2,610 | 2,610 | 2,610 |
| 进入视图路径 / 发生物理改写 / 仅拒绝 / 顺序组 | 155 / 135 / 20 / 10 | 同左 | 同左 |
| 效果重扫 | 155 | 135 | 135 |
| 投影 observe 调用 | 10,812 | 11,228 | 10,952 |
| 普通 operator new 次数 | 69,665 | 69,761 | 69,615 |
| 普通 operator new 字节 | 7,376,808 | 7,341,464 | 7,341,488 |

入口计数包含命中和失败。效果检查回调含首轮暂存分支，调用数从 33,843 增至
44,028，不能将重扫次数的下降解释为所有效果检查都减少。R127a 仍有 140 次额外
observe，其中两个行布局回退组各 60 次，符号步长组 20 次。它们来自选择前的剩余
SSA 项准备。整数地址另测 17 个样本，原始匹配访问同为 361 次，对齐探测 259 → 184。
标准 VV 样本未触发整数地址匹配。64 个 CV 请求均为 9,472 次、706,880 字节。

#### Git 统计

生产代码按已有清单的 72 条路径统计，专项为其中的 16 条路径，包含公共值构造器。
增删按各提交与父提交的 `git diff --numstat --no-renames` 计算。
阶段合计采用首尾直接差分，同一段代码中途反复修改只计最终变化。
测试和本文单列。每个单元格依次给出新增、删除、净变化。

| 阶段 | 提交 | 生产 | 专项 | 测试 | 文档 |
|---|---|---:|---:|---:|---:|
| R116 | `fdff90fe1` | +28 / −1 / +27 | 0 | +52 / −0 / +52 | 0 |
| R117 | `7348108b5` | +8 / −1 / +7 | 0 | +19 / −2 / +17 | 0 |
| R118 | `738943f3a` | +61 / −31 / +30 | +7 / −3 / +4 | +24 / −2 / +22 | 0 |
| R119 | `4158ff949` | +11 / −7 / +4 | 0 | 0 | 0 |
| R120 | `34e4e49c4` | +21 / −17 / +4 | +21 / −17 / +4 | 0 | 0 |
| R121 | `b60363224` | +38 / −39 / -1 | +6 / −14 / -8 | 0 | 0 |
| R122 | `493d6d8e6` | +91 / −61 / +30 | +72 / −51 / +21 | +5 / −0 / +5 | 0 |
| R123 | `df4570de3` | +36 / −34 / +2 | +36 / −34 / +2 | 0 | 0 |
| R124 | `80e8af7a3` | +53 / −49 / +4 | +49 / −43 / +6 | 0 | 0 |
| R125 | `6aa0e7e8e` | +24 / −14 / +10 | +24 / −14 / +10 | 0 | 0 |
| R126 | `587bcae30` | +17 / −4 / +13 | 0 | 0 | 0 |
| R127 | `ae1d4bad1` | +18 / −11 / +7 | 0 | +13 / −2 / +11 | 0 |
| R127a | `9fee16b19` | +43 / −49 / -6 | +30 / −38 / -8 | +5 / −3 / +2 | 0 |
| R128 | `ac6f77ee6` | 0 | 0 | 0 | +22 / −0 / +22 |
| R129 | `c169c4265` | 0 | 0 | 0 | +34 / −0 / +34 |
| R130 | 本节 | 0 | 0 | 0 | +148 / −0 / +148 |
| R115 至 R130 | 首尾差分 | +339 / −208 / +131 | +183 / −152 / +31 | +111 / −2 / +109 | +204 / −0 / +204 |

相对 R115，生产净增 131 行，专项净增 31 行，测试净增 109 行。生产非空且非整行注释
净增 118 行。前三项正确性修复增加 64 行，R121–R124 合计增加 35 行，后续 R127a
收回 6 行。单看文件，BatchMemoryView.cpp 减少 14 行，但布局分析增加 31 行，布局事实
和规划头文件增加 35 行，报告适配增加 34 行。未达到减行目标。
与本地 main-dev 的 `92d724b32` 相比，生产净减 966 行，专项净减 188 行。

#### 功能验证

- 在独立目录从干净 CMake 构建树完成 1,086 步构建，第二次 Ninja 无待执行任务。设备测试前后复核源码与产物摘要，并单独比对安装包的 compiler.py。
- 注册表 185 项一致。2,268 个 VV 和 420 个 CV 请求，再加 24 个扩展组合，仅替换输入 batch.ttir 的路径。原始报告、TTIR、guard、layout、computation 均为零差异。360 个 VV、64 个 CV 请求成功改写，其余保留原分析、禁用和拒绝决策。
- Linux pytest 918 项、CTest 202 项通过，lit 通过 463 项，构建未启用 Proton 的 3 项不支持。本地编译器及运行时测试 430 项、UBSan 两套测试通过，另核对 7 个深度边界、8 个 CV 补充请求。
- 135 份合法物理报告全部准入。3,375 个注入输入被拒绝，覆盖替换步长、宽度、轴、根指针、缺失或重复槽、替换端点、截断和整体降格。整体降格只在有原生交接凭据的入口验证。
- Ascend 950 主套件通过 150 项，包含 86 项 VV、26 项 CV、31 项 MemoryViews、7 项模块测试。69 项补充启动有 17 项应用合并、52 项按原判定回退。布尔、转换、偏移组合共 228 项，结果均与基线一致，各设备前后健康检查为 OK。
- 分别对两版的 141 份设备候选重绑定并核对 1,027 个拒绝结果，候选分组与拒绝原因一致，验证失败数均为零。

#### 编译、体积及运行时

在 Linux 上使用同一 LLVM 22、Clang、断言、优化与调试设置，禁用 ccache。26 个对象包括
25 个 BlockBatching 对象和公共值构造器。固定四个 CPU，四轮交替，每轮分别重编两版。
另用 Ninja 自行分派 8 个并发任务，三轮交替。绑定单元独立测三轮。磁盘字节包括调试信息，
不同构建路径长度也会影响这些数值。

| 项目 | R115 | R127a |
|---|---:|---:|
| 26 对象 CPU 总和中位数（秒） | 89.754 | 89.764 |
| 26 对象最慢一路 CPU 中位数（秒） | 31.611 | 31.427 |
| 固定分组墙钟中位数（秒） | 31.647 | 31.471 |
| 最重单元峰值 RSS 中位数（KiB） | 734,208 | 735,232 |
| Ninja 墙钟中位数（秒） | 13.701 | 14.060 |
| 绑定单元 CPU 中位数（秒） | 15.286 | 15.895 |
| 26 对象 text / 磁盘字节 | 1,125,716 / 32,818,048 | 1,130,418 / 32,878,776 |
| 绑定单元 text / 磁盘字节 | 277,140 / 5,358,304 | 283,735 / 5,456,920 |
| 27 对象 text / 磁盘字节 | 1,402,856 / 38,176,352 | 1,414,153 / 38,335,696 |
| libtriton.so 磁盘字节 | 184,625,864 | 184,638,712 |
| triton-opt 磁盘字节 | 152,577,192 | 152,583,912 |

生产构建阶段的 26 个对象增加 60,728 字节，绑定对象增加 98,616 字节。
固定分组 CPU 基本持平，Ninja 墙钟和绑定 CPU 仍有增加。原生计时进程最大 RSS
为 377,884 → 379,972 KiB，第二组为 378,092 → 380,016 KiB。
Python 存活分配见 R129，进程峰值、累计分配和存活分配口径不同。

Linux 原生绑定以相同输入、交替顺序和同版对照各测 144 对，再换核重复。
下表为相对 R115 的配对中位数及 95% 区间。

| 样本 | 首组 | 换核 |
|---|---:|---:|
| 成功 VV 360 | +0.14% [−0.11%, +0.44%] | +0.08% [−0.03%, +0.27%] |
| VV auto | +0.12% [−0.20%, +0.34%] | +0.16% [−0.14%, +0.27%] |
| VV semantic_only | +0.52% [+0.15%, +0.69%] | +0.07% [−0.07%, +0.22%] |
| 成功 CV 64 | +0.61% [+0.25%, +0.99%] | +0.17% [−0.05%, +0.43%] |

R127 的成功 VV 原生耗时两次分别增加 2.03% 和 2.50%。R127a 延后融合坐标生成，
未进入视图路径的 VV 仅在发布时验证同一代 IR。修订后两组原生计时均回到 1% 范围内。
两项改动一起复测，不能将全部差异归给其中一项。

135 份物理报告、225 份语义报告的 Python 准入各测 144 对，耗时分别变化
−15.59% [−15.96%, −15.32%] 和 −2.72% [−3.07%, −2.07%]。
另测直接 guard 入口 192 对并加同版对照，VV 变化 −0.26% [−0.36%, −0.06%]，
CV 变化 −0.10% [−0.22%, +0.04%]。结合 R129 的首组结果，直接入口没有稳定的提速证据。

TTIR 和 TTAdapter 另以 24 个任务测 144 对，含 8 个禁用、16 个启用任务。
其中 6 个成功任务的 TTIR 变化 −1.94% [−2.98%, −1.37%]，TTAdapter 为
−0.31% [−0.81%, +0.40%]，两段合计 −0.88% [−1.27%, +0.14%]。
独立切换 Python 和原生库的四组合试验，两端对照的成功任务合计
−0.49% [−1.49%, +0.04%]。两段合计不包含设备执行。

另测原生入口加 Python 准入，使用同一组已解析 TTIR，R99、R115、R127a 和
R115 同版对照交替跑 144 对。计时从调用改写接口开始，包含报告浅拷贝和准入，
禁用请求仅取回状态。物理和语义按实际是否携带布局检查分组，语义组包含
自动策略未物化的用例。每列以对应基线为分母。

| 分组 | 数量 | 相对 R115 | 相对 R99 |
|---|---:|---:|---:|
| 全部成功 VV | 360 | -2.60% [-2.86%, -2.39%] | +0.01% [-0.27%, +0.19%] |
| 有物理证明 | 135 | -5.10% [-5.33%, -4.86%] | +0.01% [-0.18%, +0.22%] |
| 语义 | 225 | -0.79% [-1.05%, -0.61%] | -0.07% [-0.34%, +0.08%] |
| 拒绝抽样 | 24 | +2.97% [+2.69%, +3.33%] | +4.99% [+4.64%, +5.41%] |
| 禁用抽样 | 24 | +9.58% [+8.27%, +10.34%] | +11.33% [+10.23%, +12.39%] |
| 成功 CV | 64 | +0.44% [+0.11%, +0.91%] | +0.67% [+0.28%, +0.96%] |

短请求的联合入口仍有额外开销。24 个拒绝样本的原生加准入时间中位数从
1.177 ms 增至 1.216 ms。24 个禁用样本直接调用接口时从 0.359 ms 增至 0.388 ms。
生产编译器对 factor 为 1 的情况直接跳过改写入口。另按上述 24 个完整编译任务的
实际决策分组，4 个 TTIR 拒绝任务合计 −1.04% [−1.98%, −0.60%]，6 个 TTAdapter
回退任务合计 +0.08% [−0.30%, +0.41%]，8 个禁用任务合计 +0.71% [−0.16%, +1.65%]。
两组的样本、计时区间不同。禁用任务的区间上界仍超过 +1%。

综合来看，成功 VV 的原生加准入耗时已回到 R99 的测量范围，绑定存活量下降。
短接口、对象体积和进程峰值仍有成本。本轮保留 v3 严格入口、跨代验证和回退诊断，
没有通过放宽检查或改变 CV 语义压缩行数。
