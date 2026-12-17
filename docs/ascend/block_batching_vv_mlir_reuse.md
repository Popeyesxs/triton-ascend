# BlockBatching VV 合并中的 MLIR 算子接口复用方案

**基线 `main-dev@92d724b32`，工作分支 `codex/vv-mlir-reuse`。** 本文记录第二版方案和后续整条 VV 合并路径的实现。第 8.1 节的 Ascend 950 结果只覆盖第一阶段。第 9 节记录完整重构的代码量和 Ascend 950 回归结果。

| 环节 | 当前实现及边界 |
| --- | --- |
| 候选与启动 | [block_auto.py](../../third_party/ascend/backend/block_auto.py) 统一候选选项和拒绝缓存。[block_batching_report.py](../../third_party/ascend/backend/block_batching_report.py) 消费原生证明。[ExecutionContract](../../third_party/ascend/backend/block_batching.py) 检查网格、核数、捕获状态与运行时 guard |
| 通用分析 | [SCFValueFlow.h](../../third_party/ascend/include/TritonToGraph/Analysis/SCFValueFlow.h) 处理传值槽和单调布尔属性的循环不动点。[AffineCoefficient.h](../../third_party/ascend/include/TritonToGraph/Analysis/AffineCoefficient.h) 处理符号系数、稀疏形式和溢出。两者均不依赖 BlockBatching |
| 计划 | 每个候选在私有克隆中创建 [BatchRewrite](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.h)，保存分析、效果证明、计划和报告。变化性、步长准入、地址规则、调度和拒绝原因由优化侧决定。保留 `batchLoopCarriesValues` 及现有循环辅助接口 |
| 生成 | [rewriteVV](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.cpp#L544) 选择按迭代分组或按 program 扩展。[LaneEmitter](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchLaneRewrite.cpp#L153) 消费已接受的计划。[rewriteCV](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchMatrixRewrite.cpp) 单独选择矩阵策略。只有矩阵批处理与 VV 的向量路径共用 lane 生成器 |
| 物理布局与发布 | [内存视图](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchMemoryView.cpp) 先证明子图闭合，再构造掩码、指针和访存。归约对应关系保留为对象，退出时序列化一次。只有已验证的重写能发布可执行 guard |

生产代码累计净减 **346 行**，含测试及测试配置净减 **17 行**，文档另计。保留 TTIR 入口、报告字段和运行时策略。第 1 至 8 节的分批计划用于追溯原始约束。

## 1. 从原设计保留什么

原工作区的 `docs/ascend/triton_to_graph_foundation.md` 第 2、3、5 节提出按使用槽区分边、按控制流转发实参、隔离私有克隆。该草案未纳入基线。参考实现取自 `refactor/ttir-graph-foundation@1b15c8853`，下表中的路径相对该提交的 `third_party/ascend/lib/TritonToGraph/`。无需合并旧分支即可复核。

| 参考实现 | VV 中的具体用法 | 保留的边界 |
| --- | --- | --- |
| `README.md`、`GraphBase/ModuleGraphIndex.cpp` | TTIR 自身持有结构和 SSA。单跳定义用 `getDefiningOp<T>()`，块参数用 `BlockArgument`，遍历使用点用 `getUses()` | 不建第二份节点、边或模块索引。仍用 VV 现有的 access、loop、aggregation 编号 |
| `utils/ValueConsumers.cpp` 的 `ConsumerWalk::follow` | 由 `scf::ForOp::getNumControlOperands()` 和当前 `OpOperand` 算出循环携带变量编号 | 不带入静态路径剪枝、穿透 `select` 和跨任意 region 的遍历。VV 仍保守合并可能的输入 |
| `Transforms/ReusePrograms.cpp` 的 `ProgramGroup::emit` | 先处理有专属语义的算子。普通叶子复用 typed op、trait、effect 查询和 MLIR clone | 不导入新的 program 映射、轴限制、准入规则或候选调度 |
| `utils/MemoryAnalysis.cpp` 的 `appendLocalAccesses` | 可参考如何读访存种类和副作用 | 不移植过滤恒假 mask 的行为。现有 VV 为每个通过分析的静态 load/store 保留身份 |

旧分支从 `0ec1efb87` 到 `1b15c8853` 移除了原 BlockBatching 头文件与实现共 50 个文件。此次仅复用相应的 MLIR 调用方式，保留 `main-dev` 的 `TritonToGraph` 构建目标，现有特性代码仍在 `mlir::triton::cfg` 中。不开新 pass，不修改 `GraphOptimizationPass`、CFG、DFG、MemorySSA、BlockAuto、Python worker、launcher 或 CV 策略。

### 1.1 依赖方向与代码归属

下图的箭头表示编译期依赖。公共能力彼此独立，不引入统一的图对象、分析管理器或接口注册框架。建议将新增头文件放在 `third_party/ascend/include/TritonToGraph/Analysis/`，使用 `mlir::triton::graph`。它们只由使用者按需包含，不要求其他图优化迁移。

```mermaid
flowchart TD
    VV["VV 合法性、调度、改写"] --> R["行域与变化性分析"]
    VV --> L["循环与布局策略"]
    R --> S["Analysis/SCFValueFlow.h"]
    R --> M["MLIR · SCF / SSA / RegionUtils"]
    S --> M
    L --> E["BatchAffine / BatchExpr · 解释 TTIR 坐标与参数"]
    E --> F["Analysis/AffineCoefficient.h"]
    F --> A["LLVM Support / C++ 标准库"]
    E --> A
```

| 边界 | 输入与输出 | 禁止引入的依赖 |
| --- | --- | --- |
| SCF 值转发 | 一次 `OpOperand` 使用 → 按顺序给出直接目标 `Value`，或报告无法解释 | 行域、变化性、轴、factor、TTIR 访存、CV/VV 开关、诊断字符串、IR 修改 |
| 仿射系数算术 | 有界的符号系数与常量 → 乘法、加权相加、精确除法的结果或失败 | `BatchExpr` 枚举、PID、grid、MLIR、布局、guard、调度 |
| BlockBatching 的表达式适配 | 将坐标、循环变量、标量参数和位宽映射成符号。按调用方的叶子集合和 profile 选取允许的表达式 | 反向依赖 `BatchPlan`、Python、代码生成器或 launcher |
| VV 合法性与调度 | 行域、访问事实、变化性和算术证明 → 接受、拒绝或需要运行时检查 | 在基础查询中回调 `BatchAnalyzer`、读取 workspace 或写入候选计划 |
| 生成与最终检查 | 消费已验证的计划、原值和新值绑定，生成并验证 IR | 反过来影响已完成的基础分析，跨克隆使用借用值 |

验收时单独编译两个基础头文件。SCF 用只含 `func/scf/arith` 的例子验证，不加载 Triton 或 Ascend 方言。仿射系数用整数或自定义符号键验证，不构造 MLIR 上下文。两者均不得包含 `BlockBatching/`、`Passes.h`、BlockAuto 或 backend 头文件，也不通过模板参数或回调传入整个优化对象。变更因子策略不改基础文件，改变 SCF 槽位解释不改 VV 的行域合并规则。

### 1.2 循环、仿射和复杂控制流的分界

**循环结构。** 直接用 `getLowerBound()`、`getUpperBound()`、`getStep()`、`getInitArgs()`、`getRegionIterArgs()`、`getYieldedValues()`、`thenYield()` 与 `elseYield()`。用原生 getter 取事实无需新建循环描述类。`!loop.getInitArgs().empty()` 只说明有携带槽，不能据此推断发生了跨行归约。某个值定义在循环之外与其表达式在迭代间恒定也是两项不同证明。

**复杂控制流。** 首轮只提取 for 和 if 的一跳结构转发。循环不动点的状态、预算和拒绝语义由各分析持有。将来需要 `scf.while`、多块 CFG 或其他 region 时，在基础分析中分别通过 `RegionBranchOpInterface`、`RegionBranchTerminatorOpInterface`、`BranchOpInterface` 读取真实实参和目标。while 的 before、after、condition 和 result 可能换序或数量不同。对同一目标块的两条不同边分别记录操作数。缺失映射要显式返回不完整，不能当作无依赖。VV 是否允许这些结构单独评审。当前的源校验继续拒绝不支持的结构。

将结构转发、路径可达性和特性语义分别测试。例如嵌套 if 的两条分支将同一个 SSA 值传给两个不同结果时，基础查询按每条 use 给出相应目标。即使条件为常真，结构边仍然存在。是否剪掉不可达路径要由独立的可达性分析证明，VV 本次沿用保守合并。没有 else 且没有结果的 if 仍需检查分支内的效果。循环边的迭代次数、行域和变化性各有自己的状态，不能复用某一分析的 visited 集合来判断另一分析已收敛。

**仿射算术。** [BatchAffine.cpp](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchAffine.cpp#L10) 重构前同时处理系数运算、把结果转回 `BatchExpr`、识别哪些叶子可参与分解。拆分后的依赖关系保证只有优化侧知道 program 和 lane。

1. 将 `Coefficient` 中的 `constant`、`parameters`、`addScaled`、`multiply`、`divide`、相等与零值判定迁为 [`graph::AffineCoefficient<Atom, MaxParameters>`](../../third_party/ascend/include/TritonToGraph/Analysis/AffineCoefficient.h)。符号使用可复制、可比较相等的有序键。使用 `llvm::AddOverflow/MulOverflow`，两个含参系数相乘、非正除数、无法整除、超限均返回失败。`addScaled` 处理自引用时先复制输入，失败后调用方丢弃部分结果。
2. [BatchAffine.h](../../third_party/ascend/include/TritonToGraph/BlockBatching/BatchAffine.h#L31) 在特性侧选择 `Atom = std::tuple<BatchExpr::Kind, int64_t, unsigned>` 和上限 32。`fromExpr` 适配不可变 DAG，决定叶子白名单、参数位宽、商余除数、预算和零系数处理。`Integer` 中 `pid-pid` 留下零系数键，`Parameter` 中消去该键。在允许这些叶子的前提下，`pid*arg` 只允许后者。已选轴上的商余不能按其他轴的常量处理。
3. 将 `Coefficient::expression()` 改成 [BatchLayoutAnalysis.cpp](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchLayoutAnalysis.cpp#L18) 内部的 `toBatchExpr(const Coefficient &)`。现有三个调用点集中在此文件。沿用原位宽、符号扩展和表达式构造顺序。基础头文件中不出现 `BatchExprRef`。
4. 通用的范围、整除、静态迭代次数运算只接受数值、位宽和边界。现有 [BatchRangeAnalysis.cpp](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRangeAnalysis.cpp#L279) 先保留从 `BatchLoopFact` 读取表达式的适配，纯算术继续使用 LLVM `APInt`，在 128 位上先做差再向上取整。后续需要复用数值算法时以三个整数边界作为输入提取，不能把 `BatchLoopFact` 作为公共接口。涉及分组后步长、端点和动态 guard 的 `batchLoopIterationArithmetic(loop, factor)` 留在特性侧。未知动态值与已证明溢出必须区分。
5. [BatchLoopSchedule.cpp](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchLoopSchedule.cpp#L121) 负责解释 `lower = pid × R`、`step = grid × R` 是否满足 Cyclic，或是否满足 Blocked 分段。基础层只给出系数，不决定选轴或调度。取 `R=4` 时，两边系数都为 4 仍需正步长、上界一致性和效果证明。若步长系数为 8，算术分解仍然成功，由策略拒绝不一致的分布。

[AffineProfilesTest.cpp](../../third_party/ascend/unittest/BlockBatching/AffineProfilesTest.cpp) 当前只需 LLVM Support，保留这一构建边界。不要把 MLIR `AffineExpr` 的规范化、`getStaticTripCount()` 或别的优化模块的私有分析直接当成上述证明。既要保留源 IR 删除后仍然有效的值事实，也要保留现有参数、除数与溢出语义。

**后续扩展边界。** 首轮实现独立了系数运算，`fromExpr` 仍然包含表达式递归和线性项的合并。需要复用完整仿射形式时，继续将常数项、按坐标键索引的项表与它们的加减、常数缩放放在同一份基础实现中，输入只包含已分类的符号、数值、零项保留约定和项数上限。两边都含坐标项的乘法返回不可表示。调用方将 `Integer/Parameter` 翻译成数值约束，承担 TTIR 解码、叶子选择、递归预算和错误定位。迁移时直接删除 `fromExpr` 中被替换的算术分支，不额外建一棵表达式树。这个扩展未纳入首轮实现，须独立满足减量和等价要求。

### 1.3 优先删除哪些重复代码

| 位置 | 直接复用 | 保留的语义 |
| --- | --- | --- |
| [ControlFlowModels.cpp](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ControlFlowModels.cpp#L72) | 用 `thenYield()/elseYield()` 与 `getYieldedValues()` 替代找末尾操作再强转 | 先校验 region 形状，仅对有结果的 if 读取 else 的 yield。原深度、预算、正步长校验、不动点和首拒顺序不变 |
| [verifyBatchReduction](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ReductionModels.cpp#L316) | 元组归约的返回值用 `value.getParentBlock() != &body` 判断是否来自外部 | 兼顾块参数与操作结果。只检查原有的多结果 reduce 返回值，保留 `UNSUPPORTED_REDUCTION_RETURN_CAPTURE` 的定位 |
| [getBatchCombinerCaptures](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ReductionModels.cpp#L354) | `llvm::SetVector<Value>` 和 `getUsedValuesDefinedAbove(op->getRegions(), captures)`，按原返回类型交给调用者 | 前置条件为已校验的单 region、单块、无嵌套 region 的 combiner。包括 terminator，去重并保持首次出现顺序。捕获值是否随轴变化、有没有生成绑定仍由调用者判断 |
| [BatchLoopSchedule.cpp](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchLoopSchedule.cpp#L40) | 单值直接用 `BatchExpr::isLaneUniform`，上下界与步长的联合判断复用 `batchLoopBoundsAreLaneUniform` | [现有实现](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRangeAnalysis.cpp#L231) 已处理空值。保留短路顺序、正步长、分段匹配和分组前的溢出判断 |
| [BatchLoopForm.h](../../third_party/ascend/include/TritonToGraph/BlockBatching/BatchLoopForm.h#L25) | 可选删除仅转发 `!loop.getInitArgs().empty()` 的 `batchLoopCarriesValues` | 首选保留接口。仅在核实仓外使用、链接兼容性和原有独立 SCF 测试意图后，才在唯一的仓内调用点展开 |

归约行域的传值查询只在 VV 调用。变化性、归约校验、捕获、仿射与循环事实存在共享调用点。比如 [生成时重绑捕获](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchLaneRewrite.cpp#L554) 还存在 `op->getNumRegions()` 分支，要验证它可达的 region 都满足上述前提。对这些共用实现做 VV 和 CV 双向回归，禁止改变 CV 的准入、策略和专用生成。若某个替换不能维持原语义，撤回该项并重新测量整批净变化。

## 2. 哪些地方可以动

VV 通过 [原生绑定](../../third_party/ascend/triton_ascend.cc#L127) 进入 [rewriteInSandbox](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.cpp#L719)。`probeBlockBatching` 和 `rewriteBlockBatching` 都在克隆上调用 `BatchRewrite::run`。后者只有在成功且状态为 `REWRITTEN` 时才转移属性和模块体。`analyzeBlockBatching` 另有前置检查，按原模块统计操作，并强制 `semanticOnly=true` 后调用 probe。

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
    D2 -->|VV VectorLanes| F["LaneEmitter · ② 逐元素叶子"]
    D2 -->|CV| G["矩阵策略 · 保持原路径"]
    F --> H["聚合对应 · grid ABI · 生成算子校验"]
    H -->|auto| I["③ rewriteViews · 独立布局克隆"]
    H -->|semantic_only| J["VV finalizer"]
    I --> J
    E --> J
    J --> K["发布 guard 和报告 · 仅成功的 rewrite 提交"]
```

图中序号表示建议的实施顺序。列探测内部用独立的 workspace 检查候选轴的变化性。确定轴后，正式分析还会考虑必须复制的 load。矩阵策略中的 `MatrixBatch` 也经过 `LaneEmitter`，必须显式隔离。

| 位置 | 所有者及不变量 | 方案 |
| --- | --- | --- |
| [源校验](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.cpp#L206) | `collect` 递归收集 `scf.if/for`。reduce/scan 的 combiner 单独验证、计数。操作数类型、属性、字节类型、shape 预算、首拒原因有既定顺序 | 不替换成一次无条件 `module.walk`。不得把 combiner 当成普通逐元素代码 |
| [归约行域](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.cpp#L362) | 唯一调用点在 `!request.cv` 下，早于轴选择和调度选择 | 首批只读查询，同时覆盖两种 VV 调度的前置分析 |
| [变化性](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ControlFlowModels.cpp#L36) | 随轴变化的值、循环不动点、volatile 和需复制的 load，由现有 `BatchRewriteWorkspace` 保存 | 只替换取 yield 的方式。保留 `Unknown/Uniform/Varying`。行域和变化性分别维护，不互推 |
| [访问事实](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchAccessAnalysis.cpp#L503)、[效果证明](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.cpp#L484) | 原始坐标、整数位宽、地址根、mask、循环 ID、读写顺序和动态实参约束 | `isMemoryEffectFree` 仅辅助判定计算链。它无法证明跨 program 的无别名、访问范围或 lane 对应 |
| [计划及生成](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewrite.cpp#L544) | `SequentialLoop` 单独返回。`VectorLanes` 与 `MatrixBatch` 共用部分代码 | 共享生成只处理已通过策略检查的操作。矩阵约束和 VV 布局要求在各自入口验证 |
| [列布局](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchMemoryView.cpp#L396) | 源图探测可能改变自动选轴，生成图的闭包检查决定物理布局 | 第三批分别验证两个调用点，绝不跨克隆复用查询结果 |

## 3. 首轮 VV 接入 · 同槽转发行域

### 3.1 现有问题与接口

对于 `tt.reduce`，行域是第一次归约后仍需彼此独立的维度集合。若后续归约又合并了其中的非单例维度，当前 VV 无法保证等价。基线 `analyzeAggregation` 已按 `Value::getUses()` 前向遍历，但用 `operandNumber - 3` 解释 `scf.for` 的初值，并在 init 和 yield 两处分开实现相同的目标选择。硬编码恰好符合当前布局，迁移无需改变任何合法输入的结论。

在 `Analysis/SCFValueFlow.h` 的 `mlir::triton::graph` 中实现一次只读查询。输入为一条使用边，输出为有序的 0 至 2 个借用值，失败表示该边无法解释。只对经过结构校验的 IR 调用，不存边、不遍历 region、不做可达性判断。先检查控制操作数的范围，再做无符号减法。仓内 [PartitionScheduling.cpp](../../lib/Dialect/TritonGPU/Transforms/WarpSpecialization/PartitionScheduling.cpp#L534) 已使用这组循环接口。

[基础查询实现](../../third_party/ascend/include/TritonToGraph/Analysis/SCFValueFlow.h) 对循环控制操作数返回空列表。循环携带值先返回块参数，再返回同槽结果。分支 yield 只返回对应结果。未支持的边或非法槽位返回失败。

[analyzeAggregation](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ReductionModels.cpp#L94) 在 `if (!budget--)` 之后、`tt.reduce` 分支之前消费一次查询结果。行域、unknown 和错误归类只在调用方出现。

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

[独立 SCF 测试](../../third_party/ascend/unittest/Analysis/SCFValueFlowTest.cpp) 在真实 MLIR 上对照每个输入及输出槽位，覆盖控制操作数、重复初值、回边交换、嵌套 if 的两条分支以及不支持的 `scf.execute_region` 父操作。空目标和未知映射有不同的断言。

[生产绑定回归](../../third_party/ascend/unittest/pytest_ut/test_block_batching_compiler.py#L322) 用嵌套 if/for 验证两种结果槽位，另外覆盖 scan 的重复捕获、仅从返回处捕获和多结果 reduce 的外部返回值。11 个用例先在基线运行，再随候选全套主机回归运行。

## 4. 逐元素算子如何复用 MLIR

### 4.1 准入、结构和生成分别由谁决定

[BatchOps.def](../../third_party/ascend/include/TritonToGraph/BlockBatching/BatchOps.def) 含 185 项，B/E/R/S 分别为 87/66/20/12。95 项标为 implemented，其中 65 项归入 Elementwise。此数包含不同上下文可用的算子，不能推导出 95 项都能用于 VV。65 项的 inactive 策略为 Preserve 40、IEEE 10、Divide 8、Shift 3、FloatToInt 2、Positive 1、Zero 1。

| 需要回答的问题 | 复用接口 | VV 仍要检查的事项 |
| --- | --- | --- |
| 该操作是否已开放 | [lookupBatchOp、verifyBatchAttributes](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchOpRegistry.cpp#L65) | 保留 implementation、model、属性、类型、上下文和原拒绝优先级。未登记、Deferred、Rejected 均不能由 trait 放行 |
| 输入与结果如何连接 | `getOpOperands()`、`getOperandNumber()`、`getResults()`、typed getter | 保留每个输入槽、结果槽及原始位置。零结果写和多结果算子各走专用路径 |
| 是否符合现有普通叶子条件 | `hasTrait<OpTrait::Elementwise>()`、`isMemoryEffectFree`、`isSpeculatable`、region/result 数 | 在测试中对照已有准入条件。禁止以 trait 取代特性白名单。副作用、推测执行安全和失活输入安全是三项独立判定 |
| 新结果类型是什么 | `RankedTensorType`、typed result、已有 `liftedType/lift` | 由 VV 决定新前缀 `F` 和广播方向。比较结果为 i1，转换结果保留目标元素类型。不能照抄首个输入类型 |
| 生成后是否可发布 | `IRRewriter`、`IRMapping`、`verify(module)` | 仍做生成算子闭包检查、绑定类型检查、聚合及效果对应、grid 和 ABI 复核 |

具体反例可从 [TritonOps.td](../../include/triton/Dialect/Triton/IR/TritonOps.td#L193) 和 [TritonAscendOps.td](../../third_party/ascend/include/Dialect/TritonAscend/IR/TritonAscendOps.td#L68) 复核。`tt.addptr`、`tt.ptr_to_int`、`tt.int_to_ptr` 声明了 Elementwise 和 Pure，注册表却归入 Memory，指针往返还有专用验证。`ascend.mod` 声明 Pure，未声明 Elementwise，仍由 VV 的 Divide 策略支持。即使是 `arith.addi`，非默认 overflow flags 也必须按原策略拒绝。

### 4.2 只保留一条生成路径

[emitComputation](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchLaneRewrite.cpp#L720) 按模型分发。形状、归约、扫描和 dot 使用 [cloneWithLaneAxis](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ShapeModels.cpp) 复用原算子及其属性。输入按各自的定义域扩展，只有原操作带有轴或排列时才调整对应属性。组合区域的外部捕获必须先通过完整映射检查。

[rewriteBatchElementwise](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ElementwiseModels.cpp#L61) 取得按槽提升的操作数，在原数组内保护失活输入。普通叶子通过 `IRMapping` 和 `cloneWithoutRegions` 生成，逐结果检查目标类型。广播和掩码缓存按插入块隔离，避免兄弟分支之间引用不支配的值。

**第一个正例。** 对 `vv-lanes.mlir` 的 `%result = arith.addf %v, %gv`，`F=3`，`%v` 已经随 program 变化，`%gv` 是原 grid 派生的共享张量。前者形状为 `[3,4]`，后者从 `[4]` 经 `[1,4]` 广播至 `[3,4]`。新 addf 仍保留两个槽，返回 `tensor<3x4xf32>`。若原 grid 为 5，第二组的逻辑 PID 是 3、4、5，最后一条 lane 失活，写入掩码仍为原 mask 与 live 的交集。归约案例中，随 lane 变化的 `[4,4]` 沿轴 1 归约要变成 `[3,4,4]` 沿轴 2 归约，得到 `[3,4]`。共享归约保持原轴。不能沿新增的轴 0 归约。

### 4.3 两类需要独立验证的行为变化

**同值占两个输入槽。** `rewriteBatchElementwise` 对 `arith.divsi %x, %x` 的失活输入分别构造 `select(live, x, 0)` 与 `select(live, x, 1)`。[现有 clone](../../third_party/ascend/lib/TritonToGraph/BlockBatching/ElementwiseModels.cpp#L100) 逐次执行 `mapping.map(original, value)`，相同 key 最后只有一个映射。这里存在丢失槽位差异的风险。它不等于已证实有效 lane 计算错误。单独测试生成 IR 中的两条边、标记、尾部无越界和有效输出。若重现，独立提交按槽位绑定的修复，并明确记录允许的 IR 差异。`pow(x,x)` 的底数和动态指数也需要分开检查。

**扩大执行域。** 不能把危险运算的结果再做一次 select 当作保护。整数除余先保护分母，移位及 float-to-int 先保护输入。`arith.ceildivui` 保留 `divui + remui + cmpi + extui + addi` 的精确展开。`tt.extern_elementwise` 保留纯函数、空库名和路径、符号、参数个数、f32 及指数常量范围检查。`tt.bitcast`、指针、IEEE 类和 combiner 暂不进入简化生成。

## 5. 按使用槽检查列布局的闭包

[proveClosedRegion](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchMemoryView.cpp#L396) 从所有 load 根经 `getUses()` 检查每条 SSA 边。一次证明内共享已访问值集合，覆盖多个根汇合的菱形子图。保留原来的 store 数据值判定，同一个 SSA 值兼任其他槽位时仍按原规则处理。

- `supports` 从定义反查同块、预期形状和受支持的单结果无区域操作。标量和常量在本次检查中缓存，保留 4,096 预算。源图和生成图各自维护缓存。
- `probeColumnRegion` 面向源 TTIR，要求证明整列可用、共享标量不随候选轴变化且无待引入的危险输入保护。显式 axis、`semantic_only` 和 CV 不进入自动列探测。探测失败保留原有选轴逻辑。
- `rewriteViews` 对生成 TTIR 的独立克隆重新证明闭包。原有 PointwiseRegion 不兼容时保持 `Keep / EXPENSIVE_LAYOUT_BRIDGE`。通过证明的 `materializeRegion` 只消费已绑定的 load，禁止复制读效果。结构错误仍返回失败。
- 在真实可达的 IR 上若出现旧判断与精确槽位判定差异，先保存前后 TTIR 和 axis/layout 报告，再单独评审是否收紧。若前置类型或 mask 规则已排除了情况，记录拒绝位置，用局部测试覆盖槽位语义。不得通过放宽源校验来制造覆盖率。

### 暂缓的复用

| 候选 | 暂缓原因 |
| --- | --- |
| 统一 `tt.trans`、`tt.expand_dims`、`tt.reshape` 的处理 | 可以共享 `getOrder()/getAxis()` 等读取。`trans` 地址反推为 `in[order[j]]=out[j]`，行域正推为 `rowsOut[j]=rowsIn[order[j]]`，生成时为 `[0, order+1]`。三个问题的方向和失败条件各异。`sourceAxes` 和 `cloneWithLaneAxis` 还服务 CV |
| 用通用依赖查询替换 `hasPureDataDependency` | 现有查询从唯一末端 store 的 **value** 反查指定 load，只经过无 region 且无内存效果的生产者，预算为 8,192 次出栈。共享地址、仅经 store mask 或另一条 load 的路径都不能替代这项证明 |
| 新建 TableGen `OpInterface`、全局外部模型、跨 pass 缓存 | 当前只需已有 typed getter、原生 SSA 和少量局部语义。同一特性的规则放回对应分析文件，跨特性结构查询遵循第 1.1 节的依赖方向 |

## 6. 状态寿命、失败与回滚

`Operation *`、`Value`、`OpOperand &` 只在所属克隆和当前读写阶段使用。一个查询结束后不缓存 `OpOperand *`。槽位目标列表在单次循环内消费。无新增的 `AnalysisManager`、模块状态、TLS、持久缓存或 IR 标记。

| 边界 | 必须保留的现有行为 |
| --- | --- |
| 归一化 → 源校验 | `normalizeBatchMemory` 和 identity reshape 清理可能替换 op。所有新查询读取清理后的 IR。不得把源 IR 自带的 `__vv_aggregation_id` 或 `__vv_effect_id` 当作内部证明 |
| 校验 → 发布计划 | `BatchFacts` 持有值事实，`BatchPlan::createChecked` 负责 axis、factor、strategy、layout、effect 及 terminal read ID 一致性。`BatchRewriteWorkspace` 持有临时绑定。`markVvAggregations` 在源校验后执行，不对带私有标记的源 op 重新跑属性白名单 |
| 源 IR → 语义 IR | `VectorLanes` 在删源前比较源与生成访存，调用 `invalidateSource()`。`SequentialLoop` 在分组前标记效果并清空源引用。聚合对应按实际生成轴、形状和数量检查 |
| 语义 IR → 布局 IR | 布局克隆用自身 `IRMapping` 定位操作。`rewriteViews` 可能整体替换模块体，返回后 `invalidateGenerated()`。只让拥有自身数据的计划和最终布局结果跨越这个边界 |
| [最终检查](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchRewriteFinalizer.cpp#L56) → 提交 | `VectorLanes` 每个源效果恰有一个目标，grid v3 只有一个 transform，附加三个原 grid 范围参数。`SequentialLoop` 保持 grid 与签名，分组循环内的每个源效果对应 `F` 或 `F+1` 个静态目标，循环外仍为一个。检查读写种类、volatile、cache、evict，清除私有标记并验证模块 |
| 未命中、正常拒绝、内部错误 | VV 无法证明合法时保留原拒绝报告和未修改的调用者 IR。已有的待定 guard 仅用于诊断。内部映射或 verifier 错误原样报错，不降级为正常拒绝。只有 finalizer 成功后才允许 `BatchRewrite::publish` 发布可执行 guard |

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

用已有的 [compiler](../../third_party/ascend/unittest/pytest_ut/test_block_batching_compiler.py#L239)、[memory](../../third_party/ascend/unittest/pytest_ut/test_block_batching_memory.py#L163)、[runtime](../../third_party/ascend/unittest/pytest_ut/test_block_batching_runtime.py#L268)、[e2e](../../third_party/ascend/unittest/pytest_ut/test_block_batching_e2e.py#L252) 测试承载回归。lit 入口是 [Inputs/rewrite.py](../../third_party/ascend/unittest/Conversion/General/BlockBatching/Inputs/rewrite.py)，它调用生产绑定。不要假设存在独立的 `triton-opt -block-batching` pass。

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
| 1a · 复用原生查询 | 第 1.3 节前四项，涉及 `ControlFlowModels.cpp`、`ReductionModels.cpp`、`BatchLoopSchedule.cpp` | 上下界、捕获顺序和拒绝定位相同。确认 [TritonToGraph 目标](../../third_party/ascend/lib/TritonToGraph/CMakeLists.txt#L69) 满足 RegionUtils 的链接需求。必要的构建修改计入净额 |
| 1b · SCF 传值 | `Analysis/SCFValueFlow.h` 和 `ReductionModels.cpp` 的 VV 调用点 | 基础测试只依赖 MLIR。删除旧 for/yield 两段解释，逐槽传播、诊断、调度、IR 和报告相同 |
| 1c · 仿射系数 | `Analysis/AffineCoefficient.h`、`BatchAffine.h/.cpp`、`BatchLayoutAnalysis.cpp` | 独立算术测试通过。两种 profile、位宽、预算、零项和动态检查一致。核实原有嵌套类型和 `expression()` 的仓外使用，正式变更不得悄悄破坏受支持的 C++ 接口 |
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

`ReductionModels.cpp` 同时出现在 1a 和 1b。所有 13 个实现及测试文件的 SHA-256 均与独立编译目录一致。生产文件物理行从 3,737 降至 3,735，去空行与整行注释后从 3,285 降至 3,276。与保留接口的临时试改预计净减 5 行相比，正式版补了自引用保护、失败契约、符号别名和控制操作数数量的局部变量，并在 [emitLeaf](../../third_party/ascend/lib/TritonToGraph/BlockBatching/BatchLaneRewrite.cpp#L519) 中复用一次捕获结果，减少对同一 combiner 的遍历。

**接口影响。** 保留循环辅助接口、策略、绑定和报告版本。`BatchAffineForm::Coefficient` 改为通用模板的类型别名，保留 `Coefficient::Atom`。原 `expression()` 的三个仓内调用点改用布局文件内的 `toBatchExpr`。仓外直接调用该方法的 C++ 代码需要适配，旧二进制与新头文件不能假定兼容。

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
3. **符合仓库规范。** 遵循[贡献指南](../zh/community/CONTRIBUTING_zh.md#L41)、[.editorconfig](../../.editorconfig)、[.clang-format](../../.clang-format) 和 [.pre-commit-config.yaml](../../.pre-commit-config.yaml)。C++ 采用 LLVM 风格。新测试优先遵循仓内 GoogleTest 规范，现有 `AffineProfilesTest` 保留启用断言的可执行测试形式。Python 采用 PEP 8、仓库 YAPF 0.43.0 与 pytest。对外接口写明输入前提、结果寿命和失败后的状态。文件私有函数置于匿名命名空间，显式包含直接依赖，避免顺手格式化无关文件。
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

**新增覆盖。** 主机及 IR 测试覆盖 SCF 回边多轮传播、仿射抵消与限额、共享多根菱形、同值双槽、跨分支捕获的列布局回退。[真机循环用例](../../third_party/ascend/unittest/pytest_ut/test_block_batching_e2e.py#L635) 让 7 个 program 以 factor 3 合并，循环归纳变量为 i64，最后一轮仅剩 1 个有效元素。断言合并实际生效、网格变为 3、读写均采用 `MemoryView`、计算结果精确相同且前后保护区不变。

**复测记录。** 上游 CMake 会递归扫描构建目录的 `test/`。Ascend lit 生成的子目录曾导致再次配置时注册重名目标。`ff0337fdc` 将输出独立到 `test-ascend/`，全量 lit 后已重新配置并构建通过。另有 3 个成本模型测试入口因 `CCACHE_BASEDIR` 改写 `__FILE__`，从错误的相对路径读取配置。仅对该测试目标关闭 ccache 重编，校验源码不变后重跑全部 CTest 通过。设备测试前后健康状态均为 OK，同时保留了已有的 HBMA RAS 事件 `80F38003`。本次只验证功能和等价性，未测性能和其他硬件。
