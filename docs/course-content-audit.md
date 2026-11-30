# CS6220 课程内容与项目方法核查

## 当前方法：按连通分量构造 CUR（2026-12-01）

当前实现是 `research/iterativecur/component_core_cur.m`：按非零元素绝对值顺序选取不重复的行列对，维护交集的连通分量，通过局部 QR 更新分解，并用分量残差界决定停止。在现有课程资料中，没有找到这一完整组合算法。课程明确覆盖 CUR、选点、QR 和稀疏图结构计算；这些基础不是本项目的原创内容。

| 课程证据 | 已覆盖的内容 | 与当前算法的关系 |
|---|---|---|
| `results/course-project/build/review/course-overlap/schedule.json`，9/10；同目录 `cur.txt`，351–389 行 | CUR、奇异向量 leverage scores、分别选取行列、投影核心 | 没有呈现按元素大小加入行列对、限制交集分量大小和局部 QR 的组合 |
| `../ccfa-workfiles/planning/cs6220-proposal/cache/demo03c_mechanics.prose.txt` | BSQR、randBSQR、随机选点与逆范数判据 | 在正交行矩阵上选点，与交集非零结构上的分量选择不同 |
| 同缓存目录 `demo02_greedy.prose.txt`、`demo06_id_figures.prose.txt` | 贪心选点、条件数、插值系数及误差 | 提供共同的数值线性代数基础 |
| `results/course-project/build/review/course-overlap/middle-evidence/rank-demo.txt`，184–204 行附近 | 几何分组、ID 骨架、局部消元和递归 | 层次骨架化不同于选中交集的连通分量分解 |
| `results/course-project/build/review/course-overlap/late-ETree.html`，225–234 行附近 | 稀疏 Cholesky、稀疏三角求解 | 覆盖图结构影响计算，但没有给出当前 CUR 选点及停止规则 |

这项结论仅针对可获得的课表、demo 和阅读资料，不覆盖没有记录的课堂讨论，也不等同于文献新颖性证明。最接近的稀疏 CUR 研究另在 report 中比较并引用。

当前三个初步实验的分量容量拒绝次数均为零。因此，实验说明算法利用了实际形成的小分量，不能据此断言容量上限的拒绝规则造成了加速。

## 历史核查：Nyström-PCG 与 Schur-CG

以下保留此前方向的核查及逐节资料索引，其中“项目”“当前故事”等表述指当时的 Nyström/Schur 项目，不适用于上面的当前 CUR 方法。

核查日期：2026-11-30。范围：官方课表截至 11 月 24 日的全部 26 次教学课，包括公开 demo、所列参考文献及已有本地 scribe。用户确认没有其他讲义或录像。三组独立检查分别覆盖早期 10 次、中期 8 次、后期 8 次课程。

## 结论

**不能确认“我们的两个方法课上都没讲过”。已经确认的是：项目的核心构造和目前故事中的重要论点，与课程资料有实质重叠；两个完整求解流程是否在课堂上讲过，现有记录无法确定。**

这里核对的两个完整流程是：

1. 对 `A = K + λI`，构造选列 Nyström 近似 `K̂ = K(:,J) K(J,J)⁻¹ K(J,:)`，以 `M = K̂ + λI` 预条件原方程的 CG。
2. 精确分解一个选定主块，形成隐式 Schur 补，对剩余系统运行 CG，再回代恢复完整解。

没有找到这两个完整流程在已检查 demo 中的直接呈现。但不能因此把 Nyström 构造、分块消元，或“近似构造用于高精度预条件迭代”说成课外内容。尤其第三点已经明确出现在课程列出的论文中。

## 最直接的重叠证据

| 项目内容 | 课程资料中的证据 | 可以得出的结论 |
|---|---|---|
| 选列 Nyström 公式 | 9/22 所列 Cortinovis–Kressner，§5 式 (5.1)；9/24 demo 4 的 Gaussian kernel / Nyström landmarks | 构造与核矩阵应用已有明确覆盖 |
| 用近似构造加速高精度迭代求解 | 9/8 Rokhlin–Tygert §5.1、Blendenpik Algorithm 1、LSRN §§3–4 | 这一求解思想已在课程参考资料中出现 |
| 正则化问题 | 9/8 LSRN §5，Tikhonov regularization / ridge regression | 正则化本身不能作为与课程内容不同的依据 |
| 选列、消元及构造/求解成本 | 10/22 实际 RankStructure demo | 这些是公开课堂材料中的主要内容 |
| 近似求逆的误差放大、近似分解预条件 CG | 10/22 所列 RS-S 论文，PDF 第 15 页式 (16)–(17)，第 22 页 §4.1 | 与目前项目故事直接重叠，不只是共同使用基础公式 |
| Schur 补的分块消元基础 | 同一 RS-S 论文 §2.1 式 (4)–(5)；11/10、11/12 block Cholesky | 消元基础已覆盖；不能据此断言完整 Schur-CG 流程也已讲授 |

来源：[9/22 论文](https://arxiv.org/abs/2412.13992)、[9/24 demo 4](https://www.cs.cornell.edu/courses/cs6220/2026fa/demos/ColSelect/demo04_accuracy_figures.html)、[Rokhlin–Tygert](https://pmc.ncbi.nlm.nih.gov/articles/PMC2734343/)、[LSRN](https://web.stanford.edu/group/SOL/papers/lsrn-sisc-2014.pdf)、[10/22 demo](https://www.cs.cornell.edu/courses/cs6220/2026fa/demos/RankStructure/)、[RS-S 全文](https://www.cs.cornell.edu/courses/cs6220/2020sp/RSS2017.pdf)、[11/12 demo](https://www.cs.cornell.edu/courses/cs6220/2026fa/demos/ETree/)。RS-S 的 PDF 虽托管在 2020 目录，但该论文本身由 2026 课表列出。

## 逐节核查

课表来源：[CS6220 Fall 2026](https://www.cs.cornell.edu/courses/cs6220/2026fa/)。课表将文献列为 References；文献内容不等于已证明教师逐节讲过其全部内容。下表明确区分实际 demo、文献和只有课题名称的情况。

| 日期 | 官方课题 | 实际核对内容及与项目的关系 |
|---|---|---|
| 8/25 | Introduction | 只有课表条目，无公开详细讲授记录，无法判定方法覆盖。 |
| 8/27 | Randomized numerical linear algebra overview | Halko–Martinsson–Tropp §5.4、Algorithm 5.5 给出 PSD Nyström 构造；§2.1.5 提及迭代求解预条件。未建立完整项目流程的讲授证据。 |
| 9/1 | Sketched GMRES | Nakatsukasa–Tropp Algorithm 1.1、§3.2、§3.6：sketched GMRES、残差性质、预条件。不是项目的两个具体构造。 |
| 9/3 | Sketched Rayleigh–Ritz | 同一论文 §1.3、§2.2：降维特征值问题、基的条件数与预条件联系。无独立课堂记录可划定具体讲授范围。 |
| 9/8 | Randomized methods for least squares | 三篇所列论文均有随机构造预条件器后迭代求解；Rokhlin–Tygert 使用 CG，LSRN §5 涉及正则化。与求解思想有强重叠。 |
| 9/10 | CUR decompositions | Mahoney–Drineas 的选列、leverage scores、CUR 构造；覆盖选列低秩近似，未给出项目完整求解器。 |
| 9/15 | Rank-revealing QR factorizations | Gu–Eisenstat 摘要与当前 demo 2 的 QRCP / Bischof–Stewart / Kahan 示例；扫描版论文正文未完整核读，不能作排除证据。 |
| 9/17 | Column selection via (approximate) singular subspaces | Armstrong–Buzali–Damle Algorithms 3.1–3.2、Damle Algorithm 4.1：近似奇异子空间与选列。GKS 原报告无法访问。 |
| 9/22 | Randomized pivoting | Cortinovis–Kressner §5 明确包含选列 Nyström，§6.5 含 Gaussian kernel 实验；另核对 Epperly 算法与 volume sampling 文献的公开部分。 |
| 9/24 | Column selection wrap-up and demos | 检查九个当前 demo 页面，并完整核读 demo 4–6 展示代码：核矩阵 Nyström、近似误差、成本、ID、条件数；demo 7 有 RPCholesky。展示代码没有完整正则化 PCG。 |
| 9/29 | The FFT | 核对 Van Loan 作者序言和详细目录：DFT 稀疏分解。未获得完整书籍或当次课堂记录。 |
| 10/1 | The NUFFT | 课表无参考材料或 demo 链接，具体覆盖无法确定。 |
| 10/6 | The idea of the FMM | Martinsson 第 6–8 章出版方简介：快速求和、多极展开、树结构；全文访问受限。不能把该书后面的逆分解章节计入本次课。 |
| 10/8 | The FMM, part 2 | 完整 FMM demo 及内嵌代码：分层低秩矩阵向量乘、上下行遍历；未呈现两个完整求解器。 |
| 10/15 | Rank-structured matrices | Ho–Greengard、Martinsson–Rokhlin 全文中的压缩、骨架选点、消元、递归直接求解、误差与条件数。与消元机制有实质联系。 |
| 10/20 | Rank-structured matrices, part 2 | 重复列出上述两篇论文和 Martinsson 书籍；没有独立课件可区分两次课分别讲了哪些公式。 |
| 10/22 | Rank-structured matrix demo | 实际 demo 展示选列、消元、递归分解、构造/求解/内存/精度权衡；所列 RS-S 论文另有近似逆误差与 CG 预条件实验。与当前故事高度相关。 |
| 10/27 | Rank-structure for oscillatory problems | Butterfly Factorization 与 Directional FMM：互补低秩分解、方向性层次压缩和快速乘法。没有完整项目求解流程的直接证据。 |
| 10/29 | Rank-structure for oscillatory problems | 完整 Butterfly demo 和本地 scribe：低秩基、传递因子、快速应用；本地 scribe 另含稀疏存储，不等同官方逐字记录。 |
| 11/3 | Sparse matrices intro and data structures | Davis 第 2 章公开片段：压缩列存储和稀疏运算；完整课堂记录不可得。 |
| 11/5 | Solving sparse triangular systems | Davis 第 3 章公开片段 §3.1 式 (3.1)，辅以作者 cs_lsolve：分块三角求解。覆盖分解应用和回代基础。 |
| 11/10 | Sparse Cholesky | Davis 第 4 章公开片段式 (4.1)，辅以作者 cs_chol：block Cholesky、消元更新。未建立部分消元后 CG 的讲授证据。 |
| 11/12 | Sparse Cholesky and fill reducing orderings | 完整 ETree demo：block Cholesky、三角求解、对角更新、fill 与 elimination tree；另核对第 7 章摘要，未获得全文。 |
| 11/17 | Functions of matrices and contour integral eigensolvers | Higham 第 1 章 §1.1 公开片段；全章及具体课堂推导未获得，无法排除某种移位系统求解内容。 |
| 11/19 | Functions of sparse matrices, part 1 | 仅课表标题，无链接资料；具体覆盖无法确定。 |
| 11/24 | Functions of sparse matrices, part 2 | 仅课表标题，无链接资料；具体覆盖无法确定。 |

10/13 秋假、11/26 感恩节无课，不计入 26 次；12/1、12/3 为 presentation。已以实时官方课表替换旧缓存中缺失的后期标题及参考资料。当前选列 demo 的构建时间晚于 9/24，因此证明的是目前课程关联材料，而非当天屏幕逐页内容。

## 对项目判断的含义

目前可以明确撤回“这两个方法课上没讲过”的保证。也不能反过来声称已找到完整 Nyström-PCG 和单块 Schur-CG 的课堂讲授记录。

实际已发现的重叠要求我们说明研究问题和分析贡献，而不能仅靠算法名称或应用换成 Gaussian kernel 来说明区别。这里尚未据此判定项目合格，也未更换题目或修改实验。

另一个需要分清的事实是：[官方项目要求](https://www.cs.cornell.edu/courses/cs6220/2026fa/assignments/project.md)允许进一步探索课堂主题，并明确允许实现课堂讨论的 rank-structured factorization，同时要求 implementation、application 和 theory。公开书面规则不等于“课上讲过即禁止”。这不替代用户提出的要求：项目应有超出课堂复述的实质内容。

## 详细记录

- [早期 10 次：逐篇章节、页码、链接和访问范围](../results/course-project/build/review/course-overlap/early.md)
- [中期 8 次：demo 与论文机制核对](../results/course-project/build/review/course-overlap/middle.md)
- [后期 8 次：分解、消元及资料缺口](../results/course-project/build/review/course-overlap/late.md)

上述记录保存了来源及访问限制。完成资料核查不等于项目要求已经满足；本次未将项目目标标记为完成。
