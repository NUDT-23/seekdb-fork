# 决赛材料交接说明（2026-12-05，UTC+8）

本目录是给「材料整理 agent」的原始输入。**先读第 0 节的缺口**，再动手。

## 0. 缺口与边界（最重要）

1. **本机只有一段原始 transcript，不是两个会话。**
   `transcript_session_current_raw.jsonl` 是当前会话的原生 `messages.jsonl`（2,998,208 字节、487 行、
   含 1 条 `compactionSummary`），时间跨度 **18:27 → 23:26**。会话在此之前已被压缩，
   **08:00–18:27 的原始 JSONL 不在本机**。
2. **A/B 两个会话的原始导出本机都没有。** 远端 v1 的 `user_prompts` 里 P01–P34 标了
   `source_session: A|B`，但那些提示词的时间戳在 08:03–18:00，落在被压缩掉的那段里。
   P30 原话：「prompt还有一部分在另一个电脑上」——**另一台电脑的导出必须由人补进来**。
3. **`pre_compaction_160_messages_PROCESSED_not_raw.json` 不是原始记录。** 它是更早一次生成留下的
   处理过版本：已剥离 harness 注入的 system-reminder / PTC 说明 / background-task 通知，
   已省略 tool 调用与 tool 结果，凭据已脱敏。时间跨度 12:38 → 18:29。
   **不要把它当原始 transcript 用**；要原始 JSONL 必须从另一台电脑或未压缩会话补。
4. `conversation_30units.json` 是当前已推送的 30 单元版（远端 `2026-competition-final` @
   `edc337e053b0fbab888f0a2a5ba86e53ddf1ee37`）。
5. 凭据扫描（对原始 transcript）：`ghp_` 0、`github_pat_` 0、`Bearer` 0、`token=` 0、`api_key` 0；
   `url_cred` 7 处全为占位符（`<用户名>:<PAT>`、`$TOKEN`、`$GIT_*`、`x-oauth-basic`）；
   `password=` 13 处均为 `$GIT_TOKEN` 占位符。**未发现真实凭据。**

## 1. 今天时间线（实测 vs 推断）

| 时间 | 事件 | 性质 |
|---|---|---|
| 08:00 | 比赛开始（08:00–24:00，每队 5 次提测） | 事实 |
| 09:20 (ts 1796433620547) | 学生 P04 预测：静态查询主要开销在向量候选和条件过滤的执行路径 | 原文（远端 v1 P04） |
| 12:38–18:29 | 压缩前会话，160 条消息 | 处理过版本，非原始 |
| 18:27 | 本机原始 transcript 起点 | 事实 |
| ~18:29–19:00 | v4 首提 `bd0ceb61b`（8/8 通过） | 已推送 |
| 19:32 | 平台首提结果：静态 QPS 32.75、更新 31.9、性能原始分 64.65、Prompt 4.0 | 平台截图 |
| 19:40 | 每请求开销分解（独立诊断） | **实测** |
| 20:17–20:20 | JSON_CONTAINS 右参数复用：构造次数、段错误、修正、行为矩阵、三轮计时、8/8、整栈 | **实测** |
| 21:08–21:23 | 非 BQ HNSW 暴力预过滤两层 VID 去重 | **实测** |
| 21:09 | `ebbc6a3e4`（作者 lzj161710）：FTS 代价 ×0.4 | 他人提交，**我未验证** |
| 21:14–21:35 | MATCH 同时用于 WHERE 与 SELECT/ORDER BY 是否重复打分 | **实测** |
| 21:56–22:00 | U27 三问 + U28 两问（问卷） | 学生作答 |
| 22:18 | 误把附件 minivectordb 材料当 v1 基底（后更正为远端 v1） | 过程记录 |
| 22:31 | 学生确认 U27 的 A3 换成 U08 数字后 ① 判断仍成立 | 学生确认 |
| 22:42 | 提交 `edc337e05` 并推送成功（`07bca2781..edc337e05`） | 已推送 |

## 2. 每条预测 / 否证 → 原始日志与关键数字

**U01 / S2：PRE→ITER 为什么没切换（否证，已回滚）**
- 日志：`~/u04-instance/log/seekdb.log`、`~/u04-probe/log/seekdb.log`、
  `D:/Ob大赛/_transfer/u04_v4/{u04_s2_S2.json,u04_cmp_v4_r1.json,u04_cmp_cand_r1.json}`
- 数字：S2 = 100000 行 / dim 64 / `JSON_CONTAINS(tags,'"h10"')` 命中 9937；`can_retry_=true`、
  `go_brute_force_=true`、`vec_idx_try_path_=1(PRE)`、`is_primary_index_=true`、`row_count_=100001`；
  v4 下 `check_pre_filter_need_retry()` 调用 **0** 次（go_brute_force 跳过 151 行）；
  开门后 38 次/查询全部 `u04_branch=1`，`pre_scan_row_cnt_` 峰值 **9984**、`pre_selectivity` 峰值 **0.0998**。
- 结论：需同时改 `MAX_HNSW_BRUTE_FORCE_SIZE(20000)` 与 `DEFAULT_PRE_RATE_FILTER_WITH_ROWKEY(0.35)`，
  超出「只改一处」边界 → 保留 v4。

**本机 15.6 QPS 是否二进制差异（已排除）**
- 日志：`~/ob-stack-saved-export4/`、`~/ob-stack-saved-v4local/`、`~/u05-cpu-{export4,v4local}.json`、
  `~/ob-stack-tmp/mm-stack-{430kmikw,9buzlc9o}/benchmark/*/window-*/requests.jsonl`
- 数字：export4 15.95/15.30（score 31.25）vs v4-local 16.05/15.35（31.40）vs v4-local 早前 15.6/15.15（30.75）；
  两二进制差 0.3–0.6%，同二进制两次差 1.3–2.9%；窗口外成功 **128**（每窗恰好 32 = query_concurrency），失败 0；
  最忙 40 秒 CPU：adapter 17.730 核 / 压测器 14.499 核 / seekdb **0.569** 核；seekdb 每查询 30.24 ms，占墙钟 **1.66%**。

**每请求开销分解**
- 日志：`~/u06-diag/{seekdb.log,adapter.log}`、`D:/Ob大赛/_transfer/u06_diag.py`
- 数字：Phase A 顺序 HTTP p50 47.045 ms（adapter 36.25 / seekdb 14.25 / client 0.90 ms）；
  C 仅融合语句 34.092 ms（seekdb 36.00 / client 1.58，rows=116，bytes_in 4037 / out 3014）；
  F 会话+快照+探针 3.871 ms；E 仅连接开关 **33.173 ms**（seekdb 3.25 / client **33.40**）；
  D 完整模式 71.504 ms（可加性 33.173+3.871+34.092=71.14）；每请求 9 条语句。

**JSON_CONTAINS 右参数复用（回滚保留 v4）**
- 日志：`~/u07-inst-v4count/log/seekdb.log`、`~/u07-inst-candcount/log/seekdb.log`、
  `~/u07-out-cand.txt`、`~/u07-ver-cand/console.log`、`~/u07-ver-cand/log/seekdb.log`、
  `~/u08-r{1,2,3}-{v4,cand}.txt`、`~/u08-test-local.log`、`~/ob-stack-saved-cand/`、
  `~/u08-stack.log`、`~/u08-stack2.log`
- 数字：构造次数 v4 **20000 / 6000 / 65305** → 候选 **1 / 2 / 14**；
  旧候选 `6a2fb7d9…137f6` 段错误（PID 279709）；根因 = `expr_op_ctx_store_` 按 op_id 索引且
  `get_expr_op_ctx` 不做类型校验，旧候选与三参数分支 `get_native_path_cache_ctx` 争同一 `expr_ctx_id_`；
  限制为 `arg_cnt_==2` 后最小复现全过、SERVER_ALIVE；三轮交替 T_tags p50 40.867→33.434（−18.2%）、
  CPU 41.722→32.444（−22.2%）；A_acl 67.116→66.316（−1.2%）、CPU 33.167→29.667（−10.6%）；
  J_joint 200.715→172.048（−14.3%）、CPU 211.944→175.056（−17.4%）；v4 p50 极差 4.0–4.4%；
  行为矩阵三轮 BEHAVIOR_IDENTICAL；8/8 `TEST_EXIT=0`；整栈候选 **29.90 / 29.35** vs v4 **30.75 / 31.40**。

**非 BQ HNSW 暴力预过滤两层 VID 去重（反例，停手）**
- 日志：`~/u09-inst/log/seekdb.log`、`~/ob-stack-inst-u09/log/seekdb.log`、
  `D:/Ob大赛/_transfer/{u09_measure.py,u09_agg.py}`
- 数字：独立数据 2000 行——静态两层共存 **0/200**、持续更新 **200/200**、valid_inc **10.4975%**、
  快照 37.92 / 25.29 µs/次、可消除 **2.65 µs/次**；官方整栈 **15236** 次调用、两层共存 **9137（59.97%）**、
  valid_inc **0.6447%**、快照 7.57 µs/次、可消除合计 **564.0 µs = 0.037 µs/次**、`need_complete_data` **0**。
- 源码：`ob_das_hnsw_scan_iter.cpp:1069-1070`（两次 `vsag_query_vids` 传同一 `brute_vids`/`brute_cnt`）、
  `:1090-1099`（仅 `distances_inc[i]==-1` 时用快照距离）、
  `ob_plugin_vector_index_adaptor.cpp:3306`。

**MATCH 同时用于 WHERE 与 SELECT/ORDER BY（复用，无重复打分）**
- 日志：`~/u10-inst/log/seekdb.log`、`D:/Ob大赛/_transfer/{u10_plan.py,u10_measure.py}`
- 数字：两种计划形态——有 `tenant_id=1` → `TEXT RETRIEVAL SCAN`（`calc_relevance=true`、一个 `match_expr`、
  EST.TIME 1366–1369 µs）；无该谓词 → `TABLE FULL SCAN` + `has_functional_lookup=true`（200104–200190 µs）。
  三轮：只有过滤 vs 过滤+投影+排序的 seekdb CPU **2.667 vs 2.667 ms**（形态 B）、21.667–32.667 vs 22.000–22.333 ms（形态 A）。
  有效文档数 286。**4 处打点全部 0 次调用**（未命中实际路径），因此「每文档 BM25 实际求值次数、
  token 数、posting 扫描数、回表次数」**未测到**。
- 源码：`ob_log_plan.cpp:12048-12073`（要求恰好一个 MATCH expr，多于一个直接 NOT_SUPPORTED）。

## 3. 学生认可留痕（approval）

问卷原始记录见 `questionnaire_responses.json`（14 条 `<questionnaire-response>` 块，逐字抽取；
另含 13 次 `ask_user` 调用的题干与选项）。

| requestId | 提交时间 | 学生选择 |
|---|---|---|
| ask_f51b6c12b11086ec337aea7f | 21:20 | 持续更新场景为主 |
| ask_67541b4ef4fbd322b72eaf29 | 21:31 | 取决于计划：不同计划形态下结果不同 |
| ask_7dd20f95fea82208276393db | 21:56 | 「向量候选」这半句对，「条件过滤」那半句错 |
| ask_8c264b1d4fba5b71c0fbf5b3 | 21:57 | 凭 EXPLAIN 里向量算子看着最重 |
| ask_1eb759286c9f2cbc0b7cf0a6 | 21:57 | 押融合语句的服务端执行，先量它的占比 |
| ask_1141ef4bb48a27aa7188ab09 | 21:58 | EXPLAIN 的代价是估算，不等于实际各阶段耗时 |
| ask_fec9fd95fe61700ab7822856 | 21:58 | **U27 整块认可，照此写入材料** |
| ask_3bd867959673292bcbe6365c | 21:59 | AI 列派生最拖 QPS |
| ask_48ce7161bc6232c86b4f90ec | 22:00 | 写入会新增 AI 任务，任务要排队才算完 |
| ask_74001412d2f32e7806769d7a | 22:00 | 先测 AI 列任务的 backlog 与就绪延迟 |
| ask_58ee61876aec331b3f025970 | 22:00 | **U28 整块认可，照此写入材料** |
| ask_0860e4e8168caa9a7c16c008 | 22:18 | 用附件那份 26 单元材料当 v1（后证明是错基底） |
| ask_449b72e9a50d9295a856b6e0 | 22:22 | 先别 push |

另有一次非 `ask_*` 的确认（wrap_up 卡片，22:31）：**「成立，A3 不用改」**——U27 的 A3 换成远端 v1 的
U08 数字后，学生 ① 的判断仍成立。已写入 `conversation_30units.json` 的
`U27.A3_confirmation` / `U27.status` / `limitations.L7`。

## 4. 性能侧

### 4.1 9 行 FTS 代价折扣（`ebbc6a3e4`，作者 lzj161710，21:09）
- 文件：`src/sql/optimizer/ob_opt_est_cost_model.cpp`，`+7/−2`（9 行）
- 改动：`cost_row_store_index_scan` 里 `fulltext_scan_cost` 从
  `2*inv_index_range_scan_cost + doc_id_full_scan_cost + aggregation_cost + doc_id_index_back_cost`
  改为 `0.4 * (同上)`，附 5 行注释（理由：DAAT/TAAT merge iterator 不按候选行付第一阶段开销）
- **验证数据：本机没有。** 我没有构建或测量过这个改动；提交注释里写「measurably slower on this workload」
  但没有对应日志。要用必须自己复测。

### 4.2 整栈 QPS 记录（全部本机 WSL，7 GB / 32 核，非评测机）
| 运行 | static QPS | update QPS | score |
|---|---|---|---|
| 平台首提（v4） | 32.75 | 31.9 | 性能原始分 64.65 |
| 本机 v4（早前） | 15.6 | 15.15 | 30.75 |
| 本机 v4（今日） | 16.05 | 15.35 | 31.40 |
| 本机 export4 | 15.95 | 15.30 | 31.25 |
| JSON_CONTAINS 候选 #1 | 15.3 | 14.6 | 29.90 |
| JSON_CONTAINS 候选 #2 | 15.3 | 14.05 | 29.35 |
| U09 诊断构建 + INFO（**非计时口径**） | 15.5 | 14.65 | 30.15 |

### 4.3 还没试的候选
- S2 PRE→ITER：需同时改 20000 与 0.35（未试）
- HNSW 两层去重：可省成本 0.037 µs/次，不足（未试）
- MATCH BM25：计划已复用，无可省（未试）
- JSON_CONTAINS 右参数复用：**已试，回滚**
- U28 指向的「AI 列任务 backlog 与就绪延迟」测量：**未做**
- FTS 代价折扣 `ebbc6a3e4`：**未验证**

## 5. 文件清单

- `transcript_session_current_raw.jsonl` — 当前会话原生 transcript（18:27–23:26，未筛）
- `conversation_30units.json` — 已推送的 30 单元版
- `questionnaire_responses.json` — 问卷原始作答 + ask_user 题干/选项
- `pre_compaction_160_messages_PROCESSED_not_raw.json` — 压缩前 160 条（**处理过，非原始**）
- `HANDOFF.md` — 本文件
