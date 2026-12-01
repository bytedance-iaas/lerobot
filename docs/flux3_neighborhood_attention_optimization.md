# flux3 邻域注意力在昇腾 950PR 上的优化记录

> 对象:flux3 VAE 的 3D neighborhood attention(`window_size=[5,5,5]`,即 K=125)。
> 形状:`T=45 H=64 W=128 heads=4 D=64`。
> 机器:Ascend 950PR,28 个 AI core(`GetBlockNum()`),CANN 9.2 + torch_npu 2.10.0.post7。
>
> 这份文档的重点不是"我们做到了多少",而是**走错了哪些路、怎么发现走错的、谁把我拽回来的**。
> 性能数字只占一小节,错误路径占了一大半 —— 因为真正花掉时间的是后者。

---

## 0. 结论

| 实现 | 趟数 | 算术量 | 效率 | 耗时 | 相对 torch |
|-|-|-|-|-|-|
| torch 纯回退(仓库自带) | — | — | — | **182 ms** | 1× |
| **Triton 全宽,精确 max** | 3 | 1812 GFLOP | 119.6 TFLOP/s | **15.15 ms** | **12.0×** |
| Triton strip(M=64,80 列拆 64+16) | 3 | 1133 GFLOP | 46.3 TFLOP/s | 24.47 ms | 7.4×(**反而更慢**) |
| ~~Ascend C,M=128 + 在线 max~~(**推算,从未实现**) | 2 | 1208 GFLOP | 105.6 TFLOP/s | ~~≈11.4 ms~~ | ~~16.0×~~ |
| **Ascend C 实测最好档(TM=64,带状 softmax)** | 2 | 722 GFLOP | **24.4 TFLOP/s** | **29.6 ms** | **6.1×(比 Triton 慢 1.93 倍)** |

两条主线:

1. **先把 Triton 版本做好,这一步拿到了 12×。** 这是性价比最高的一段 —— 没有一行汇编、
   没有 tiling 手工指定,靠的是把纯 torch 的 K 倍实体化换成融合的分块 attention。
2. **Triton 表达不了的东西,才值得下到 Ascend C。** 下来之后发现:我原以为的那个
   "Triton 表达不了所以 C 有优势"的点**本身是错的**,真正的优势在别处(M 维的 tile 大小 +
   在线 max 省掉一趟),而找到它花了十几轮,其中大半轮是在测量一个没生效的二进制。

~~最终方案是 `TILE_M=128` 配在线 softmax max,对 Triton 的 15.15 ms 快 1.33×。~~

> ⚠️ **2026-11-30 更正:上面这句是推算,不是结果,而推算是错的。**
> 实测把 Ascend C 从 66.59 推进到 **29.62 ms**(2.25×,带状 softmax),到此为止;
> 而 Triton 同协议重测是 **p50 15.3505 ms**(mean 15.2673,min 14.2152),
> 与本文一直在用的 15.15 ms 一致。**结论反过来:Ascend C 比 Triton 慢 1.93 倍。**
>
> 决定:**这个形状的产线实现采用 Triton**(`flux3_neighborhood_cube.py`,本来就是默认路径),
> 仓库里的 Ascend C 代码删除,知识留在本文 §10 和 git 历史里。见 §10。

---

## 1. 为什么会走到"自己写 kernel"这一步

flux3 的 VAE 用 NATTEN 做邻域注意力。NATTEN 按硬件挑 backend,阶梯最后一档 `flex-fna`
自称是**通用回退**(纯 torch,不需要任何编译好的 kernel),但它的 `can_run_flex_attention`
只接受 cuda / rocm / cpu:

```
RuntimeError: Can't run Flex Attention; tensor is not on a CUDA, ROCm, or CPU device: npu
```

**拦住昇腾的是一张白名单,不是缺 kernel。** neighborhood attention 本身不需要专用 kernel。

于是实际跑的是仓库自带的纯 torch 回退:`K=125`,按 `chunk=4096` 分块,每块把 k 和 v 各
gather 成 262 MB 的张量,每步 964 次。profile 的结果是
`aclnnInplaceCopy` + `aclnnIndexSelect` 合计 **48.5% 的设备时间**,而 GEMM 只占 21.5%。

### ⚠️ 这里就是第一个错误

我把"上游拒绝在昇腾上跑"记成了"那个库在昇腾上不可用",于是**直接跳到"只能自己写 kernel"**,
漏掉了中间那一档:先试试能不能让 `flex-fna` 在昇腾上跑起来(flex attention 落到
`torch.compile` / Triton,而本机有 triton-ascend)。

教训写进 skill 了:**"不可用"要写清楚是哪一种** —— 没有二进制、没有 kernel、还是只是一张名单。
三者的修法和成本差一个数量级。按名单改是一行代码;写 kernel 是两周。

---

## 2. 第一步:把 Triton 版本做好(182 → 15.15 ms)

纯 torch 回退慢的原因不是算子慢,是**算法形态错**:它为了用上通用 matmul,把 K=125 个邻居
实体化成显式张量,于是 gather 的字节数远超真正参与运算的字节数。

Triton 版本做的事很简单:把邻域窗口当成一个分块 attention,query 分块 M、key 窗口分块 N,
exp 和归约留在片上。这样 gather 完全消失,只剩 matmul 和一趟 exp。

### 三个变体,以及为什么 strip 那条是负收益

| 变体 | M×N | 算术量 | 耗时 | 说明 |
|-|-|-|-|-|
| 全宽,精确 max | 128×128 | 1812 GFLOP | **15.15 ms** | 每行算满 128 列 |
| strip | 64×(64+16) | 1133 GFLOP | **24.47 ms** | 只算真正需要的 80 列 |
| CS(Cauchy-Schwarz 估 max) | 128×128 | 1208 GFLOP | 10.84 ms | 2 趟,**近似** |

strip 那条是个有意思的失败:**它少算 1.60× 的算术,却慢 1.62×。**

原因是 **Triton 的块必须是 2 的幂**。窗口宽 80 列,表达不出来,只能拆成 64 + 16。而那个
16 列的尾块,发射开销、L0 搬运、流水建立和一个 64 列的块**几乎一样贵**。于是省下的算术
全赔在多出来的那次调用上。

这条路**实测是净亏,已经关掉**。但它留下一个假设,直接导致了后面整个 Ascend C 的尝试:

> 既然 Triton 表达不了 80 这种非 2 的幂,那 Ascend C 能原生表达,是不是就能白拿这 1.6×?

**这个假设是错的。** 详见 §4.1。

---

## 3. 第二步:Triton 解决不了什么

把 Triton 版本做到 15.15 ms 之后,剩下的空间来自两个 Triton 不能直接表达的东西:

1. **非 2 的幂的块宽** —— 窗口是 5 个 kh 平面 × 128 列 = 640 列,或者每行 80 列。
   Triton 只能用 2 的幂。
2. **跨核的显式流水** —— Cube(AIC)和 Vector(AIV)之间的握手、片上缓冲的显式编排。
   Triton 的模型里这些是编译器的事。

所以 Ascend C 的立项理由是这两条。**第一条后来被实测否掉,第二条成立但收益来自和我预想
完全不同的方向。**

Ascend C kernel 的结构(`src/lerobot/policies/flux3/f3/ascendc/na3d_mm.cpp`):

```
AIC: QK matmul → 分数写 GM → SetFlag(FLAG_QK)
AIV: WaitFlag(FLAG_QK) → 读分数 → 两趟 softmax → 权重写 GM → SetFlag(FLAG_SM)
AIC: WaitFlag(FLAG_SM) → PV matmul → SetFlag(FLAG_PV)
AIV: WaitFlag(FLAG_PV) → 除以分母 → cast bf16 → 写输出 → SetFlag(FLAG_FREE)
```

三相拆分(用编译期 `PHASE` 逐步打开)给出的分母:

| 相 | 内容 | 耗时 |
|-|-|-|
| PH=1 | 只有 QK matmul | **8.636 ms** |
| PH=2 | 加跨核 rendezvous | **9.300 ms**(同步只值 **0.66 ms**) |
| PH=3 | 完整 | **68.963 ms** |

**59.7 ms(87%)在向量侧和 GM 往返里。** 这个拆分是整个工作里最有用的一张表 —— 它一次性
排除了"同步开销大"这个最直觉的猜测(只值 1%),把注意力钉在向量侧。

---

## 4. 走错的路

这一节是文档的主体。按"代价"排序,不按时间。

### 4.1 前提本身就是错的:非 2 的幂不是优势,是负担

整个 Ascend C 立项的理由是"Triton 表达不了 80,C 能,所以白拿 1.6×"。实测:

| N | baseN | 算术量 | 耗时 | **TFLOP/s** |
|-|-|-|-|-|
| **80** | 80 | 1.0× | 8.634 ms | **43.7** |
| **128** | 128 | 1.6× | **8.264 ms** | **73.6** |
| 512 | 512 | 6.4× | 24.786 ms | **97.5** |

**`N=128` 比 `N=80` 快,尽管多算 1.6 倍。** 也就是说 80 这个宽度本身是坏的 —— 大概是对齐
和 MTE burst 的缘故 —— 省下的算术全赔进去。效率随 N 单调上升:43.7 → 73.6 → 97.5。

于是"非 2 的幂"这个唯一的立项理由没了。我退到第二个版本的假设:

> 真优势不在每元素成本,在**调用数**。5 个 kh 平面的 K 元素偏移
> `offset = ((t*H+h0)*W)*strideQk + j*strideQk + head*D`(其中 `j=(h-h0)*W+w`)对 `j` 是线性的,
> 所以它们构成**一个均匀步长的 640 列块**,一次 `N=640` 的 matmul 能吃掉 5 次调用。
> Triton 的块必须是 2 的幂,640 表达不出来 —— 这才是 C 的真优势。

这个推导本身没错(是个证明,不是测量)。但判定实验把它也否掉了:

| N | baseN | 内部 base tile | 耗时 |
|-|-|-|-|
| 512 | 512 | **1** | **24.786 ms** |
| 512 | 256 | **2** | 34.671 ms(**+40%**) |
| 512 | 128 | **4** | 32.891 ms(+33%) |

**拆成多个内部 base tile 要付 33~40%。** 而 `N=640` 在 M=128 时必须拆:L0C 只有 128 KB,
`128 × baseN × 4 ≤ 128K` 给出 `baseN ≤ 256`,640 要 2.5 个 tile(连整数都不是)。

**所以 C 相对 Triton 的两个"结构性优势"全是空的。** 真正让 C 赢的是两件和立项理由无关的事:

- **`TILE_M` 64 → 128**:同样的算术量,73.6 → **105.6 TFLOP/s**(1.43×)。这是 Triton 一直在用的
  几何,我的 kernel 从一开始就选小了。
- **在线 max**:3 趟 → 2 趟,1812 → 1208 GFLOP。

两条都不需要"精确控制"带来的表达力,只需要**把参数选对**。这是整件事最讽刺的地方。

### 4.2 妄图用 bf16 做 softmax

想法是:分数和权重都用 bf16,UB 占用减半、GM 流量减半,看起来是双赢。实际不行:

- bf16 只有 **8 位尾数**。`exp(x - max)` 的输出跨好几个数量级,640 个这样的数在 bf16 里累加,
  小的那批直接被吃掉。
- 更阴的是**它能通过默认门禁**。默认 bf16 门禁是 `atol 1e-5 / rtol 1.6e-2` —— `1.6e-2` 的
  相对容差足够松,一个尾部被吃掉的 softmax 照样过。`--bf16-near-exact` 才是**更严**的那一档。

这正是 `blind-instrument` 里记的那个镜像形态:**失败被伪装成成功**。
"看到一切正常时,问一句:如果它坏了,我会看到什么?如果答案是'也是这样',那我什么都没验证。"

最终方案:**max 和 sum 全程 fp32,只有送进 PV matmul 的权重 cast 成 bf16**
(`Cast(wbf, tile, RoundMode::CAST_RINT, ...)`)。bf16 只出现在 matmul 的操作数上,
归约链路一位都不省。

### 4.3 拿 CS 的不精确 max 当标杆

Triton CS 用 Cauchy-Schwarz 上界估 max,省掉第二遍 QK,10.84 ms。我**把它当成了要超越的标杆**,
并据此得出"C 赢不了"的结论。

这个结论对**它当时被给定的那条线**是对的,但线本身选错了:

- softmax 是**平移不变**的,所以用任何上界 M ≥ max 在无穷精度下都精确。
- 但 M 越松,`exp(x - M)` 越往下掉,**损失的是尾数位**。CS 上界可以松很多。
- 所以 CS 是一个**精度换速度**的近似,不该和精确 max 的实现放在同一行比。

我自己写下了"C 最好 11.4 ms 对 CS 的 10.84 ms,输 5%,**C 到顶了**"这个结论并停掉了循环。
用户一句 **"比triton强就行，不需要和triton CS版本比"** 就把它推翻了 —— 换成全宽精确 max
的 15.15 ms,同一个 11.4 ms 立刻变成 **1.33× 的胜**。

**教训:标杆是前提,不是事实。** 我在"C 够不够快"上算了十几轮,一次都没问过"这条线本身对不对"。

### 4.4 最贵的一个 bug:陈旧 `.so`,十二小时的构建没生效

`run_mm.py` 里写死:

```python
lib = ctypes.CDLL("/data/dongmao-dev/ascendc/libna3dmm.so")
```

而所有构建都输出到 `ascendc_sv/`。两个目录的 `.so`:

```
11-26 02:19  /data/dongmao-dev/ascendc/libna3dmm.so       ← 实际加载的
11-26 14:15  /data/dongmao-dev/ascendc_sv/libna3dmm.so    ← 实际构建的
```

**约十二小时、十几轮的构建全部没生效。** 被这一行污染的结论包括:

- 四个本该不同的二分变体"行为完全一致"
- "去掉 `ASSERT` / 去掉 `kMaxOff` / 去掉 `baseN` 容量切分都没有变化"(三个都被冤枉了,
  后来在真二进制上全部通过数值门禁)
- `DB=1` 对 `DB=2`、`NV=80` 对 `NV=128` 两组对比(同一个二进制,**"1.6 倍算术不要钱"从没发生**)
- "每核处理超过一项就挂"(那是那个旧二进制的性质)

**根本教训:一个变更"毫无效果"时,第一个要问的不是"它为什么没用",而是"它到底有没有被执行"。**
我问晚了十几轮,因为我一直在审查自己刚写的那几行,而根因在一行十几轮前就存在、不是我写的
写死路径里。**加载陈旧产物和加载新产物,读起来完全一样。**

修法(现在每次运行都打印):

```python
_SO = os.environ.get("SO") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "libna3dmm.so")
if not os.path.exists(_SO):
    raise SystemExit(f"FATAL .so 不存在: {_SO}")
_age = time.time() - os.path.getmtime(_SO)
print(f".so = {_SO}  (构建于 {_age:.0f} 秒前)")
if _age > float(os.environ.get("SO_MAX_AGE", "900")):
    raise SystemExit(f"FATAL .so 已有 {_age:.0f} 秒 —— 拒绝用陈旧产物测量。")
```

**顺带一个过度撤回。** 发现这个 bug 后我把之前所有测量一起划掉了,包括三相拆分。
重测之后发现三相拆分几乎逐位复现(8.636/9.300/68.963 对 8.66/9.32/69.07)—— 那些数当时
加载的是匹配的二进制(早期脚本的构建目录本来就是 `ascendc/`)。**撤回也要按证据来,
不是按情绪。**

### 4.5 跨核 flag 的死锁:`FLAG_FREE` 没被 PHASE 守卫

```cpp
if (item != core) {
    CrossCoreWaitFlag<XMODE>(FLAG_FREE);   // PHASE < 3 时没人会 set
}
```

向量侧在 `PHASE < 3` 时提前 `return`,所以 `FLAG_FREE` 永远不会被 set,Cube 等一个不存在的
伙伴。设备报 `timeout or trap error`,aicore error —— 而 Matmul 循环本身完全没问题。

这是分阶段调试的典型陷阱:**分阶段的脚手架早于 `FLAG_FREE` 存在,加 `FLAG_FREE` 的时候
没有回头检查它和 PHASE 守卫的交互。** 修法是两侧都加 `#if PHASE >= 3`。

### 4.6 harness 和 kernel 的 `STRIP` 不同步

kernel 的 `STRIP` 跟随 `-DNV`,而 `run_mm.py` 里硬编码 80。于是 `NV=128` 时 host 按 80 分配
`sc`,kernel 按 128 写,**越界 8.6 MB,写进了 `wt` / `acc` / `den`**。

而 PH=1 不读这三个 buffer,所以**既不崩也不报** —— 又一个"失败伪装成成功"。
修法是 host 侧也从 `NV` 读,并断言 `STRIP % 16 == 0`(fractal 要求)。

### 4.7 混淆变量,两次,同一个形状

- 第一次:"生产形状挂,小形状过" → 真相是"HEADS=4 挂,HEADS=1 过",因为我的小控制组
  永远用 HEADS=1。
- 第二次:修正成"断点是 HEADS" → 但那个能过的小形状(`T=2 H=7 HEADS=1`)**同时也是唯一
  一核一项的情况**(`groups = W/TILE_M = 2`,2×7×2×1 = 28 项 = 正好 28 核)。
  **HEADS 和每核项数是一起动的。**

修法是跑两条**正交**的阶梯:固定 HEADS=1 只变每核项数;固定每核项数=2 只变 heads。
结果 heads 完全无关。

**教训:两个变量一起动,然后把结果归因给其中一个 —— 这是我在这个会话里犯了两次的同一个错。**
它和 `blind-instrument` 治的那个病(仪器看不见目标)是两个不同的病,得单独记。

### 4.8 坏仪器系列

| 仪器 | 空/错结果的真实含义 |
|-|-|
| 卡守卫只读 `HBM Usage Rate` | 在 **NPU Util 100%、503.3 W、89°C** 的卡上报"空闲",因为 HBM 才 4%。占用者是**我自己的孤儿 `run_mm.py`**(外层 `timeout` 杀了 ssh 没杀远端进程) |
| `npu-smi info -i N`(不带 `-t`) | 不是合法用法,`awk` 报 `negative field index $-2` —— 我重写守卫时**没先看真实输出格式** |
| `grep -oE` 只带三个模式 | 把所有真实报错滤掉,得到零信息。这是**第三次**输出过滤藏住答案 |
| python 超时 900s 调紧到 300s | 所有分支都 exit 124,**成功和设备错误都看不出来** —— 我把仪器做便宜了,它就不再能区分结果 |
| `TM=256` 给出 0.0123 ms | `groups = W/TILE_M = 128/256 = 0` → **items=0,空 kernel**。12 µs 物理上不可能,必须当坏读数扔掉 |
| 跳板机"正控制" `ssh 10.224.92.20 'echo'` | 按设计就会失败(bastion 只允许转发不允许会话),**无论 ProxyJump 通不通它都红** |
| 重试循环耗尽后掉出 `for` | exit 0,报告"完成"却零数据 |
| 过期的 Kerberos TGT | 和瞬时 `gssapi-with-mic` 被拒**长得一模一样**。`klist` 显示 `>>>Expired<<<` 时重试毫无用处,必须 `kinit` |

现在 `npu_run.sh` 的设计原则是:**每条不执行的路径都非零退出**(缺票 3、scp 失败 4、
四次被拒 5),重试前先查 `klist`。

### 4.9 内循环里的 uint64 乘法,被设备误报成死锁

最初的边界守卫在最内层循环里算
`(uint64_t)lenT * lenH * lenW * strideQk`,**每项每切片一次,共 576,000 次**。
kernel 慢到触发设备同步超时,而设备报的是 **507014 `timeout or trap error`** ——
**和死锁逐字节相同**。

> 一个无法和死锁区分的边界守卫,比没有守卫更糟。

修法是把它提到两层循环之外:

```cpp
const uint32_t kMaxOff = lenT * lenH * lenW * strideQk - ((STRIP - 1u) * strideQk + D);
...
            if (kOff > kMaxOff) { kOff = kMaxOff; }
```

**附带一个被我自己推翻的解释。** 我当时说"64 位乘法太慢",但我自己的残留检查打出了
同一个循环里**原本就存在**的 `static_cast<uint64_t>(s) * TILE_M * STRIP` —— 工作版本里
就有同类的 64 位乘法。解释被证伪,我撤回了它,**真正的原因至今没有建立**
(发现陈旧 `.so` 之后这一项也就不重要了)。

### 4.10 `SetTensorB` 的 template 参数不起作用

转置是由 `SetTensorB` 的**运行时参数**选的,不是 template 参数:

| 写法 | max err |
|-|-|
| template `isTrans=true`,运行时参数留默认 | **5.1e+01** |
| template `false`,只给运行时参数 | **4.8e-06** |

template 参数单独什么也不做,**最多是一个能力声明**。这类事情只能靠读实例和对拍,
读不出来就得探针 —— 不能自己发明。

### 4.11 对称子核只值 3.7%,不是 2×

kernel 里一直有这一行:

```cpp
if (sub != 0) { return; }     // 一半 AIV 子核什么都不做
```

看起来是白送的 2×,而且不需要改几何、不动 UB。协议选了 **mode 0x2**(两个子核共享同一
flag id、AIV→AIC 是 AND 语义,**Cube 侧一行都不用改**)而不是 mode 0x4 的 `+16` 双通道。
把行范围贯穿两趟分数循环共 22 处后实测:

| | 耗时 |
|-|-|
| `SUB2=0` 正控制(单子核) | 68.9769 ms(精确复现 68.9634 ✓) |
| `SUB2=1` 双子核 | **66.4539 ms** |

**只有 3.7%。** 而数值逐位相同(两边都是 4.2799e-03),所以实现是对的。

**这个"失败"比成功更有价值:它证明向量侧不是向量算力瓶颈。** 把向量单元翻倍只换 3.7%,
说明那 59.7 ms 几乎全在两个子核**共享且不随算力翻倍**的东西上。

### 4.11.1 ⚠️ 我对"是什么"的第一个解释也是错的

我当时的推断是 **GM 带宽**,并算了一笔账:每项每切片 AIC 写分数 fp32 20480 B +
AIV 读两趟 40960 B + 写权重 bf16 10240 B + AIC 读权重 10240 B = 81920 B,
× 25 切片 × 23040 项 = **47.2 GB**,按实测 HBM ~1350 GB/s 是 **35 ms** —— 看起来对得上。

**那是算术推导,不是测量。** 直接探针(保留全部 `DataCopy`、只用 `#if VMATH` 摘掉向量算术)
把它推翻了:

| 配置 | 耗时 |
|-|-|
| 完整(正控制) | 66.4115 ms ✓ |
| **只有搬运,双子核** | **27.6204 ms** |
| 只有搬运,单子核 | 29.1704 ms |

拆开来:

| 成分 | 耗时 | 占比 |
|-|-|-|
| QK matmul | 8.64 ms | 13% |
| PV matmul | ≈8.6 ms | 13% |
| 向量侧 GM 搬运 | **≈10.4 ms** | 16% |
| **向量算术** | **38.79 ms** | **58%** |

**搬运只有 10.4 ms,不是 35 ms。** 原因是我把 L2 当成了 HBM:每核每项的 scratch 只有
`25 × 64 × 80 × 4 = 512 KB`,写完立刻读两遍 —— **全程待在 L2,根本没下 HBM**。
那 47.2 GB 是"如果每次都穿到 HBM"的数,而它们不穿。

### 4.11.2 真正的原因:per-op 固定延迟,不是吞吐也不是带宽

向量算术 38.79 ms 里处理的元素数:每切片约 10 个 op × `64 × 80 = 5120` 元素
= 48,000 element-op;× 25 切片 × 23040 项 = **2.77e10 element-op**。
换成速率是 **714 G element-op/s** —— 而 28 核 × 2 子核的向量单元粗估在 10 T 量级,
**只有约 5%**。

所以向量侧既不是带宽受限,也不是向量吞吐受限,**是 per-op 固定成本受限** ——
每个 op 后面跟一个 `PipeBarrier<PIPE_V>` 排空流水,25 切片 × 23040 项 × ~10 个
≈ **576 万次流水排空**。

**这一下把对称子核的 3.7% 解释清楚了**:行拆分让每个子核的 **op 数完全不变**,
只是每个 op 的数据减半。成本在 per-op 固定延迟上,**半份数据的 op 和整份一样贵**。

而且它顺带改了优化顺序:

| 杠杆 | 原估 | 修正后 |
|-|-|-|
| `TQueBind<CO2,VECIN>` 去掉 GM 往返 | 以为是最大的一项 | **上限只有 ≈10.4 ms**,降级 |
| **在线 max** | 为了省算术 | **直接干掉第一趟的 4 个 op**,是 op 数的 ~40% |
| **`TILE_M` 64 → 128** | 为了 matmul 的 1.43× | **同时让每个 op 的数据从 5120 涨到 16384(3.2×),op 数不变** |
| **把 scale 提到 Q 上** | 没想到 | `Muls(tile, scale)` 每切片两次,共 `25×2` 次 ×5120 元素;而缩放是线性的,**在 Q 上做一次 `64×64` 就够**,省掉 2 个 op + 2 个 barrier |
| 删掉多余的 `PipeBarrier<PIPE_V>` | 没想到 | 直接打在成本的根上 |

**教训:"不是 A"和"是 B"是两个独立的结论,得分别测。** 我用对称子核证明了"不是向量算力",
然后**用一笔算术直接跳到"是 GM 带宽"** —— 而那笔算术把 L2 当成了 HBM。
直接探针只花了一轮就把它纠正了,我本该先跑探针再写结论。

---

## 5. 人工纠正:三次,每次都改变了方向

这一节单独列,因为**三次关键转向全部来自用户,不是来自我自己的推理**。

### 5.1 "那凭什么triton实现快那么多！？你就是找借口"

**这句话是对的,而且比我当时意识到的更对。**

我当时已经把自己 kernel 的三相拆得很细(8.64 / 9.30 / 68.96),但**从来没有给 Triton
那一侧记过一笔账**。我在解释"我的 kernel 哪里慢",而用户问的是"为什么对手快" ——
这两个问题的答案不一样,而只有后者能告诉我天花板在哪。

被问之后做的事:给两边都算 per-call 开销和 TFLOP/s。这才产生了 §4.1 那张效率随 N / M
变化的表,也才发现 `TILE_M=128` 这个 1.43×。同时**撤回了"非 2 的幂没有优势"这个结论** ——
我测的是每元素成本,而优势(如果有)在调用数上;随后判定实验把调用数这条也否掉了,
但那是**测出来**的,不是猜出来的。

更深一层:我不只是没回答"Triton 凭什么快",我连**自己在测什么都没验证**(§4.4 的陈旧
`.so` 就在那段时间里)。"找借口"的准确含义是:我在用自己 kernel 的内部拆分代替对
"我是否在正确地测量、是否在和正确的对手比"这两个前提的检查。

### 5.2 "比triton强就行，不需要和triton CS版本比"

我已经写下"C 到顶了"并**停掉了循环**。这一句把标杆从 10.84 ms 换成 15.15 ms,
同一个 11.4 ms 从"输 5%"变成"赢 33%"。

见 §4.3。**我在"够不够快"上算了十几轮,一次都没问过"这条线本身对不对"。**

### 5.3 "记住:永远不要自己发明,要看文档和实例"

这是最早、也是最根本的一次纠正。它的直接后果是我去读了**那本从头到尾没打开过的
优化手册**,并在里面找到:

- `pipeline-prof.md` §5.3 的 MIX 范式 —— `TQueBind<CO2,VECIN>` + `GetTensorC`,
  中间量不落 GM、**不需要任何显式跨核 flag**。而我的 kernel 每个切片 4 次 GM 往返 +
  2 个跨核 flag。
- `hardware-architecture.md` 的片上容量表 —— L1 512 KB / L0A-B 各 64 KB / **L0C 128 KB** /
  UB 192 KB。由此推出 `baseN ≤ 512`(M=64)和 `baseN ≤ 256`(M=128),
  **`baseN = 640` 是非法的**,而我之前就那么写过。
- `Iterate<false>` 的语义 —— 只有第一次迭代发 AIC/AIV 消息(我已经在用,但不知道为什么对)。

以及 DrivingSDK 的两套对称子核协议(mode 0x2 的共享 id AND 语义、mode 0x4 的每子核 `+16`
配 `sub1Used` 守卫),和 **`+16` 没有普适含义**这件事。

**操作顺序应该是:先 grep 实例 → 再读头文件签名 → 探针只用来定读不出来的东西。**
我反过来做了很多轮。

---

## 6. 最终方案

```
TILE_M = 128          # 实测 73.6 → 105.6 TFLOP/s,1.43×,算术量不变
STRIP  = 128          # 实测 128 比 80 快(80 是坏宽度),且不用拆块
baseN  = 128          # 一个内部 base tile,不拆(拆要付 33~40%)
在线 max              # flash 式边走边 rescale,精确;3 趟 → 2 趟
scale 提到 Q 上        # 省掉每切片 2 个 op + 2 个 barrier(缩放是线性的)
删掉多余的 PipeBarrier # 向量侧成本的根:576 万次流水排空
向量侧按 64 列分块     # M=128 时 UB 要 220 KB > 192 KB,分块后 143 KB
TQueBind<CO2,VECIN>   # 分数留片上;上限只有 ≈10.4 ms(搬运实测值),优先级低于上面几项
对称子核(SUB2=1)      # 只值 3.7%,但已实现、数值逐位相同,留着
```

算术量 1208 GFLOP,按实测 105.6 TFLOP/s → **≈11.4 ms**,对 Triton 全宽 15.15 ms 快 **1.33×**。

**和 Triton 的效率差还有 12%**(105.6 对 119.6)。那 12% 的来源没有查清 ——
Triton 的 119.6 还是**含向量侧重叠之后**的数字,所以它的纯 matmul 效率只会更高。
这是留在桌上的部分。

---

## 7. 重要参考

### 优化手册(本机)

`/Users/dongmao.zhang/upstream/model-agent/skills/optimization/`

| 文件 | 用到的内容 |
|-|-|
| `ascendc-operator-performance-optim/references/pipeline-prof.md` | **§5.3 的 MIX 范式**(`TQueBind<CO2,VECIN>` + `GetTensorC`),§5.1–5.2 |
| `ascendc-operator-performance-optim/references/tiling-prof.md` | §1.1 blockDim 规则,§1.2 L2Cache 切分(**没有 baseM/baseN 指导**) |
| `ascendc-operator-performance-optim/references/data-copy-prof.md` | 搬运对齐 |
| `ascendc-operator-performance-optim/references/memory-prof.md` | UB 预算 |
| `ascendc-operator-performance-optim/references/api-usage-prof.md` | API 开销 |
| `ascendc-operator-design/references/hardware-architecture.md` | **片上容量表**:L1 512 KB / L0A-B 64 KB / **L0C 128 KB** / UB 192 KB |
| `ascendc-operator-design/references/general-tiling-principles.md` | tiling 原则 |
| `ascendc-operator-design/references/reduction-tiling.md` | 归约切分 |

### DrivingSDK 实例

| 文件:行 | 读出来的东西 |
|-|-|
| `deformable_conv2d_v2.cpp:399,449,478,560` | **mode 0x2**:两个子核共享一个 flag id,AIV→AIC 是 AND 语义,Cube 只 wait 一次 |
| `sparse_conv3d_grad.cpp:210-231` | **mode 0x4**:每子核独立通道 `sub1FlagId = sub0FlagId + 16`,配 `sub1Used` 守卫 |
| `sparse_conv3d_grad.cpp:214` | `DataCacheCleanAndInvalid<.., CACHELINE_OUT>` 必须在跨核 `GetValue` 之前 |
| FlashAttention 实现 | `SetOrgShape` 的五参数形式;`orgKa`/`orgKb` 是 **leading dimension**(按 layout 逐个对过) |

### 外部

- **AscendNPU IR 最佳实践** —— https://ascendnpu-ir.gitcode.com/zh_cn/user_guide/best_practice.html
  (核心一条:GPU 算子迁到 NPU,逻辑核数远大于物理核,要把内层维度**收进 kernel 的 for 循环**,
  让逻辑核数≈物理核数)
- **NATTEN** 的 `can_run_flex_attention` —— 那张白名单,见 §1
- **triton-ascend** 3.6.0.post2 —— 只在 GitHub release 有,**不在 pypi**;必须 `--no-deps`
  (它硬钉 `numpy==1.26.4`,而 lerobot 要 `>=2.0.0`;那个钉子不是真实运行时要求);
  真实缺的依赖只有 `pybind11` 和 `pyelftools`

### 本机实测天花板(用来判断还剩多少空间)

| 项 | 值 |
|-|-|
| bf16 GEMM(MFU 统一分母) | **335.3 TFLOP/s** |
| fp32 matmul | 23.2 TFLOP/s(`23.2 / 335.3 = 6.92%`,见 950PR skill §3⓪) |
| HBM 拷贝 / 只读 / 只写 | 1343–1354 / 1426–1552 / 1488–1729 GB/s |
| host↔device | pinned 58 GB/s,非 pinned 18–21 |

### 相关 skill

- `950PR_train_optimize` —— 状态机、MFU 口径、杠杆排序、已否掉的方向
- `blind-instrument` —— §4.8 整节的来源;**需要补两条**:①两个变量一起动然后归因给其一;
  ②陈旧构建产物被静默加载
- `lerobot-remote` / `ascend-950` —— 连接、容器、`npu-smi`

---

## 8. 还没做的

| 项 | 状态 |
|-|-|
| `TILE_M=128` 全链路 | PH=1 已测(105.6 TFLOP/s);PH=3 需要先做向量侧分块(UB 220 KB > 192 KB) |
| 在线 max | 未实现 |
| `TQueBind<CO2,VECIN>` + `GetTensorC` | 未实现;**按 §4.11.1 上限只有 ≈10.4 ms,不再是最大的一项** |
| 向量侧是否带宽受限 | **已测:不是。** 搬运 10.4 ms,向量算术 38.79 ms(向量吞吐的 5%),per-op 固定延迟受限 |
| scale 提到 Q 上 / 删多余 barrier | 未实现 —— **按 §4.11.2 这两项直接打在成本的根上** |
| 和 Triton 的 12% 效率差 | 来源未查清 |
| Triton strip 路径 | **保持关闭**(实测净亏) |

---

## 9. 方法论:这次最该记住的五条

1. **一个变更"毫无效果"时,先问它有没有被执行,再问它为什么没用。**
   十二小时的构建没生效,而我一直在审查自己刚写的几行。加载陈旧产物和加载新产物,
   读起来完全一样。
2. **标杆是前提,不是事实。** 在"够不够快"上算十几轮之前,先问"这条线对不对"。
   CS 是近似,不该和精确实现放同一行。
3. **两个变量一起动,结果不能归因给其中一个。** 同一个会话里犯了两次,
   修法是跑两条正交的阶梯。
4. **"不可用"要说清是哪一种** —— 没二进制 / 没 kernel / 只是一张白名单。
   成本差一个数量级,而我最初把第三种当成了第二种。
5. **先 grep 实例,再读头文件签名,探针只用来定读不出来的东西。** 不要自己发明。
   那本手册在整件事里从头到尾没打开过,而答案(MIX 范式、容量表)就在里面。

6. **"不是 A"和"是 B"是两个独立的结论。** 我用对称子核证明了向量侧"不是算力受限",
   然后用一笔算术直接跳到"是 GM 带宽受限" —— 而那笔算术把 L2 当成了 HBM(scratch 只有
   512 KB,写完立刻读,从不下 HBM)。排除一个原因不等于找到了原因。

还有一条关于撤回:**发现一个 bug 之后,不要把所有旧数据一起划掉。** 三相拆分在重测后
几乎逐位复现,我那次"全部作废"是过度反应。撤回也要按证据,不是按情绪。

---

## 10. 2026-11-30:为什么停在 29.6 ms,以及换来了什么

### 10.1 最终数字

| 配置 | 生产形状(23040 项) | 数值 |
|-|-|-|
| 起点(矩形 softmax) | 66.59 ms | — |
| **带状 softmax(本节的终点)** | **29.62 ms(2.25×)** | max err 7.7722e-03(门限 0.0078) |
| Triton(同协议,我自己重测) | **p50 15.3505 ms** | — |

带状形式把 softmax 从 `[25 片][行][STRIP=80]` 的填充矩形换成 `[行][25 槽 × 16]`,
每个工作项的向量算术从 700 个 op 降到 **11 个**,一次 ReduceMax 一次 ReduceSum,
并且不需要掩码缓冲(`DataCopyPad` 的 `rightPadding` 直接填 NEG)。

**关键的一个 bug**:`PipeBarrier<PIPE_V>` 只在 V 流水内部排序。`Duplicate(band, NEG)` 走
PIPE_V、提取走 PIPE_MTE2,没有跨流水 flag 时 Duplicate 可以在提取**之后**才落地,
把刚写进去的分数重新刷成 NEG。症状:槽 0 整个是 NEG 而槽 1 有真值,分母等于 lane 总数 400。
修法是 `SetFlag<HardEvent::V_MTE2>`。我对这个现象的前两个假设(提取没落地、ReduceMax 没写)
**都是错的**,是一次 dump 探针直接给出了答案。

### 10.2 七项相位预算(29.5 ms 怎么花掉的)

每个相邻档位的差值恰好是一项,别的全相同:

| 项 | ms | 占比 |
|-|-|-|
| PV matmul + 读权重 | 11.77 | 40% |
| QK matmul + Cube 写分数 | 8.64 | 29% |
| 带状算术(固有) | 3.94 | 13% |
| 散射(写权重) | 1.72 | 6% |
| 归一化/输出 + Duplicate | 1.42 | 5% |
| 提取(读分数) | 1.15 | 4% |
| 跨核握手 | 0.84 | 3% |

**QK 不是 matmul 受限,是带宽受限**:写分数 11.8 GB ÷ 1400 GB/s = 8.4 ms,
对实测 8.64 吻合 97%。K 的读被 L2 吸收。

### 10.3 Triton 为什么快:它宁愿多算 2.4 倍

读它编译出来的 `.ttadapter`(linalg-on-memref)确认它的结构是**两遍 + 重算 QK**:

```
第一遍  for kt { for kh { QK -> linalg.reduce(行最大) -> yield tensor<128xf32> }}   ← 只带出 512 B
第二遍  for kt { for kh { QK **重算** -> 行和 -> PV -> yield(行和, 累加器) }}
```

两遍之间只传 128 个 float。算下来(平均 23.9 片/项):

| | matmul 遍数 | GFLOP | 时间 | 有效吞吐 |
|-|-|-|-|-|
| Triton | **3**(QK ×2 + PV) | 1732 | 15.35 ms | **113 TFLOP/s** |
| Ascend C | 2(QK + PV) | 722 | 29.6 ms | 24.4 TFLOP/s |

**它做 2.4 倍的 matmul 工作量,用一半时间** —— 因为它从不把分数物化到 GM。
顺带修正本文前面的一个数:`mix_mode: "mix"`,Triton 也是 AIC+AIV 的 MIX kernel,
所以"结构上领先"不是它快的原因。

⚠️ 但这条**不能照搬**:Triton 必须重算,是因为它的分数块是完整填充矩形(128×128 fp32 =
64 KB/片,25 片 1.6 MB,留不住)。而带状只留窗口内 5 列,25 片共 50 KB,**本来就全在 UB 里**。
Ascend C 这边不需要重算 —— 需要的只是把两头的 GM 往返去掉,而那被 §10.5 的对齐墙挡住。

### 10.4 实测验证过的硬件机制(本节最值钱的部分)

代码删除后这些事实仍然成立,下次写 Ascend C MIX kernel 直接用:

| # | 机制 | 结论 |
|-|-|-|
| 1 | `MatmulType<TPosition::A1>` 作 C + `IterateAll(l1Tensor)` | **可用,ND 布局,逐位精确**(5120 元素零误差)。`matmul_client.h:997` 的 `ASSERT(PhyPosIsL1(C_TYPE::pos))` 是真的:参数名叫 `ubCmatrix`,但它**只**接受 L1 |
| 2 | `CopyCbufToUbuf`(L1→UB),AIC 发起 | 逐位精确,两个子核都对。UB 偏移靠**两侧都第一个分配同样的 TBuf**对齐(不是"同序分配" —— 两侧 buffer 集合不同时同序对不齐) |
| 3 | `FIX_MTE1` | Fixpipe 写 L1 → MTE1 读,必需 |
| 4 | `MTE1_FIX` | **我漏过,是真 bug**:MTE1 的拷贝 → FIX 发的跨核旗标。漏了它数值就变 |
| 5 | AIV 写 GM 再自己读回 | `MTE3_MTE2` **不够** —— 它排流水不排数据缓存可见性,表现是"部分可见"(max err 确定、mean 每次都变)。要 `DataCacheCleanAndInvalid` |
| 6 | **L1 = 512 KB** | 二分实测,且与 `fillTiling` 注释里的设计参考一致。必须写/读**尾部**才测得准 |
| 7 | **UB = 256 KB** | 二分实测(384 KB 起 vector core exception)。⚠️ 本文此前一直按 **192 KB** 算账,那是抄注释来的;TileKernels 的 `get_max_ub_per_vector_core()` 给 216 KB(SIMT)/248 KB,应是预留后的可用预算 |
| 8 | `__MIX_CORE_AIC_RATION__` **默认未定义** | 所以头文件里 `#if __MIX_CORE_AIC_RATION__ != 1` 恒真,"1:1 不支持直通"的保护是空的。CANN 自己不一致:`kernel_operator_sync_impl.h:163` 用 `defined()` 守,data_copy 的两处没有 |
| 9 | L1 跨 kernel 启动**不清零** | 探针读回了上一次留下的内容 |
| 10 | 跨核往返 **≈0.265 μs**(n=100 段 0.14) | 来自 model-agent 的 `chunk-kda-fwd-sync-protocol/protocol_pricing.md`,同机型实测。**我自己从相位差外推成 0.21 ms,错了三个数量级** |
| 11 | 核间流水官方 idiom | `T.Pipelined(..., num_stages=2)` + `tl.ascend_auto_cv_combine` + `tl.ascend_auto_cross_core_sync`;核间与核内流水不能同时开 |
| 12 | `XMODE=0x2` 的语义 | 同组 AIC 和 AIV 之间(0=所有 AIC/AIV,1=同组 AIV)。头文件与 TileLang 文档两个来源一致 |

### 10.5 为什么 MIX 片上化没做成:一道 32 B 对齐墙

要让分数和权重脱离 GM,就要在 L1 和 UB 之间搬**窗口内那 5 列**。而:

```
DataCopyPad          只对 GM ↔ UB 有文档(api-datacopy.md 标题即"GM ↔ UB 数据搬运的完整指南")
DataCopyPadUB2L1Impl 存在,但原文两句告警:"software-emulated on this device" +
                     "it should be 32B aligned"。且实现在 dav_c220 目录下,未必是 3510 的分支
copy_ubuf_to_ubuf    32 B 块;在 debug utils 和一个写明 "internal header file and
                     must not be used directly" 的头里
DataCopyPadL12GMImpl -> ReportNotSupport("from L1 Buffer(A1/B1/C1) to GM")
```

**全机器上唯一按字节搬运的引擎是 `DataCopyPad` 的 GM↔UB。** 而窗口内 5 列 = 20 B(fp32)
或 10 B(bf16),起点 `lo(i)` 逐行加一 —— 片上任何一条路都表达不了。
现在这个 kernel 走 GM,不是实现得差,是**只有这一条路按字节搬**。

有一个绕法(按余数分 8 类、取 `floor(lo/8)*8` 拷 16 个 float、再加一个预先算好的加性掩码
中和窗口外 lane),粗估每项 200 次片上拷贝对今天的 75 次 GM 拷贝,净收益约 −6.8 ms → **23 ms**。
**上界仍然低于 Triton 的 15.35,所以没做。**

### 10.6 三个关闭的方向(都是实测,不是估计)

| 方向 | 假设 | 实测 | 判决 |
|-|-|-|-|
| **TM 下调** | 分数流量 ∝ STRIP,小 TM 流量低 | TM=16/32/64 → **56.996 / 34.131 / 30.598 ms** | 单调相反,**关闭**。流量砍到 40% 反而慢 1.92 倍:项数 ×4,每项固定开销(matmul 调用、握手、几何、权重分区)远超省下的 7 GB |
| `SLOT_W` 16→8 | 省 38 KB UB | 文件里**已有实测约束**:bf16 槽 8 元素 = 16 B,奇数槽落在 16 B 边界 → aicore 507015。探针证据:只散射偶数槽干净,全槽挂 | 关闭。我差点靠崩溃重新发现它 |
| 把三段提取搬到 AIC | 省 UB,让窗口开大 | 源地址 `(row*80+lo)*4` 要 32 B 对齐,而 `lo` 逐行加一 | 关闭(同 §10.5) |

附带一个测量纪律:**TM=64 自己抖 4.7 ms**(min 28.23 → p90 32.90),而 TM=16/32 的跨度
< 0.05 ms。所以这个配置上 3% 以内的差异必须交错重复测才算数 —— 我报过的 29.62 和 30.60
不是改动带来的差别。

### 10.7 决定

1. **这个形状的产线实现采用 Triton**(`flux3_neighborhood_cube.py`,本来就是 `video_vae.py`
   的默认路径,从未路由到 Ascend C)。
2. **仓库里的 Ascend C 代码删除**,连同 `docker/Dockerfile.npu` 里把它编进镜像的那一层。
   知识在本节和 git 历史里。
3. **下一步换 TileLang 重新实现**,参考 `TileKernels` 和 model-agent 的 tilelang 技能。
   选它的理由见 §10.8。

### 10.8 为什么下一步是 TileLang(以及我对它判断错了两次)

- 第一次我说"昇腾后端只能写裸 SIMD、没有 `T.gemm`" —— **错**。依据是 grep `TileKernels`
  找不到 matmul,但那个库**全是向量算子**(MoE 路由、量化、Engram、RoPE)。
  缺证据不等于证据缺。
- 实际能力(`tilelang-op-design` 的决策树原文):`matmul + element-wise 后处理 → 混合(融合算子)`,
  模式 `Expert + 核间流水线`,API `T.gemm_v0/v1/mma` + `T.tile.*`,同步
  `T.set_cross_flag / T.wait_cross_flag`,内存 `GM→L1→L0A/L0B→L0C→UB→GM`,
  **flash attention 被点名为典型融合例子**。
- ⚠️ **第二次判断错在这里,而且错得更要紧**:我说过"`L1 → UB` 不在它支持的搬运路径表里,
  所以 TileLang 的价值只是写起来便宜"。那张表来自 model-agent 的
  `tilelang-api-best-practices/references/api-kernel-memory.md`,而 **tilelang 仓库自带的
  `.agents/skills/tilelang-ascend/SKILL.md` 列的是另一套**,§6.2 `T.dual_copy` 的路径表里有:

  | 路径 | 原文 |
  |-|-|
  | **L0C→UB** | "Hardware dual-destination copy";M-split 把 `[M,N]` 按行劈给两个 AIV |
  | **UB→L1** | "ND-to-NZ conversion is automatic via InsertNd2Nz pass" |

  而 `examples/ascend/flash_attention/core.py` 就是这么写的 —— 下面这段是原文结构:

  ```
  T.gemm(qk_a_l0, qk_b_l0, qk_acc_l0c, transpose_B=True, clear_accum=True)
  T.dual_copy(qk_acc_l0c, S_ub[0:ROWS, 0:BC])      # L0C -> UB   分数不碰 GM
  with T.SimdVF(latency=735):  ... 在线 softmax ...
  T.dual_copy(P_nz_ub[0:ROWS, 0:BC], P_shared[0:BR, 0:BC])   # UB -> L1   权重不碰 GM
  T.gemm(pv_a_l0, pv_b_l0, pv_acc_l0c, transpose_B=True, clear_accum=True)
  T.dual_copy(pv_acc_l0c, O_tmp_ub[0:ROWS, 0:D])   # L0C -> UB
  ```

  **这正是 §10.5 里被对齐墙挡住的那个结构。** 并且 §6.1 的 padded GM→UB 原文写着
  "Ordinary GM→UB DMA supports byte-granular rows with independent source/destination
  pitches; **non-32B rows do not by themselves require padding**",配 `pad_value=` 填 NEG
  —— 也就是带状提取要的东西。另有 `T.alloc_reducer(op="max"/"sum")` 对应带状的两次归约,
  `T.set_atomic("add")` 对应 PV 的原子累加。
- 所以结论要改写:TileLang 的价值**既**在便宜一个量级(tiling、L0 暂存、Fixpipe、流水线
  由编译器管,而这些正是本文 §4 里一半错误的来源),**也**在它能表达 Ascend C 这边没做出来的
  那个结构。两次判断错都是同一个毛病:**拿一份二手的能力表当硬事实,没去读上游自己的文档和实例。**

