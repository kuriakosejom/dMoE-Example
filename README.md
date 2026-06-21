Below I use one concrete top-2 routing example and run it through:

1. **standard capacity-based MoE**
2. **MegaBlocks dMoE with grouped dense GEMM**
3. **MegaBlocks dMoE with block-sparse SDD/DSD**

I will use **no expert parallelism**, **no bias**, and a simple activation (\phi(z)=z) for arithmetic clarity. In real MegaBlocks, the activation is `args.activation_fn`; the matmul placement is the same.

One caveat matters: the real MegaBlocks sparse path hard-codes block size (128), and the code requires `ffn_hidden_size` to be divisible by that block size. The paper also says groups are padded to the nearest multiple of 128. With your toy dimensions (H=2), (F=3), the real sparse kernel would not literally run. So, for the sparse hand example, I use a **miniature block size (b=3)**. The indexing, topology, SDD/DSD math, gather, and scatter are the same as MegaBlocks; only the block size is scaled down so the example fits on paper. MegaBlocks code sets `self.blocking = 128`, constructs padded bins, builds topology, does `padded_gather`, `sdd`, `dsd`, and `padded_scatter`. ([GitHub][1])

---

# 0. Setup

We have:

[
T=8 \quad \text{tokens}
]

[
H=2 \quad \text{embedding / model hidden size}
]

[
E=4 \quad \text{experts}
]

[
F=3 \quad \text{expert FFN hidden size}
]

[
k=2 \quad \text{top-k experts per token}
]

Input token matrix:

[
X \in \mathbb{R}^{8 \times 2}
]

[
X =
\begin{bmatrix}
x_0\
x_1\
x_2\
x_3\
x_4\
x_5\
x_6\
x_7
\end{bmatrix}
=============

\begin{bmatrix}
1 & 0\
0 & 1\
1 & 1\
2 & 0\
0 & 2\
2 & 1\
1 & -1\
-1 & 1
\end{bmatrix}
]

Each expert is a 2-layer MLP:

[
\mathrm{Expert}_e(x)
====================

\phi(x W_{1,e}^{\top}) W_{2,e}
]

where:

[
W_{1,e} \in \mathbb{R}^{3 \times 2}
]

[
W_{2,e} \in \mathbb{R}^{3 \times 2}
]

For the numerical example, (\phi) is identity.

The router in MegaBlocks is a learned linear projection from hidden size to number of experts, followed by softmax and top-k selection. The code returns `scores`, `expert_weights`, and `expert_indices`. ([GitHub][2])

Here I will assume the router already produced the following top-2 choices.

| token (t) |    (x_t) | top-1 expert | top-1 weight | top-2 expert | top-2 weight |
| --------: | -------: | -----------: | -----------: | -----------: | -----------: |
|         0 |  ([1,0]) |            0 |         0.70 |            1 |         0.30 |
|         1 |  ([0,1]) |            0 |         0.60 |            2 |         0.40 |
|         2 |  ([1,1]) |            3 |         0.80 |            0 |         0.20 |
|         3 |  ([2,0]) |            1 |         0.55 |            0 |         0.45 |
|         4 |  ([0,2]) |            1 |         0.90 |            2 |         0.10 |
|         5 |  ([2,1]) |            1 |         0.65 |            3 |         0.35 |
|         6 | ([1,-1]) |            1 |         0.75 |            0 |         0.25 |
|         7 | ([-1,1]) |            2 |         0.50 |            0 |         0.50 |

The flattened route id is:

[
q = k t + r
]

where (r \in {0,1}) is the top-k slot.

So the flattened expert ids are:

[
\texttt{top_experts}
====================

[0,1,0,2,3,0,1,0,1,2,1,3,1,0,2,0]
]

and the flattened router weights are:

[
\texttt{expert_weights}
=======================

[0.70,0.30,0.60,0.40,0.80,0.20,0.55,0.45,
0.90,0.10,0.65,0.35,0.75,0.25,0.50,0.50]
]

Count the number of routed token copies per expert:

[
n_0=6,\quad n_1=5,\quad n_2=3,\quad n_3=2
]

So:

[
\texttt{tokens_per_expert}=[6,5,3,2]
]

This is intentionally imbalanced.

MegaBlocks computes these values by sorting expert ids, histogramming expert ids, and taking an inclusive cumulative sum to get bin boundaries. That appears in `indices_and_bins` in the MoE base class and in the padded version for dMoE. ([GitHub][3])

---

# 1. Shared sort / binning metadata

Sort the 16 flattened routes by expert id. Assuming stable order within each expert group, we get:

[
\texttt{indices}
================

[0,2,5,7,13,15,\ 1,6,8,10,12,\ 3,9,14,\ 4,11]
]

[
\texttt{bin_ids}
================

[0,0,0,0,0,0,\ 1,1,1,1,1,\ 2,2,2,\ 3,3]
]

The inclusive bin boundaries are:

[
\texttt{bins}
=============

[6,11,14,16]
]

Meaning:

| expert | sorted route positions | flattened route ids (q) | count |
| -----: | ---------------------: | ----------------------: | ----: |
|      0 |                  (0:6) |       ([0,2,5,7,13,15]) |     6 |
|      1 |                 (6:11) |         ([1,6,8,10,12]) |     5 |
|      2 |                (11:14) |              ([3,9,14]) |     3 |
|      3 |                (14:16) |                ([4,11]) |     2 |

For any sorted position (s):

[
q_s=\texttt{indices}[s]
]

[
t_s=\left\lfloor \frac{q_s}{k} \right\rfloor
]

[
r_s=q_s \bmod k
]

The gather/scatter kernels use exactly this idea: gather uses `index_a // TOP_K` to recover the original token row, and scatter uses the flattened route id so the result lands in the correct ((t,r)) slot. The Triton kernel also computes the offset inside each expert bin using `bins` and `padded_bins`. ([GitHub][4])

---

# 2. Expert weights used in the example

I define:

[
W_{1,0}
=======

\begin{bmatrix}
1&0\
0&1\
1&1
\end{bmatrix},
\quad
W_{2,0}
=======

\begin{bmatrix}
1&0\
0&1\
1&-1
\end{bmatrix}
]

[
W_{1,1}
=======

\begin{bmatrix}
2&0\
0&1\
-1&1
\end{bmatrix},
\quad
W_{2,1}
=======

\begin{bmatrix}
1&1\
1&0\
0&1
\end{bmatrix}
]

[
W_{1,2}
=======

\begin{bmatrix}
1&-1\
1&0\
0&2
\end{bmatrix},
\quad
W_{2,2}
=======

\begin{bmatrix}
2&0\
0&-1\
1&1
\end{bmatrix}
]

[
W_{1,3}
=======

\begin{bmatrix}
0&1\
1&1\
2&-1
\end{bmatrix},
\quad
W_{2,3}
=======

\begin{bmatrix}
1&0\
-1&1\
0&2
\end{bmatrix}
]

For expert (e):

[
z_{t,e}=x_t W_{1,e}^{\top}
]

[
y_{t,e}=z_{t,e}W_{2,e}
]

The final MoE output is:

[
o_t
===

\sum_{r=0}^{k-1}
g_{t,r}
,
y_{t,e_{t,r}}
]

The paper describes exactly this last un-permutation stage: outputs are restored to token order, scaled by router probabilities, and for multiple experts the weighted outputs are summed. ([arXiv][5])

---

# 3. Standard capacity-based MoE

Standard MoE uses a fixed expert capacity so all experts have the same batch shape. The paper explains that conventional MoE implementations use batched matrix multiplication, which requires each expert to receive the same number of tokens; overflow routes are dropped and underfull experts are padded. ([arXiv][5])

For top-2, expected routes per expert are:

[
\frac{T k}{E}
=============

# \frac{8 \cdot 2}{4}

4
]

With capacity factor 1:

[
C=4
]

MegaBlocks’ standard MoE path computes capacity from `top_k * tokens * world_size / num_experts` times the capacity factor; if capacity is set to zero, the code instead uses the maximum observed count to avoid dropping. In this example, I use the normal capacity-factor-1 behavior, so the capacity is 4. ([GitHub][3])

## 3.1 Standard MoE flowchart

```text
X [8,2]
  |
  | router top_k=2
  v
flattened routes [16]
  |
  | sort + histogram + bins
  v
binned_gather with capacity C=4
  |
  v
X_bin [4 experts, 4 capacity, 2 hidden]
  |
  | batched expert MLP
  | for each expert e:
  |   [4,2] x [2,3] -> [4,3]
  |   [4,3] x [3,2] -> [4,2]
  v
Y_bin [4,4,2]
  |
  | binned_scatter + router weights + sum top_k
  v
O [8,2]
```

The code path is:

```python
x = ops.binned_gather(x, indices, bins, expert_capacity, top_k)
x = self.mlp(x)
x = ops.binned_scatter(x, indices, expert_weights, bins, top_k)
```

The expert MLP uses batched matrix multiplication: `torch.bmm(x, w1)`, activation, then `torch.bmm(x, w2)`. ([GitHub][3])

## 3.2 Standard MoE binned gather

Expert capacity:

[
C=4
]

So the gathered tensor is:

[
X_{\text{bin}} \in \mathbb{R}^{4 \times 4 \times 2}
]

Routes per expert:

| expert |  sorted route ids |   kept slots |   dropped |        padded |
| -----: | ----------------: | -----------: | --------: | ------------: |
|      0 | ([0,2,5,7,13,15]) |  (q=0,2,5,7) | (q=13,15) |          none |
|      1 |   ([1,6,8,10,12]) | (q=1,6,8,10) |    (q=12) |          none |
|      2 |        ([3,9,14]) |   (q=3,9,14) |      none |  one zero row |
|      3 |          ([4,11]) |     (q=4,11) |      none | two zero rows |

So:

[
X_{\text{bin},0}
================

\begin{bmatrix}
x_0\
x_1\
x_2\
x_3
\end{bmatrix}
\in \mathbb{R}^{4 \times 2}
]

[
X_{\text{bin},1}
================

\begin{bmatrix}
x_0\
x_3\
x_4\
x_5
\end{bmatrix}
\in \mathbb{R}^{4 \times 2}
]

[
X_{\text{bin},2}
================

\begin{bmatrix}
x_1\
x_4\
x_7\
0
\end{bmatrix}
\in \mathbb{R}^{4 \times 2}
]

[
X_{\text{bin},3}
================

\begin{bmatrix}
x_2\
x_5\
0\
0
\end{bmatrix}
\in \mathbb{R}^{4 \times 2}
]

## 3.3 Standard MoE batched matmul diagram

For each expert:

[
X_{\text{bin},e}
\in
\mathbb{R}^{4 \times 2}
]

[
W_{1,e}^{\top}
\in
\mathbb{R}^{2 \times 3}
]

[
Z_{\text{bin},e}
================

X_{\text{bin},e} W_{1,e}^{\top}
\in
\mathbb{R}^{4 \times 3}
]

Then:

[
Y_{\text{bin},e}
================

\phi(Z_{\text{bin},e}) W_{2,e}
\in
\mathbb{R}^{4 \times 2}
]

Diagram:

```text
Expert 0: [4,2] x [2,3] -> [4,3] x [3,2] -> [4,2]
Expert 1: [4,2] x [2,3] -> [4,3] x [3,2] -> [4,2]
Expert 2: [4,2] x [2,3] -> [4,3] x [3,2] -> [4,2]
Expert 3: [4,2] x [2,3] -> [4,3] x [3,2] -> [4,2]

As one batched operation:
X_bin [4,4,2] x W1 [4,2,3] -> Z_bin [4,4,3]
Z_bin [4,4,3] x W2 [4,3,2] -> Y_bin [4,4,2]
```

The computed expert outputs in binned layout are:

[
Y_{\text{bin},0}
================

\begin{bmatrix}
2&-1\
1&0\
3&-1\
4&-2
\end{bmatrix}
]

[
Y_{\text{bin},1}
================

\begin{bmatrix}
2&1\
4&2\
2&2\
5&3
\end{bmatrix}
]

[
Y_{\text{bin},2}
================

\begin{bmatrix}
0&2\
0&4\
-2&3\
0&0
\end{bmatrix}
]

[
Y_{\text{bin},3}
================

\begin{bmatrix}
-1&4\
-2&9\
0&0\
0&0
\end{bmatrix}
]

## 3.4 Standard MoE scatter

The kept routes are scattered back and multiplied by their router weights. Dropped routes contribute zero.

Final standard-MoE output:

[
O_{\text{std}}
==============

\begin{bmatrix}
2.00&-0.40\
0.60&0.80\
-0.20&3.00\
4.00&0.20\
1.80&2.20\
2.55&5.10\
0.00&0.00\
-1.00&1.50
\end{bmatrix}
]

Notice tokens 6 and 7 are harmed by dropped routes:

* token 6 had routes (q=12) and (q=13), both dropped here.
* token 7 had route (q=15) dropped, so only expert 2 contributes.

This is exactly the tradeoff the MegaBlocks paper criticizes: fixed capacity gives efficient batched shapes but can drop tokens when routing is imbalanced. ([arXiv][5])

---

# 4. MegaBlocks dMoE with grouped dense GEMM

This path is `mlp_impl="grouped"`.

The dMoE grouped code does:

```python
indices, bin_ids, bins, tokens_per_expert = self.indices_and_bins(top_experts)

x = ops.gather(x, indices, bin_ids, bins, top_k)

x = self.mlp(x, tokens_per_expert)

x = ops.scatter(x, indices, bin_ids, expert_weights, bins, top_k)
```

In `GroupedMLP.forward`, MegaBlocks reshapes weights to `[num_experts, ffn_hidden, hidden]`, passes `tokens_per_expert` as `batch_sizes`, and calls grouped GEMM twice: first with `trans_b=True`, then without it. ([GitHub][1])

## 4.1 Grouped dMoE flowchart

```text
X [8,2]
  |
  | router top_k=2
  v
flattened routes [16]
  |
  | sort + histogram + bins
  v
gather, no capacity padding
  |
  v
X_perm [16,2]
  |  expert ranges:
  |    e0 rows  0:6   -> 6 tokens
  |    e1 rows  6:11  -> 5 tokens
  |    e2 rows 11:14  -> 3 tokens
  |    e3 rows 14:16  -> 2 tokens
  |
  | grouped GEMM #1
  |    e0: [6,2] x [2,3] -> [6,3]
  |    e1: [5,2] x [2,3] -> [5,3]
  |    e2: [3,2] x [2,3] -> [3,3]
  |    e3: [2,2] x [2,3] -> [2,3]
  v
Z_perm [16,3]
  |
  | activation
  v
A_perm [16,3]
  |
  | grouped GEMM #2
  |    e0: [6,3] x [3,2] -> [6,2]
  |    e1: [5,3] x [3,2] -> [5,2]
  |    e2: [3,3] x [3,2] -> [3,2]
  |    e3: [2,3] x [3,2] -> [2,2]
  v
Y_perm [16,2]
  |
  | scatter + router weights + sum top_k
  v
O [8,2]
```

## 4.2 Gather

The gathered layout is:

[
X_{\text{perm}}
===============

\begin{bmatrix}
x_0\
x_1\
x_2\
x_3\
x_6\
x_7\
x_0\
x_3\
x_4\
x_5\
x_6\
x_1\
x_4\
x_7\
x_2\
x_5
\end{bmatrix}
\in
\mathbb{R}^{16 \times 2}
]

With expert segments:

```text
rows  0:6   expert 0: x0, x1, x2, x3, x6, x7
rows  6:11  expert 1: x0, x3, x4, x5, x6
rows 11:14  expert 2: x1, x4, x7
rows 14:16  expert 3: x2, x5
```

Mathematically, for sorted position (s):

[
q_s=\texttt{indices}[s]
]

[
X_{\text{perm}}[s,:]
====================

X\left[
\left\lfloor \frac{q_s}{2} \right\rfloor,
:
\right]
]

This is exactly the `A_TO_B=True` gather behavior in the Triton `_padded_copy` kernel, where `offset = index_a // TOP_K`. ([GitHub][4])

## 4.3 Grouped GEMM #1

For expert (e):

[
X_e \in \mathbb{R}^{n_e \times 2}
]

[
W_{1,e}^{\top} \in \mathbb{R}^{2 \times 3}
]

[
Z_e = X_e W_{1,e}^{\top}
\in
\mathbb{R}^{n_e \times 3}
]

The grouped GEMM problem list is:

| expert | (n_e) | GEMM                       |
| -----: | ----: | -------------------------- |
|      0 |     6 | ([6,2]\times[2,3]\to[6,3]) |
|      1 |     5 | ([5,2]\times[2,3]\to[5,3]) |
|      2 |     3 | ([3,2]\times[2,3]\to[3,3]) |
|      3 |     2 | ([2,2]\times[2,3]\to[2,3]) |

So:

[
Z_{\text{perm}}
===============

\begin{bmatrix}
Z_0\
Z_1\
Z_2\
Z_3
\end{bmatrix}
\in
\mathbb{R}^{16 \times 3}
]

## 4.4 Grouped GEMM #2

For expert (e):

[
Y_e = \phi(Z_e) W_{2,e}
]

[
\phi(Z_e) \in \mathbb{R}^{n_e \times 3}
]

[
W_{2,e} \in \mathbb{R}^{3 \times 2}
]

[
Y_e \in \mathbb{R}^{n_e \times 2}
]

Problem list:

| expert | (n_e) | GEMM                       |
| -----: | ----: | -------------------------- |
|      0 |     6 | ([6,3]\times[3,2]\to[6,2]) |
|      1 |     5 | ([5,3]\times[3,2]\to[5,2]) |
|      2 |     3 | ([3,3]\times[3,2]\to[3,2]) |
|      3 |     2 | ([2,3]\times[3,2]\to[2,2]) |

The grouped output is:

[
Y_{\text{perm}}
===============

\begin{bmatrix}
2&-1\
1&0\
3&-1\
4&-2\
1&-1\
-1&1\
2&1\
4&2\
2&2\
5&3\
1&0\
0&2\
0&4\
-2&3\
-1&4\
-2&9
\end{bmatrix}
\in
\mathbb{R}^{16 \times 2}
]

## 4.5 What CUTLASS grouped GEMM does here

MegaBlocks uses the external `grouped_gemm` package through `grouped_gemm_util.py`. The external package calls `backend.gmm`; when built with the CUTLASS path, it creates CUTLASS grouped GEMM arguments with per-expert problem sizes, pointers, and leading dimensions. The code uses `cutlass::gemm::device::GemmGrouped`, and the wrapper supports a dynamic dimension placeholder expanded from `batch_sizes`. ([GitHub][6])

CUTLASS grouped GEMM is one persistent grouped kernel. It does not concatenate the matrices into one giant GEMM. CUTLASS treats all output tiles from all problems as one schedule; each threadblock repeatedly asks the grouped scheduler which tile to compute next. The CUTLASS docs call this scheduler the “problem visitor.” ([NVIDIA Docs][7])

For this toy:

```text
Grouped GEMM #1 descriptors:

problem 0:
  A = X_perm[0:6, :]      shape [6,2]
  B = W1_0                shape [3,2], used transposed -> [2,3]
  C = Z_perm[0:6, :]      shape [6,3]

problem 1:
  A = X_perm[6:11, :]     shape [5,2]
  B = W1_1                shape [3,2], used transposed -> [2,3]
  C = Z_perm[6:11, :]     shape [5,3]

problem 2:
  A = X_perm[11:14, :]    shape [3,2]
  B = W1_2                shape [3,2], used transposed -> [2,3]
  C = Z_perm[11:14, :]    shape [3,3]

problem 3:
  A = X_perm[14:16, :]    shape [2,2]
  B = W1_3                shape [3,2], used transposed -> [2,3]
  C = Z_perm[14:16, :]    shape [2,3]
```

The `batch_sizes` passed to grouped GEMM are:

[
[6,5,3,2]
]

In the CUTLASS argument template for the forward non-transposed-A case:

[
(M_e,N,K)=(n_e,\text{hidden_out},\text{hidden_in})
]

so the variable dimension is (M_e=n_e). The grouped-gemm C++ code validates that there is one size per expert and constructs a `GemmCoord(kDynamicDim, hidden_out, hidden_in)` for the dynamic batch dimension. ([GitHub][8])

## 4.6 Grouped dMoE scatter

For sorted row (s):

[
q_s = \texttt{indices}[s]
]

[
t_s=\left\lfloor \frac{q_s}{2} \right\rfloor
]

[
r_s=q_s \bmod 2
]

Scatter writes:

[
O_{\text{routes}}[t_s,r_s,:]
============================

g_{q_s}Y_{\text{perm}}[s,:]
]

Then:

[
O[t,:]
======

O_{\text{routes}}[t,0,:]
+
O_{\text{routes}}[t,1,:]
]

MegaBlocks’ scatter kernel creates a `[tokens, top_k, hidden]` temporary and returns `out.sum(dim=1)` when `top_k > 1`. ([GitHub][4])

Final grouped-dMoE output:

[
O_{\text{grouped-dMoE}}
=======================

\begin{bmatrix}
2.00&-0.40\
0.60&0.80\
-0.20&3.00\
4.00&0.20\
1.80&2.20\
2.55&5.10\
1.00&-0.25\
-1.50&2.00
\end{bmatrix}
]

Unlike standard MoE with capacity (4), no route was dropped.

---

# 5. MegaBlocks dMoE with block-sparse SDD/DSD

This path is `mlp_impl="sparse"`.

The code does:

```python
indices, bin_ids, bins, padded_bins, tokens_per_expert = (
    self.indices_and_padded_bins(top_experts)
)

x = ops.padded_gather(x, indices, bin_ids, bins, padded_bins, top_k)

topo = self.topology(x, padded_bins)

x = self.mlp(x, topo)

x = ops.padded_scatter(
    x,
    indices,
    bin_ids,
    expert_weights,
    bins,
    padded_bins,
    top_k,
)
```

`SparseMLP.forward` does:

```python
x = stk.ops.sdd(x, w1.t(), topo)
x = act_fn(x, self.args.activation_fn)
x = stk.ops.dsd(x, w2)
```

This is the exact sparse dMoE structure from the paper: construct topology, padded gather, SDD, DSD, padded scatter. ([GitHub][1])

The paper’s notation is:

* **SDD**: sparse output, dense left input, dense right input.
* **DSD**: dense output, sparse left input, dense right input.

The paper says the first expert FFN layer is SDD and the second is DSD. ([arXiv][5])

## 5.1 Sparse dMoE flowchart

Using miniature block size:

[
b=3
]

```text
X [8,2]
  |
  | router top_k=2
  v
flattened routes [16]
  |
  | sort + histogram
  v
tokens_per_expert = [6,5,3,2]
  |
  | round each count up to multiple of b=3
  v
padded_tokens_per_expert = [6,6,3,3]
padded_bins = [6,12,15,18]
  |
  | padded_gather
  v
X_pad [18,2]
  |
  | topology construction
  | block grid of sparse intermediate Z:
  |   rows: 18 / 3 = 6 block rows
  |   cols: (4 experts * 3 ffn) / 3 = 4 block cols
  v
topology with 6 nonzero blocks
  |
  | SDD
  | [18,2] x [2,12] -> sparse Z [18,12]
  v
Z_sparse, block-sparse
  |
  | activation
  v
A_sparse
  |
  | DSD
  | sparse [18,12] x dense [12,2] -> dense [18,2]
  v
Y_pad [18,2]
  |
  | padded_scatter + router weights + sum top_k
  v
O [8,2]
```

## 5.2 Padded gather

Original counts:

[
[n_0,n_1,n_2,n_3]=[6,5,3,2]
]

Round to multiples of (b=3):

[
[\tilde n_0,\tilde n_1,\tilde n_2,\tilde n_3]
=============================================

[6,6,3,3]
]

Therefore:

[
\texttt{padded_bins}
====================

[6,12,15,18]
]

The padded gathered matrix is:

[
X_{\text{pad}} \in \mathbb{R}^{18 \times 2}
]

Layout:

```text
expert 0 rows  0:6   real rows: x0, x1, x2, x3, x6, x7
expert 1 rows  6:12  real rows: x0, x3, x4, x5, x6, zero-pad
expert 2 rows 12:15  real rows: x1, x4, x7
expert 3 rows 15:18  real rows: x2, x5, zero-pad
```

So:

[
X_{\text{pad}}
==============

\begin{bmatrix}
x_0\
x_1\
x_2\
x_3\
x_6\
x_7\
x_0\
x_3\
x_4\
x_5\
x_6\
0\
x_1\
x_4\
x_7\
x_2\
x_5\
0
\end{bmatrix}
\in
\mathbb{R}^{18 \times 2}
]

The real code’s `padded_gather` allocates the padded output using the last padded bin boundary and initializes it with zeros, so padding rows are zero. ([GitHub][4])

## 5.3 Sparse topology

The first FFN layer conceptually produces:

[
Z
=

X_{\text{pad}} W_1^{\top}
]

where all expert weights are stacked:

[
W_1
===

\begin{bmatrix}
W_{1,0}\
W_{1,1}\
W_{1,2}\
W_{1,3}
\end{bmatrix}
\in
\mathbb{R}^{12 \times 2}
]

[
W_1^{\top}
\in
\mathbb{R}^{2 \times 12}
]

If dense, this would produce:

[
Z_{\text{dense}}
\in
\mathbb{R}^{18 \times 12}
]

But each row belongs to exactly one expert, so each row only needs the 3 FFN columns for that expert.

Column ranges:

| expert | FFN columns in global sparse matrix |
| -----: | ----------------------------------: |
|      0 |                       columns (0:3) |
|      1 |                       columns (3:6) |
|      2 |                       columns (6:9) |
|      3 |                      columns (9:12) |

Thus:

```text
Z_sparse shape: [18,12]

rows  0:6   expert 0 -> only columns 0:3 nonzero
rows  6:12  expert 1 -> only columns 3:6 nonzero
rows 12:15  expert 2 -> only columns 6:9 nonzero
rows 15:18  expert 3 -> only columns 9:12 nonzero
```

With block size (b=3):

[
\text{block rows}=\frac{18}{3}=6
]

[
\text{block columns}=\frac{12}{3}=4
]

Since each expert has (F=3) hidden units and (b=3), each expert owns one block column.

The nonzero block layout is:

```text
block grid of Z_sparse: 6 block rows x 4 block columns

          col0/e0   col1/e1   col2/e2   col3/e3
row0       NZ         .         .         .
row1       NZ         .         .         .
row2        .        NZ         .         .
row3        .        NZ         .         .
row4        .         .        NZ         .
row5        .         .         .        NZ
```

So the BCSR/BCOO metadata is:

[
\texttt{row_offsets}
====================

[0,1,2,3,4,5,6]
]

[
\texttt{column_indices}
=======================

[0,0,1,1,2,3]
]

[
\texttt{row_indices}
====================

[0,1,2,3,4,5]
]

Transpose metadata:

[
\texttt{offsets_t}
==================

[0,2,4,5,6]
]

[
\texttt{column_indices_t}
=========================

[0,1,2,3,4,5]
]

[
\texttt{block_offsets_t}
========================

[0,1,2,3,4,5]
]

In the real MegaBlocks topology code:

[
\texttt{block_rows}
===================

\frac{\texttt{padded_tokens}}{\texttt{blocking}}
]

[
\texttt{blocks_per_row}
=======================

\frac{\texttt{ffn_hidden_size}}{\texttt{blocking}}
]

and `offsets` increments by `blocks_per_row`. Then `ops.topology` builds dynamic column indices from `padded_bins`, and `stk.Matrix` stores row indices, column indices, offsets, and transposed metadata. ([GitHub][1])

The custom CUDA `indices` kernel uses each expert’s padded bin range, divides by block size, and writes the expert’s block-column ids as:

[
\text{column index}
===================

\text{local block id}
+
e \cdot \text{blocks_per_row}
]

which is exactly what our toy metadata does. ([GitHub][9])

## 5.4 Hybrid blocked CSR-COO meaning

The paper says MegaBlocks uses blocked compressed sparse row, BCSR, as the primary format. BCSR gives row offsets and column indices, which makes row-wise sparse traversal efficient. But SDD needs each threadblock to know the row and column of its output sparse block; pure BCSR would require searching row offsets to recover row indices. So MegaBlocks additionally materializes the row index for each nonzero block. That makes the matrix usable as both BCSR and blocked COO. ([arXiv][5])

For our toy:

```text
Nonzero block id:       0  1  2  3  4  5
row_indices:           0  1  2  3  4  5
column_indices:        0  0  1  1  2  3
```

As BCSR:

```text
row_offsets = [0,1,2,3,4,5,6]
column_indices = [0,0,1,1,2,3]
```

As BCOO:

```text
(row_indices[i], column_indices[i])

block 0 -> (0,0)
block 1 -> (1,0)
block 2 -> (2,1)
block 3 -> (3,1)
block 4 -> (4,2)
block 5 -> (5,3)
```

The paper also says MegaBlocks stores transpose indices rather than copying the sparse values into a physically transposed matrix; the transpose metadata contains offsets of nonzero blocks in memory and lets kernels traverse the sparse matrix in transposed order. ([arXiv][5])

## 5.5 SDD: dense × dense → sparse

The first layer is:

[
Z_{\text{sparse}}
=================

\mathrm{SDD}
\left(
X_{\text{pad}},
W_1^{\top},
\mathcal{T}
\right)
]

where:

[
X_{\text{pad}}
\in
\mathbb{R}^{18 \times 2}
]

[
W_1^{\top}
\in
\mathbb{R}^{2 \times 12}
]

[
Z_{\text{sparse}}
\in
\mathbb{R}^{18 \times 12}
\quad
\text{but only the topology } \mathcal{T} \text{ is materialized.}
]

Dense view of the matmul dimensions:

```text
X_pad [18,2] x W1_stack.T [2,12] -> Z_sparse [18,12]

Only these column ranges are computed:

rows  0:6   use W1_0 -> columns 0:3
rows  6:12  use W1_1 -> columns 3:6
rows 12:15  use W1_2 -> columns 6:9
rows 15:18  use W1_3 -> columns 9:12
```

The six (3 \times 3) sparse blocks are:

[
B_0 = Z[0:3,0:3]
================

\begin{bmatrix}
1&0&1\
0&1&1\
1&1&2
\end{bmatrix}
]

[
B_1 = Z[3:6,0:3]
================

\begin{bmatrix}
2&0&2\
1&-1&0\
-1&1&0
\end{bmatrix}
]

[
B_2 = Z[6:9,3:6]
================

\begin{bmatrix}
2&0&-1\
4&0&-2\
0&2&2
\end{bmatrix}
]

[
B_3 = Z[9:12,3:6]
=================

\begin{bmatrix}
4&1&-1\
2&-1&-2\
0&0&0
\end{bmatrix}
]

[
B_4 = Z[12:15,6:9]
==================

\begin{bmatrix}
-1&0&2\
-2&0&4\
-2&-1&2
\end{bmatrix}
]

[
B_5 = Z[15:18,9:12]
===================

\begin{bmatrix}
1&2&1\
1&3&3\
0&0&0
\end{bmatrix}
]

The full dense view would contain many zeros, but the sparse kernel stores only the block data above plus metadata.

## 5.6 DSD: sparse × dense → dense

Stack second-layer weights:

[
W_2
===

\begin{bmatrix}
W_{2,0}\
W_{2,1}\
W_{2,2}\
W_{2,3}
\end{bmatrix}
\in
\mathbb{R}^{12 \times 2}
]

Then:

[
Y_{\text{pad}}
==============

\mathrm{DSD}
\left(
\phi(Z_{\text{sparse}}),
W_2
\right)
]

[
Y_{\text{pad}}
\in
\mathbb{R}^{18 \times 2}
]

Dimension diagram:

```text
A_sparse [18,12] x W2_stack [12,2] -> Y_pad [18,2]

Only sparse nonzero blocks of A_sparse participate.
Rows 0:6   use expert 0's W2 rows 0:3
Rows 6:12  use expert 1's W2 rows 3:6
Rows 12:15 use expert 2's W2 rows 6:9
Rows 15:18 use expert 3's W2 rows 9:12
```

The output is:

[
Y_{\text{pad}}
==============

\begin{bmatrix}
2&-1\
1&0\
3&-1\
4&-2\
1&-1\
-1&1\
2&1\
4&2\
2&2\
5&3\
1&0\
0&0\
0&2\
0&4\
-2&3\
-1&4\
-2&9\
0&0
\end{bmatrix}
\in
\mathbb{R}^{18 \times 2}
]

Rows 11 and 17 are padded rows.

## 5.7 Padded scatter

Sparse padded scatter uses the same original `indices`, `bin_ids`, and `bins`, plus `padded_bins`.

For sorted row (s) belonging to expert (e):

[
\text{offset_in_bin}
====================

s -
\begin{cases}
0,& e=0\
\texttt{bins}[e-1],& e>0
\end{cases}
]

The padded source row is:

[
p_s
===

\text{offset_in_bin}
+
\begin{cases}
0,& e=0\
\texttt{padded_bins}[e-1],& e>0
\end{cases}
]

Then:

[
q_s=\texttt{indices}[s]
]

[
t_s=\left\lfloor \frac{q_s}{2} \right\rfloor
]

[
r_s=q_s \bmod 2
]

Scatter writes:

[
O_{\text{routes}}[t_s,r_s,:]
============================

g_{q_s}
Y_{\text{pad}}[p_s,:]
]

Then:

[
O[t,:]
======

\sum_{r=0}^{1}
O_{\text{routes}}[t,r,:]
]

The padded rows are never referenced by `indices`, so they do not contribute.

Final sparse-dMoE output:

[
O_{\text{sparse-dMoE}}
======================

\begin{bmatrix}
2.00&-0.40\
0.60&0.80\
-0.20&3.00\
4.00&0.20\
1.80&2.20\
2.55&5.10\
1.00&-0.25\
-1.50&2.00
\end{bmatrix}
]

This matches the grouped dMoE result, because both are computing the same dropless mathematical function.

---

# 6. Side-by-side comparison of outputs

| token | standard MoE, capacity 4 |   dMoE grouped |    dMoE sparse |
| ----: | -----------------------: | -------------: | -------------: |
|     0 |           ([2.00,-0.40]) | ([2.00,-0.40]) | ([2.00,-0.40]) |
|     1 |            ([0.60,0.80]) |  ([0.60,0.80]) |  ([0.60,0.80]) |
|     2 |           ([-0.20,3.00]) | ([-0.20,3.00]) | ([-0.20,3.00]) |
|     3 |            ([4.00,0.20]) |  ([4.00,0.20]) |  ([4.00,0.20]) |
|     4 |            ([1.80,2.20]) |  ([1.80,2.20]) |  ([1.80,2.20]) |
|     5 |            ([2.55,5.10]) |  ([2.55,5.10]) |  ([2.55,5.10]) |
|     6 |            ([0.00,0.00]) | ([1.00,-0.25]) | ([1.00,-0.25]) |
|     7 |           ([-1.00,1.50]) | ([-1.50,2.00]) | ([-1.50,2.00]) |

The difference is exactly token dropping.

Standard MoE with capacity 4 dropped:

[
q=13,\quad q=15,\quad q=12
]

Those are routes for tokens 6 and 7.

Grouped dMoE and sparse dMoE do not drop them.

---

# 7. One compact visual summary

```text
Shared routing:

X [8,2]
  |
  v
top_k=2 routes -> 16 flattened routes
  |
  v
top_experts = [0,1,0,2,3,0,1,0,1,2,1,3,1,0,2,0]
  |
  v
sort by expert
  |
  v
indices = [0,2,5,7,13,15, 1,6,8,10,12, 3,9,14, 4,11]
tokens_per_expert = [6,5,3,2]
bins = [6,11,14,16]
```

```text
Standard MoE:

capacity = 4

expert 0: 6 routes -> keep 4, drop 2
expert 1: 5 routes -> keep 4, drop 1
expert 2: 3 routes -> keep 3, pad 1
expert 3: 2 routes -> keep 2, pad 2

X_bin [4,4,2]
  -> batched GEMM
Y_bin [4,4,2]
  -> binned scatter
O_std [8,2]
```

```text
Grouped dMoE:

no capacity

expert 0: 6 routes
expert 1: 5 routes
expert 2: 3 routes
expert 3: 2 routes

X_perm [16,2]
  -> grouped GEMM with variable M:
       [6,2]x[2,3], [5,2]x[2,3], [3,2]x[2,3], [2,2]x[2,3]
  -> grouped GEMM with variable M:
       [6,3]x[3,2], [5,3]x[3,2], [3,3]x[3,2], [2,3]x[3,2]
Y_perm [16,2]
  -> scatter
O_grouped [8,2]
```

```text
Sparse dMoE:

mini block size b = 3
real MegaBlocks block size b = 128

tokens_per_expert         = [6,5,3,2]
padded_tokens_per_expert  = [6,6,3,3]
padded_bins               = [6,12,15,18]

X_pad [18,2]
  -> SDD with topology:
       [18,2] x [2,12] -> sparse [18,12]
  -> DSD:
       sparse [18,12] x [12,2] -> dense [18,2]
Y_pad [18,2]
  -> padded scatter
O_sparse [8,2]
```

---

# 8. Does this match MegaBlocks code and paper exactly?

**Standard MoE:** yes, for the capacity-based formulation. The paper’s standard MoE description is routing, permutation with capacity/drop/pad, expert computation by batched matrix multiplication, and un-permutation with router weights. The MegaBlocks standard `MoE` path implements `binned_gather`, `self.mlp`, and `binned_scatter`; the standard MLP uses batched matrix multiplication. ([arXiv][5])

**dMoE sparse:** yes at the algorithm and code-path level. The paper’s dMoE pseudo-code is: make topology, padded gather, SDD, DSD, padded scatter/scale. The current MegaBlocks sparse path does exactly that: `indices_and_padded_bins`, `padded_gather`, `topology`, `SparseMLP` using `stk.ops.sdd` and `stk.ops.dsd`, then `padded_scatter`. The only difference in this hand example is that I used (b=3) instead of the real (b=128), because your toy (F=3) cannot satisfy the production kernel’s 128-block requirement. ([arXiv][5])

**dMoE grouped:** this matches the **current MegaBlocks code**, but it is not the original block-sparse formulation emphasized in the 2022 paper. The current code has a grouped path where dMoE does ordinary gather, calls `GroupedMLP`, and scatters. `GroupedMLP` uses grouped GEMM with `tokens_per_expert` as batch sizes, so the expert matmuls are dense and variable-(M). When the external grouped-gemm package is built with CUTLASS support, it constructs CUTLASS grouped GEMM problems and runs `GemmGrouped`; otherwise that package has a cuBLAS fallback. ([GitHub][1])

So the precise conclusion is:

[
\boxed{
\text{Grouped dMoE and sparse dMoE compute the same dropless MoE math.}
}
]

[
\boxed{
\text{Grouped dMoE implements it as variable-size dense GEMMs.}
}
]

[
\boxed{
\text{Sparse dMoE implements it as SDD then DSD over a block-sparse topology.}
}
]

[
\boxed{
\text{The original MegaBlocks paper describes the sparse SDD/DSD path; the grouped GEMM path is a current-code backend alternative.}
}
]

[1]: https://raw.githubusercontent.com/databricks/megablocks/main/megablocks/layers/dmoe.py "raw.githubusercontent.com"
[2]: https://raw.githubusercontent.com/databricks/megablocks/main/megablocks/layers/router.py "raw.githubusercontent.com"
[3]: https://raw.githubusercontent.com/databricks/megablocks/main/megablocks/layers/moe.py "raw.githubusercontent.com"
[4]: https://raw.githubusercontent.com/databricks/megablocks/main/megablocks/backend/kernels.py "raw.githubusercontent.com"
[5]: https://arxiv.org/pdf/2211.15841 "MegaBlocks: Efficient Sparse Training with Mixture-of-Experts"
[6]: https://raw.githubusercontent.com/databricks/megablocks/main/megablocks/grouped_gemm_util.py "raw.githubusercontent.com"
[7]: https://docs.nvidia.com/cutlass/latest/media/docs/cpp/grouped_scheduler.html "Grouped Kernel Schedulers — NVIDIA CUTLASS Documentation"
[8]: https://raw.githubusercontent.com/tgale96/grouped_gemm/main/csrc/grouped_gemm.cu "raw.githubusercontent.com"
[9]: https://raw.githubusercontent.com/databricks/megablocks/main/csrc/indices.h "raw.githubusercontent.com"
