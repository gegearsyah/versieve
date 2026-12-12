# Proposal: formal statement, pipeline figure and code listing for "Knowledge as a Ring"

Status: proposal only. The paper source was not edited. Every rule below was transcribed from `src/weft-v2-ring-engine.js` and the constants are the function defaults; nothing here was run or tested as LaTeX.

## 1. What the paper has now

Checked against `paper/versieve-knowledge-as-a-ring.tex`:

- Zero displayed equations, zero formal definitions, zero algorithm boxes, zero code listings.
- Five figures, all of them result plots or a flat-versus-ring comparison (`fig:arch`).
- The method is stated in paragraphs that name constants inline ("$\rho_{\mathrm{S1}} \ge 0.45$", "$p / (p + p_{\mathrm{half}})$", "clear the witness core affinity") without a symbol for any of them.
- The template already loads `amsmath` and `amssymb`, so equations need no new package. `algorithm` and `listings` are not loaded; an enumerated list and a `verbatim` block avoid adding them.

## 2. Proposed text

A "Problem setup" paragraph and Definitions 1 to 3 go at the start of the section "Pivot-Witnessed Concentric Rings, Mutable Lifecycle, and Erasure". Proposition 1 replaces the first two sentences of the "Lossless serialization" paragraph.

```latex
\paragraph{Setup.}
Let $U=\{u_1,\dots,u_n\}$ be knowledge units, each a verbatim text $t_u$ with a source
$\sigma(u)$ and a discourse role $\rho(u)\in\{\textsc{op},\textsc{cl},\textsc{pv}\}$
(question, answer, or neither). Let $s:U\times U\to[0,1]$ be a pair score with
$s(u,u)=1$ and $s(u,v)=0$ when a pair was never scored. Let $\ell(u,v)\in[0,1]$ be a
lexical-inversion penalty and $P$ the set of provenance-linked pairs (reply chains).

\begin{definition}[Pivot-witnessed closure]
Starting from singletons and processing scored pairs in descending $s$, two disjoint
clusters $C_a,C_b$ are merged on a pair $(a,b)$ with $s(a,b)\ge\tau_{\min}$ and
$|C_a|+|C_b|\le 24$ exactly when no trap veto applies and either (L) or (W) holds:
\begin{align}
\text{(L)}\quad & \max_{u\in C_a,\,v\in C_b} s(u,v)\ge\tau_p \ \wedge\
                  \min_{u\in C_a,\,v\in C_b} s(u,v)\ge\tau_\ell, \\
\text{(W)}\quad & s(a,b)\ge\tau_c \ \wedge\ \exists x\in C_a\cup C_b:
  \begin{cases}
    s(m,x)\ge\tau_c & \forall m\in C_a\cup C_b,\ m\neq x, \\
    \textsc{comp}(u,v)\ \vee\ (u,v)\in P\ \vee\ \{(u,x),(x,v)\}\subset P
       & \forall u\in C_a,\,v\in C_b,\ u\neq x,\,v\neq x,\ s(u,v)<\tau_\ell, \\
    \neg\bigl(s(n,x)<\tau_\ell \wedge s(m,n)>s(m,x)-\mu\bigr)
       & \forall m\in C_a\cup C_b,\ m\neq x,\ \forall n\notin C_a\cup C_b,\ \ell(m,n)<\kappa,
  \end{cases}
\end{align}
where a trap veto is $\exists u\in C_a,v\in C_b:\ \ell(u,v)\ge\kappa$, and
$\textsc{comp}(u,v)$ means $\{\rho(u),\rho(v)\}=\{\textsc{op},\textsc{cl}\}$.
Constants as shipped: $\tau_p{=}0.6$, $\tau_c{=}0.56$, $\tau_\ell{=}0.34$,
$\mu{=}0.08$, $\kappa{=}0.15$, $\tau_{\min}{=}\min(\tau_p,\tau_c)$.
\end{definition}

The rule (L) is complete linkage with two thresholds. The rule (W) is the
contribution: a pair $(u,v)$ that fails the latch threshold $\tau_\ell$ is still
admitted when one witness $x$ clears $\tau_c$ with both and the pair is
complementary or provenance-linked,
\begin{equation}
s(u,v)<\tau_\ell \ \wedge\ \bigl[\exists x:\ s(u,x)\ge\tau_c \wedge s(v,x)\ge\tau_c
\ \wedge\ (\textsc{comp}(u,v)\ \vee\ (u,v)\text{ linked through }x)\bigr].
\end{equation}
Single linkage admits on any spanning pair, complete linkage demands every pair, and
pivot-witnessed closure admits on every pair \emph{or} every pair through a shared witness.
```

```latex
\begin{definition}[Concentric ring]
For a cluster $U$ with $|U|\ge 3$, let $A$ be the opening unit with smallest
identifier (any unit if none opens) and $A'$ a closing unit other than $A$ whose
source differs from $A$ where one exists. Let $X$ be the unit of $U\setminus\{A,A'\}$
with the largest summed affinity $\sum_{v\in U} s(X,v)$. The remaining units are sorted
by $s(\cdot,X)$ and paired as twin shells $(u_k,u'_k)$ from different sources where
possible; an unpaired unit $w$ sits next to $A$. The stored order is
\begin{equation}
r = (A,\,w,\,u_1,\dots,u_m,\,X,\,u'_m,\dots,u'_1,\,A'),
\end{equation}
positions $i$ and $|r|-1-i$ are mirrors, and units are packed into consecutive
documents under a character budget $L$ with no generated text.
\end{definition}

\begin{definition}[Mirror-latch walk]
For a query $q$ with seed $u_0=\arg\max_u \cos(q,u)$ in ring $r$ at position $p_0$,
the retrieved list of $k$ units starts $u_0$, its mirror, then $X$, and continues
outwards $r_{p_0+\delta}$, its mirror, $r_{p_0-\delta}$, its mirror, for
$\delta=1,2,\dots$ until $k$ units are chosen; it is padded from the dense ranking
if the ring is short.
\end{definition}

\paragraph{Lossless serialization and zero-copy causal ring folding.}
For a stored ring $r$ with pivot at position $p$, the causal view is the permutation
\begin{equation}
\operatorname{fold}(r) = (X,\ r_{p-1},\ r_{p+1},\ r_{p-2},\ r_{p+2},\ \dots,\ r_1,\ r_{|r|-2},\ A,\ A'),
\end{equation}
an $O(|r|)$ index bijection that reorders a view and copies no stored bytes.

\begin{proposition}[Withdrawal]
Given assemblies over disjoint rings and a withdrawal set $W\subset U$, the engine
(1) produces exactly the multiset $U\setminus W$, (2) carries every document of a
ring disjoint from $W$ over byte for byte, re-verified by SHA-256, (3) regenerates
only the rings that intersect $W$, and (4) generates no tokens.
\end{proposition}
\emph{Proof sketch.} Rings partition $U$. An untouched ring contributes its compiled
documents unchanged; each touched ring is recompiled from its surviving units, and
compilation asserts the multiset invariant. The union is $U\setminus W$. The engine
checks (1) and (2) at run time and raises on failure, so the receipt records the
proof of each withdrawal rather than a claim about it. \qed
```

## 3. What the formulas expose (decide before inserting)

1. **Closure is evaluated once.** After a withdrawal, the surviving units of a touched ring are kept as one ring and the admission rule is not re-run across rings. A unit that has lost its witness stays in the same ring. The paper does not say this. One sentence in the lifecycle paragraph would pre-empt a reviewer finding it in the code.
2. **Witness and pivot are chosen differently.** The admission witness is the highest-centrality unit of the merged set that passes the three tests; the serialization pivot is the highest summed affinity among units other than the two anchors. They are usually the same unit but need not be.
3. **Unscored pairs count as zero.** Under rule (L) this means every cross pair must have been scored. That is why the rule needs rule (W) at all.
4. **The constants now have a visible place.** Reviewer item 13 ("zero-tuning constants have no stated origin") becomes harder to overlook once $\tau_p,\tau_c,\tau_\ell,\mu,\kappa$ are printed. Each needs one clause on where it came from, or an admission that it was fixed once on one corpus.

## 4. Pipeline figure

None of the five figures shows the method as a sequence of steps. Proposed figure, six panels left to right, drawn in the style of `fig_kaar_arch.pdf`:

1. Source documents become verbatim units tagged with role and source.
2. Anchors are extracted (named entities and procedural anchors) and dense scores propose candidates.
3. The pair score $s$ and the trap penalty $\ell$ are computed for proposed pairs.
4. Rule (L) and rule (W): a low-overlap opening and closing unit admitted through a witness, next to a rejected trap pair.
5. The ring $A\ldots X\ldots A'$ with mirror positions, and the fold arrow showing the causal view at read time.
6. A withdrawal: one ring rebuilt, every other ring marked byte-identical.

Cost: one new drawing function in `scripts/draw-weft-v2-figures.py` and one PDF. The script already has the paper's drawing helpers.

## 5. Code listing

Twelve lines against the public functions of the engine, to show that the three operations are calls and not a pipeline of prompts. Not executed as written; the signatures match `compileConcentricRingAssembly`, `RingKnowledgeIndex`, and `eraseFromRingAssembly`.

```latex
\begin{verbatim}
const asm = compileConcentricRingAssembly(units, clusters, pairScores);
const index = new RingKnowledgeIndex(asm.rings);
const { selectedIds } = index.retrieve(seedId, 4, denseRanking);
const { assembly, receipt } = eraseFromRingAssembly(asm, (u) => u.id === "unit-42");
// receipt: { unchangedDocsCount, recomputedDocsCount,
//            unchangedShare, erasedMultisetExact, llmTokensUsed: 0 }
\end{verbatim}
```

## 6. Not done

- No LaTeX was compiled; the `cases` block inside `align` may need a `aligned` or a `tabular` wrapper under the MLSys class.
- No figure was drawn.
- The constants in Section 2 are the engine defaults; the receipts may have been produced with other values. Confirmed for two of them: `scripts/run-weft-pivot-closure-bench.py` calls the closure once with margin 0.06 and maximum size 28 (lines 1257 and 1258) and once with 0.08 and 24 (lines 1859 and 1860), and the paper's closure receipt records neither. The printed values for the margin and the size must be tied to the call that produced the paper's row before the text is inserted.
