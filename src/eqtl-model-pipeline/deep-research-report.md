# Diagnosing Frozen Early-Epoch Metrics in Your Conditional eQTL Model

## Executive summary

Your reported training behavior is much more consistent with a **pipeline or optimization failure** than with ordinary underfitting. A binary direction loss of about **0.695** is essentially the uninformed baseline for a two-class problem, and an allele loss of about **1.099** is essentially the uninformed baseline for a three-class problem; paired with **dir\_acc = 0.500** and **argmax ≈ 0.339**, that pattern means the model is behaving like a near-constant predictor after the first epoch. When those quantities then remain flat, the highest-probability explanations are: the optimizer is not updating the live model parameters, gradients are `None` or detached, AMP is skipping optimizer steps, the dataloader is feeding duplicated or degenerate batches, or the training loop is accidentally staying in eval / no-grad mode. PyTorch’s documented behavior makes all of those failure modes plausible and observable with a small amount of instrumentation. citeturn32view0turn30view1turn19view0turn22view1turn32view1

Even if the implementation bug is fixed, your broader concern about the data is well founded. The assumptions you stated for your draft and EDA—heavy tails, mixture regimes, chromosome-split drift, and correlated confidence variables—are consistent with the literature on eQTL effect-size estimation, winner’s curse, adaptive shrinkage, and the current limits of sequence-based regulatory models on personal-genome effect direction. That is exactly the setting where a single Gaussian point-regression stage is most fragile. fileciteturn0file0 citeturn11search0turn25view1turn26search0turn25view8

The most efficient plan is therefore two-stage. First, **isolate the freeze** with a one-batch FP32 overfit harness, full parameter-delta logging, dataloader fingerprinting, LR logging, and AMP/clipping ablations. Second, once learning is restored, replace the current first stage with a **measurement-aware supervised mixture density model** that predicts a distribution over latent regulatory effects instead of a single mean. That gives you a principled way to handle heavy tails, multimodality, experimental uncertainty, and directional calibration while keeping the same overall paper structure you already started building. citeturn19view0turn28view2turn27view0turn25view9turn4search3turn31search0

## What the frozen metrics imply

The current log already tells you more than it might seem. If the direction head sits near the binary baseline and the three-way allele head sits near the uniform baseline, then the network is almost certainly emitting logits that are either nearly constant or never meaningfully updated. In other words, the model is not merely “learning slowly”; it is behaving as if it has converged immediately to the trivial predictor. This distinction matters, because it changes the first debugging question from “how do I regularize better?” to “what prevents parameter motion?” citeturn30view1turn19view1turn32view0

A useful interpretation grid is:

| Signal in log | Most likely meaning |
|---|---|
| `loss_dir ≈ 0.695`, `dir_acc = 0.500` | binary head predicts about 0.5 for everyone |
| `allele ≈ 1.099`, `argmax ≈ 0.339` | three-way head predicts almost uniform probabilities |
| RMSE / MAE fixed after epoch one | regression head predicts a near-constant mean |
| all metrics flat together | shared upstream failure, not a single bad head |

That specific combination most often comes from one of five families of bugs: optimizer-param mismatch, detached loss graph, duplicated or degenerate batches, train/eval or no-grad misuse, or AMP / clipping / scheduler logic suppressing steps. PyTorch documents a particularly important optimizer-param mismatch: if `.cuda()` or `.to(device)` happens **after** optimizer construction, the model parameters become different objects, so the optimizer can update stale parameters while the forward pass uses new ones. citeturn32view0turn30view3

## High-probability failure modes and the debugging checklist

The highest-yield diagnosis order is: **parameter updates, graph connectivity, dataloader sanity, learning-rate behavior, then AMP/clipping**. That order is justified by cost and by the symptoms you described: constant random-baseline metrics are usually caused by zero or skipped updates before they are caused by subtle data geometry. PyTorch’s APIs make these checks direct: parameters only update if they are in the optimizer’s parameter groups; gradients left as `None` are skipped by optimizers; `no_grad` forces outputs to have `requires_grad=False`; BatchNorm and Dropout change behavior between `train()` and `eval()`; gradient clipping modifies gradients in place; AMP can underflow gradients and `GradScaler.step()` can skip `optimizer.step()` if infs or NaNs are found. citeturn30view1turn22view2turn32view1turn14view1turn14view2turn14view3turn19view0turn16view4

A practical priority checklist is:

1. **Run one-batch overfit in pure FP32**
   - `num_workers=0`
   - scheduler off
   - clipping off
   - AMP off
   - fixed seed  
   If the model cannot nearly memorize one batch, stop all modeling changes and fix the implementation first.

2. **Log parameter deltas after every optimizer step**
   - if `max|Δθ| = 0` across trainable tensors, the optimizer is not advancing the live model.

3. **Audit graph connectivity**
   - search for `.detach()`, `.item()`, `.cpu().numpy()`, `torch.tensor(existing_tensor)`, or accidental `with torch.no_grad():` in forward / loss logic.

4. **Fingerprint batches**
   - print sample ids, target summaries, and a hash of representative input tensors across the first several batches in two epochs.

5. **Print LR at every step**
   - if LR collapses right after the first epoch or batch, hold it constant until learning is restored.

6. **Only then re-enable clipping and AMP**
   - if FP32 learns and AMP does not, the failure is numerical, not statistical. citeturn14view6turn14view9turn19view2turn28view3

The dataloader is especially worth checking because PyTorch explicitly warns that iterable datasets can duplicate data across workers unless replicas are configured separately, and that non-PyTorch RNGs may be duplicated unless seeded in `worker_init_fn`. It also notes that in distributed mode, `set_epoch()` must be called each epoch to get proper shuffling across epochs. These issues do not always freeze training by themselves, but they can make a broken run look deceptively “stable.” citeturn28view2turn28view0turn14view4

A compact instrumentation block for the most important checks is below.

```python
# P0: one-batch overfit, FP32 only
model.train()
batch = next(iter(train_loader))
x = batch["x"].to(device)
y = batch["y"].to(device)

for step in range(300):
    optimizer.zero_grad(set_to_none=True)
    out = model(x)
    loss = criterion(out, y)
    assert torch.is_tensor(loss) and loss.requires_grad, "detached loss"
    loss.backward()
    optimizer.step()

    if step % 25 == 0:
        print("step", step, "loss", float(loss), "out_std", float(out.float().std()))
```

```python
# P0: parameter delta logger
before = {n: p.detach().clone() for n, p in model.named_parameters()}

loss.backward()
optimizer.step()

for n, p in model.named_parameters():
    if not p.requires_grad:
        continue
    delta = (p.detach() - before[n]).abs().max().item()
    gnorm = None if p.grad is None else p.grad.detach().norm().item()
    print(f"{n:40s} grad={gnorm} delta_max={delta:.3e}")
```

```python
# P0/P1: batch fingerprinting
import hashlib

def fp(t):
    t = t.detach().cpu().contiguous()
    return hashlib.sha1(t.numpy().tobytes()).hexdigest()[:12]

for epoch in range(2):
    print("EPOCH", epoch)
    for bi, batch in enumerate(train_loader):
        print({
            "batch": bi,
            "id0": batch.get("id", [None])[0],
            "x0_fp": fp(batch["x"][0]),
            "y_head": batch["y"][:8].tolist(),
        })
        if bi == 5:
            break
```

```bash
CUDA_LAUNCH_BLOCKING=1 TORCH_SHOW_CPP_STACKTRACES=1 \
python train.py --amp 0 --num-workers 0 --clip-grad 0 --scheduler none
```

A concise debugging flow you can paste into your paper or notes:

```mermaid
flowchart TD
    A[Metrics freeze near random baselines] --> B[Run one-batch FP32 overfit]
    B -->|fails| C[Implementation failure]
    C --> D[Check optimizer-param match]
    C --> E[Check detach or no_grad]
    C --> F[Check dataloader duplicates and targets]
    C --> G[Check LR, AMP, clipping, scheduler]
    B -->|passes| H[Pipeline is learnable]
    H --> I[Re-enable full loop]
    I --> J[Evaluate chromosome-split drift]
    J --> K[Replace point loss with robust density model]
```

## State of the art and why the data are plausibly the deeper issue

The sequence-model side of the literature supports keeping a sequence-based first stage, but it also supports your concern that **evaluation must remain chromosome-aware**. DeepSEA explicitly used strictly nonoverlapping chromosome train/test splits; Basenji was framed around prediction across chromosomes; ExPecto targeted tissue-specific transcriptional effects from sequence; and Enformer improved long-range sequence-to-expression prediction by modeling distal context up to 100 kb away. These are the right SOTA reference points for the architecture class and the split protocol. citeturn29search4turn7search0turn8search0turn25view7

At the same time, current sequence models still struggle on the precise problem you care about most: recovering **personal-genome effect direction**. Huang et al. evaluated Enformer, Basenji2, ExPecto, and Xpresso on paired personal genome and transcriptome data and found limited performance for cross-individual gene-expression variation; when the models did capture regulatory variation, they often got the **direction of effect** wrong. That makes a purely point-estimate stage-one objective even less appealing in your setting. citeturn25view8

On the statistical-genetics side, the reason is straightforward. GTEx-scale eQTL datasets provide effect estimates and standard errors, but those slopes are still finite-sample summary statistics. Winner’s curse inflates discovered eQTL effect sizes in low- and moderate-power settings, and empirical-Bayes shrinkage methods such as adaptive shrinkage and `mash` are built specifically around the fact that one should model **effect estimate + standard error** jointly, not just regress on discovered betas as if they were noiseless labels. That is directly consistent with your EDA assumptions that heavy tails, regime mixtures, and correlated confidence variables are not incidental artifacts but central properties of the training signal. citeturn26search2turn11search0turn25view1turn26search0turn26search17

The robust-modeling literature points the same way. Huber’s work motivates robust losses under contamination; Lange, Little, and Taylor motivate Student-`t` modeling for longer-than-normal tails; Peel and McLachlan show why `t`-mixtures are robust in settings with atypical observations; Bishop’s MDN explains why conditional means are inadequate when the target is multimodal; and the supervised GMM paper you cited is a natural historical bridge for using label information to constrain mixture structure instead of learning it purely unsupervised. citeturn4search1turn4search2turn4search3turn27view0turn25view9

## Proposed model and mathematical properties

I recommend replacing the current point-regression first stage with a **measurement-aware supervised mixture density model**. Let `x_i` denote deployment-available features for example `i`: reference sequence, candidate alternative sequence, allele-change encoding, and any covariates that will still exist at deployment time. Let `y_i = \hatβ_i` be the observed eQTL slope and `s_i = se(\hatβ_i)` its standard error. The encoder-head pair outputs a `K`-component conditional mixture:

\[
h_i = f_\phi(x_i), \qquad
\rho_i, \mu_i, \tau_i = g_\psi(h_i),
\]

with mixture weights `ρ_{ik} = softmax(α_i)_k`, means `μ_{ik}`, and positive scales `τ_{ik} = softplus(r_{ik}) + τ_min`.

The latent biological effect is modeled as

\[
p_\theta(\beta_i \mid x_i) = \sum_{k=1}^K \rho_{ik} \, \mathcal{N}(\beta_i; \mu_{ik}, \tau_{ik}^2),
\]

and the observed summary statistic is generated through a measurement model

\[
y_i \mid \beta_i, s_i \sim \mathcal{N}(\beta_i, s_i^2 + \epsilon_s^2).
\]

Because Gaussian convolution is analytic, the marginal likelihood becomes

\[
p_\theta(y_i \mid x_i, s_i)
=
\sum_{k=1}^K
\rho_{ik}
\,
\mathcal{N}(y_i; \mu_{ik}, v_{ik}),
\qquad
v_{ik} = \tau_{ik}^2 + s_i^2 + \epsilon_s^2.
\]

This is the key conceptual change: **standard errors belong in the observation model**, not as raw predictive features that the encoder can overfit. That choice is directly aligned with adaptive-shrinkage and `mash`, which treat effect estimates and standard errors as the core statistical objects. citeturn25view1turn26search0

To make the model useful for conditional allele generation, train it with a directional margin `γ ≥ 0` and define

\[
q_i^{\up} = \Pr_\theta(\beta_i > \gamma \mid x_i)
=
\sum_{k=1}^K \rho_{ik}
\,
\Phi\!\Big(\frac{\mu_{ik}-\gamma}{\sqrt{v_{ik}}}\Big),
\]

\[
q_i^{\down} = \Pr_\theta(\beta_i < -\gamma \mid x_i)
=
\sum_{k=1}^K \rho_{ik}
\,
\Phi\!\Big(\frac{-\gamma-\mu_{ik}}{\sqrt{v_{ik}}}\Big).
\]

Then score each admissible alternative allele `a` by a directional utility

\[
U_\theta^C(a)
=
\big(q_\theta^C(a)+\delta\big)^{\eta_q}
\big(m_\theta^C(a)+\delta\big)^{\eta_m},
\]

where `m_\theta^C(a)` is an optional expected directional magnitude term and `C ∈ {up, down}` is the requested condition. The final allele distribution is

\[
\pi_\theta(a \mid s_{\mathrm{ref}}, C)
=
\frac{\exp(\log U_\theta^C(a)/T)}
{\sum_b \exp(\log U_\theta^C(b)/T)}.
\]

That policy is preferable to a hard sign mask because it stays defined when all three candidate alleles are low-confidence and because it is calibrated by construction around directional probability rather than just point estimates. The MDN and supervised-GMM literature support the mixture structure; the shrinkage literature supports zero-centered regularization because many effects should remain near zero unless data support otherwise. citeturn27view0turn25view9turn25view1turn26search0

The training objective should be

\[
\mathcal{L}
=
\mathcal{L}_{\mathrm{nll}}
+
\lambda_{\mathrm{dir}}\mathcal{L}_{\mathrm{dir}}
+
\lambda_{\mathrm{cal}}\mathcal{L}_{\mathrm{cal}}
+
\lambda_{\mathrm{shr}}\mathcal{L}_{\mathrm{shr}}
+
\lambda_{\mathrm{ord}}\mathcal{L}_{\mathrm{ord}}.
\]

A practical version is:

\[
\mathcal{L}_{\mathrm{nll}}
=
-\frac{1}{\sum_i w_i}
\sum_i
w_i
\log p_\theta(y_i \mid x_i, s_i),
\qquad
w_i = \min\!\Big(w_{\max}, \frac{1}{(s_i^2+\epsilon_w)^\alpha}\Big),
\]

with `α ∈ [0,1]` to temper precision weighting and `w_max` to stop a tiny high-confidence subset from dominating training. Then add a three-way direction loss (`up`, `down`, `ambiguous`) and a calibration term such as Brier score. A shrinkage regularizer can be expressed as

\[
\mathcal{L}_{\mathrm{shr}}
=
\frac{1}{n}
\sum_i
\mathrm{KL}\big(p_\theta(\beta \mid x_i)\,\|\,p_0(\beta)\big),
\]

where `p_0` is a zero-centered scale-mixture prior estimated on the training fold only, in the spirit of adaptive shrinkage and `mash`. citeturn25view1turn26search0

Three short mathematical facts justify this choice.

First, **the old formulation is a special case**. If `K = 1` and the predictive variance is fixed, then the negative log-likelihood reduces to inverse-variance weighted squared error up to constants. So the proposed model is not a radical break; it strictly generalizes the original stage.

Second, **the gradients are easy to inspect**, which is good for debugging. If

\[
r_{ik}
=
\frac{\rho_{ik}\,\mathcal{N}(y_i;\mu_{ik},v_{ik})}
{\sum_j \rho_{ij}\,\mathcal{N}(y_i;\mu_{ij},v_{ij})}
\]

are the component responsibilities, then for the NLL term,

\[
\frac{\partial \mathcal{L}_i}{\partial \alpha_{ik}}
=
w_i(\rho_{ik}-r_{ik}),
\qquad
\frac{\partial \mathcal{L}_i}{\partial \mu_{ik}}
=
w_i r_{ik}\frac{\mu_{ik}-y_i}{v_{ik}}.
\]

Those formulas are operationally useful: if responsibilities are nontrivial but gradients are zero, your graph is broken; if responsibilities stay uniform and gradients stay tiny, the model is stuck in the constant-prediction regime.

Third, **identifiability is defensible**. Classical finite-mixture theory gives identifiability of finite Gaussian mixtures up to label permutation; if you impose ordered component means, then for almost every `x` that label-switching ambiguity is removed. The measurement model preserves the Gaussian family by simply adding known variance to each component. citeturn31search0

## Training protocol, ablations, and artifacts

The best optimizer default here is **AdamW**, with a pure-FP32 constant-LR debug phase followed by a warmup-plus-decay modeling phase. PyTorch’s AdamW implementation is explicitly decoupled from momentum/variance accumulation, and the warmup literature supports small early updates for adaptive optimizers. A good starting point is `lr = 1e-3` for smaller heads and `lr = 3e-4` for larger encoders, with 2–5% warmup and then cosine decay or OneCycle. If you use OneCycle, step it **every batch**, because that is how PyTorch defines the scheduler. citeturn14view8turn10search0turn27view9turn14view9

For regularization and stability, keep these rules hard-coded into the first clean rerun:
- `model.train()` must be called in the training loop.
- if BatchNorm is present and batches are small or highly non-iid, freeze it after warmup or replace it.
- keep Dropout modest during debugging.
- if AMP is on, use `BCEWithLogitsLoss` for binary direction heads, unscale before clipping, and log `GradScaler` scale and skipped steps.
- do not apply aggressive clipping before you know unclipped FP32 training works. PyTorch documents that clipping modifies gradients in place and AMP examples document that clipping should happen only after `scaler.unscale_(optimizer)`. citeturn32view1turn14view1turn14view2turn16view0turn19view2turn14view3

For splits, I recommend keeping **chromosome-aware evaluation as primary** and random splits as diagnostic controls only. That matches DeepSEA-style nonoverlapping chromosome evaluation, the Basenji family’s across-chromosome framing, and later work that still uses cross-chromosome validation for regulatory prediction. Because your draft already notes chromosome-split drift, the right reaction is not to abandon that split but to treat it as the realistic deployment test. citeturn29search4turn7search0turn29search5turn25view8

A practical split recommendation by dataset scale is:

| Dataset size | Recommended protocol |
|---|---|
| small | repeated chromosome-group CV, e.g. 5 folds with 2 val chromosomes and 2 test chromosomes per fold |
| medium | fixed train/val/test chromosome partition plus 3 seeds |
| large | fixed chromosome split plus a distance-thinned robustness test set |

The minimum ablation table you should populate after reruns is:

| model | loss | lr | batch | val_loss | test_rmse | dir_acc |
|---|---:|---:|---:|---:|---:|---:|
| current baseline | original | TBD | TBD | TBD | TBD | TBD |
| fixed baseline | original | TBD | TBD | TBD | TBD | TBD |
| fixed + clipped weights | original | TBD | TBD | TBD | TBD | TBD |
| robust single-component | Huber or `t` NLL | TBD | TBD | TBD | TBD | TBD |
| supervised mixture-aware | MDN/GMM NLL | TBD | TBD | TBD | TBD | TBD |
| mixture + shrinkage | MDN/GMM NLL + KL | TBD | TBD | TBD | TBD | TBD |

The required plots should be: training and validation loss curves, direction-head curves, gradient norms, parameter norms, learning-rate curves, calibration curves for `q_up` and `q_down`, and subgroup metrics by chromosome, substitution type, MAF bin, and effect-size bin.

A compact experiment timeline you can paste into the report is:

```mermaid
gantt
    title Suggested experiment timeline
    dateFormat  YYYY-MM-DD
    section Debugging
    One-batch FP32 overfit              :done, a1, 2026-05-16, 1d
    Parameter/update instrumentation    :active, a2, 2026-05-17, 1d
    Dataloader and target audit         :a3, 2026-05-18, 1d
    section Baselines
    Fixed original baseline             :b1, 2026-05-19, 2d
    Robust single-component baseline    :b2, 2026-05-21, 2d
    section Proposed model
    Supervised mixture-aware model      :c1, 2026-05-23, 3d
    Calibration and shrinkage ablations :c2, 2026-05-26, 2d
    section Reporting
    Curves, tables, and subgroup audit  :d1, 2026-05-28, 2d
```

The new paper-style files are ready here:

- [Download the TeX file](sandbox:/mnt/data/frozen_metrics_eqtl_report.tex)
- [Download the PDF](sandbox:/mnt/data/frozen_metrics_eqtl_report.pdf)

Two limitations remain explicit. I did not inspect your training code directly, so the debugging section is a high-confidence diagnosis plan rather than an executed fault localization. And because your full EDA tables were not supplied inline, the modeling section treats heavy tails, mixture regimes, chromosome drift, and correlated confidence variables as the operative assumptions—consistent with your prompt and draft—but the exact hyperparameters for weight clipping, margin choice, and number of mixture components should still be finalized on the training fold only. fileciteturn0file0