# Model implementation

References follow Wang et al., PIFRNet, IEEE JSTARS 2025, DOI 10.1109/JSTARS.2025.3582927. This file distinguishes the supplied article's method from configuration choices required to make its equations and diagrams executable.

| Paper location | Code | Implementation |
| --- | --- | --- |
| Fig. 3 dual encoder | `LocalEncoder`, `GlobalEncoder` | Five local/global feature scales and additive fusion |
| Fig. 3(a), Eqs. 1-7 | `SCAM` | Axis aggregation, projection, BN/Swish and sigmoid of summed coordinate logits |
| Fig. 3(b), Algorithm 1, Eqs. 8-13 | `PSSAM` | Full pair-dependent Q/K/V position vectors and exact global attention |
| Fig. 3(c), Eqs. 14-20 | `MSAM` | Nonoverlapping query groups with 4x4 and 2x2 key/value extraction |
| Fig. 3(d), Eqs. 21-22 | `FRM` | Content kernel prediction, pixel shuffle, kernel softmax and neighborhood reassembly |
| Eqs. 23-25 | `SaliencyLoss` | Mean of five BCE + soft IoU terms |

## Hybrid encoder and routing

The local branch uses TorchVision ResNet-101: the stem at stride 2 and four residual stages at strides 4/8/16/32. The global branch uses timm's PVTv2 implementation. Since standard PVTv2 has four stages while the article labels five global stages, this release supplies a trainable stride-2 shallow convolution and the four PVTv2 feature outputs. PVTv2-B2 is the default variant; the article does not name a variant.

Local/global features are projected to a common width and added at matching resolutions. Additional two-stage skip additions carry shallow fused information to deeper fused stages. The deepest fused feature supplies resized positional context to all four SCAM branches. Figure 3 is followed for alternating attention: PSSAM at strides 16 and 4; MSAM at strides 8 and 2. A top-down feature path connects them. Four auxiliary saliency heads produce P2-P5; their resized sigmoid maps guide the final FRM together with the shallow SCAM and decoded features to produce P1.

The prose describes a cascade while Algorithm 2 lists both attention modules for each Si. The detailed skip edges, prediction-guidance fusion and exact tensor widths are not fully indexed. The routing above makes these choices explicit rather than treating all descriptions as a uniquely specified graph. Prediction maps are used as learned guidance; synthetic ground truth is never fed into prediction-time feature reconstruction.

New decoder convolutions use GroupNorm and SiLU. SCAM uses the paper's BatchNorm and Swish/SiLU. ResNet batch statistics remain frozen during training while its affine parameters remain trainable. These normalization choices are exposed implementation behavior, not training settings recovered from the article.

## SCAM

The article's 1x1 axis convolutions are accompanied by reduced spatial shapes CxHx1 and Cx1xW. A 1x1 convolution alone cannot produce these shapes, so width/height mean aggregation is performed before the respective 1x1 projections. The two branches are independent. Their channel-restored outputs are added with spatial broadcasting, passed through sigmoid and multiplied with the input feature. They are not multiplied as two independent coordinate gates. The default reduction is 16 with a minimum hidden width of eight.

## Exact PSSAM

Coordinates use the Manhattan index `E(n,m)=min(abs(hn-hm)+abs(wn-wm), T)`. The threshold follows the printed expression literally as `T=round(W+H/5)`. Three learned tables contain Q/K/V relative vectors. The linear transformations in Eq. 11 are applied to both feature and relative vectors, with projection bias added once to the feature term.

For each pair, let qn, km and vm denote projected features, and rq[d], rk[d], rv[d] the projected relative vectors. The attention logit is calculated exactly as:

```text
(qn + rq[d]) dot (km + rk[d])
= qn dot km + qn dot rk[d] + rq[d] dot km + rq[d] dot rk[d]
```

Attention weights are normalized across all key positions, scaled by the square root of the per-head dimension. Values are aggregated as the ordinary weighted value sum plus the weighted relative-value sum. Relative mass is accumulated by distance bucket using scatter-add. This avoids an NxNxC feature tensor without dropping any query/key interaction. Query chunking and optional activation checkpointing bound intermediate memory. They do not change the global neighborhood. A direct six-pixel pairwise test compares both outputs and parameter/input gradients in float64.

The learnable tables have a fixed configurable capacity (default 256). Inputs requiring a larger relative index raise an explicit error rather than creating parameters after optimizer construction. The default 256x256 model input is within capacity. Head count four, table capacity, chunk size and checkpointing are release choices.

## MSAM

Spatial and aligned top-down guidance features are added. A depthwise 3x3 convolution provides an additive spatial position encoder; the article does not define FSA's exact implementation. Features are partitioned into nonoverlapping windows of size eight by default. The compact configuration uses four. Odd spatial sizes are padded and cropped, and fully padded key patches are masked.

Each high-resolution query sequence is split into two channel halves. One attends to key/value tokens extracted with a 4x4 stride-4 convolution; the other attends to tokens from a 2x2 stride-2 convolution. The two half-width results are concatenated and projected, retaining C channels. This resolves the ambiguous `Concat(L1+L2)` notation in Eq. 17 by following the stated output width and the figure's concatenation operation. The scale kernels and strides are literal, rather than replacing multiscale attention with resized ordinary convolutions.

## FRM

A 1x1 convolution compresses channels to `max(8,C/4)`. A kxk content encoder predicts sigma-squared times k-squared channels. Pixel shuffle moves the sigma-squared subpixel groups into spatial dimensions; softmax over k-squared neighborhoods supplies normalized reconstruction weights. Every channel at an output position shares those weights.

Unfolded input neighborhoods are combined directly with the predicted kernels. The implementation does not expand a full channel-by-neighborhood tensor to the upsampled grid. An einsum reconstructs the output in subpixel order. Border neighborhoods use zero padding. The default is k=5 and sigma=2; the compact configuration uses k=3. For odd feature sizes, excess final rows/columns are cropped to the requested skip/input size. Direct weighted-neighborhood tests cover both kernels.

The enabled FRM path contains no bilinear fallback. Disabling `use_frm` explicitly selects bilinear upsampling for ablation. Spatial alignment inside encoder fusion and auxiliary logit resizing still uses interpolation as documented; this is separate from FRM reconstruction.

## Supervision and training choices

P1-P5 are all resized to the ground-truth dimensions. Each loss is pixel-mean BCE-with-logits plus per-image soft IoU, and the five losses are averaged. The first term printed in Eq. 23 appears as `P log G`; standard BCE uses `G log P`. The code implements standard numerically stable BCE, consistent with the surrounding description, rather than evaluating log(0) on binary ground truth. IoU uses epsilon 1e-6 for empty-mask stability.

Training inputs are 256x256, the schedule is 95 epochs, batch size 16 and initial learning rate 1e-5. Adam follows the implementation paragraph. SGD with momentum 0.9 is separately configured to follow Algorithm 2. Weight decay 0.05 comes from Algorithm 2. Polynomial power 0.9, gradient clipping, optional ImageNet initialization and the choice of checkpoint by validation loss are explicit release settings.

The data loader supplies the original and three independently augmented views. Rotation angles are sampled from [-30,30] degrees, color enhancement factors from [0.75,1.25], and additive Gaussian noise has standard deviation 0.03 on [0,1] images. The paper does not give these magnitudes. Masks use nearest-neighbor geometry and are unchanged by the color/noise views.

Algorithm 2 mentions using the test set to choose weights. This release requires a separate validation manifest and rejects train/validation overlap. Official test data should remain separate for final reporting. Resume preserves optimizer and random states at complete epoch boundaries and verifies manifest hashes/configuration consistency.

## Evaluation and scope

PySODMetrics 1.7.1 supplies S-measure, F-measure with beta-squared=0.3, E-measure, MAE and threshold curves. Both raw-probability MAE and the standard uint8/min-max evaluation protocol are made explicit. Maximum curves are taken after averaging over images. Original-size ground truth is used after restoring predictions. E-measure's reference N-1 denominator can produce a small value above one; no manual clipping is applied.

This code was written against the supplied article. Original training sources, encoder variant identifiers, data split files and real-data model weights were not provided with this task. The recorded software checks establish functioning modules and interfaces, not source-level identity with an archival implementation or reproduction of the article's benchmark tables.
