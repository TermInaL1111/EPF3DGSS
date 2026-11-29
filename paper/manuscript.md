# Feed-Forward Gaussian Reconstruction from Events with a Distilled DVLT Backbone

## Abstract

We investigate feed-forward novel-view synthesis from two temporal packets of a single event camera. An event-adapted Déjà View backbone predicts depth and relative source poses. A multiscale octree head aggregates backprojected samples using the sensor intrinsics, then predicts Gaussian attributes for rendering at a supplied query pose. A frozen RGB teacher supervises geometry distillation. We test whether adding source-view grayscale reconstruction during Gaussian-head training improves synthesis under a fixed sampling schedule and budget. Source supervision reduces both LPIPS measures on held-out DSEC and EventScape. It changes PSNR by −0.046 dB on DSEC, +0.016 dB on EventScape, and −0.446 dB on cross-domain MVSEC. On MVSEC, real events improve both LPIPS measures over the zero-event control while scoring lower in PSNR. The joint analysis of perceptual metrics, same-window controls and rendered examples identifies where the model uses event structure and where the recovered scene still lacks fine detail.

## Motivation and related work

Predicting Gaussian appearance from events requires recovering scene attributes that events constrain unevenly. Moving edges generate strong evidence of spatial structure. A locally constant surface can generate few events across a broad range of absolute intensities. RGB multiview transformers offer a training signal for geometry in this setting. The central question is whether their event-adapted features support consistent Gaussian appearance at a new view.

Déjà-Events adapts Déjà View to multiview events through event tokenization, low-rank adaptation of the image and recurrent encoders, sparsity-aware adaptive gates, and alignment of the student's final tokens to the RGB teacher. Its geometric outputs include pose, depth and pointmaps. Our design takes this event geometry backbone as its starting point and extends it with a renderable scene output. [@Demirtas2026D1; @Alessandro2026D12]

REALM aligns events with the RGB model DUNE through progressive spatial masking and input patch dropout. We apply those two training mechanisms to the recurrent DVLT token loss. F³ supplies local features learned to predict events, which enter the event stem and the Gaussian head. EvGGS provides an external feed-forward Gaussian reconstruction baseline with calibrated source cameras. [@Vincenzo2026REALM11; @Wang2024EvGGS2] · [Fast Feature Field](https://doi.org/10.1126/scirobotics.aec8218)

IncEventGS incrementally optimizes Gaussians and camera motion for each sequence. Its Replica image metrics use linear colour alignment with the reference. Its TUM-VIE novel-view examples are qualitative. Our MVSEC comparison directly scores the grayscale renders and supplies a requested query transform. [@Huang2025IncEventGS3]

## Method

**Event tokenization.** Each source packet contributes signed polarity to five linearly interpolated temporal bins. The stem normalizes the bins separately, sums their positive, absolute and negative responses, normalizes each channel by its maximum, and applies a learned affine transform. A projection of the frozen F³ feature field adds an event-specific residual. The resulting three-channel tensor enters the student's DINOv2 patch encoder at 224 × 168 pixels. The spatial token grid has 16 × 12 positions per view.

**Multiview geometry.** We initialize the student from the released DVLT weights, including the geometry decoders. We add rank-16 updates to the query/key/value projections of all twelve DINOv2 blocks and to the frame and global attention branches of the shared recurrent block. Each branch adapts its step gate and applies trainable patchwise corrections to the attention and MLP residuals based on event density and step embeddings. Camera and register tokens retain the step-dependent gate. The recurrent block refines the tokens for all input views. We decode depth and world rays and use DVLT's ray fitting procedure to recover source intrinsics and camera transforms. All Gaussian centers are expressed in the first source camera frame.

**Distillation.** A frozen teacher processes aligned RGB views. For each training clip the teacher and student share a recurrence count sampled from a Beta(2,1) distribution mapped to 8–16 steps. We train with 2–18 views and match final tokens using cosine distance and teacher-magnitude-weighted absolute error. The REALM-inspired curriculum applies a spatial activity mask to the token loss and later enables input patch dropout. Camera and register tokens remain in the loss. We map the REALM milestones onto the relative progress of the full DSEC run. Geometry evaluation uses 16 refinement steps and events alone.

**Gaussian readout.** The multi-scene renderer freezes the EventScape-distilled DVLT backbone. It backprojects predicted depth with known sensor intrinsics and a scale fitted on training data. The source poses fitted from event-predicted rays transform those points into the first source camera frame. The head taps recurrent steps 4, 8, 12, and 16, projects each 768-channel token grid to 24 channels, and fuses the grids from coarse to fine with convolutional refinement. It combines the resulting feature map with local F³ features and event voxels.

We group the backprojected samples at cell widths of 0.20, 0.10, and 0.05 m. The octree splits cells according to the maximum per-view point count and retains the selected leaves across all three levels. Each retained leaf contributes one anisotropic Gaussian. The center is the depth-confidence-weighted mean of its samples. An MLP reads the average leaf features and predicts scales, rotation, opacity, and a grayscale residual. In the pixel-colour variant used for the paired runs, a convolutional branch first predicts a grayscale value for each source pixel. The average of those values within the leaf provides the Gaussian base colour. [Camera ablation](../results/gaussian_camera_components.json) · [Head implementation](../voxel_gaussians.py)

**Training-only appearance distillation.** We test a frozen DVLT image encoder as a source-view appearance teacher. At each of the two source times, we render the same Gaussian scene at the reference image camera and resize the rendering and corresponding RGB frame to 224 × 168. We replicate rendered grayscale across three channels before encoding. The teacher loss averages one minus cosine similarity over the two views and their corresponding patch tokens. We add it with weight 0.1 to the baseline objective, which includes the target photometric loss and the mean source-view photometric loss with weight 0.5. Gradients flow through the rendered patch features to the Gaussian head. Reconstruction at test time uses the distilled event model, sensor intrinsics and predicted source poses.

## Experimental protocol

The DSEC distillation comparison uses 34 training sequences and 22,522 clip starts per arm. The two arms use the same sample order and recurrence and masking schedules. EventScape compares direct distillation, SAAG, and SAAG + REALM at 20,000 steps. Geometry results report aligned depth, pointmaps, and pose, with the original decoder scale reported separately for the DSEC monocular evaluation. [Geometry evidence](../results/monocular_geometry_final.json)

For the current rendering comparison, the two heads start from the same mixed DSEC and EventScape checkpoint. Both see the same training windows and use sensor intrinsics and event-predicted source poses. One optimizes the target rendering alone. The second adds the mean reconstruction loss of the two source views with weight 0.5. Source grayscale is a training label. Inference uses event inputs. We evaluate DSEC and EventScape using the same temporal sampling as training and evaluate MVSEC separately with the shared baseline windows. We compare against EvGGS using calibrated source poses for both methods on the same target frames and grayscale image grid. The primary EPF scores use predicted source poses. [Training protocol](../md/next_goal.md) · [EvGGS protocol](../md/evggs_baseline.md)

The integration experiment uses the first twelve training objects and six validation objects listed in the EV3DS split. For each object we sample eight triplets with four-frame spacing between sources and a midpoint target. We warm up the event adapters with token distillation, then jointly optimize distillation and foreground and full-frame rendering losses. During training and evaluation a reference query transform specifies the requested viewpoint. It never enters the reconstruction network. Reference foreground masks are used only in the loss and evaluation. We keep all 48 validation windows, including the previously identified anomalous Arms camera record.

The controls include empty event inputs and a matched event pair. We report image PSNR and foreground PSNR separately. Fixed source spacing and largely uniform synthetic backgrounds can otherwise conceal pose and appearance failures. The previously completed convolutional experiments, including their real-flight and EvGGS comparisons, concern a different student. Their numbers are recorded separately. [Convolutional pilot](convolutional_pilot.md)

## Held-out novel-view rendering

The paired 12,000-step runs use the same 4,034 training windows in the same order. They differ by the addition of two source-view grayscale rendering losses. We score 21 DSEC windows from one held-out sequence and 463 EventScape windows from Town05. Ground-truth target images provide scoring references. Query transforms specify the requested views, while the scene is reconstructed using events and predicted relative source poses.

| Test set | Training supervision | PSNR (dB) ↑ | SSIM ↑ | LPIPS-VGG ↓ | LPIPS-Alex ↓ | Zero-event PSNR (dB) |
|---|---|---:|---:|---:|---:|---:|
| DSEC | Target | 18.432 | 0.7292 | 0.6406 | 0.5849 | 10.295 |
| DSEC | Target and sources | 18.385 | 0.7295 | 0.6359 | 0.5784 | 10.631 |
| EventScape | Target | 18.098 | 0.6046 | 0.5758 | 0.5363 | 11.263 |
| EventScape | Target and sources | 18.114 | 0.6057 | 0.5692 | 0.5223 | 11.928 |
| MVSEC | Target | 13.687 | 0.3219 | 0.7131 | 0.7397 | 14.990 |
| MVSEC | Target and sources | 13.240 | 0.3138 | 0.7129 | 0.7395 | 14.997 |

Adding source-view losses changes mean PSNR by −0.046 dB on DSEC and +0.016 dB on EventScape. The two LPIPS scores decrease on both sets. With source-view supervision, real events score 7.75 dB above zero inputs on DSEC and 6.19 dB above zero inputs on EventScape. On 72 cross-domain MVSEC windows, adding source-view supervision reduces PSNR from 13.687 to 13.240 dB. The latter falls 1.76 dB below its zero-event control, although both LPIPS scores improve over the zero-event control. In the largest displacement terciles, the PSNR change is −0.007 dB on DSEC, +0.018 dB on EventScape, and −0.516 dB on MVSEC. [Paired window and displacement results](../results/source_view_supervision/comparison.json)

With calibrated source poses and the same query projection, EvGGS scores 12.471 dB on MVSEC. The target-only and source-supervised EPF models score 13.702 and 13.259 dB. Both EPF models have higher SSIM and worse LPIPS with VGG and AlexNet. EvGGS uses official weights trained on EV3DS, while the EPF Gaussian head is trained on DSEC and EventScape. [Official-weight MVSEC rerun](../results/source_view_supervision/evggs_mvsec_aligned.json)

We resample the 116 Town05 scenes as clusters and recompute window-weighted differences. The 95% bootstrap interval for EventScape PSNR is +0.002 to +0.030 dB. All 116 scenes show a decrease in both LPIPS scores. MVSEC shows a PSNR decrease on each of the three flights, from 0.394 to 0.522 dB. These intervals describe variation across test scenes for a single paired training run. DSEC contributes one held-out sequence and MVSEC contributes three flights, so we report descriptive sequence results for those datasets. [Per-scene differences and intervals](../results/source_view_supervision/comparison.json)

For the source-supervised model on MVSEC, real events improve PSNR in 15 of 72 windows, LPIPS-VGG in 65, and LPIPS-Alex in 55. Replacing predicted source poses with calibrated poses in both input conditions changes the real-minus-zero PSNR gap from −1.756 to −1.746 dB. Copying the first source grayscale image yields 24.399 dB on the same windows, whose median target translation is 2.58 cm. This copy control measures image similarity over the chosen time intervals and uses grayscale unavailable to the event-only reconstruction. [MVSEC window scores](../results/source_view_supervision/source_12000/mvsec.json)

![Example renders on DSEC, EventScape, and MVSEC. Each row shows the same target view for the two training conditions and the source-supervised model's zero-event control.](source_view_comparison.png)

### Evaluation coverage

DSEC and EventScape use disjoint sequence IDs across the camera train, validation, and test splits. The RGB-D camera quality check retains 21 of 24 DSEC test candidates and 463 of 464 EventScape candidates. The rendering metrics therefore describe the accepted camera windows. Each 50-frame DSEC span has four correlated targets. Its seven sequences come from two drive recordings, and six previously served as validation data. We report descriptive means for this set and the strict Thun holdout. The paired continuations share seed 11. The Town05 scene bootstrap quantifies evaluation-scene variation conditional on that training run. [Split and window audit](../results/nvs_protocol_audit.json)

### RGB appearance supervision on held-out views

The frozen encoder takes the RGB frame paired with each source event packet to compute its feature target. We compare this target with features of the grayscale image rendered at the corresponding RGB camera. Event packets enter the event student. Adding the training loss at the same 12,000-step budget changes PSNR by −0.062 dB on DSEC, +0.013 dB on EventScape, and −0.130 dB on MVSEC. LPIPS-Alex improves by 2.58%, 5.01%, and 1.27%, respectively. The teacher-supervised MVSEC model scores 13.111 dB with real events and 15.155 dB with zero events. [Paired metrics and window groups](../results/source_view_supervision/rgb_teacher_comparison.json)

| Test set | PSNR (dB) ↑ | SSIM ↑ | LPIPS-VGG ↓ | LPIPS-Alex ↓ |
|---|---:|---:|---:|---:|
| DSEC | 18.323 | 0.7287 | 0.6284 | 0.5635 |
| EventScape | 18.126 | 0.6057 | 0.5588 | 0.4961 |
| MVSEC | 13.111 | 0.3125 | 0.7090 | 0.7301 |

These are real-event scores with predicted source poses. In the largest-displacement tercile of each domain, adding the appearance loss changes PSNR by −0.038, +0.006, and −0.116 dB, respectively. Neither training intervention reaches 19 dB on the held-out sets. [Paired per-window results](../results/source_view_supervision/rgb_teacher_comparison.json)

![Held-out comparison of source-view supervision and additional RGB appearance supervision. The last column shows the latter model with zero events.](rgb_teacher_comparison.png)

### Effect by target displacement

The groups are within-dataset terciles of the first-source-to-target translation. Both contrasts use the same windows, and both columns give the change from the respective preceding training condition. The MVSEC frame spacing and motion are smaller than those of the other two sets. [Source-view contrast](../results/source_view_supervision/comparison.json) · [Appearance contrast](../results/source_view_supervision/rgb_teacher_comparison.json)

| Test set | Tercile | Windows | Translation (m) | Source loss Δ (dB) | RGB appearance Δ (dB) |
|---|---|---:|---:|---:|---:|
| DSEC | Short | 7 | 1.011–1.220 | -0.140 | -0.101 |
| DSEC | Medium | 7 | 1.281–1.355 | +0.009 | -0.049 |
| DSEC | Long | 7 | 1.362–1.451 | -0.007 | -0.038 |
| EventScape | Short | 155 | 0.042–0.553 | +0.026 | +0.024 |
| EventScape | Medium | 154 | 0.554–0.765 | +0.004 | +0.007 |
| EventScape | Long | 154 | 0.765–1.886 | +0.018 | +0.006 |
| MVSEC | Short | 24 | 0.0000–0.0170 | -0.472 | -0.135 |
| MVSEC | Medium | 24 | 0.0171–0.0342 | -0.352 | -0.137 |
| MVSEC | Long | 24 | 0.0344–0.1137 | -0.516 | -0.116 |

## External novel-view baselines on DSEC and EventScape

EA3D reports two-view novel-view synthesis on seven static DSEC sequences. The rows below are from its Table 2. E-NeRF and Event3DGS optimize each test scene with sparse image supervision. The evaluation protocol in Section 4.1 describes simulating aligned events for these optimization-based baselines, and Appendix B.1 specifies a 50-frame range for the two-view DSEC setting. EA3D uses RGB and events at inference. Our experiment uses a single held-out DSEC sequence, an event-only input, and grayscale targets. The reported scores describe each paper's evaluation protocol. [@Yu2026EA3D13]

| DSEC method (published) | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| E-NeRF | 15.52 | 0.622 | 0.503 |
| Event3DGS | 14.63 | 0.605 | 0.518 |
| ViewCrafter | 18.71 | 0.684 | 0.279 |
| NVS-Solver | 18.68 | 0.689 | 0.283 |
| EA3D | 24.89 | 0.792 | 0.211 |

For a paired comparison, we rerun EvGGS with its official EV3DS checkpoint and reevaluate EPF with its 12,000-step RGB appearance checkpoint. Both methods receive the same two source timestamps, calibration, offline RGB-D source poses, and target camera with aligned raster pixel centers. The metrics use the full grayscale frame, scored at 640 × 480 on DSEC and 512 × 256 on EventScape. We report 21 windows from DSEC and 463 windows across 116 EventScape Town05 scenes. [Evaluation protocol](../md/evggs_baseline.md) · [Per-window results](../results/external_nvs/pixel_center_comparison.json)

| Held-out set | Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS-VGG ↓ | LPIPS-Alex ↓ |
|---|---|---:|---:|---:|---:|
| DSEC (21 windows) | EvGGS official checkpoint, zero-shot | 7.266 | 0.0144 | 0.6695 | 0.7687 |
| | EPF, RGB appearance supervision | 18.385 | 0.7307 | 0.6253 | 0.5585 |
| EventScape (463 windows) | EvGGS official checkpoint, zero-shot | 8.087 | 0.0485 | 0.7234 | 0.9068 |
| | EPF, RGB appearance supervision | 18.159 | 0.6107 | 0.5553 | 0.4904 |

EvGGS retains the official 0.8 m depth cap and transfers from EV3DS. EPF is trained on DSEC and EventScape training splits, so the comparison measures the performance of these checkpoints under shared camera and scoring conditions. An external baseline trained on the same DSEC and EventScape data remains to be evaluated.

![First paired held-out window from each dataset. EvGGS and EPF use the same reference source cameras and target image.](dsec_eventscape_evggs_aligned.png)

### Two source views separated by 50 frames on DSEC

We evaluate the frozen EPF checkpoint at the 50-frame input spacing specified in EA3D Appendix B.1. Seven sequences excluded from Gaussian-head training provide 21 disjoint spans. Six sequences previously served as validation data. Each span uses source indices 0 and 50 and target indices 10, 25, 40, and 60. The median source-camera displacement is 16.51 m. KISS-ICP applied to the DSEC LiDAR recordings supplies the reference trajectory. EPF uses two 50 ms real event packets, and we score the full grayscale target at 640 × 480. The exact EA3D evaluation frame list was unavailable, so we report the results for the declared DSEC protocol. [@Yu2026EA3D13] · [Paired window results](../results/dsec_wide_nvs/comparison.json)

| Method, 84 target views | PSNR (dB) ↑ | SSIM ↑ | LPIPS-VGG ↓ | LPIPS-Alex ↓ |
|---|---:|---:|---:|---:|
| EPF, predicted source poses | 14.345 | 0.6148 | 0.6826 | 0.7511 |
| EPF, reference source poses | 14.833 | 0.6243 | 0.6787 | 0.7352 |
| EPF, zero events | 8.974 | 0.2792 | 0.6876 | 0.8346 |
| EvGGS official, reference source poses | 7.492 | 0.0137 | 0.6894 | 0.8420 |

The reference source poses improve EPF PSNR by 0.49 dB overall and by 1.86 dB on the extrapolated targets. The E-NeRF and Event3DGS values in the published DSEC table retain their original optimization and input protocols.

![First DSEC evaluation span with 50 frames between the sources. The same target image is scored for all four local conditions.](dsec_wide_nvs.png)

## Held-out monocular geometry

We evaluate five checkpoints on the same 207 nonoverlapping 18-frame clips from seven held-out DSEC sequences. The depth reference comes from rectified event-camera disparity with a 50 m cap. We align depth by one median scale per window and align camera trajectories and pointmaps with Sim(3). KISS-ICP trajectories from the two source LiDAR drives provide pseudo-ground-truth camera poses. Every clip had synchronized reference poses. The published Déjà-Events protocol uses a different validation split and LiDAR odometry reference.

| Training domain and adaptation | Depth AbsRel ↓ | δ1 ↑ | Pointmap AbsRel ↓ | ATE (m) ↓ | AUC@20° ↑ |
|---|---:|---:|---:|---:|---:|
| EventScape, direct distillation | 0.1855 | 0.7680 | 0.1958 | 0.1592 | 0.8108 |
| EventScape, SAAG | 0.1816 | 0.7723 | 0.1928 | 0.1194 | 0.8122 |
| EventScape, SAAG + REALM | 0.1725 | 0.7685 | 0.1882 | 0.1723 | 0.8272 |
| DSEC, without F³ | 0.1426 | 0.8215 | 0.1640 | 0.1231 | 0.8449 |
| DSEC, with F³ | 0.1425 | 0.8227 | 0.1625 | 0.1341 | 0.8538 |

Compared with direct distillation, SAAG + REALM reduces DSEC scale-aligned depth error by 7.00% and pointmap error by 3.89%, while ATE rises by 8.19%. Without scale alignment, all five depth AbsRel values exceed 0.90 under the raw decoder scale. On 948 EventScape clips with checked RGB-D pose references, SAAG alone changes the pointmap error by less than 0.01% and lowers ATE by 0.10%. These results qualify the geometry gains separately from rendering quality. [Evaluation evidence](../results/monocular_geometry_final.json)

On EventScape Town05, the combined adaptation changes depth AbsRel from 0.1742 to 0.1718 and δ1 from 0.7777 to 0.7705 across 1,368 windows. In the 948-window subset with checked pose references, pointmap AbsRel changes from 0.4219 to 0.4230. On 146 MVSEC outdoor night1 windows, day1 adaptation reduces depth AbsRel from 0.3946 to 0.3482 and ATE from 0.3594 to 0.2479 m. The same adaptation reduces AUC@20° from 0.6628 to 0.6319. The reproduced MVSEC numbers describe night1. [EventScape and MVSEC evaluation evidence](../results/nov28_completed.json)

## Discussion and conclusion

Training-time source-view supervision yields small changes in DSEC and EventScape PSNR. The appearance loss reduces both LPIPS measures on each evaluated domain, with the largest relative AlexNet LPIPS change on EventScape. Both interventions reduce MVSEC PSNR. The MVSEC zero-event and source-copy controls show why an image-level gain on these small-motion windows must be interpreted alongside the event conditioning and the target displacement.

The 50-frame DSEC experiment increases the input spacing and tests extrapolation beyond the later source. The 1.86 dB benefit from supplying reference poses on the extrapolation targets locates some of the error in source pose estimation. The reference-pose result still averages 14.83 dB across all target offsets. These measurements concern two drive recordings and a grayscale rendering protocol. The EventScape and DSEC EvGGS comparison uses an EV3DS-trained checkpoint, and the literature table uses the datasets, inputs and metrics of its own evaluation. These comparisons support a scoped assessment of the rendering pipeline. They leave a same-training-domain external comparison and variation across training seeds open.

## Appendix. EV3DS and early-stage diagnostics

### EvGGS under its native EV3DS protocol

We evaluate the official EvGGS checkpoint on native EV3DS windows with the background-masked grayscale target. The table also scores the same renders against unmasked grayscale. The native validation and test sets exclude windows that wrap from the end of an event sequence to its start.

| Split | Windows | Masked PSNR (dB) | Masked SSIM | Masked LPIPS-VGG | Unmasked PSNR (dB) |
|---|---:|---:|---:|---:|---:|
| Validation | 3,366 | 29.310 | 0.9560 | 0.0568 | 11.623 |
| Test | 3,168 | 27.745 | 0.9428 | 0.0665 | 11.670 |

On validation, changing the target background changes mean PSNR by 17.687 dB for the same renders. The unmodified upstream evaluation protocol, with all 3,417 validation windows, yields 29.294 dB against the masked target. [EV3DS protocol and run records](../md/evggs_baseline.md)

### EPF integration experiment

After 32 distillation updates and 64 joint updates, the masked student reaches 11.67 dB full-image PSNR and 12.19 dB foreground PSNR across 48 held-out windows. With both event inputs zeroed the same weights yield 12.31 and 12.95 dB. Disabling masking during training yields 11.78 and 12.29 dB on matched events. This single-seed experiment shows no reconstruction gain from masking. The matched-versus-empty result also leaves unresolved whether the student recovers useful event-conditioned geometry. Gaussian count measures output capacity only.

On 72 zero-shot MVSEC windows sampled equally from three indoor flights, matched events yield 13.41 dB and 2.43 degrees mean relative rotation error. Empty inputs yield 13.09 dB and 1.88 degrees. Both protocols use grayscale rendering. These results motivate checking the teacher and student geometry on the same windows and isolating the effect of token distillation before attributing a reconstruction benefit to RGB priors.

### Where does geometry transfer fail?

We run the frozen RGB teacher and the masked event student on the same 48 held-out source pairs. We fit cameras from the decoded rays using the same random seed and measure rotation relative to the first view. For each of 96 source images we measure Spearman correlation between the decoded depth and the nearest-neighbor-resized reference depth over valid foreground pixels. This tests depth ordering before Gaussian readout and is invariant to a global scale factor.

| Training and input | Mean foreground depth rank correlation ↑ | Mean relative rotation error ↓ | Foreground rendering PSNR ↑ |
|---|---:|---:|---:|
| Frozen teacher, RGB | 0.819 | 6.05° | — |
| Masked token distillation, events | 0.237 | 9.65° | 12.19 dB |
| Masked token and decoded geometry distillation, events | 0.148 | 9.84° | 12.16 dB |

The third row adds mean absolute errors on teacher log-depth and six ray channels, averaged within each 14 × 14 patch, with unit weight for each term. The matched experiment keeps initialization, training windows, schedule and event-only inference fixed. The teacher recovers substantial foreground depth ordering on these objects. The additional supervision does not improve held-out foreground rendering or relative rotation at this training budget. Its empty-input foreground score is 12.83 dB. The apparent gap between teacher and student concerns these six held-out synthetic objects and this single training seed.

![Mean foreground depth rank correlation by held-out object, averaged over sixteen source views per object.](geometry_transfer.png)

### Temporal pairing audit

Each training item pairs source PNGs at indices i and i + 4 with two NPY packets carrying the same scene and indices. We tested both source indices for all 12 training and 17 validation objects, totaling 464 packets. For each packet, we accumulated signed polarities per pixel and computed cosine similarity against log-grayscale differences for three candidate RGB intervals ending at i − 1, i, and i + 1. The mean similarities were 0.184, 0.782, and 0.146. The nominal interval had the highest similarity for 463 packets. The exception, Towel frame 43, favored the following interval and was retained in training.

The RGB video frame at each index also had the smallest mean pixel error against the corresponding scene PNG among the three candidates in all 464 cases. Repeating the event check on the independent H5 stream using the video rate and timestamp-defined intervals selected the nominal interval in all 464 cases. This audit supports visual alignment at the frame level. It does not establish a common physical clock for the H5 and NPY streams or subframe timestamp accuracy.

### Equal-budget distillation comparison

We train two students for 384 joint updates on the same 12 objects with identical initialization, sampled windows, 25% event-token masking and rendering supervision throughout. Both start from pretrained DVLT. One additionally receives RGB teacher token alignment with unit weight. We evaluate all 17 validation objects (136 windows). The shuffled condition replaces the entire source pair with events from the next validation object at the same frame indices.

| Training | Matched foreground PSNR | Shuffled foreground PSNR | Empty foreground PSNR | Matched full PSNR |
|---|---:|---:|---:|---:|
| RGB token distillation | 13.03 | 13.06 | 13.00 | 12.19 |
| Rendering supervision only | 13.88 | 13.76 | 13.40 | 21.09 |

The distilled student changes matched foreground PSNR by -0.84 dB on average, with positive differences on 4 of 17 objects. This comparison isolates the additional paired RGB token loss under one training schedule and one seed. It leaves the benefit of DVLT pretraining itself unmeasured. The figure shows center-target foreground crops for the first triplet of each of the first six validation objects in split order.

![Target and event-conditioned reconstructions after 384 updates. The final two columns use the distilled checkpoint with cross-object and empty inputs.](event_conditioning.png)

### Strength and location of token supervision

Using the same 384-update schedule, we reduce the token loss coefficient to 0.05. One variant weights spatial tokens uniformly. A second mixes equal parts uniform weight and normalized square-root event activity on the patch grid. Camera and register tokens retain unit weight. We apply the same weighting to the masked-token term.

| Token supervision | Matched | Cross-object | Empty |
|---|---:|---:|---:|
| Weak, uniform | 13.54 | 13.41 | 13.76 |
| Weak, event-weighted | 13.59 | 13.60 | 13.73 |

Entries are mean foreground PSNR in dB over 136 validation windows. Reducing the coefficient recovers part of the gap to the rendering-only student (13.88 dB). Event weighting changes matched foreground PSNR by 0.05 dB, and both variants score higher with empty inputs than with matched ones. These single-seed results provide little evidence that spatial weighting helps recover scene-specific appearance.

### Separating appearance and geometry errors

We render the weak, uniformly distilled student under controlled substitutions on the same 136 windows. Source-gray substitution assigns the true grayscale at each source pixel to its corresponding Gaussian. Camera substitution backprojects student depths using reference intrinsics and source transforms. Full reference geometry uses calibrated cameras, reference foreground depth, isotropic pixel-sized Gaussians and unit opacity. Background pixels use a far plane at 10 scene units.

| Inputs substituted for diagnosis | Foreground PSNR (dB) | Foreground intensity correlation |
|---|---:|---:|
| Event student as trained | 13.54 | 0.116 |
| Source gray | 13.55 | 0.024 |
| Source cameras | 13.51 | 0.060 |
| Source cameras and gray | 13.85 | 0.093 |
| Full reference geometry | 13.38 | 0.231 |
| Full reference geometry and gray | 23.53 | 0.925 |

With predicted geometry, even true source intensities transfer poorly to the target. With reference geometry, the student’s predicted intensities also miss much of the foreground texture. Simultaneously replacing geometry and appearance raises foreground PSNR by 9.98 dB. The last row measures what this renderer can recover with privileged inputs and a chosen background model. Only the first row measures event-only reconstruction.

## References
