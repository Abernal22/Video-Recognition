Establishing a Real-Video Baseline for Evaluating Synthetic Data in Video Action Recognition (syn2real_DG)Author: Alexander BernalAffiliation: Department of Electrical and Computer Engineering, The University of New MexicoThis repository contains my end-to-end codebase, multimodal preprocessing pipeline, and source-only evaluation framework for investigating how synthetic training data generalizes to real-world human activity recognition. My central objective is to establish a consistent, reproducible real-video baseline across Sims4Action (synthetic source) and two real target benchmarks—Toyota Smarthome and ETRI-Activity3D—so that improvements from multimodal learning, novel domain generation (MMGen), and unsupervised modality selection (ModSelect) can be measured rigorously without target-domain leakage.Framework OverviewI organize my codebase around two complementary modules built on top of a unified real-video evaluation protocol:1. Multimodal Domain Generation (L2A-OT/ — MMGen Module)Trains strictly on synthetic Sims4Action recordings across 10 shared activities of daily living (ADLs)Synthesizes novel visual appearances across source modalities using optimal-transport (Sinkhorn) novelty and diversity objectives paired with semantic preservation and $\ell_1$ cycle consistencyEvaluates transfer performance on real Toyota Smarthome (7 held-out test subjects) and ETRI-Activity3D (full inter-dataset test split)2. Unsupervised Modality Selection (utils/modselect_analysis/ — ModSelect Module)Trains unimodal action classifiers across five representations: RGB, Pose Heatmaps, Skeleton Limbs, Optical Flow, and 80-D YOLO object-context vectorsComputes class-wise prediction correlation ($\rho$) and linear mean-embedding discrepancy ($MMD$) without target labels, applying Winsorized-mean thresholds ($\lambda = 0.2$) to filter out domain-fragile modalitiesEvaluates multi-modality combinations via late-fusion aggregation (Borda Count, Sum, and Squared Sum)Installationgit clone <your-repo-url>
cd syn2real_DG
pip install torch torchvision numpy pandas tqdm tensorboard opencv-python pillow
Requirements:Python 3.8+PyTorch $\ge$ 1.7numpy, pandas, tensorboard, tqdmopencv-python, pillow (for video frame extraction and processing)dcor (optional, for energy-distance discrepancy analysis)Dataset StructureMy data loaders expect each extracted modality directory to follow a uniform action-and-video hierarchy aligned to the 10 shared activity labels:dataset_root/
├── <Action>/
│   └── <video_id>/
│       ├── heatmaps.avi
│       ├── limbs.avi
│       ├── optical_flow.avi
│       └── rgb.avi
Multimodal RepresentationsMy pipeline supports five complementary video and spatial-context streams:ModalityBackboneInput ShapeDescriptionHeatmaps (H)S3D / I3D1 ch ($112 \times 112$)Spatial Gaussian response maps generated from 17 AlphaPose joint coordinatesLimbs (L)S3D / I3D1 ch ($112 \times 112$)Skeleton line segments connecting estimated AlphaPose jointsOptical Flow (OF)S3D / I3D3 ch ($112 \times 112$)Dense Farnebäck inter-frame motion encoded in HSV color spaceRGBS3D / I3D3 ch ($112 \times 112$)Original raw video framesYOLO ContextMLP80-D vectorNormalized reciprocal Euclidean distances between person box center and detected object centersMMGen Experiments (L2A-OT/)In my MMGen pipeline, I expand the synthetic source distribution by transforming the four video-derived modalities (RGB, Heatmaps, Limbs, and Optical Flow) into novel appearances while preserving underlying action semantics.Source and Novel ModalitiesH: Heatmaps, L: Limbs, OF: Optical Flow. The action classifier trains jointly on all 8 streams (4 original source + 4 generated novel modalities) and is evaluated strictly on real target video.Architecture OverviewMy implementation coordinates four networks:Frozen Action Classifier ($AC_f$): Pretrained S3D network trained on source modalities and frozen during generator training to enforce semantic consistency.Trainable Action Classifier ($AC$): S3D backbone optimized jointly across original and generated 16-frame sequences.Domain Generator ($DG$): Frame-level encoder-decoder (downsampling convolutions, instance-normalized residual blocks, and transposed-convolution upsampling) mapping source frames to novel appearances.Frozen Domain Classifier ($DC$): ResNet-18 (512-D embedding space) trained to separate source modalities and frozen to supply a stable metric space for Sinkhorn optimal-transport distances.Two-Phase Training DynamicsPhase 1 — Train Domain Classifier ($DC$): $DC$ learns a 4-way classification across the source modalities (H, L, OF, RGB), establishing a structured embedding space that separates modality domains.Phase 2 — Jointly Train Generator ($DG$) and Action Classifier ($AC$): $DC$ is frozen (eval mode) and acts as a fixed geometric distance metric rather than an adversarial discriminator:$DG$ transforms individual source frames $\widetilde{X}_k = DG(X_k)$ across all four modalities.Sinkhorn distances computed in $DC$'s frozen 512-D embedding space maximize novelty relative to source inputs and diversity across generated modalities.Frozen $AC_f$ penalizes semantic drift via cross-entropy loss, while $\ell_1$ cycle consistency preserves spatial structure.Generated frames are reassembled into 16-frame clips to train $AC$ alongside original source clips.Running the MMGen Training PipelineMy framework evaluates all 15 non-empty subsets of {H, L, OF, RGB} via early-fusion channel concatenation. Below is the full 4-modality workflow.Prerequisites for L2A-OT/: Download ResNet-18 pretrained weights for the domain classifier:cd L2A-OT/checkpoints
wget https://download.pytorch.org/models/resnet18-5c106cde.pth
cd ../..
Step 1: Pretrain Action Classifier ($AC_f$) on Source ModalitiesTrain an early-fusion S3D classifier on Sims4Action:python main.py --gpu 0 1 \
    --dataset sims_video_multimodal \
    --modalities heatmaps limbs optical_flow rgb \
    --dataset_roots /path/to/sims/heatmaps /path/to/sims/limbs /path/to/sims/optical_flow /path/to/sims/rgb \
    --n_modalities 4 \
    --n_channels_each_modality 1 1 3 3 \
    --n_channels 8 \
    --epochs 200 \
    --img_dim 112 \
    --seq_len 16
This saves the source checkpoint at experiments/<exp>/model/model_best_val_acc.pth.tar, which serves as the frozen semantic anchor $AC_f$.Step 2: Train Domain Classifier ($DC$), Generator ($DG$), and Classifier ($AC$)Run the joint training script inside L2A-OT/. It first trains $DC$ for num_iterations_D steps, then freezes $DC$ and jointly trains $DG$ and $AC$ for num_iterations_G steps:cd L2A-OT
python main_SIMS_S3D.py \
    --gpu 0 1 \
    --modalities heatmaps limbs optical_flow rgb \
    --modality_indices 0 1 2 3 \
    --dataset_roots /path/to/sims/heatmaps /path/to/sims/limbs /path/to/sims/optical_flow /path/to/sims/rgb \
    --dataset_roots_test /path/to/adl/heatmaps /path/to/adl/limbs /path/to/adl/optical_flow /path/to/adl/rgb \
    --pretrained_model_C ../experiments/<exp>/model/model_best_val_acc.pth.tar \
    --num_iterations_D 1000 \
    --num_iterations_G 30000 \
    --test_every 500 \
    --save_img_every 1000 \
    --exp_tag GAN_h_l_of_rgb \
    --batch_size 6
# Flag mapping:
#   --pretrained_model_C  -> AC_f (frozen action classifier)
#   --num_iterations_D    -> DC training iterations
#   --num_iterations_G    -> DG + AC joint training iterations
Step 3: Evaluate on Real Target VideoEvaluate the trained action classifier ($AC$) on Toyota Smarthome or ETRI-Activity3D:cd L2A-OT
python main_SIMS_S3D.py \
    --gpu 0 1 \
    --modalities heatmaps limbs optical_flow rgb \
    --modality_indices 0 1 2 3 \
    --dataset_roots /path/to/sims/heatmaps /path/to/sims/limbs /path/to/sims/optical_flow /path/to/sims/rgb \
    --dataset_roots_test /path/to/adl/heatmaps /path/to/adl/limbs /path/to/adl/optical_flow /path/to/adl/rgb \
    --pretrained_model_DGC checkpoints/GAN_h_l_of_rgb/best_val_DGC.tar \
    --pretrained_model_G checkpoints/GAN_h_l_of_rgb/G_iteration_30000.pth \
    --test_classifier_only \
    --exp_tag eval_GAN_h_l_of_rgb
# Flag mapping:
#   --pretrained_model_DGC -> AC (trained action classifier)
#   --pretrained_model_G   -> DG (trained domain generator)
This reports both balanced accuracy (mean per-class accuracy) and unbalanced accuracy across the 10 shared action classes.Configuring Modality Subsets (15 Combinations)To run single-modality or partial-modality baselines and MMGen ablations, adjust --modalities, --modality_indices, and --n_channels:# Single modality: Limbs only
--modalities limbs --modality_indices 1 --n_channels 1

# Two modalities: Heatmaps + Limbs
--modalities heatmaps limbs --modality_indices 0 1 --n_channels 2

# Three modalities: Heatmaps + Limbs + Optical Flow
--modalities heatmaps limbs optical_flow --modality_indices 0 1 2 --n_channels 5
Generator Objective and HyperparametersThe domain generator $DG$ optimizes:$$\mathcal{L}_{DG} = \lambda_c \mathcal{L}_{\mathrm{Class}} + \lambda_r \mathcal{L}_{\mathrm{Cycle}} - \lambda_d \left(\mathcal{L}_{\mathrm{Novelty}} + \mathcal{L}_{\mathrm{Diversity}}\right)$$Novelty Loss ($\mathcal{L}_{\mathrm{Novelty}}$): Maximizes Sinkhorn distance between each generated modality $\widetilde{X}_k$ and its source input $X_k$Diversity Loss ($\mathcal{L}_{\mathrm{Diversity}}$): Maximizes Sinkhorn distance between distinct generated modalities $\widetilde{X}_k$ and $\widetilde{X}_l$Semantic Classification Loss ($\mathcal{L}_{\mathrm{Class}}$): Cross-entropy loss computed through frozen $AC_f$Cycle Consistency Loss ($\mathcal{L}_{\mathrm{Cycle}}$): $\ell_1$ reconstruction loss $\Vert{}DG(DG(X_k)) - X_k\Vert{}_1$Default Hyperparameters:Input resolution: $112 \times 112$ | Sequence length: 16 frames | Video chunk size: 90 framesOptimizer: Adam ($\text{lr} = 10^{-4}$, $\beta_1 = 0.5$, $\beta_2 = 0.999$, weight decay $= 5 \times 10^{-5}$)Loss weights: $\lambda_c = 1$, $\lambda_d = 1$, $\lambda_r = 10$ | Gaussian kernel $\sigma = 6$, $\alpha = 0.5$Schedule: 200 pretraining epochs + 50 joint training epochs equivalentGenerated ArtifactsTraining outputs are saved to:checkpoints/<exp_tag>/G_iteration_<N>.pth: Domain generator ($DG$) checkpointscheckpoints/<exp_tag>/best_val_DGC.tar: Best action classifier ($AC$) weightsresults/<exp_tag>/*.jpg: Visual samples of generated novel modality framesruns/<exp_tag>/: TensorBoard training curvesDomain Embedding Visualizationt-SNE projection of frozen ResNet-18 ($DC$) embeddings showing clear separation between original source modalities and synthesized novel domains.ModSelect Experiments (Unsupervised Modality Selection)Adding every available modality to a late-fusion ensemble can degrade real-world accuracy when a modality suffers from severe domain shift or upstream extraction noise. My ModSelect module identifies reliable modalities without using target ground-truth labels:Train five unimodal classifiers on Sims4Action: four S3D networks (H, L, OF, RGB) and one MLP on 80-D YOLO object-context vectors.Evaluate late-fusion ensembles across all $\sum_{i=1}^5 \binom{5}{i} = 31$ non-empty modality subsets.Compute class-wise normalized softmax prediction correlation $\rho(m,n)$ and linear mean-embedding discrepancy $MMD(m,n) = \Vert{}\mathbb{E}[\mathbf{h}_m] - \mathbb{E}[\mathbf{h}_n]\Vert{}_2$, filtering modalities via Winsorized-mean thresholds ($\lambda = 0.2$).YOLO Object-Context Feature Construction: For each frame, an 80-dimensional vector $\mathbf{v}$ encodes the reciprocal Euclidean distance from the person bounding-box center to each detected COCO object class center, normalized via $\mathbf{v} \leftarrow \mathbf{v} / \Vert{}\mathbf{v}\Vert{}_2$.Step 1: Train Unimodal Classifiers# Heatmaps
python main.py --gpu 0 1 --dataset sims_video --modality heatmaps \
    --n_channels 1 --epochs 200 --dataset_video_root /path/to/heatmaps

# Limbs
python main.py --gpu 0 1 --dataset sims_video --modality limbs \
    --n_channels 1 --epochs 200 --dataset_video_root /path/to/limbs

# Optical Flow
python main.py --gpu 0 1 --dataset sims_video --modality optical_flow \
    --n_channels 3 --epochs 200 --dataset_video_root /path/to/optical_flow

# RGB
python main.py --gpu 0 1 --dataset sims_video --modality rgb \
    --n_channels 3 --epochs 200 --dataset_video_root /path/to/rgb
Train the YOLO object-context MLP (requires RGB video paths for frame indexing and precomputed detections.csv files):python main.py --gpu 0 1 \
    --dataset YOLO_detections_only \
    --model_vid YOLO_mlp \
    --epochs 200 \
    --dataset_video_root /path/to/rgb \
    --detections_root /path/to/yolo_detections
Step 2: Run Target Inference and Export Predictions & Embeddings# Video modalities (repeat for H, L, OF, RGB)
python main.py --gpu 0 1 --test_only \
    --dataset sims_video --modality heatmaps --n_channels 1 \
    --pretrained_model experiments/<exp_heatmaps>/model/model_best_val_acc.pth.tar \
    --eval_dataset_root /path/to/target/heatmaps

# YOLO object-context MLP
python main.py --gpu 0 1 --test_only \
    --dataset YOLO_detections_only --model_vid YOLO_mlp \
    --pretrained_model experiments/<exp_yolo>/model/model_best_val_acc.pth.tar \
    --dataset_video_root /path/to/target/rgb \
    --detections_root /path/to/target/yolo_detections
Each evaluation exports three files inside experiments/<exp>/logs/:results_test_*.csv: Top-5 class predictions per video (vid_id, label, pred1..pred5)*_embeddings.npy: Penultimate linear-layer feature embeddings $\mathbf{h}_m$*_scores.npy: Raw softmax class probability vectors $\mathbf{z}_m$Step 3: Late-Fusion EvaluationBorda Count (4 Video Modalities):python utils/late_fusion_borda_count.py \
    --csv_roots results_h.csv results_l.csv results_of.csv results_rgb.csv \
    --modalities heatmaps limbs optical_flow rgb
Borda Count (All 5 Modalities including YOLO):python utils/late_fusion_borda_count_multimodal.py \
    --csv_roots results_h.csv results_l.csv results_of.csv results_rgb.csv results_yolo.csv \
    --modalities heatmaps limbs optical_flow rgb yolo \
    --save_path results_fused.txt
Late-Fusion Implementation StatusTo maintain complete transparency between the six theoretical fusion rules in ModSelect and the checked-out repository scripts:Fusion StrategyScript LocationRepository StatusBorda Countutils/late_fusion_borda_count.py / *_multimodal.pyImplementedSumutils/late_fusion_sum_square_multimodal.pyImplementedSquared Sumutils/late_fusion_sum_square_multimodal.pyImplementedProductPlanned extensionNot yet implementedMaximumPlanned extensionNot yet implementedMedianPlanned extensionNot yet implementedUnsupervised Selection & Discrepancy Analysis (utils/modselect_analysis/)1. Compute Mean Embeddingspython utils/modselect_analysis/mean_embedding.py \
    --embeddings_path experiments/<exp>/logs/results_test_*_embeddings.npy \
    --save_path results/<dataset>/<modality>/mean_vec.npy
2. Compute Linear Mean-Embedding MMD Matrixpython utils/modselect_analysis/mmd_table.py --datasets Sims Toyota
# Outputs: MMD_tables/mmd_Sims_Toyota.npy, .svg, .pdf
(Note: YOLO embeddings are excluded from cross-modality MMD tables because the MLP embedding dimensionality differs from S3D.)3. Visualize Embeddings via t-SNEpython utils/modselect_analysis/tsne.py \
    --embeddings_path results/Sims/heatmaps/*_embeddings.npy \
    --labels_path results/Sims/*_labels.npy \
    --save_path tsne_plots/sims_heatmaps.svg
4. Plot Discrepancy vs. Late-Fusion Accuracypython utils/modselect_analysis/line_plot_performance_discrepancy.py
python utils/modselect_analysis/line_plot_similarity_discrepancy.py
Analysis ScriptFunctionmean_embedding.pyComputes mean penultimate feature vectors $\mathbb{E}[\mathbf{h}_m]$mmd_table.pyComputes pairwise $\ell_2$ mean-embedding discrepancy tables and plotsenergy_dist.pyComputes energy distance between embedding distributions (requires dcor)tsne.pyGenerates 2D t-SNE projections of classifier embeddingsline_plot_performance_discrepancy.pyPlots prediction correlation $\rho$ against late-fusion accuracyline_plot_similarity_discrepancy.pyPlots MMD and energy distance against late-fusion accuracyData PreprocessingExtract AlphaPose Heatmaps and Skeleton Limbspython utils/generate_skeletons_heatmaps.py \
    --root_dir /path/to/alphapose_results \
    --result_dir /path/to/output
Extract HSV Farnebäck Optical Flowpython utils/generate_optical_flow.py \
    --root_dir /path/to/rgb_videos \
    --result_dir /path/to/output \
    --n_workers 3
CLI Argument ReferenceCore Training & Evaluation Arguments (main.py)ArgumentDescription--datasetsims_video, sims_video_multimodal, adl, YOLO_detections_only, sims_video_with_YOLO_detections--model_vidBackbone architecture: s3d, i3d, YOLO_mlp, s3d_yolo_fusion--modalitySingle-modality target: heatmaps, limbs, optical_flow, rgb--modalitiesList of modalities for early-fusion channel concatenation--n_channelsTotal concatenated input channels across selected modalities--G_pathPath to trained domain generator ($DG$) weights for inference--split_policyDataset split protocol: frac, cross-subject, cross-view-1, cross-view-2--test_onlyEvaluate frozen checkpoint without gradient updates--pretrained_modelPath to pretrained classifier checkpointModSelect & YOLO ArgumentsArgumentDescription--detections_rootRoot directory containing per-video detections.csv files--yolo_archMLP variant: SimpleNet, BaseNet, TanyaNet, PyramidNet, LongNet, LastNet--pretrained_YOLO_mlpPretrained YOLO MLP checkpoint path--pretrained_s3d_yolo_fusionPretrained joint S3D + YOLO fusion checkpoint--fine_tune_yolo_mlpEnable fine-tuning on the YOLO MLP branchMMGen / L2A-OT Arguments (main_SIMS_S3D.py)ArgumentDescriptionComponent--pretrained_model_CFrozen source action classifier for semantic loss$AC_f$--pretrained_model_DGCTrainable/evaluated task action classifier$AC$--pretrained_model_GDomain generator checkpoint$DG$--num_iterations_DTraining iterations for domain classifier$DC$--num_iterations_GJoint training iterations for generator and classifier$DG + AC$--test_classifier_onlyRun real-video test evaluation only—Monitoring with TensorBoard# Action classifier pretraining & unimodal runs
tensorboard --logdir experiments/<exp-folder>/logs

# Joint MMGen (L2A-OT) runs
tensorboard --logdir L2A-OT/runs/<exp_tag>
Repository VIDEO-RECOGNITION/
├── main.py                     # Primary entry point for S3D/I3D and YOLO MLP training/testing
├── lib/                        # Model definitions (S3D, I3D, YOLO MLP architectures)
├── datasets/                   # Multimodal video & detection dataset loaders
├── training/                   # Source-only training loops
├── testing/                    # Evaluation and embedding extraction routines
├── utils/                      # Preprocessing, fusion, and discrepancy analysis utilities
│   ├── late_fusion_*.py        # Late-fusion scripts (Borda Count, Sum, Squared Sum)
│   ├── generate_*.py           # AlphaPose heatmap/limb and Farnebäck optical-flow extractors
│   └── modselect_analysis/     # ModSelect correlation, MMD, energy distance, and t-SNE scripts
│       ├── mean_embedding.py
│       ├── mmd_table.py
│       ├── energy_dist.py
│       ├── tsne.py
│       └── line_plot_*.py
└── L2A-OT/                     # MMGen domain generation training module
    ├── main_SIMS_S3D.py        # Joint DC, DG, and AC training and evaluation entry point
    ├── model.py                # Frame-level encoder-decoder domain generator (DG)
    ├── resnet.py               # Frozen ResNet-18 domain classifier (DC)
    ├── lib/                    # S3D backbone definitions for AC and AC_f
    └── utils/                  # Sinkhorn optimal-transport loss and augmentation helpers
Scientific Background & ReferencesMy evaluation framework builds upon and benchmarks against the following foundational methods:MMGen: Marinov et al., Multimodal Domain Generation for Synthetic-to-Real Activity Recognition, IROS 2022 (arXiv:2208.01910)ModSelect: Marinov et al., Unsupervised Modality Selection for Cross-Domain Action Recognition, ECCV 2022 Workshop (arXiv:2208.09414)L2A-OT: Zhou et al., Learning to Generate Novel Domains for Domain Generalization, ECCV 2020 (arXiv:2007.03304)S3D: Xie et al., Rethinking Spatiotemporal Feature Learning, ECCV 2018 (arXiv:1712.04851)