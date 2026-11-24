# Training configs for the GT-sampling experiments (nuScenes)

These are the configs behind the GT / no-GT pairs and the fade experiments of the paper that the patches in
`../<repo>/` do not already add. Each file goes at the same relative path inside the upstream repository
(the commits are listed in `../README.md`):

```bash
cp -r configs/openpcdet/tools  /path/to/OpenPCDet/
cp -r configs/lion/tools       /path/to/LION/
cp -r configs/dsvt/tools       /path/to/DSVT/
cp -r configs/centerformer/configs /path/to/centerformer/
```

Every file is a copy of an upstream config. The only changes are the ones described in its header
comment: `gt_sampling` disabled, the GT-sampling fade hook removed, or the E1 fine-tuning schedule.

## OpenPCDet (`openpcdet/tools/cfgs/nuscenes_models/`)

| detector | GT arm | no-GT arm | total batch | epochs | GT-sampling fade |
|---|---|---|---|---|---|
| PointPillars | `cbgs_pp_multihead_gt.yaml` | `cbgs_pp_multihead_no_gt.yaml` | 32 | 20 | none |
| CenterPoint-PP | `cbgs_dyn_pp_centerpoint_gt.yaml` | `cbgs_dyn_pp_centerpoint_no_gt.yaml` | 32 | 20 | none |
| SECOND | `cbgs_second_multihead_gt.yaml` | `cbgs_second_multihead_no_gt.yaml` | 32 | 20 | none |
| VoxelNeXt | `cbgs_voxel0075_voxelnext_gt.yaml` | `cbgs_voxel0075_voxelnext_no_gt.yaml` | 32 | 20 | none |
| TransFusion-L | `transfusion_lidar_gt.yaml` | `transfusion_lidar_no_gt.yaml` | 32 | 20 | last 5 epochs |
| BEVFusion | `bevfusion_gt.yaml` | `bevfusion_no_gt.yaml` | 24 | 6 | (no GT sampling) |

- `*_gt.yaml` is the upstream recipe unchanged. `*_no_gt.yaml` adds `gt_sampling` to
  `DATA_AUGMENTOR.DISABLE_AUG_LIST` and changes nothing else (network, optimizer, schedule, CBGS, other
  augmentations). Both arms are trained from scratch with the same total batch size. We used 8 GPUs ×
  `BATCH_SIZE_PER_GPU`, or 4 GPUs × twice that.
- **BEVFusion.** The upstream BEVFusion recipe has no `gt_sampling` augmentation; it fine-tunes from a
  TransFusion-L checkpoint. The two arms therefore share the same config and differ only in the
  TransFusion-L run that initializes the LiDAR branch:

  ```bash
  cd OpenPCDet/tools
  # GT arm
  bash scripts/dist_train.sh 8 --cfg_file cfgs/nuscenes_models/bevfusion_gt.yaml \
      --pretrained_model <transfusion_lidar_gt run>/ckpt/checkpoint_epoch_20.pth
  # no-GT arm
  bash scripts/dist_train.sh 8 --cfg_file cfgs/nuscenes_models/bevfusion_no_gt.yaml \
      --pretrained_model <transfusion_lidar_no_gt run>/ckpt/checkpoint_epoch_20.pth
  ```

  The Swin-T image backbone is initialized from `swint-nuimages-pretrained.pth` (the OpenPCDet BEVFusion
  release), and both configs read the `*_withcam.pkl` info files.
- **No-fade continuation** (`transfusion_lidar_gt_nofade.yaml`): the GT recipe without its
  `DisableAugmentationHook`, resumed with `--ckpt` from epoch 15 of the `transfusion_lidar_gt.yaml` run (the
  last epoch before the fade), so that only the last 5 epochs differ.

## LION, DSVT, CenterFormer

The no-GT configs of these detectors are in `../lion/`, `../dsvt/` and `../centerformer/`. The files here
are only for the fade experiments.

| file | what it is | started from |
|---|---|---|
| `lion/.../lion_mamba_nusc_8x_1f_1x_one_stride_128dim_nofade.yaml` | upstream LION recipe without the fade (GT sampling through epoch 36) | `--ckpt` epoch 32 of the GT run |
| `lion/.../lion_mamba_nusc_8x_1f_1x_one_stride_128dim_e1ft.yaml` | **E1**: 4 more epochs without GT sampling, Adam, constant LR $3\times10^{-4}$, no weight decay | `--pretrained_model` epoch 36 of the GT run |
| `dsvt/.../dsvt_plain_1f_onestage_nusences_gt_nofade.yaml` | upstream DSVT recipe without the fade (GT sampling through epoch 20) | `--ckpt` epoch 16 of the GT run |
| `centerformer/.../nuscenes_centerformer_separate_detection_head_gt_nofade.py` | upstream CenterFormer recipe without `disable_dbsampler_after_epoch` | resumed from epoch 15 of the GT run |

Upstream fade lengths, for reference: TransFusion-L and CenterFormer turn GT sampling off for the last 5
of 20 epochs, DSVT for the last 4 of 20, and LION for the last 4 of 36. The CenterFormer no-fade run uses
4 GPUs × 8 samples instead of 8 × 4, which keeps the global batch size at 32.
