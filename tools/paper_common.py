"""Shared helpers for paper analysis / visualization. Inference only."""
from types import SimpleNamespace

import torch

from datasets.coco import make_coco_transforms
from datasets.torchvision_datasets.open_world import OWDetection
from models import build_model
from models.prob_deformable_detr import box_quality_from_corners


TOWOD_NAMES = (
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair',
    'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person', 'pottedplant',
    'sheep', 'sofa', 'train', 'tvmonitor', 'truck', 'traffic light', 'fire hydrant',
    'stop sign', 'parking meter', 'bench', 'elephant', 'bear', 'zebra', 'giraffe',
    'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'microwave', 'oven',
    'toaster', 'sink', 'refrigerator', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
    'hot dog', 'pizza', 'donut', 'cake', 'bed', 'toilet', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'book', 'clock', 'vase', 'scissors',
    'teddy bear', 'hair drier', 'toothbrush', 'wine glass', 'cup', 'fork', 'knife',
    'spoon', 'bowl', 'unknown',
)


def default_args(**overrides):
    args = SimpleNamespace(
        lr=2e-4,
        lr_backbone=2e-5,
        backbone='dino_resnet50',
        dilation=False,
        position_embedding='sine',
        position_embedding_scale=2 * 3.141592653589793,
        num_feature_levels=4,
        enc_layers=6,
        dec_layers=6,
        dim_feedforward=1024,
        hidden_dim=256,
        dropout=0.1,
        nheads=8,
        num_queries=100,
        dec_n_points=4,
        enc_n_points=4,
        masks=False,
        aux_loss=True,
        with_box_refine=False,
        two_stage=False,
        set_cost_class=2,
        set_cost_bbox=5,
        set_cost_giou=2,
        cls_loss_coef=2,
        bbox_loss_coef=5,
        giou_loss_coef=2,
        focal_alpha=0.25,
        obj_loss_coef=8e-4,
        nc_loss_coef=2,
        unmatched_boxes=False,
        NC_branch=False,
        featdim=1024,
        top_unk=5,
        bbox_thresh=0.3,
        unk_conf_w=1.0,
        invalid_cls_logits=False,
        num_classes=81,
        PREV_INTRODUCED_CLS=0,
        CUR_INTRODUCED_CLS=20,
        dataset='TOWOD',
        data_root='./data/OWOD',
        train_set='owod_t1_train',
        test_set='owod_all_task_test',
        dataset_file='coco',
        model_type='prob',
        obj_temp=1.3,
        device='cuda',
        use_fdr=False,
        reg_max=32,
        reg_scale=4.0,
        fgl_loss_coef=0.15,
        fdr_decoder_refine=True,
        use_golsd=False,
        golsd_temp=5.0,
        ddf_loss_coef=1.5,
        use_lqc=False,
        lqc_loss_coef=1.0,
        box_quality_gate=False,
        box_quality_replace_obj=False,
        box_quality_gamma=1.0,
        box_quality_mode='entropy',
        box_quality_fusion='objcond',
        box_quality_tau=0.5,
    )
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


def load_model(args, ckpt_path, device):
    model, criterion, postprocessors, _ = build_model(args, mode=args.model_type)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f'[load] missing {len(missing)} keys, e.g. {missing[:5]}')
    if unexpected:
        print(f'[load] unexpected {len(unexpected)} keys, e.g. {unexpected[:5]}')
    model.to(device)
    model.eval()
    return model, criterion, postprocessors


def build_test_dataset(args):
    return OWDetection(
        args, args.data_root,
        image_set=args.test_set,
        dataset=args.dataset,
        transforms=make_coco_transforms(args.test_set),
    )


def entropy_q(outputs, reg_max=32):
    corners = outputs.get('pred_corners', None)
    if corners is None:
        return None
    return box_quality_from_corners(corners, reg_max=reg_max, mode='entropy')


def fuse_objcond(obj, q):
    return obj * ((1.0 - obj) + obj * q)
