#!/usr/bin/env python3
"""Export GANet's tensor-only inference graph to ONNX."""

import argparse
import os.path as osp
import sys

import torch
from torch import nn

sys.path.insert(0, osp.abspath(osp.join(osp.dirname(__file__), '..')))

from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet.models import build_detector

from projects.plugin import *  # noqa: F401,F403 - register project modules


class GANetONNXWrapper(nn.Module):
    """Expose only dense predictions; decoding remains outside the graph."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        features = self.model.extract_feat(image)
        outputs = self.model.bbox_head.forward(features)
        return outputs['kpts_hm'], outputs['pts_offset'], outputs['int_offset']


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', help='GANet configuration file')
    parser.add_argument('checkpoint', help='GANet checkpoint')
    parser.add_argument('output', help='destination .onnx file')
    parser.add_argument('--height', type=int, default=320)
    parser.add_argument('--width', type=int, default=800)
    parser.add_argument('--opset', type=int, default=11)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--verbose', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.output.endswith('.onnx'):
        raise ValueError('output must have an .onnx extension')
    if not args.device.startswith('cuda'):
        raise ValueError('GANet custom DCN only implements CUDA execution')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required to trace the custom DCN implementation')

    cfg = Config.fromfile(args.config)
    # Avoid downloading torchvision weights; the checkpoint supplies them.
    if cfg.model.get('pretrained') is not None:
        cfg.model.pretrained = None
    if cfg.model.backbone.get('init_cfg') is not None:
        cfg.model.backbone.init_cfg = None

    model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.to(args.device).eval()
    wrapper = GANetONNXWrapper(model).to(args.device).eval()

    image = torch.randn(1, 3, args.height, args.width, device=args.device)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            image,
            args.output,
            export_params=True,
            opset_version=args.opset,
            custom_opsets={'trt.plugins': 1},
            do_constant_folding=True,
            input_names=['image'],
            output_names=['kpts_hm', 'pts_offset', 'int_offset'],
            verbose=args.verbose)

    print('Exported {}'.format(args.output))
    print('Input:  image [1, 3, {}, {}]'.format(args.height, args.width))
    print('Custom operator: trt.plugins::DCNv2_TRT')


if __name__ == '__main__':
    main()
