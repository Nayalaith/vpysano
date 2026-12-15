import os
import os.path as osp
import json

import torch
import torch.nn.functional as F

from .odm_model import ResNet, _build_vision_encode, _dtype_func


def get_param(state_dict):
    backbone_dict = {}
    for k, v in state_dict['state_dict'].items():
        if k.startswith('module.visual.') and 'fpn_head' not in k:
            new_k = k[len('module.visual.'):]
            backbone_dict[new_k] = v
    return backbone_dict

def convert_param_name(state_dict):
    backbone_dict = {}
    for k, v in state_dict['state_dict'].items():
        if k.startswith('module.visual.') and 'fpn_head' not in k and 'attnpool' not in k:
            new_k = k[len('module.visual.'):]
            # update parameter name in stem layers
            if new_k.startswith('conv1'):
                new_k = new_k.replace('conv1', 'stem.0')
            elif new_k.startswith('bn1'):
                new_k = new_k.replace('bn1', 'stem.1')
            elif new_k.startswith('conv2'):
                new_k = new_k.replace('conv2', 'stem.3')
            elif new_k.startswith('bn2'):
                new_k = new_k.replace('bn2', 'stem.4')
            elif new_k.startswith('conv3'):
                new_k = new_k.replace('conv3', 'stem.6')
            elif new_k.startswith('bn3'):
                new_k = new_k.replace('bn3', 'stem.7')
            
            # update parameter name in bottleneck blocks
            new_k = new_k.replace('downsample.1', 'downsample.2').replace('downsample.0', 'downsample.1')
            new_k = 'backbone.' + new_k

            backbone_dict[new_k] = v
    return backbone_dict

def convert_param_name_reverse(state_dict):
    backbone_dict = {}
    for k, v in state_dict.items():
        if k.startswith('backbone.'):
            new_k = k[len('backbone.'):]
            # update parameter name in stem layers
            if new_k.startswith('stem.0'):
                new_k = new_k.replace('stem.0', 'conv1')
            elif new_k.startswith('stem.1'):
                new_k = new_k.replace('stem.1', 'bn1')
            elif new_k.startswith('stem.3'):
                new_k = new_k.replace('stem.3', 'conv2')
            elif new_k.startswith('stem.4'):
                new_k = new_k.replace('stem.4', 'bn2')
            elif new_k.startswith('stem.6'):
                new_k = new_k.replace('stem.6', 'conv3')
            elif new_k.startswith('stem.7'):
                new_k = new_k.replace('stem.7', 'bn3')
            
            # update parameter name in bottleneck blocks
            new_k = new_k.replace('downsample.1', 'downsample.0').replace('downsample.2', 'downsample.1')

            backbone_dict[new_k] = v
    return backbone_dict

class ODMLoss:
    def __init__(
        self,
        modelpath,
        w_loss_f=0.7,
        w_loss_1=0.1,
        w_loss_2=0.2,
        w_loss_3=0.3,
        w_loss_4=0.4,
        input_resolution=None,
    ):
        self.w_loss_f = w_loss_f
        self.w_loss_1 = w_loss_1
        self.w_loss_2 = w_loss_2
        self.w_loss_3 = w_loss_3
        self.w_loss_4 = w_loss_4

        current_directory = os.path.dirname(__file__)
        odm_json_file_path = os.path.join(current_directory, 'odm_model/ODM.json')

        with open(odm_json_file_path, 'r') as f:
            ODM_model_info = json.load(f)
            embed_dim = ODM_model_info["embed_dim"]
            vision_cfg = ODM_model_info["vision_cfg"]
            if input_resolution is not None:
                vision_cfg['image_resolution'] = input_resolution
            vision_heads = vision_cfg['vision_width'] * 32 // 64
            self.ResNet1 = ResNet(
                layers=vision_cfg['vision_layers'],
                output_dim=embed_dim,
                heads=vision_heads,
                input_resolution=vision_cfg['image_resolution'],
                width=vision_cfg['vision_width'],
        )
        self.ResNet1.requires_grad_(False).eval()
        self.dtype = _dtype_func(self.ResNet1)
        state_dict = torch.load(modelpath)
        new_state_dict = get_param(state_dict)
        post_state_dict = {}
        for key in new_state_dict:
            if not key.startswith('attnpool'):
                post_state_dict[key] = new_state_dict[key]
        self.ResNet1.load_state_dict(post_state_dict, strict=False)

    def _resize_to_match(self, pred, target):
        """Resize pred spatial dims to match target if they differ (fallback for input size mismatch)."""
        if pred.shape[-2:] != target.shape[-2:]:
            pred = F.interpolate(
                pred, size=target.shape[-2:], mode="bilinear", align_corners=False
            )
        return pred

    def _masked_mse_loss(self, pred, target, mask):
        """MSE under a broadcast mask without materializing both masked inputs."""
        mask = mask.to(device=pred.device, dtype=pred.dtype)
        diff = pred - target
        diff.mul_(mask)
        return diff.square_().mean()

    def loss(self, image_pred, imgs, mask=None, return_dict=False):
        if image_pred.shape[-2:] != imgs.shape[-2:]:
            image_pred = F.interpolate(
                image_pred, size=imgs.shape[-2:], mode="bilinear", align_corners=False
            )
        pred_feature, p_att = self.ResNet1(image_pred.type(self.dtype))
        px1 = pred_feature[0]
        px2 = pred_feature[1]
        px3 = pred_feature[2]
        px4 = pred_feature[3]
        p_encoded_image = pred_feature[-1]
        p_encoded_image = p_encoded_image[1:]

        feature, att = self.ResNet1(imgs.type(self.dtype))
        x1 = feature[0]
        x2 = feature[1]
        x3 = feature[2]
        x4 = feature[3]
        encoded_image = feature[-1]
        encoded_image = encoded_image[1:]

        px1 = self._resize_to_match(px1, x1)
        px2 = self._resize_to_match(px2, x2)
        px3 = self._resize_to_match(px3, x3)
        px4 = self._resize_to_match(px4, x4)

        if mask is not None:
            # Interpolation expects masks in BCHW layout.
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
            # Apply the text mask at each feature-map resolution.
            mask1 = F.interpolate(mask, size=x1.shape[-2:], mode='nearest')
            mask2 = F.interpolate(mask, size=x2.shape[-2:], mode='nearest')
            mask3 = F.interpolate(mask, size=x3.shape[-2:], mode='nearest')
            mask4 = F.interpolate(mask, size=x4.shape[-2:], mode='nearest')
            if px1.shape != x1.shape:
                px1 = F.interpolate(px1, size=x1.shape[-2:], mode="bilinear", align_corners=False)
            if px2.shape != x2.shape:
                px2 = F.interpolate(px2, size=x2.shape[-2:], mode="bilinear", align_corners=False)
            if px3.shape != x3.shape:
                px3 = F.interpolate(px3, size=x3.shape[-2:], mode="bilinear", align_corners=False)
            if px4.shape != x4.shape:
                px4 = F.interpolate(px4, size=x4.shape[-2:], mode="bilinear", align_corners=False)
            loss_x1 = self._masked_mse_loss(px1, x1, mask1)
            loss_x2 = self._masked_mse_loss(px2, x2, mask2)
            loss_x3 = self._masked_mse_loss(px3, x3, mask3)
            loss_x4 = self._masked_mse_loss(px4, x4, mask4)
            final_loss = self.w_loss_1 * loss_x1 + self.w_loss_2 * loss_x2 + self.w_loss_3 * loss_x3 + self.w_loss_4 * loss_x4
        else:
            if px1.shape != x1.shape:
                px1 = F.interpolate(px1, size=x1.shape[-2:], mode="bilinear", align_corners=False)
            if px2.shape != x2.shape:
                px2 = F.interpolate(px2, size=x2.shape[-2:], mode="bilinear", align_corners=False)
            if px3.shape != x3.shape:
                px3 = F.interpolate(px3, size=x3.shape[-2:], mode="bilinear", align_corners=False)
            if px4.shape != x4.shape:
                px4 = F.interpolate(px4, size=x4.shape[-2:], mode="bilinear", align_corners=False)
            loss_x1 = torch.nn.functional.mse_loss(px1, x1, reduction="mean")
            loss_x2 = torch.nn.functional.mse_loss(px2, x2, reduction="mean")
            loss_x3 = torch.nn.functional.mse_loss(px3, x3, reduction="mean")
            loss_x4 = torch.nn.functional.mse_loss(px4, x4, reduction="mean")
            loss_f = torch.nn.functional.mse_loss(p_encoded_image, encoded_image, reduction="mean")

            final_loss = self.w_loss_f * loss_f + self.w_loss_1 * loss_x1 + self.w_loss_2 * loss_x2 + self.w_loss_3 * loss_x3 + self.w_loss_4 * loss_x4
        if return_dict:
            return final_loss, {'final_loss': final_loss, 'loss_x1': loss_x1, 'loss_x2': loss_x2, 'loss_x3': loss_x3, 'loss_x4': loss_x4}
        return final_loss
