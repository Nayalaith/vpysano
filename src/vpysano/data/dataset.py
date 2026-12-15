import os
import random
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageFont
import torchvision.transforms as T
from torch.utils.data import Dataset

from .io import load
from .glyph_renderer import draw_glyph2
from .preprocessing import (
    AnnotationFilterConfig,
    annotation_filter_reason,
    apply_long_text_policy,
    is_allowed_language,
)


class AnnotatedTextDataset(Dataset):
    """Load text-editing annotations and construct raw model inputs."""
    def __init__(
            self,
            json_path,
            max_lines=5,
            max_chars=20,
            place_holder='*',
            font_path='./font/Arial_Unicode.ttf',
            glyph_scale=1,
            percent=1.0,
            wm_thresh=1.0,
            allowed_languages=None,
            long_text_policy='truncate',
            min_text_height_at_target=None,
            min_pixels_per_character=None,
            target_size=None,
            scan_limit=None,
            missing_image_log_limit=5,
            accepted_sample_limit=None,
            filter_annotations=True,
            filter_recognition_invalid=True,
            ):
        assert isinstance(json_path, (str, list))
        if isinstance(json_path, str):
            json_path = [json_path]
        data_list = []
        self.max_lines = max_lines
        if not filter_annotations:
            max_chars = None
        self.max_chars = max_chars
        self.filter_annotations = bool(filter_annotations)
        self.filter_recognition_invalid = bool(filter_recognition_invalid)
        self.place_holder = place_holder
        self.font = ImageFont.truetype(font_path, size=60)
        self.glyph_scale = glyph_scale
        self.wm_thresh = wm_thresh
        self.allowed_languages = set(allowed_languages) if allowed_languages else None
        self.scan_limit = int(scan_limit) if scan_limit is not None else None
        if accepted_sample_limit is not None and accepted_sample_limit < 1:
            raise ValueError("accepted_sample_limit must be positive")
        self.accepted_sample_limit = accepted_sample_limit
        self.missing_image_log_limit = max(0, int(missing_image_log_limit))
        self.annotation_filter = AnnotationFilterConfig(
            max_chars=max_chars,
            long_text_policy=str(long_text_policy).strip().lower(),
            min_text_height_at_target=(
                float(min_text_height_at_target)
                if min_text_height_at_target is not None
                else None
            ),
            min_pixels_per_character=(
                float(min_pixels_per_character)
                if min_pixels_per_character is not None
                else None
            ),
            target_size=float(target_size) if target_size is not None else None,
        )
        for jp in json_path:
            data_list += self.load_data(jp, percent)
        self.data_list = data_list
        self.organize_data()
        print(f'All dataset loaded, imgs={len(self.data_list)}')

    def organize_data(self):
        content = {
            'path': [],
            'id': [],
            'height': [],
            'width': [],
            'fps': [],
            'num_frames': [],
        }
        for i, data in enumerate(self.data_list):
            content['path'].append(data['img_path'])
            content['id'].append(i)
            content['height'].append(data['height'])
            content['width'].append(data['width'])
            content['fps'].append(1)
            content['num_frames'].append(1)
        self.data = pd.DataFrame(content)
        self.fps_max = 1

    def is_vertical_screen(self, ploygon):
        ploygon = np.array(ploygon)
        x, y, w, h = cv2.boundingRect(ploygon)
        if h > 2*w:
            return True
        else:
            return False

    def isvalid_img(self, anns):
        valid_img = True
        for ann in anns:
            polygon = ann.get('polygon')
            if not polygon:
                continue
            if self.is_vertical_screen(polygon):
                # Vertical text is exempt from the recognition-validity check.
                continue
            if ann.get('valid', False) and not ann.get('recog_valid', True):
                valid_img = False
                break
        return valid_img

    def load_data(self, json_path, percent):
        tic = time.time()
        if len(json_path) == 3:
            json_path, json_root, percent = json_path
        else:
            json_path, json_root = json_path
        content = load(json_path)
        d = []
        count = 0
        wm_skip = 0
        valid_skip = 0
        filter_counts = {
            'long_text': 0,
            'small_text': 0,
            'dense_text': 0,
            'invalid_geometry': 0,
        }
        no_eligible_text_skip = 0
        missing_image_skip = 0
        missing_name_skip = 0
        language_annotation_skip = 0
        scanned = 0
        # Values <= 1.0 select a fraction; larger values cap the image count.
        data_entries = content.get('data_list', [])
        max_img = int(percent) if percent > 1 else len(data_entries) * percent
        if self.accepted_sample_limit is not None:
            max_img = min(max_img, self.accepted_sample_limit)
        for gt in data_entries:
            if len(d) >= max_img:
                break
            if self.scan_limit is not None and scanned >= self.scan_limit:
                break
            scanned += 1
            if self.filter_annotations and 'wm_score' in gt and gt['wm_score'] > self.wm_thresh:
                wm_skip += 1
                continue
            annotations = gt.get('annotations')
            if not annotations:
                if not self.filter_annotations:
                    raise ValueError(f"Sample has no annotations: {gt.get('img_name')}")
                continue
            if self.filter_annotations and self.filter_recognition_invalid:
                if not self.isvalid_img(annotations):
                    valid_skip += 1
                    continue
            data_root = json_root
            img_name = gt.get('img_name')
            if not img_name:
                if not self.filter_annotations:
                    raise ValueError(f"Sample has no img_name in {json_path}")
                missing_name_skip += 1
                if missing_name_skip <= self.missing_image_log_limit:
                    print(f"Skipping sample without img_name in {json_path}")
                continue
            reroot = gt.get('reroot')
            img_name_re = gt.get('img_name_re')
            if gt.get('use_re', False) and reroot and img_name_re:
                img_root = gt.get('imroot', '')
                img_path = os.path.join(data_root, img_root, img_name)
                ref_path = os.path.join(data_root, reroot, img_name_re)
            else:
                img_path = os.path.join(data_root, img_name)
                ref_path = img_path
            # Skip if either image file does not exist
            if not os.path.exists(img_path) or not os.path.exists(ref_path):
                if not self.filter_annotations:
                    raise FileNotFoundError(f"Missing image: {img_path} or {ref_path}")
                missing_image_skip += 1
                if missing_image_skip <= self.missing_image_log_limit:
                    print(f"Skipping missing image: {img_path} or {ref_path}")
                continue
            width = gt.get('width')
            height = gt.get('height')
            try:
                width = int(width)
                height = int(height)
                if width <= 0 or height <= 0:
                    raise ValueError('non-positive image dimensions')
            except (TypeError, ValueError):
                try:
                    with Image.open(img_path) as image:
                        width, height = image.size
                except Exception as exc:
                    if not self.filter_annotations:
                        raise ValueError(f"Unreadable image: {img_path}") from exc
                    print(f"Skipping unreadable image for size fallback: {img_path} ({exc})")
                    continue
            info = {}
            info['img_path'] = img_path
            info['ref_path'] = ref_path
            info['caption'] = gt.get('caption') or ''
            if self.place_holder in info['caption']:
                count += 1
                info['caption'] = info['caption'].replace(self.place_holder, " ")
            polygons = []
            invalid_polygons = []
            texts = []
            for annotation_index, annotation in enumerate(annotations):
                polygon = annotation.get('polygon')
                if not polygon:
                    if not self.filter_annotations:
                        raise ValueError(f"Missing polygon: {img_name}, annotation {annotation_index}")
                    continue
                text = annotation.get('text', '')
                if len(text) == 0:
                    if not self.filter_annotations:
                        raise ValueError(f"Empty text: {img_name}, annotation {annotation_index}")
                    continue
                language = annotation.get('language', '')
                if self.filter_annotations and not is_allowed_language(language, self.allowed_languages):
                    language_annotation_skip += 1
                    continue
                if self.filter_annotations and annotation.get('valid', True) is False:
                    invalid_polygons.append(polygon)
                    continue
                filter_reason = annotation_filter_reason(
                    text, polygon, width, height, self.annotation_filter
                ) if self.filter_annotations else None
                if filter_reason is not None:
                    invalid_polygons.append(polygon)
                    filter_counts[filter_reason] += 1
                    continue
                text = apply_long_text_policy(text, self.annotation_filter)
                polygons.append(polygon)
                texts.append(text)
            if len(polygons) == 0 and (
                len(invalid_polygons) == 0
                or self.annotation_filter.skip_samples_without_eligible_annotations
            ):
                no_eligible_text_skip += 1
                continue
            info['polygons'] = [np.array(i) for i in polygons]
            info['invalid_polygons'] = [np.array(i) for i in invalid_polygons]
            info['texts'] = texts
            info['width'] = width
            info['height'] = height
            d.append(info)
        print(
            f'{json_path} loaded, scanned={scanned}, imgs={len(d)}, '
            f'missing_image_skip={missing_image_skip}, '
            f'missing_name_skip={missing_name_skip}, '
            f'language_annotation_skip={language_annotation_skip}, '
            f'wm_skip={wm_skip}, '
            f'valid_skip={valid_skip}, long_text_skip={filter_counts["long_text"]}, '
            f'small_text_skip={filter_counts["small_text"]}, '
            f'dense_text_skip={filter_counts["dense_text"]}, '
            f'invalid_geometry_skip={filter_counts["invalid_geometry"]}, '
            f'no_eligible_text_skip={no_eligible_text_skip}, '
            f'time={(time.time()-tic):.2f}s'
        )
        if count > 0:
            print(f"Found {count} image's caption contain placeholder: {self.place_holder}, change to ' '...")
        return d

    def __getitem__(self, item):
        item, num_frames, height, width = [int(val) for val in item.split("-")]
        fullimg_size = (height, width)

        item_dict = {}
        cur_item = self.data_list[item]
        target = np.array(Image.open(cur_item['img_path']).convert('RGB'))
        ref_image = np.array(Image.open(cur_item['ref_path']).convert('RGB'))

        # Never mutate stored annotations: samples are read again in later
        # epochs and may be assigned a different bucket resolution.
        scaled_polygons = [
            np.array(polygon, copy=True).reshape(-1, 2)
            for polygon in cur_item['polygons']
        ]

        if target.shape[0] != fullimg_size[0] or target.shape[1] != fullimg_size[1]:
            h_ratio = target.shape[0] / fullimg_size[0]
            w_ratio = target.shape[1] / fullimg_size[1]

            for i, polygon in enumerate(scaled_polygons):
                _type = polygon.dtype
                polygon[:, 0] = polygon[:, 0] / w_ratio
                polygon[:, 1] = polygon[:, 1] / h_ratio
                scaled_polygons[i] = polygon.astype(_type)
            target = cv2.resize(target, (fullimg_size[1], fullimg_size[0]))
        if ref_image.shape[0] != fullimg_size[0] or ref_image.shape[1] != fullimg_size[1]:
            ref_image = cv2.resize(ref_image, (fullimg_size[1], fullimg_size[0]))
        item_dict['img'] = target
        item_dict['refimg'] = ref_image
        item_dict['img_path'] = str(cur_item['img_path'])
        item_dict['ref_path'] = str(cur_item['ref_path'])
        item_dict['caption'] = cur_item['caption'] or 'text editing'
        item_dict['glyphs'] = []
        item_dict['positions'] = []
        item_dict['texts'] = []
        texts = cur_item.get('texts', [])
        if len(texts) > 0:
            idxs = [i for i in range(len(texts))]
            line_cap = self.max_lines if self.max_lines is not None and self.max_lines > 0 else None
            if line_cap is not None and len(texts) > line_cap:
                sel_idxs = random.sample(idxs, line_cap)
            else:
                sel_idxs = idxs
            item_dict['polygons'] = [scaled_polygons[i] for i in sel_idxs]
            item_dict['texts'] = [cur_item['texts'][i][:self.max_chars] for i in sel_idxs]
            for idx, text in enumerate(item_dict['texts']):
                glyphs = draw_glyph2(self.font, text, item_dict['polygons'][idx], scale=self.glyph_scale,  width=fullimg_size[1], height=fullimg_size[0])
                item_dict['glyphs'] += [glyphs]
            for polygon in item_dict['polygons']:
                item_dict['positions'] += [self.draw_pos(polygon, fullimg_size=fullimg_size)]
        item_dict['hint'] = self.get_hint(item_dict['positions'], fullimg_size=fullimg_size)
        if len(texts) > 0:
            del item_dict['polygons']

        # Text lists must have equal length for PyTorch's default collator.
        if self.max_lines is not None and self.max_lines > 0:
            n_lines = min(min(len(texts), self.max_lines), len(item_dict['texts']))
            n_pad = self.max_lines - n_lines
        else:
            n_lines = len(item_dict['texts'])
            n_pad = 0
        if n_pad > 0:
            item_dict['texts'] += [' '] * n_pad

        return item_dict

    def __len__(self):
        return len(self.data_list)

    def draw_pos(self, ploygon, fullimg_size):
        img = np.zeros(fullimg_size)
        rect = cv2.minAreaRect(ploygon)
        w, h = rect[1]
        small = False
        if w < 20 or h < 20:
            small = True
        pts = ploygon.reshape((-1, 1, 2))
        cv2.fillPoly(img, [pts], color=255)
        random_value = random.random()
        kernel = np.ones((3, 3), dtype=np.uint8)
        if random_value < 0.7:
            pass
        elif random_value < 0.8:
            img = cv2.dilate(img.astype(np.uint8), kernel, iterations=1)
        elif random_value < 0.9 and not small:
            img = cv2.erode(img.astype(np.uint8), kernel, iterations=1)
        elif random_value < 0.95:
            img = cv2.dilate(img.astype(np.uint8), kernel, iterations=2)
        elif not small:
            img = cv2.erode(img.astype(np.uint8), kernel, iterations=2)
        img = img[..., None]
        return img/255.

    def get_hint(self, positions, fullimg_size):
        if len(positions) == 0:
            return np.zeros((fullimg_size[0], fullimg_size[1], 1))
        return np.sum(positions, axis=0).clip(0, 1)

class FluxTextDataset(AnnotatedTextDataset):
    """Convert annotated samples into tensors consumed by vpysano training."""

    to_tensor = T.ToTensor()
    def __init__(
        self,
        drop_text_prob: float = 0.1,
        drop_image_prob: float = 0.0,
        json_paths=None,
        wm_thresh: float = 0.5,
        allowed_languages=None,
        font_path: str = "./font/Arial_Unicode.ttf",
        max_chars=20,
        long_text_policy='truncate',
        min_text_height_at_target=None,
        min_pixels_per_character=None,
        target_size=None,
        scan_limit=None,
        missing_image_log_limit=5,
        accepted_sample_limit=None,
    ):
        self.drop_text_prob = drop_text_prob
        self.drop_image_prob = drop_image_prob
        self.condition_size = 512

        self.bucket_class = 'Bucket'

        self.to_tensor = T.ToTensor()

        if not json_paths:
            raise ValueError("train.dataset.json_paths must contain at least one source")

        super().__init__(
            json_paths,
            max_lines=8,
            max_chars=max_chars,
            font_path=font_path,
            glyph_scale=1,
            percent=1.0,
            wm_thresh=wm_thresh,
            allowed_languages=allowed_languages,
            long_text_policy=long_text_policy,
            min_text_height_at_target=min_text_height_at_target,
            min_pixels_per_character=min_pixels_per_character,
            target_size=target_size,
            scan_limit=scan_limit,
            missing_image_log_limit=missing_image_log_limit,
            accepted_sample_limit=accepted_sample_limit,
        )

    def __getitem__(self, item):
        item_dict = super().__getitem__(item)

        image = item_dict['img']
        ref_image = item_dict['refimg']
        description = item_dict['caption']
        texts = item_dict['texts']
        for text in texts:
            description = description.replace('*', text, 1)

        if item_dict['glyphs']:
            glyph_img = np.sum(item_dict['glyphs'], axis=0)
            glyph_img = np.tile(glyph_img, (1, 1, 3))
        else:
            height, width = image.shape[:2]
            glyph_img = np.zeros((height, width, 3), dtype=np.float32)

        hint = item_dict['hint']
        hint = np.tile(hint, (1,1,3))

        if glyph_img.shape[:2] != (self.condition_size, self.condition_size):
            glyph_img = cv2.resize(
                glyph_img,
                (self.condition_size, self.condition_size),
                interpolation=cv2.INTER_LINEAR,
            )

        # Randomly drop text or image
        drop_text = random.random() < self.drop_text_prob
        drop_image = random.random() < self.drop_image_prob
        if drop_text:
            description = ""
        if drop_image:
            condition_img = Image.new(
                "RGB", (glyph_img.shape[1], glyph_img.shape[0]), (0, 0, 0)
            )
            condition_img = np.array(condition_img)
        else:
            condition_img = glyph_img

        return {
            "image": self.to_tensor(image),
            "ref_image": self.to_tensor(ref_image),
            "condition": self.to_tensor(condition_img),
            "hint": self.to_tensor(hint),
            "description": description,
            "img_path": item_dict.get('img_path', ''),
            "ref_path": item_dict.get('ref_path', ''),
            "texts": item_dict['texts'],
        }
