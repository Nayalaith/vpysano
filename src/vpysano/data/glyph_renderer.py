"""Render line and polygon-aligned glyph images for text editing."""

import cv2
import numpy as np
from PIL import Image, ImageDraw


def insert_spaces(text: str, count: int) -> str:
    """Insert ``count`` spaces between adjacent characters."""
    if count == 0:
        return text
    return (" " * count).join(text)


def draw_glyph2(
    font,
    text,
    polygon,
    vertAng=10,
    scale=1,
    width=512,
    height=512,
    add_space=True,
):
    """Render text aligned to its annotated polygon."""
    enlarged_polygon = polygon * scale
    rect = cv2.minAreaRect(enlarged_polygon)
    box = cv2.boxPoints(rect).astype(np.int32)
    box_width, box_height = rect[1]
    angle = rect[2]
    if angle < -45:
        angle += 90
    angle = -angle
    if box_width < box_height:
        angle += 90

    vertical = False
    if abs(angle) % 90 < vertAng or abs(90 - abs(angle) % 90) % 90 < vertAng:
        polygon_width = max(box[:, 0]) - min(box[:, 0])
        polygon_height = max(box[:, 1]) - min(box[:, 1])
        border_margin = max(2, scale)
        touches_border = (
            np.min(enlarged_polygon[:, 0]) <= border_margin
            or np.min(enlarged_polygon[:, 1]) <= border_margin
            or np.max(enlarged_polygon[:, 0]) >= width * scale - border_margin
            or np.max(enlarged_polygon[:, 1]) >= height * scale - border_margin
        )
        strong_vertical = polygon_height >= polygon_width * 2.0
        if strong_vertical and not touches_border:
            vertical = True
            angle = 0
        elif polygon_height > polygon_width:
            angle = 0

    image = Image.fromarray(np.zeros((height * scale, width * scale, 3), np.uint8))
    measurement_image = Image.new("RGB", image.size, "white")
    draw = ImageDraw.Draw(measurement_image)
    _, _, measured_width, measured_height = draw.textbbox(
        xy=(0, 0), text=text, font=font
    )
    text_width_at_box_height = min(box_width, box_height) * (
        measured_width / measured_height
    )

    if text_width_at_box_height <= max(box_width, box_height):
        if len(text) > 1 and not vertical and add_space:
            for candidate in range(1, 100):
                spaced = insert_spaces(text, candidate)
                _, _, candidate_width, candidate_height = draw.textbbox(
                    xy=(0, 0), text=spaced, font=font
                )
                if min(box_width, box_height) * (
                    candidate_width / candidate_height
                ) > max(box_width, box_height):
                    break
            text = insert_spaces(text, candidate - 1)
        font_size = min(box_width, box_height) * 0.80
    else:
        shrink = 0.75 if vertical else 0.85
        font_size = (
            min(box_width, box_height)
            / (text_width_at_box_height / max(box_width, box_height))
            * shrink
        )
    rendered_font = font.font_variant(size=int(font_size))

    left, top, right, bottom = rendered_font.getbbox(text)
    text_width = right - left
    text_height = bottom - top
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    if not vertical:
        draw.text(
            (rect[0][0] - text_width // 2, rect[0][1] - text_height // 2 - top),
            text,
            font=rendered_font,
            fill=(255, 255, 255, 255),
        )
    else:
        x_start = min(box[:, 0]) + polygon_width // 2 - text_height // 2
        y_start = min(box[:, 1])
        for character in text:
            draw.text(
                (x_start, y_start),
                character,
                font=rendered_font,
                fill=(255, 255, 255, 255),
            )
            _, _, _, character_bottom = rendered_font.getbbox(character)
            y_start += character_bottom

    rotated_layer = layer.rotate(
        angle, expand=1, center=(rect[0][0], rect[0][1])
    )
    x_offset = int((image.width - rotated_layer.width) / 2)
    y_offset = int((image.height - rotated_layer.height) / 2)
    image.paste(rotated_layer, (x_offset, y_offset), rotated_layer)
    return np.expand_dims(np.asarray(image.convert("1")), axis=2).astype(np.float64)


__all__ = ["draw_glyph2", "insert_spaces"]
