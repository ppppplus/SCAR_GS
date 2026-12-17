"""Numbered SAM-region inputs for spatial VLM verification."""
import numpy as np
from PIL import Image, ImageDraw

REGION_PROMPT = (
    'Images 1 and 2 show BEFORE and AFTER at the same camera; BEFORE is a reconstruction. '
    'Images 3 and 4 repeat them with colored SAM regions and numeric IDs. IDs are local to each image. '
    'Identify each physical articulated part that actually moved between states. '
    'For each instance select ALL region IDs covering its MOVING surfaces in BEFORE and AFTER. '
    'Group the door panel, handle and its moving edges as ONE instance. '
    'Exclude the stationary body, frame, shelves/interior revealed by opening, walls and floor. '
    'Do not confuse newly visible stationary interiors with the moving door. '
    'Ignore rendering blur, holes and lighting. Judge motion from the original pair. '
    'Return JSON: {"changes": [{"description": "short object-part name", '
    '"motion": "rotate or translate or uncertain", "confidence": 0.0, '
    '"before_ids": [1,2], "after_ids": [3,4]}]}. '
    'Use only provided region IDs. If the moving part cannot be localized in BOTH images, omit it. '
    'Return an empty changes list if no physical motion is supported. Do not invent parts.'
)


def numbered_regions(rgb, ids):
    array = np.uint8(np.clip(rgb, 0, 1) * 255)
    labels = [int(i) for i in np.unique(ids) if i >= 0 and (ids == i).sum() >= 20]
    colors = np.random.default_rng(42).integers(40, 240, (max(labels, default=0) + 1, 3))
    for i in labels:
        mask = ids == i
        array[mask] = np.uint8(array[mask] * 0.7 + colors[i] * 0.3)
    scale = 3
    image = Image.fromarray(array).resize((array.shape[1] * scale, array.shape[0] * scale))
    draw = ImageDraw.Draw(image)
    for i in labels:
        y, x = np.where(ids == i)
        k = np.argmin((x - np.median(x)) ** 2 + (y - np.median(y)) ** 2)
        xy = (int(x[k]) * scale, int(y[k]) * scale)
        box = draw.textbbox(xy, str(i))
        draw.rectangle((box[0]-2, box[1]-2, box[2]+2, box[3]+2), fill='black')
        draw.text(xy, str(i), fill='white')
    return image, labels
