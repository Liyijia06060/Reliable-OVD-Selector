"""Draw real prediction records only."""

from pathlib import Path
from PIL import Image, ImageDraw
from ..candidates.schema import image_id


def draw_predictions(images, predictions, output):
    from ..upstream.extraction import image_paths

    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    saved = []
    for p in image_paths(images):
        image = Image.open(p).convert("RGB")
        draw = ImageDraw.Draw(image)
        for row in predictions:
            if int(row["image_id"]) != image_id(p):
                continue
            x, y, w, h = row["bbox"]
            label = str(row.get("open_label", row.get("label", row.get("category_id", ""))))
            draw.rectangle([x, y, x + w, y + h], outline="#23b990", width=3)
            draw.text((x, max(0, y - 14)), label + " " + format(row["score"], ".3f"), fill="#23b990")
        dest = out / (p.stem + ".png")
        image.save(dest)
        saved.append(str(dest))
    return saved
