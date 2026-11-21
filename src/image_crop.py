from PIL.Image import Image

def crop_image(
    image: Image,
    x_min: int,
    x_max: int,
    y_min: int,
    y_max: int,
) -> Image:
    """Return the part of the image inside the bounding box."""
    width, height = image.size

    if not (0 <= x_min < x_max <= width and 0 <= y_min < y_max <= height):
        raise ValueError("The bounding box must have a positive size and fit inside the image.")

    return image.crop((x_min, y_min, x_max, y_max))