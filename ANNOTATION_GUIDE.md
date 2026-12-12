# Annotation guide
- Use polygon masks (Ultralytics YOLO Segmentation format).
- Label only visible, identifiable pixels; do not guess hidden geometry.
- Classes: generator, pallet, window, hook, structure, terrain.
- `structure`: major man-made structures such as walls, buildings and tiles.
- `terrain`: natural/environmental ground or large natural obstacles.
- Keep class definitions consistent. Leave uncertain objects unlabeled for review.
- Split validation data by match/recording, not adjacent frames.
