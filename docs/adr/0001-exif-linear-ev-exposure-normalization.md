# EXIF Linear-Light EV Exposure Normalization Anchored at P90

Time-lapse sequences spanning dawn, midday, sunset, and night must preserve real **Scene Illumination** (dark scenes remain dark, bright scenes remain bright) while optionally compensating for camera exposure shifts across frames. We normalize exposure by converting each frame from sRGB to linear light and scaling R, G, and B equally by `2 ** clamp(EV_100,i - EV_ref, -max_ev_shift, +max_ev_shift)`, where `EV_100` is computed strictly from physical EXIF `(ExposureTime, FNumber, ISO)` and `EV_ref` is the 90th percentile (P90) of sequence `EV_100`.

## Considered Options

- **Pixel-histogram / rolling luminance equalization**: rejected because equalizing pixel brightness stretches dark night frames into noisy "high-key" gray and flattens real weather and sunset lighting transitions.
- **Anchoring `EV_ref` to Frame #1**: rejected because sequences starting at night or pre-dawn (high ISO / long shutter, low `EV_100`) apply massive positive gain to daytime shots and clip them to white.
- **Including `ExposureBiasValue` in `EV_100`**: rejected because exposure bias shifts are already physically realized in recorded shutter speed, aperture, or ISO and would be double-counted.

## Consequences

- Frames captured with identical manual exposure settings receive an exact `1.0x` multiplier (`0 EV` shift), leaving natural lighting and color temperature untouched.
- Because 8-bit raster inputs have limited dynamic range and unrecoverable clipped highlights, extreme multi-stop auto-exposure swings between noon and midnight require the configurable symmetric EV clamp (`±4.0` stops by default) to avoid crushing night frames to pure `(0, 0, 0)` black.
