# `i2v` Specification

## 1. Purpose & Scope

`i2v` is a command-line tool that compiles an **Image Sequence** of thousands or tens of thousands of stationary-camera **Source Images** into a single `.mp4` time-lapse video.

- **In scope**: recursive directory discovery, EXIF-based chronological sorting, robust **Capture Cadence** inference, **Temporal Gap** detection and **Gap Slate** insertion, opt-in EXIF-driven **Exposure Normalization**, aspect-ratio conforming, bounding-preset or explicit resolution scaling, localized **Timestamp Overlay** (`en`, `de`), **Day-Progress Dial**, bounded-memory two-pass execution, and dry-run sequence inspection.
- **Out of scope**: camera RAW decoding, pixel-feature optical image registration/stabilization, pixel-histogram auto-leveling, and audio tracks.

## 2. CLI Interface

```text
i2v <input_dir> [-o <output.mp4>] [options]
```

### Arguments & Options

| Flag / Argument | Default | Description |
|---|---|---|
| `<input_dir>` | *(required)* | Root directory scanned for Source Images. |
| `-o`, `--output <path>` | *(required unless `--dry-run`)* | Destination `.mp4` video path. Fails if the file already exists unless `--overwrite` is given. |
| `--overwrite` | `false` | Permit overwriting an existing `--output` file. |
| `--no-recursive` | `false` | Scan only the top level of `<input_dir>` instead of recursing into subdirectories. |
| `--skip-invalid` | `false` | Warn and skip unreadable/corrupt matching image files or files missing an EXIF capture timestamp instead of failing fast. |
| `--dry-run` | `false` | Execute Pass 1 only, print the sequence and anomaly summary, and exit without encoding video. |
| `--cadence <duration>` | *(inferred)* | Override automatic Capture Cadence inference (accepts positive seconds such as `300` or unit-suffixed durations `<N>s`, `<N>m`, `<N>h`). |
| `--gap-multiplier <float>` | `1.5` | Threshold multiplier (`> 1.0`): adjacent frames with `Δt > gap_multiplier * cadence` form a Temporal Gap. |
| `--gap-mode <slate\|none>` | `slate` | Insert synthetic Gap Slate frames at each Temporal Gap (`slate`) or stitch directly across gaps (`none`). Detected gaps are always reported in console output when a cadence is available. |
| `--gap-slate-seconds <float>` | `2.0` | Playback duration (`> 0`) of each inserted Gap Slate in seconds (`max(1, round(gap_slate_seconds * fps))` frames). |
| `--normalize-exposure` | `false` | Enable EXIF linear-light EV Exposure Normalization. |
| `--max-ev-shift <float>` | `4.0` | Symmetric clamp ceiling (`>= 0`, in EV stops) applied during Exposure Normalization. |
| `--aspect-mismatch <pad\|crop\|fail>` | `pad` | Policy when a Source Image's oriented aspect ratio differs from the target canvas: `pad` (fit centered on black bars, logging a warning), `crop` (center-crop to fill), or `fail` (abort). Stretching is never performed. |
| `--resolution <preset\|WxH>` | `720p` | Output sizing. Presets: `720p` (`1280×720`), `1080p` (`1920×1080`), `1440p` (`2560×1440`), `4k` (`3840×2160`), `original`, or explicit `<width>x<height>` (positive even integers). |
| `--fps <number>` | `10` | Output playback frame rate (`> 0`). Each valid Source Image emits exactly one Video Frame. |
| `--codec <h264\|h265>` | `h264` | Video compression codec inside `.mp4` (`h264` via `libx264` or `h265` via `libx265` with `hvc1` tag). |
| `--crf <int>` | `23` (`h264`) / `28` (`h265`) | Constant Rate Factor override passed to the video encoder. |
| `--lang <en\|de>` | `en` | Localization language for Timestamp Overlays and Gap Slates. |
| `--no-timestamp` | `false` | Disable the Timestamp Overlay (enabled by default). |
| `--no-day-dial` | `false` | Disable the Day-Progress Dial (enabled by default). |
| `--timestamp-position <corner>` | `bottom-left` | Corner placement for the Timestamp Overlay: `bottom-left`, `bottom-right`, `top-left`, `top-right`. |
| `--dial-position <corner>` | `bottom-right` | Corner placement for the Day-Progress Dial: `bottom-left`, `bottom-right`, `top-left`, `top-right`. |
| `--timestamp-scale <float>` | `1.0` | Relative size multiplier (`> 0`) for the Timestamp Overlay (`1.0` = base text height of `3.5%` of `min(output_width, output_height)`). |
| `--dial-scale <float>` | `1.0` | Relative size multiplier (`> 0`) for the Day-Progress Dial (`1.0` = base outer diameter of `6.0%` of `min(output_width, output_height)`). |

## 3. Pass 1 — Discovery, Metadata & Sequence Analysis

1. **File Discovery**:
   - Traverse `<input_dir>` recursively by default (or top-level only with `--no-recursive`).
   - Match raster image extensions case-insensitively: `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.webp`, `.png`. Non-matching files are ignored.
   - Read only image headers and EXIF metadata during Pass 1 (no full pixel decoding).

2. **Timestamps, Timezones & Orientation**:
   - Extract local capture timestamp from EXIF `DateTimeOriginal` (incorporating `SubSecTimeOriginal` when present), falling back only to `DateTimeDigitized`. Filesystem modification/creation times are never used.
   - Retain the camera's local wall-clock date/time for overlays and Day-Progress Dial calculations. When `OffsetTimeOriginal` (or matching digitized offset) is present on both images of an adjacent pair, compute elapsed `Δt` between true instants so daylight-saving transitions do not trigger false gaps; otherwise compute `Δt` from naive local wall-clock times.
   - Apply EXIF `Orientation` (`1`–`8`) conceptually in Pass 1 to record each image's true oriented `(width, height)`.
   - Unreadable/corrupt matching files or files missing an EXIF capture timestamp cause an immediate error naming the offending path(s), unless `--skip-invalid` is set (which logs a warning and excludes them).
   - Fewer than **2** valid Source Images after filtering is always a fatal error.

3. **Chronological Ordering**:
   - Sort valid Source Images by capture timestamp ascending (using offset-aware instants only when all valid images carry offsets, otherwise local wall-clock timestamp), breaking ties deterministically by normalized POSIX path relative to `<input_dir>`.

4. **Capture Cadence & Temporal Gaps**:
   - Compute consecutive pairwise elapsed intervals `Δt_i = t_i - t_{i-1}` for all sorted adjacent pairs.
   - Unless `--cadence` is explicitly provided, infer **Capture Cadence** as `median(Δt_i)`. This estimator is invariant to recording pauses and clock-phase shifts across restarted capture sessions.
   - If `inferred_cadence <= 0` and `--cadence` was not supplied:
     - Fail with a clear diagnostic when `--gap-mode slate` is active.
     - Log a warning and proceed without gap detection when `--gap-mode none` is explicitly set.
   - Every adjacent pair with `Δt_i > gap_multiplier * cadence` is recorded as a **Temporal Gap**.
   - Sub-cadence intervals (`Δt_i <= cadence`) never drop Source Images; every valid Source Image is preserved in sequence order.

5. **Aspect Ratio & Output Dimensions**:
   - Group oriented image aspect ratios (`width / height`, treating ratios within `0.5%` relative difference as identical to tolerate camera even-pixel rounding) and select the **dominant aspect ratio** by highest Source Image count (ties broken by largest pixel area, then earliest image).
   - Resolve target output `(output_width, output_height)`:
     - **Named presets** (`720p` = `1280×720`, `1080p` = `1920×1080`, `1440p` = `2560×1440`, `4k` = `3840×2160`): apply orientation-agnostically (`long_edge ≤ preset_long`, `short_edge ≤ preset_short`) to the dominant aspect ratio **without upscaling** beyond the dominant group's maximum dimensions, then round both dimensions to the nearest positive even integers (`>= 2`).
     - **`original`**: use the dominant aspect-ratio group's maximum `(width, height)`, rounded to positive even integers.
     - **Explicit `WxH`**: validate that `W` and `H` are positive even integers and use `(W, H)` directly as the target canvas (applying `--aspect-mismatch` whenever a Source Image's aspect ratio differs from `W / H`).
   - If any Source Image differs from the target aspect ratio beyond `0.5%` and `--aspect-mismatch fail` is set, abort in Pass 1 before encoding.

6. **Exposure Normalization Parameters (when `--normalize-exposure` is set)**:
   - Compute physical sensor exposure in stops from EXIF `ExposureTime` (`t`), `FNumber` (`N`), and `ISO` (`PhotographicSensitivity` / `ISOSpeedRatings`), deliberately ignoring `ExposureBiasValue` to avoid double-counting physical exposure shifts:
     `EV_100 = log2(N^2 / t) - log2(ISO / 100)`
   - If `FNumber` is absent across the sequence (fixed-aperture camera) while `ExposureTime` and `ISO` are present, treat `N = 1.0` uniformly so relative `ΔEV` remains exact.
   - Compute **Reference Exposure** `EV_ref` as the **90th percentile (P90)** of valid `EV_100` values across the sequence (anchoring to low-gain / bright-scene settings so dark starts never blow out daytime highlights).
   - Individual Source Images missing usable exposure tags log a warning and receive `ΔEV_i = 0.0`.
   - For each image with valid `EV_100,i`, compute clamped linear gain:
     `ΔEV_i = clamp(EV_100,i - EV_ref, -max_ev_shift, +max_ev_shift)`
     `gain_i = 2 ** ΔEV_i`

7. **Summary & `--dry-run`**:
   - Print sequence span, valid/skipped counts, inferred/configured Capture Cadence, detected Temporal Gaps (with timestamps and skipped durations), target output resolution, mismatched-aspect frame count, Exposure Normalization summary (when enabled), total output Video Frames, and playback duration. Exit `0` here if `--dry-run` is set.

## 4. Pass 2 — Streaming Frame Processing & Encoding

Pass 2 processes one Source Image at a time with `O(1)` frame memory and streams raw `rgb24` frames directly to `ffmpeg` via stdin pipe.

1. **Decode & Orient**:
   - Decode the Source Image, apply EXIF `Orientation`, and convert to 8-bit `sRGB` (compositing any alpha transparency onto opaque black `#000000`).

2. **Exposure Normalization (when enabled)**:
   - Decode `sRGB` channel values `[0, 255]` into linear light `[0.0, 1.0]` using the standard piecewise sRGB transfer function.
   - Multiply R, G, and B equally by `gain_i` (luminance-only scaling, preserving color temperature), clamp to `[0.0, 1.0]`, and re-encode to `sRGB`.

3. **Aspect-Ratio Conforming & Resize**:
   - Conform to `(output_width, output_height)` without geometric stretching:
     - `pad`: scale proportionally to fit inside `(output_width, output_height)` and center on `#000000` black bars.
     - `crop`: scale proportionally to cover `(output_width, output_height)` and center-crop excess edges.

4. **Overlays on Source Image Frames**:
   - All overlay dimensions, padding, stroke widths, and screen-edge margins derive from `short_edge = min(output_width, output_height)` for resolution-agnostic sizing.
   - **Timestamp Overlay** (active unless `--no-timestamp`):
     - `en`: `<Mon|Tue|Wed|Thu|Fri|Sat|Sun> YYYY-MM-DD HH:MM`
     - `de`: `<Mo|Di|Mi|Do|Fr|Sa|So> DD.MM.YYYY HH:MM`
     - Rendered in a bundled monospace font (base height `timestamp_scale * 0.035 * short_edge`) inside a semi-transparent dark rounded pill at `--timestamp-position`.
   - **Day-Progress Dial** (active unless `--no-day-dial`):
     - Rendered as a circular ring outline (outer diameter `dial_scale * 0.06 * short_edge`) containing a clockwise-filling pie sector starting at 12 o'clock, with fill fraction `(hour * 3600 + minute * 60 + second) / 86400` (`00:00` empty, `24:00` full), inside a semi-transparent dark rounded pill at `--dial-position`.
   - **Same-corner layout**: when both overlays are active and assigned to the same corner, render them side-by-side inside a single non-overlapping pill container.

5. **Gap Slate Frames (when `--gap-mode slate`)**:
   - Immediately before rendering frame `i` across a Temporal Gap `(i-1, i)`, emit `max(1, round(gap_slate_seconds * fps))` identical synthetic frames on a `#141414` dark background with centered typography scaled to `short_edge`:
     - Header line: `GAP · +<human_duration>` (`en`) or `LÜCKE · +<human_duration>` (`de`)
     - Range line: `<formatted t_{i-1}> → <formatted t_i>` localized per `--lang`
   - Suppress corner Timestamp Overlay and Day-Progress Dial on Gap Slate frames.

6. **Video Encoding**:
   - Container: `.mp4` with `-movflags +faststart`, pixel format `yuv420p`, frame rate `--fps`, no audio (`-an`).
   - Codecs:
     - `h264`: `libx264`, default `CRF 23` (or `--crf`).
     - `h265`: `libx265` with `-tag:v hvc1`, default `CRF 28` (or `--crf`).
