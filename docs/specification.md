# `i2v` Specification

## 1. Purpose & Scope

`i2v` is a command-line tool that compiles an **Image Sequence** of thousands or tens of thousands of stationary-camera **Source Images** into a single `.mp4` time-lapse video.

- **In scope**: recursive directory discovery, EXIF-based chronological sorting, recurring **Capture Window** filtering, robust **Capture Cadence** inference, **Temporal Gap** detection and **Gap Slate** insertion, opt-in EXIF-driven **Exposure Normalization**, aspect-ratio conforming with blurred or solid-color padding, bounding-preset or explicit resolution scaling, localized **Timestamp Overlay** (`en`, `de`), **Day-Progress Dial**, bounded-memory two-pass execution with parallel Pass-2 frame rendering, per-pass TTY progress bars, and dry-run sequence inspection.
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
| `--take-window <expr>` | *(none)* | Repeatable recurring local **Capture Window** inclusion rule (`[<weekdays>] [<HH:MM>-<HH:MM>]`). When one or more are given, a Source Image must match at least one to be retained. |
| `--skip-window <expr>` | *(none)* | Repeatable recurring local **Capture Window** exclusion rule (`[<weekdays>] [<HH:MM>-<HH:MM>]`). Overrides `--take-window` on overlap. |
| `--dry-run` | `false` | Execute Pass 1 only, print the sequence and anomaly summary, and exit without encoding video. |
| `--cadence <duration>` | *(inferred)* | Override automatic Capture Cadence inference (accepts positive seconds such as `300` or unit-suffixed durations `<N>s`, `<N>m`, `<N>h`). |
| `--gap-multiplier <float>` | `1.5` | Threshold multiplier (`> 1.0`): adjacent retained Source Images with `Δt_active > gap_multiplier * cadence` form a Temporal Gap. |
| `--gap-mode <slate\|none>` | `slate` | Insert synthetic Gap Slate frames at each Temporal Gap (`slate`) or stitch directly across gaps (`none`). Detected gaps are always reported in console output when a cadence is available. |
| `--gap-slate-seconds <float>` | `2.0` | Playback duration (`> 0`) of each inserted Gap Slate in seconds (`max(1, round(gap_slate_seconds * fps))` frames). |
| `--normalize-exposure` | `false` | Enable EXIF linear-light EV Exposure Normalization. |
| `--max-ev-shift <float>` | `4.0` | Symmetric clamp ceiling (`>= 0`, in EV stops) applied during Exposure Normalization. |
| `--aspect-mismatch <pad\|crop\|fail>` | `pad` | Policy when a Source Image's oriented aspect ratio differs from the target canvas: `pad` (fit centered over a backdrop per `--pad-mode`, logging one aggregated Pass-1 `WARNING` per mismatched aspect-ratio group), `crop` (center-crop to fill, without warning), or `fail` (abort). Stretching is never performed. |
| `--pad-mode <blur\|color>` | `blur` | Backdrop fill style, applied only when `--aspect-mismatch pad` conforms a non-filling frame: `blur` (heavily blurred, darkened cover-scaled copy of the frame) or `color` (solid sRGB fill per `--pad-color`). Validated but ignored under `--aspect-mismatch crop` or `fail`. |
| `--pad-color <#RRGGBB>` | `#000000` | Case-insensitive 6-digit hex sRGB fill color for solid-color bars, applied only when `--aspect-mismatch pad` is active with `--pad-mode color`; validated but ignored under `--aspect-mismatch crop` or `fail`. Passing `--pad-color` without `--pad-mode` implies `--pad-mode color`; combining `--pad-color` with an explicit `--pad-mode blur` is a CLI validation error. |
| `--resolution <preset\|WxH>` | `720p` | Output sizing. Presets: `720p` (`1280×720`), `1080p` (`1920×1080`), `1440p` (`2560×1440`), `4k` (`3840×2160`), `original`, or explicit `<width>x<height>` (positive even integers). |
| `--fps <number>` | `10` | Output playback frame rate (`> 0`). Each decoded retained Source Image emits exactly one Video Frame (plus any Gap Slate frames). |
| `--codec <h264\|h265>` | `h264` | Video compression codec inside `.mp4` (`h264` via `libx264` or `h265` via `libx265` with `hvc1` tag). |
| `--crf <int>` | `23` (`h264`) / `28` (`h265`) | Constant Rate Factor override passed to the video encoder. |
| `--lang <en\|de>` | `en` | Localization language for Timestamp Overlays and Gap Slates. |
| `--no-timestamp` | `false` | Disable the Timestamp Overlay (enabled by default). |
| `--no-day-dial` | `false` | Disable the Day-Progress Dial (enabled by default). |
| `--timestamp-position <corner>` | `bottom-left` | Corner placement for the Timestamp Overlay: `bottom-left`, `bottom-right`, `top-left`, `top-right`. |
| `--dial-position <corner>` | `bottom-right` | Corner placement for the Day-Progress Dial: `bottom-left`, `bottom-right`, `top-left`, `top-right`. |
| `--timestamp-scale <float>` | `1.0` | Relative size multiplier (`> 0`) for the Timestamp Overlay (`1.0` = base text height of `3.5%` of `min(output_width, output_height)`). |
| `--dial-scale <float>` | `1.0` | Relative size multiplier (`> 0`) for the Day-Progress Dial (`1.0` = base outer diameter of `6.0%` of `min(output_width, output_height)`). |
| `--workers <int>` | `min(8, cpu_count)` | Worker thread count (`>= 1`, falling back to `1` if `cpu_count` is unavailable; `1` runs strictly serially) for Pass-2 per-frame CPU rendering. |
| `--no-progress` | `false` | Suppress per-pass `tqdm` progress bars on `stderr`. |

## 3. Pass 1 — Discovery, Metadata & Sequence Analysis

1. **File Discovery**:
   - Traverse `<input_dir>` recursively by default (or top-level only with `--no-recursive`).
   - Match raster image extensions case-insensitively: `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.webp`, `.png`. Non-matching files are ignored.
   - Materialize the sorted list of matching candidate paths (`N` files) before header/EXIF scanning, so Pass 1 has an exact `0..N` candidate denominator for progress reporting.
   - Read only image headers and EXIF metadata during Pass 1 (no full pixel decoding).

2. **Timestamps, Timezones & Orientation**:
   - Extract local capture timestamp from EXIF `DateTimeOriginal` (incorporating `SubSecTimeOriginal` when present), falling back only to `DateTimeDigitized`. Filesystem modification/creation times are never used.
   - Retain the naive local wall-clock capture time for Capture Window evaluation, overlays, and Day-Progress Dial calculations. When `OffsetTimeOriginal` (or matching digitized offset) is present, retain it as well for true-instant elapsed math: when both images of an adjacent pair carry offsets, compute elapsed `Δt` between true instants so daylight-saving transitions do not trigger false Temporal Gaps; otherwise compute `Δt` from naive local wall-clock times.
   - Apply EXIF `Orientation` (`1`–`8`) conceptually in Pass 1 to record each image's true oriented `(width, height)`.
   - Unreadable/corrupt matching files or files missing an EXIF capture timestamp cause an immediate error naming the offending path(s), unless `--skip-invalid` is set. Under `--skip-invalid`, each skipped image's relative POSIX path is logged at `DEBUG`, one aggregated Pass-1 `WARNING` per skip reason is emitted with counts, and the images are excluded.

3. **Capture Window Filtering & Sequence Retention**:
   - Each repeatable `--take-window <expr>` / `--skip-window <expr>` accepts a single argument string `[<weekdays>] [<HH:MM>-<HH:MM>]` (at least one component required; invalid syntax fails CLI validation):
     - `<weekdays>`: case-insensitive three-letter English names (`mon`, `tue`, `wed`, `thu`, `fri`, `sat`, `sun`), independent of `--lang`, supporting single days (`mon`), contiguous ranges including week-boundary wrap-around (`mon-fri`, `sat-sun`, `fri-mon`), and comma-separated combinations (`mon,wed,fri`, `mon-thu,sat`). Omitting `<weekdays>` applies to all seven days.
     - `<HH:MM>-<HH:MM>`: 24-hour local times with `start` in `00:00`–`23:59` and `end` in `00:00`–`24:00`, requiring `start != end` (`24:00` is permitted only as end-of-day; omitting the time range covers `00:00-24:00`).
     - Time ranges are **half-open `[start, end)`** evaluated against the Source Image's full sub-second local wall-clock capture time (`start <= t < end`).
     - Midnight-wrapping ranges (`start > end`) use **start-weekday ownership**: each listed weekday `D` spans continuously from `D start` into `(D + 1) end`.
   - The **active weekly schedule** is the union of all `--take-window` spans (or the full week when no `--take-window` is given) minus the union of all `--skip-window` spans.
   - Precedence: a valid Source Image is **retained** iff `(no --take-window given OR matches at least one --take-window) AND (matches no --skip-window)`.
   - Fail fast in Pass 1 if `--take-window` / `--skip-window` leaves zero active minutes in the week.
   - Fewer than **2** retained valid Source Images (after `--skip-invalid` exclusion and any Capture Window filtering) is always a fatal error.
   - All downstream Pass 1 and Pass 2 stages (sorting, Capture Cadence inference, Temporal Gap detection, dominant aspect-ratio selection, and `EV_ref` P90 Exposure Normalization) operate strictly on the retained Source Images.

4. **Chronological Ordering**:
   - Sort retained Source Images by capture timestamp ascending (using offset-aware instants only when all retained images carry offsets, otherwise local wall-clock timestamp), breaking ties deterministically by normalized POSIX path relative to `<input_dir>`.

5. **Capture Cadence & Temporal Gaps**:
   - For each sorted adjacent retained pair `(i-1, i)`, compute:
     - Elapsed duration `Δt_i` (between true UTC instants when both images carry EXIF offsets so daylight-saving transitions do not trigger false Temporal Gaps, otherwise between naive local wall-clock times).
     - Active schedule elapsed duration `Δt_active,i`: equal to `Δt_i` when no Capture Windows are configured or when the entire span between image `i-1` and image `i` lies inside the active weekly schedule; otherwise, when both images carry EXIF offsets, the integral of active weekly schedule time across the true instant interval `[t_{i-1}, t_i)` (evaluated at the local wall-clock time along the interval), or across naive `[local_{i-1}, local_i)` when offsets are absent (`0` if `local_i <= local_{i-1}`). When the two images carry different EXIF UTC offsets (`offset_{i-1} != offset_i`), the local clock transition instant inside the interval is not observable from EXIF, so `Δt_active,i` is the minimum over every candidate transition instant `τ` in `[t_{i-1}, t_i]` of `I([t_{i-1}, τ), offset_{i-1}) + I([τ, t_i), offset_i)`, where `I(span, offset)` is the active weekly schedule integral of `span` evaluated at local wall-clock times obtained by applying that single constant `offset`; because both assumed clocks advance at the same rate, this minimum is attained at an interval endpoint or at a point where either assumed local clock crosses an active-schedule boundary, so it is found by evaluating that expression only at the two endpoints and at the weekly boundaries shifted into the interval, in time proportional to the number of weekly boundaries rather than to the length of the span, and it reduces to the single value above when the offsets are equal; when the resulting interval is non-increasing (`t_i <= t_{i-1}`), `Δt_active,i = 0`.
   - Unless `--cadence` is explicitly provided, infer **Capture Cadence** as `median(Δt_active,i)`. This estimator is invariant to recording pauses and clock-phase shifts across restarted capture sessions.
   - If `inferred_cadence <= 0` and `--cadence` was not supplied:
     - Fail with a clear diagnostic when `--gap-mode slate` is active.
     - Log a warning and proceed without gap detection when `--gap-mode none` is explicitly set.
   - Every adjacent retained pair with `Δt_active,i > gap_multiplier * cadence` is recorded as a **Temporal Gap** carrying wall-clock skipped duration `Δt_i`, so routine Capture Window exclusions stitch seamlessly without Gap Slates, while genuine camera outages inside active windows emit Temporal Gaps whose displayed skipped duration matches `t_{i-1} → t_i`.
   - Sub-cadence intervals (`Δt_active,i <= cadence`) never drop Source Images; every retained Source Image is preserved in sequence order.

6. **Aspect Ratio & Output Dimensions**:
   - Group oriented image aspect ratios across the retained Source Images (`width / height`, treating ratios within `0.5%` relative difference as identical to tolerate camera even-pixel rounding) and select the **dominant aspect ratio** by highest Source Image count (ties broken by largest pixel area, then earliest image).
   - Resolve target output `(output_width, output_height)`:
     - **Named presets** (`720p` = `1280×720`, `1080p` = `1920×1080`, `1440p` = `2560×1440`, `4k` = `3840×2160`): apply orientation-agnostically (`long_edge ≤ preset_long`, `short_edge ≤ preset_short`) to the dominant aspect ratio **without upscaling** beyond the dominant group's maximum dimensions, then round both dimensions to the nearest positive even integers (`>= 2`).
     - **`original`**: use the dominant aspect-ratio group's maximum `(width, height)`, rounded to positive even integers.
     - **Explicit `WxH`**: validate that `W` and `H` are positive even integers and use `(W, H)` directly as the target canvas (applying `--aspect-mismatch` whenever a Source Image's aspect ratio differs from `W / H`).
   - When any retained Source Image differs from the target aspect ratio beyond `0.5%`:
     - `--aspect-mismatch fail`: abort in Pass 1 before encoding.
     - `--aspect-mismatch pad`: log individual mismatched relative POSIX paths at `DEBUG` and emit **one `WARNING` per non-target aspect-ratio group** in Pass 1 with the group's count and dimensions (`blur` and `color` pad modes alike).
     - `--aspect-mismatch crop`: emit no aspect-mismatch warning.

7. **Exposure Normalization Parameters (when `--normalize-exposure` is set)**:
   - Compute physical sensor exposure in stops from EXIF `ExposureTime` (`t`), `FNumber` (`N`), and `ISO` (`PhotographicSensitivity` / `ISOSpeedRatings`), deliberately ignoring `ExposureBiasValue` to avoid double-counting physical exposure shifts:
     `EV_100 = log2(N^2 / t) - log2(ISO / 100)`
   - If `FNumber` is absent across the sequence (fixed-aperture camera) while `ExposureTime` and `ISO` are present, treat `N = 1.0` uniformly so relative `ΔEV` remains exact.
   - Compute **Reference Exposure** `EV_ref` as the **90th percentile (P90)** of valid `EV_100` values across the retained sequence (anchoring to low-gain / bright-scene settings so dark starts never blow out daytime highlights).
   - Individual retained Source Images missing usable exposure tags receive `ΔEV_i = 0.0`; per-file relative POSIX paths are logged at `DEBUG` and **one aggregated Pass-1 `WARNING`** is emitted with the missing-tag image count (alongside the existing single sequence-level warning when zero retained images have usable exposure tags).
   - For each image with valid `EV_100,i`, compute clamped linear gain:
     `ΔEV_i = clamp(EV_100,i - EV_ref, -max_ev_shift, +max_ev_shift)`
     `gain_i = 2 ** ΔEV_i`

8. **Summary & `--dry-run`**:
   - Print sequence span, retained/skipped counts, inferred/configured Capture Cadence, detected Temporal Gaps (with timestamps and skipped durations), target output resolution, mismatched-aspect frame count, Exposure Normalization summary (when enabled), total output Video Frames, and playback duration. Exit `0` here if `--dry-run` is set.
   - When neither `--take-window` nor `--skip-window` is supplied, the summary layout is unchanged; when at least one window option is supplied, append `, <filtered> filtered` to the `Image Sequence:` headline and include a `Capture Windows:` line displaying the configured take/skip windows.

## 4. Pass 2 — Streaming Frame Processing & Encoding

Pass 2 executes the stateless per-image CPU stages (Decode & Orient, Exposure Normalization, Aspect-Ratio Conforming & Resize, and Overlays) across `--workers` worker threads (default `min(8, cpu_count)`; `1` = strictly serial) with a bounded lookahead window of at most `2 * workers` frames in flight when `workers > 1` (and a single frame under `--workers 1`), keeping memory `O(1)` independent of sequence length. The coordinator recomputes boundary Temporal Gaps between the last emitted Source Image and the current Source Image using the criterion from §3.5 (`Δt_active > gap_multiplier * cadence`) and the wall-clock `Δt` skipped duration, emits any preceding Gap Slate frames, and streams raw `rgb24` frames into `ffmpeg` via stdin pipe strictly in sequence order.

1. **Decode & Orient**:
   - Decode the Source Image, apply EXIF `Orientation`, and convert to 8-bit `sRGB` (compositing any alpha transparency onto opaque black `#000000`).
   - Under `--skip-invalid`, a retained Source Image that fails full pixel decoding in Pass 2 is logged at `DEBUG` with its relative POSIX path, skipped (reconciling the Pass-2 progress bar's expected total), and counted; if the skipped decode count is `> 0`, **one aggregated `WARNING`** is emitted at the end of Pass 2 (zero per-frame `WARNING` lines during Pass 2).

2. **Exposure Normalization (when enabled)**:
   - Decode `sRGB` channel values `[0, 255]` into linear light `[0.0, 1.0]` using the standard piecewise sRGB transfer function.
   - Multiply R, G, and B equally by `gain_i` (luminance-only scaling, preserving color temperature), clamp to `[0.0, 1.0]`, and re-encode to `sRGB`.

3. **Aspect-Ratio Conforming & Resize**:
   - Conform to `(output_width, output_height)` without geometric stretching:
     - `pad`: scale proportionally (Lanczos) to fit inside `(output_width, output_height)`, producing the sharp foreground `fg`. When `fg` already fills `(output_width, output_height)`, emit `fg` directly without generating a backdrop. Otherwise:
       - `--pad-mode blur` (default): bilinear-scale and center-crop `fg` (post-Exposure Normalization, pre-Overlays) to cover `(max(1, output_width // 8), max(1, output_height // 8))`, apply Gaussian blur with radius `max(1, round(0.06 * short_edge)) / 8` (where `short_edge = min(output_width, output_height)`), darken RGB channels by `95 / 255` (matching the `(0, 0, 0, 160)` overlay pill scrim), bilinear-upsample to `(output_width, output_height)`, and composite `fg` centered on top.
       - `--pad-mode color`: center `fg` on a solid `--pad-color` canvas (`#000000` by default).
     - `crop`: scale proportionally (Lanczos) to cover `(output_width, output_height)` and center-crop excess edges.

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

## 5. Console Streams, Logging & Progress Bars

- **`stdout` vs `stderr` separation**: `stdout` carries exclusively the Pass 1 summary so callers can pipe it cleanly; all console diagnostics and `tqdm` progress bars render exclusively on `stderr`, never `stdout` (`i2v`'s default `stderr` log handler renders `INFO`, `WARNING`, and `ERROR` records, while caller-configured handlers attached to the `"i2v"` logger receive `DEBUG`, `INFO`, `WARNING`, and `ERROR` records according to the caller's own configuration).
- **Per-pass `tqdm` progress bars**:
  - Active only when `--no-progress` is `false`, `stderr` is an interactive TTY, and the `"i2v"` package logger has no caller-configured handlers; completely suppressed otherwise (emitting zero progress control characters or carriage returns on redirected output).
  - **Pass 1 bar**: tracks scanned candidate files (`0..N`); auto-clears on completion (`leave=False`) during `--dry-run` so only the summary remains visible, and remains visible at `100%` (`leave=True`) during a full run.
  - **Pass 2 bar**: tracks emitted Video Frames (Source Image frames + Gap Slate frames) against Pass 1's planned total, dynamically reconciling `total` if Pass-2 `--skip-invalid` decode skips alter the emitted frame count so the bar finishes at `100%`, and remains visible (`leave=True`).
  - **Active-bar log routing**: whenever a progress bar is active, the default `stderr` log handler writes through `tqdm.write(..., file=sys.stderr)` so diagnostic messages do not collide with rendered progress bars and never reach `stdout`.
- **Bounded `O(1)` warning volume**: per-image diagnostic events never scale `WARNING` output with sequence length; individual relative POSIX paths are logged at `DEBUG`, while `WARNING` output is bounded to Pass-1 category/group summaries (plus at most one end-of-Pass-2 decode-skip summary under `--skip-invalid`).
