# Two-Pass Header Scan and Raw-Frame Pipe to FFmpeg

An Image Sequence may contain tens of thousands of high-resolution photos split across rolled-over camera subdirectories (`100CANON/IMG_9999.JPG` → `101CANON/IMG_0001.JPG`). We split execution into a lightweight **Pass 1** that reads only image headers and EXIF tags across all files, followed by a bounded-memory **Pass 2** that decodes, normalizes, resizes, overlays, and pipes raw `rgb24` frames one by one into an `ffmpeg` subprocess over stdin.

## Considered Options

- **`ffmpeg` glob / image2 / concat demuxer**: rejected because filename globbing misorders camera rollover folders, cannot perform per-frame EXIF linear-light EV math or dynamic Day-Progress Dial vector rendering without brittle multi-thousand-stage filtergraphs, and cannot provide an instant `--dry-run` anomaly report.
- **Writing processed intermediate frames to disk**: rejected because materializing tens of thousands of temporary lossless frames requires tens to hundreds of gigabytes of scratch disk and doubles I/O time.

## Consequences

- Sequence-wide quantities (chronological order, median Capture Cadence, Temporal Gaps, dominant aspect ratio, and P90 Reference Exposure) are known accurately before frame 1 is encoded, powering `--dry-run` with the exact same Pass-1 logic.
- Peak RAM stays bounded to a single decoded Source Image and Video Frame regardless of sequence length, with zero temporary image files on disk.
