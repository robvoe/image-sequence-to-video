# Image Sequence to Video

Compiles chronological series of stationary-camera photographs into time-lapse videos while preserving natural scene lighting and surfacing timeline continuity.

## Language

### Sequence & Continuity

**Image Sequence**:
A chronological series of photographs captured from a single stationary camera position to be compiled into one time-lapse video.
_Avoid_: Photo batch, recording, clip

**Source Image**:
An input photograph file on disk carrying pixel data and capture metadata.
_Avoid_: Input frame, raw frame

**Video Frame**:
A single rendered raster image emitted into the output video stream, produced either from a Source Image or as a synthetic marker.
_Avoid_: Picture, photo

**Capture Cadence**:
The nominal elapsed time between consecutive Source Images during uninterrupted capture.
_Avoid_: Time step, FPS, sample rate

**Capture Window**:
A recurring local weekday and/or time-of-day schedule used to retain or exclude Source Images by when they were photographed.
_Avoid_: Time slice, date filter, cron rule

**Temporal Gap**:
An unscheduled interruption in an Image Sequence where the elapsed time within active Capture Windows between two consecutive retained Source Images exceeds the Capture Cadence beyond normal timer jitter.
_Avoid_: Temporary gap, missing frame, scheduled exclusion

**Gap Slate**:
One or more synthetic dark Video Frames inserted at a Temporal Gap displaying the skipped duration and boundary timestamps.
_Avoid_: Red frame, blank frame

### Lighting & Exposure

**Scene Illumination**:
The real-world ambient lighting of the photographed subject across time of day and weather, whose natural brightness variation remains visible in the output video.
_Avoid_: Image brightness, histogram level

**Exposure Normalization**:
Compensation applied to a Source Image's brightness based on its recorded camera exposure parameters so camera-setting changes do not introduce artificial brightness jumps across natural Scene Illumination.
_Avoid_: Auto-brightness, histogram equalization, deflickering

**Reference Exposure**:
The baseline camera exposure value against which Source Images are scaled during Exposure Normalization.
_Avoid_: First-frame exposure, target brightness

### Overlays

**Timestamp Overlay**:
A localized human-readable caption of capture weekday, date, and 24-hour time rendered onto a Video Frame.
_Avoid_: Time step, timecode

**Day-Progress Dial**:
A circular indicator rendered onto a Video Frame that fills progressively from empty at midnight (`00:00`) to full at end of day (`24:00`) as the day progresses.
_Avoid_: Clock circle, pie chart
