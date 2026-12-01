"""Verify CLI argument parsing and startup validation."""

import datetime
import os
import pathlib

import pytest

from i2v._cli_parser import (
    _build_argument_parser,
    parse_cadence_duration,
    parse_cli_args,
    parse_resolution_spec,
)
from i2v._errors import CliValidationError
from i2v._models import (
    AspectMismatchPolicy,
    EncodingConfig,
    ExecutionConfig,
    ExposureConfig,
    FrameDimensions,
    GapConfig,
    GapMode,
    Language,
    OutputConfig,
    OverlayConfig,
    OverlayCorner,
    OverlayPlacement,
    PadConfig,
    PadMode,
    RenderConfig,
    ResolutionPreset,
    ResolutionSpec,
    ScanConfig,
    VideoCodec,
    WindowConfig,
)


def test_only_input_dir_with_dry_run_yields_documented_defaults(tmp_path: pathlib.Path) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()

    config = parse_cli_args(["--dry-run", str(input_dir)])

    expected_config = RenderConfig(
        scan=ScanConfig(input_dir=input_dir, recursive=True, skip_invalid=False, dry_run=True),
        output=OutputConfig(
            output_path=None,
            overwrite=False,
            resolution_spec=ResolutionSpec(preset=ResolutionPreset.P720),
            aspect_mismatch=AspectMismatchPolicy.PAD,
            encoding=EncodingConfig(fps=10.0, codec=VideoCodec.H264, crf=23),
            padding=PadConfig(mode=PadMode.BLUR, color_rgb=(0, 0, 0)),
        ),
        gaps=GapConfig(
            configured_cadence=None,
            gap_multiplier=1.5,
            gap_mode=GapMode.SLATE,
            gap_slate_seconds=2.0,
        ),
        exposure=ExposureConfig(normalize_exposure=False, max_ev_shift=4.0),
        overlays=OverlayConfig(
            language=Language.EN,
            timestamp=OverlayPlacement(
                enabled=True,
                position=OverlayCorner.BOTTOM_LEFT,
                scale=1.0,
            ),
            day_dial=OverlayPlacement(
                enabled=True,
                position=OverlayCorner.BOTTOM_RIGHT,
                scale=1.0,
            ),
        ),
        windows=WindowConfig(),
        execution=ExecutionConfig(),
    )
    assert config == expected_config
    assert config.output.output_path is None
    assert config.execution.workers == min(8, os.cpu_count() or 1)


@pytest.mark.parametrize(
    ("extra_args", "expected_recursive", "expected_skip_invalid", "expected_dry_run"),
    [
        pytest.param((), True, False, False, id="defaults"),
        pytest.param(("--no-recursive",), False, False, False, id="no-recursive"),
        pytest.param(("--skip-invalid",), True, True, False, id="skip-invalid"),
        pytest.param(("--dry-run",), True, False, True, id="dry-run"),
    ],
)
def test_scan_flags_map_to_scan_config(
    tmp_path: pathlib.Path,
    extra_args: tuple[str, ...],
    expected_recursive: bool,
    expected_skip_invalid: bool,
    expected_dry_run: bool,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    config = parse_cli_args([str(input_dir), "-o", str(output_path), *extra_args])

    assert config.scan == ScanConfig(
        input_dir=input_dir,
        recursive=expected_recursive,
        skip_invalid=expected_skip_invalid,
        dry_run=expected_dry_run,
    )


def test_take_window_flag_is_repeatable_and_keeps_argument_order(
    tmp_path: pathlib.Path,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    config = parse_cli_args(
        [
            str(input_dir),
            "-o",
            str(output_path),
            "--take-window",
            "mon-fri 08:00-18:00",
            "--take-window",
            "sat,sun",
        ]
    )

    assert [rule.raw_expression for rule in config.windows.take_rules] == [
        "mon-fri 08:00-18:00",
        "sat,sun",
    ]
    assert [rule.canonical_expression for rule in config.windows.take_rules] == [
        "mon-fri 08:00-18:00",
        "sat-sun",
    ]
    assert config.windows.skip_rules == ()
    assert config.windows.is_configured is True


def test_skip_window_flag_is_repeatable_and_keeps_argument_order(
    tmp_path: pathlib.Path,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    config = parse_cli_args(
        [
            str(input_dir),
            "-o",
            str(output_path),
            "--skip-window",
            "sun 22:00-06:00",
            "--skip-window",
            "mon 12:00-13:00",
        ]
    )

    assert [rule.canonical_expression for rule in config.windows.skip_rules] == [
        "sun 22:00-06:00",
        "mon 12:00-13:00",
    ]
    assert config.windows.take_rules == ()
    assert config.windows.is_configured is True


@pytest.mark.parametrize(
    ("window_flag", "raw_expression"),
    [
        pytest.param("--take-window", "", id="take-empty"),
        pytest.param("--take-window", "   ", id="take-whitespace-only"),
        pytest.param("--take-window", "mo-fr", id="take-abbreviated-weekday"),
        pytest.param("--take-window", "24:00-06:00", id="take-start-at-end-of-day"),
        pytest.param("--take-window", "08:00-08:00", id="take-empty-time-range"),
        pytest.param("--take-window", "08:00-18:00 mon", id="take-time-before-weekday"),
        pytest.param("--take-window", "mon 8:00-18:00", id="take-single-digit-hour"),
        pytest.param("--skip-window", "", id="skip-empty"),
        pytest.param("--skip-window", "mon 25:00-26:00", id="skip-hour-out-of-range"),
        pytest.param("--skip-window", "mon 08:00", id="skip-missing-range-end"),
        pytest.param("--skip-window", "mon-fri 08:00-18:00 extra", id="skip-extra-component"),
    ],
)
def test_invalid_capture_window_expression_raises_cli_validation_error(
    tmp_path: pathlib.Path,
    window_flag: str,
    raw_expression: str,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    with pytest.raises(CliValidationError, match="invalid Capture Window expression") as error_info:
        parse_cli_args([str(input_dir), "-o", str(output_path), window_flag, raw_expression])

    assert error_info.value.exit_code == 2


def test_take_and_skip_window_flags_together_populate_both_rule_tuples(
    tmp_path: pathlib.Path,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    config = parse_cli_args(
        [
            str(input_dir),
            "-o",
            str(output_path),
            "--take-window",
            "mon-fri 08:00-18:00",
            "--skip-window",
            "mon-fri 12:00-13:00",
        ]
    )

    assert [rule.canonical_expression for rule in config.windows.take_rules] == [
        "mon-fri 08:00-18:00"
    ]
    assert [rule.canonical_expression for rule in config.windows.skip_rules] == [
        "mon-fri 12:00-13:00"
    ]


@pytest.mark.parametrize(
    ("extra_args", "create_existing_output", "expected_overwrite"),
    [
        pytest.param((), False, False, id="defaults"),
        pytest.param(("--overwrite",), True, True, id="overwrite-existing-file"),
        pytest.param(("--overwrite",), False, True, id="overwrite-new-file"),
    ],
)
def test_output_flags_map_to_output_config(
    tmp_path: pathlib.Path,
    extra_args: tuple[str, ...],
    create_existing_output: bool,
    expected_overwrite: bool,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"
    if create_existing_output:
        output_path.write_text("existing video")

    config = parse_cli_args([str(input_dir), "-o", str(output_path), *extra_args])

    assert config.output.output_path == output_path
    assert config.output.overwrite is expected_overwrite


@pytest.mark.parametrize(
    ("extra_args", "expected_gaps"),
    [
        pytest.param((), GapConfig(), id="defaults"),
        pytest.param(
            ("--cadence", "2h"),
            GapConfig(configured_cadence=datetime.timedelta(hours=2)),
            id="cadence",
        ),
        pytest.param(
            ("--gap-multiplier", "2.5"),
            GapConfig(gap_multiplier=2.5),
            id="gap-multiplier",
        ),
        pytest.param(("--gap-mode", "none"), GapConfig(gap_mode=GapMode.NONE), id="gap-mode-none"),
        pytest.param(
            ("--gap-slate-seconds", "3.5"),
            GapConfig(gap_slate_seconds=3.5),
            id="gap-slate-seconds",
        ),
    ],
)
def test_gap_flags_map_to_gap_config(
    tmp_path: pathlib.Path,
    extra_args: tuple[str, ...],
    expected_gaps: GapConfig,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    config = parse_cli_args([str(input_dir), "-o", str(output_path), *extra_args])

    assert config.gaps == expected_gaps


@pytest.mark.parametrize(
    ("extra_args", "expected_exposure"),
    [
        pytest.param((), ExposureConfig(), id="defaults"),
        pytest.param(
            ("--normalize-exposure",),
            ExposureConfig(normalize_exposure=True),
            id="normalize-exposure",
        ),
        pytest.param(("--max-ev-shift", "0"), ExposureConfig(max_ev_shift=0.0), id="max-ev-shift"),
    ],
)
def test_exposure_flags_map_to_exposure_config(
    tmp_path: pathlib.Path,
    extra_args: tuple[str, ...],
    expected_exposure: ExposureConfig,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    config = parse_cli_args([str(input_dir), "-o", str(output_path), *extra_args])

    assert config.exposure == expected_exposure


@pytest.mark.parametrize(
    ("extra_args", "expected_overlays"),
    [
        pytest.param((), OverlayConfig(), id="defaults"),
        pytest.param(("--lang", "de"), OverlayConfig(language=Language.DE), id="lang-de"),
        pytest.param(
            ("--no-timestamp",),
            OverlayConfig(timestamp=OverlayPlacement(enabled=False)),
            id="no-timestamp",
        ),
        pytest.param(
            ("--no-day-dial",),
            OverlayConfig(
                day_dial=OverlayPlacement(
                    enabled=False,
                    position=OverlayCorner.BOTTOM_RIGHT,
                )
            ),
            id="no-day-dial",
        ),
        pytest.param(
            ("--timestamp-position", "bottom-left"),
            OverlayConfig(timestamp=OverlayPlacement(position=OverlayCorner.BOTTOM_LEFT)),
            id="timestamp-position-bottom-left",
        ),
        pytest.param(
            ("--timestamp-position", "bottom-right"),
            OverlayConfig(timestamp=OverlayPlacement(position=OverlayCorner.BOTTOM_RIGHT)),
            id="timestamp-position-bottom-right",
        ),
        pytest.param(
            ("--timestamp-position", "top-left"),
            OverlayConfig(timestamp=OverlayPlacement(position=OverlayCorner.TOP_LEFT)),
            id="timestamp-position-top-left",
        ),
        pytest.param(
            ("--timestamp-position", "top-right"),
            OverlayConfig(timestamp=OverlayPlacement(position=OverlayCorner.TOP_RIGHT)),
            id="timestamp-position-top-right",
        ),
        pytest.param(
            ("--dial-position", "bottom-left"),
            OverlayConfig(day_dial=OverlayPlacement(position=OverlayCorner.BOTTOM_LEFT)),
            id="dial-position-bottom-left",
        ),
        pytest.param(
            ("--dial-position", "bottom-right"),
            OverlayConfig(day_dial=OverlayPlacement(position=OverlayCorner.BOTTOM_RIGHT)),
            id="dial-position-bottom-right",
        ),
        pytest.param(
            ("--dial-position", "top-left"),
            OverlayConfig(day_dial=OverlayPlacement(position=OverlayCorner.TOP_LEFT)),
            id="dial-position-top-left",
        ),
        pytest.param(
            ("--dial-position", "top-right"),
            OverlayConfig(day_dial=OverlayPlacement(position=OverlayCorner.TOP_RIGHT)),
            id="dial-position-top-right",
        ),
        pytest.param(
            ("--timestamp-scale", "1.5"),
            OverlayConfig(timestamp=OverlayPlacement(scale=1.5)),
            id="timestamp-scale",
        ),
        pytest.param(
            ("--dial-scale", "0.5"),
            OverlayConfig(
                day_dial=OverlayPlacement(
                    position=OverlayCorner.BOTTOM_RIGHT,
                    scale=0.5,
                )
            ),
            id="dial-scale",
        ),
    ],
)
def test_overlay_flags_map_to_overlay_config(
    tmp_path: pathlib.Path,
    extra_args: tuple[str, ...],
    expected_overlays: OverlayConfig,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    config = parse_cli_args([str(input_dir), "-o", str(output_path), *extra_args])

    assert config.overlays == expected_overlays


@pytest.mark.parametrize(
    ("extra_args", "expected_encoding"),
    [
        pytest.param((), EncodingConfig(), id="defaults"),
        pytest.param(
            ("--codec", "h265"),
            EncodingConfig(codec=VideoCodec.H265, crf=28),
            id="codec-h265-default-crf",
        ),
        pytest.param(("--fps", "24"), EncodingConfig(fps=24.0), id="fps"),
        pytest.param(("--fps", "7.5"), EncodingConfig(fps=7.5), id="fractional-fps"),
        pytest.param(("--crf", "17"), EncodingConfig(crf=17), id="crf-h264"),
        pytest.param(
            ("--codec", "h265", "--crf", "17"),
            EncodingConfig(codec=VideoCodec.H265, crf=17),
            id="crf-h265",
        ),
    ],
)
def test_encoding_flags_map_to_encoding_config(
    tmp_path: pathlib.Path,
    extra_args: tuple[str, ...],
    expected_encoding: EncodingConfig,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    config = parse_cli_args([str(input_dir), "-o", str(output_path), *extra_args])

    assert config.output.encoding == expected_encoding


@pytest.mark.parametrize(
    ("extra_args", "expected_policy"),
    [
        pytest.param(("--aspect-mismatch", "pad"), AspectMismatchPolicy.PAD, id="pad"),
        pytest.param(("--aspect-mismatch", "crop"), AspectMismatchPolicy.CROP, id="crop"),
        pytest.param(("--aspect-mismatch", "fail"), AspectMismatchPolicy.FAIL, id="fail"),
    ],
)
def test_aspect_mismatch_flag_maps_to_policy(
    tmp_path: pathlib.Path,
    extra_args: tuple[str, ...],
    expected_policy: AspectMismatchPolicy,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    config = parse_cli_args([str(input_dir), "-o", str(output_path), *extra_args])

    assert config.output.aspect_mismatch is expected_policy


@pytest.mark.parametrize(
    ("extra_args", "expected_padding"),
    [
        pytest.param((), PadConfig(mode=PadMode.BLUR, color_rgb=(0, 0, 0)), id="defaults"),
        pytest.param(
            ("--pad-mode", "blur"),
            PadConfig(mode=PadMode.BLUR, color_rgb=(0, 0, 0)),
            id="pad-mode-blur",
        ),
        pytest.param(
            ("--pad-mode", "color"),
            PadConfig(mode=PadMode.COLOR, color_rgb=(0, 0, 0)),
            id="pad-mode-color-defaults-to-black",
        ),
        pytest.param(
            ("--pad-color", "#112233"),
            PadConfig(mode=PadMode.COLOR, color_rgb=(17, 34, 51)),
            id="pad-color-implies-color-mode",
        ),
        pytest.param(
            ("--pad-color", "#000000"),
            PadConfig(mode=PadMode.COLOR, color_rgb=(0, 0, 0)),
            id="pad-color-black-implies-color-mode",
        ),
        pytest.param(
            ("--pad-color", "#000000", "--pad-mode", "color"),
            PadConfig(mode=PadMode.COLOR, color_rgb=(0, 0, 0)),
            id="pad-color-black-with-explicit-color-mode",
        ),
        pytest.param(
            ("--pad-mode", "color", "--pad-color", "#ffffff"),
            PadConfig(mode=PadMode.COLOR, color_rgb=(255, 255, 255)),
            id="pad-mode-before-pad-color",
        ),
        pytest.param(
            ("--pad-color", "#AbCdEf"),
            PadConfig(mode=PadMode.COLOR, color_rgb=(171, 205, 239)),
            id="pad-color-mixed-case-hex",
        ),
        pytest.param(
            ("--aspect-mismatch", "crop", "--pad-color", "#112233"),
            PadConfig(mode=PadMode.COLOR, color_rgb=(17, 34, 51)),
            id="pad-flags-still-map-under-crop",
        ),
        pytest.param(
            ("--aspect-mismatch", "fail", "--pad-mode", "color"),
            PadConfig(mode=PadMode.COLOR, color_rgb=(0, 0, 0)),
            id="pad-flags-still-map-under-fail",
        ),
    ],
)
def test_pad_flags_map_to_pad_config(
    tmp_path: pathlib.Path,
    extra_args: tuple[str, ...],
    expected_padding: PadConfig,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    config = parse_cli_args([str(input_dir), "-o", str(output_path), *extra_args])

    assert config.output.padding == expected_padding


@pytest.mark.parametrize(
    ("extra_args", "error_fragment"),
    [
        pytest.param(
            ("--pad-color", "#112233", "--pad-mode", "blur"),
            "must not be combined",
            id="pad-color-then-blur",
        ),
        pytest.param(
            ("--pad-mode", "blur", "--pad-color", "#000000"),
            "must not be combined",
            id="blur-then-pad-color-black",
        ),
        pytest.param(("--pad-color", "#12345"), "6-digit", id="five-hex-digits"),
        pytest.param(("--pad-color", "#1234567"), "6-digit", id="seven-hex-digits"),
        pytest.param(("--pad-color", "112233"), "6-digit", id="missing-hash"),
        pytest.param(("--pad-color", "#GGGGGG"), "6-digit", id="non-hex-digits"),
        pytest.param(("--pad-color", "# 11223"), "6-digit", id="embedded-space"),
        pytest.param(("--pad-color", "#112233 "), "6-digit", id="trailing-space"),
        pytest.param(("--pad-color", "0x112233"), "6-digit", id="zero-x-prefix"),
        pytest.param(("--pad-color", ""), "6-digit", id="empty-color"),
    ],
)
def test_invalid_pad_flags_raise_cli_validation_error(
    tmp_path: pathlib.Path,
    extra_args: tuple[str, ...],
    error_fragment: str,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    with pytest.raises(CliValidationError, match=error_fragment) as error_info:
        parse_cli_args([str(input_dir), "-o", str(output_path), *extra_args])

    assert error_info.value.exit_code == 2


@pytest.mark.parametrize(
    ("aspect_mismatch_policy",),
    [
        pytest.param("pad", id="pad"),
        pytest.param("crop", id="crop"),
        pytest.param("fail", id="fail"),
    ],
)
@pytest.mark.parametrize(
    ("extra_args",),
    [
        pytest.param(("--pad-color", "#12345"), id="invalid-hex"),
        pytest.param(
            ("--pad-color", "#112233", "--pad-mode", "blur"),
            id="color-with-blur",
        ),
    ],
)
def test_pad_flags_are_validated_under_every_aspect_mismatch_policy(
    tmp_path: pathlib.Path,
    aspect_mismatch_policy: str,
    extra_args: tuple[str, ...],
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    with pytest.raises(CliValidationError) as error_info:
        parse_cli_args(
            [
                str(input_dir),
                "-o",
                str(output_path),
                "--aspect-mismatch",
                aspect_mismatch_policy,
                *extra_args,
            ]
        )

    assert error_info.value.exit_code == 2


@pytest.mark.parametrize(
    ("extra_args", "expected_workers", "expected_no_progress"),
    [
        pytest.param(("--workers", "1"), 1, False, id="workers-one-runs-serially"),
        pytest.param(("--workers", "3"), 3, False, id="workers-three"),
        pytest.param(("--workers", "128"), 128, False, id="workers-above-cpu-count"),
        pytest.param(("--no-progress",), None, True, id="no-progress"),
        pytest.param(("--workers", "2", "--no-progress"), 2, True, id="workers-and-no-progress"),
    ],
)
def test_execution_flags_map_to_execution_config(
    tmp_path: pathlib.Path,
    extra_args: tuple[str, ...],
    expected_workers: int | None,
    expected_no_progress: bool,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    config = parse_cli_args([str(input_dir), "-o", str(output_path), *extra_args])

    if expected_workers is None:
        assert config.execution.workers == min(8, os.cpu_count() or 1)
    else:
        assert config.execution.workers == expected_workers
    assert config.execution.no_progress is expected_no_progress


@pytest.mark.parametrize(
    ("detected_cpu_count", "expected_workers"),
    [
        pytest.param(1, 1, id="single-cpu"),
        pytest.param(2, 2, id="two-cpus"),
        pytest.param(8, 8, id="eight-cpus"),
        pytest.param(16, 8, id="sixteen-cpus-capped-at-eight"),
        pytest.param(None, 1, id="unknown-cpu-count-falls-back-to-one"),
        pytest.param(0, 1, id="zero-cpu-count-falls-back-to-one"),
    ],
)
def test_default_worker_count_is_capped_at_eight(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    detected_cpu_count: int | None,
    expected_workers: int,
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: detected_cpu_count)
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    config = parse_cli_args([str(input_dir), "-o", str(output_path)])

    assert config.execution.workers == expected_workers


@pytest.mark.parametrize(
    ("extra_args",),
    [
        pytest.param(("--workers", "0"), id="zero"),
        pytest.param(("--workers=-1"), id="negative"),
        pytest.param(("--workers", "1.5"), id="fractional"),
        pytest.param(("--workers", "many"), id="non-numeric"),
    ],
)
def test_invalid_worker_count_raises_cli_validation_error(
    tmp_path: pathlib.Path,
    extra_args: tuple[str, ...],
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    with pytest.raises(CliValidationError) as error_info:
        parse_cli_args([str(input_dir), "-o", str(output_path), *extra_args])

    assert error_info.value.exit_code == 2


@pytest.mark.parametrize(
    ("extra_args", "error_fragment"),
    [
        pytest.param(
            ("--gap-multiplier", "nan"),
            "must be a finite number",
            id="gap-multiplier-nan",
        ),
        pytest.param(
            ("--gap-multiplier", "inf"),
            "must be a finite number",
            id="gap-multiplier-inf",
        ),
        pytest.param(
            ("--gap-multiplier=-inf",),
            "must be a finite number",
            id="gap-multiplier--inf",
        ),
        pytest.param(
            ("--gap-slate-seconds", "nan"),
            "must be a finite number",
            id="gap-slate-seconds-nan",
        ),
        pytest.param(
            ("--gap-slate-seconds", "inf"),
            "must be a finite number",
            id="gap-slate-seconds-inf",
        ),
        pytest.param(
            ("--gap-slate-seconds=-inf",),
            "must be a finite number",
            id="gap-slate-seconds--inf",
        ),
        pytest.param(
            ("--max-ev-shift", "nan"),
            "must be a finite number",
            id="max-ev-shift-nan",
        ),
        pytest.param(
            ("--max-ev-shift", "inf"),
            "must be a finite number",
            id="max-ev-shift-inf",
        ),
        pytest.param(
            ("--max-ev-shift=-inf",),
            "must be a finite number",
            id="max-ev-shift--inf",
        ),
        pytest.param(("--fps", "nan"), "must be a finite number", id="fps-nan"),
        pytest.param(("--fps", "inf"), "must be a finite number", id="fps-inf"),
        pytest.param(("--fps=-inf",), "must be a finite number", id="fps--inf"),
        pytest.param(
            ("--timestamp-scale", "nan"),
            "must be a finite number",
            id="timestamp-scale-nan",
        ),
        pytest.param(
            ("--timestamp-scale", "inf"),
            "must be a finite number",
            id="timestamp-scale-inf",
        ),
        pytest.param(
            ("--timestamp-scale=-inf",),
            "must be a finite number",
            id="timestamp-scale--inf",
        ),
        pytest.param(
            ("--dial-scale", "nan"),
            "must be a finite number",
            id="dial-scale-nan",
        ),
        pytest.param(
            ("--dial-scale", "inf"),
            "must be a finite number",
            id="dial-scale-inf",
        ),
        pytest.param(
            ("--dial-scale=-inf",),
            "must be a finite number",
            id="dial-scale--inf",
        ),
    ],
)
def test_non_finite_float_flags_raise_cli_validation_error(
    tmp_path: pathlib.Path,
    extra_args: tuple[str, ...],
    error_fragment: str,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    with pytest.raises(CliValidationError, match=error_fragment) as error_info:
        parse_cli_args([str(input_dir), "-o", str(output_path), *extra_args])

    assert error_info.value.exit_code == 2


@pytest.mark.parametrize(
    ("raw_resolution", "expected_resolution_spec"),
    [
        pytest.param("720p", ResolutionSpec(preset=ResolutionPreset.P720), id="720p"),
        pytest.param("1080p", ResolutionSpec(preset=ResolutionPreset.P1080), id="1080p"),
        pytest.param("1440p", ResolutionSpec(preset=ResolutionPreset.P1440), id="1440p"),
        pytest.param("4k", ResolutionSpec(preset=ResolutionPreset.P4K), id="4k"),
        pytest.param("original", ResolutionSpec(preset=ResolutionPreset.ORIGINAL), id="original"),
        pytest.param(
            "1920x1080",
            ResolutionSpec(explicit_dimensions=FrameDimensions(width=1920, height=1080)),
            id="explicit-1080p",
        ),
        pytest.param(
            "2x6",
            ResolutionSpec(explicit_dimensions=FrameDimensions(width=2, height=6)),
            id="explicit-even-minimum",
        ),
    ],
)
def test_resolution_flag_maps_to_resolution_spec(
    tmp_path: pathlib.Path,
    raw_resolution: str,
    expected_resolution_spec: ResolutionSpec,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    config = parse_cli_args(
        [str(input_dir), "-o", str(output_path), "--resolution", raw_resolution]
    )

    assert config.output.resolution_spec == expected_resolution_spec


@pytest.mark.parametrize(
    ("raw_duration", "expected_duration"),
    [
        pytest.param("300", datetime.timedelta(seconds=300), id="bare-integer-seconds"),
        pytest.param("0.5", datetime.timedelta(seconds=0.5), id="bare-decimal-seconds"),
        pytest.param("30s", datetime.timedelta(seconds=30), id="seconds-suffix"),
        pytest.param("1.5m", datetime.timedelta(minutes=1.5), id="minutes-suffix"),
        pytest.param("2h", datetime.timedelta(hours=2), id="hours-suffix"),
        pytest.param(
            "0.000001",
            datetime.timedelta(microseconds=1),
            id="one-microsecond-minimum",
        ),
    ],
)
def test_parse_cadence_duration_accepts_documented_forms(
    raw_duration: str,
    expected_duration: datetime.timedelta,
) -> None:
    assert parse_cadence_duration(raw_duration) == expected_duration


@pytest.mark.parametrize(
    ("raw_duration",),
    [
        pytest.param("0", id="zero"),
        pytest.param("-5", id="negative"),
        pytest.param("nan", id="nan"),
        pytest.param("inf", id="inf"),
        pytest.param("5x", id="unknown-suffix"),
        pytest.param("", id="empty"),
        pytest.param("1h30m", id="multiple-suffixes"),
        pytest.param("1m30", id="suffix-before-trailing-number"),
        pytest.param("0.0000004", id="rounds-to-zero-timedelta"),
        pytest.param("1e3", id="scientific-notation"),
        pytest.param("1e308", id="scientific-notation-rejected-by-pattern"),
        pytest.param("86400000000000", id="seconds-above-timedelta-max"),
        pytest.param("999999999999999h", id="hours-above-timedelta-max"),
        pytest.param("1_000", id="underscore"),
        pytest.param(" 300", id="leading-whitespace"),
        pytest.param("300 ", id="trailing-whitespace"),
        pytest.param("3 00", id="internal-whitespace"),
        pytest.param("+300", id="leading-plus"),
        pytest.param(".5", id="missing-leading-digit"),
        pytest.param("5.", id="missing-trailing-digit"),
    ],
)
def test_parse_cadence_duration_rejects_invalid_forms(raw_duration: str) -> None:
    with pytest.raises(CliValidationError) as error_info:
        parse_cadence_duration(raw_duration)

    assert error_info.value.exit_code == 2


@pytest.mark.parametrize(
    ("raw_resolution",),
    [
        pytest.param("3x2", id="odd-width"),
        pytest.param("2x3", id="odd-height"),
        pytest.param("0x100", id="zero-width"),
        pytest.param("100x0", id="zero-height"),
        pytest.param("1x1", id="below-even-minimum"),
        pytest.param("abc", id="non-numeric"),
        pytest.param("100", id="missing-separator"),
        pytest.param("100x200x300", id="extra-separator"),
        pytest.param("-2x100", id="negative-width"),
        pytest.param("2x-100", id="negative-height"),
        pytest.param("+100x200", id="leading-plus"),
        pytest.param(" 100x200", id="leading-whitespace"),
        pytest.param("100x200 ", id="trailing-whitespace"),
        pytest.param("100x 200", id="internal-whitespace"),
        pytest.param("100_x200", id="underscore"),
        pytest.param("100x200.0", id="decimal-height"),
        pytest.param(".5x100", id="missing-leading-digit"),
        pytest.param("1e3x100", id="scientific-notation"),
    ],
)
def test_parse_resolution_spec_rejects_invalid_specs(raw_resolution: str) -> None:
    with pytest.raises(CliValidationError) as error_info:
        parse_resolution_spec(raw_resolution)

    assert error_info.value.exit_code == 2


@pytest.mark.parametrize(
    ("extra_args",),
    [
        pytest.param(("--gap-multiplier", "1.0"), id="gap-multiplier-at-one"),
        pytest.param(("--gap-slate-seconds", "0"), id="gap-slate-seconds-zero"),
        pytest.param(("--max-ev-shift", "-0.1"), id="max-ev-shift-negative"),
        pytest.param(("--fps", "0"), id="fps-zero"),
        pytest.param(("--timestamp-scale", "0"), id="timestamp-scale-zero"),
        pytest.param(("--dial-scale", "-1"), id="dial-scale-negative"),
        pytest.param(("--crf", "52"), id="crf-above-range"),
        pytest.param(("--crf", "-1"), id="crf-below-range"),
    ],
)
def test_out_of_range_numeric_flags_raise_cli_validation_error(
    tmp_path: pathlib.Path,
    extra_args: tuple[str, ...],
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    with pytest.raises(CliValidationError):
        parse_cli_args([str(input_dir), "-o", str(output_path), *extra_args])


@pytest.mark.parametrize(
    ("extra_args", "expected_gap_multiplier", "expected_max_ev_shift", "expected_crf"),
    [
        pytest.param(("--gap-multiplier", "1.01"), 1.01, 4.0, 23, id="gap-multiplier-just-above"),
        pytest.param(("--max-ev-shift", "0"), 1.5, 0.0, 23, id="max-ev-shift-at-zero"),
        pytest.param(("--crf", "0"), 1.5, 4.0, 0, id="crf-lower-bound"),
        pytest.param(("--crf", "51"), 1.5, 4.0, 51, id="crf-upper-bound"),
    ],
)
def test_accepted_numeric_boundaries_map_to_config(
    tmp_path: pathlib.Path,
    extra_args: tuple[str, ...],
    expected_gap_multiplier: float,
    expected_max_ev_shift: float,
    expected_crf: int,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"

    config = parse_cli_args([str(input_dir), "-o", str(output_path), *extra_args])

    assert config.gaps.gap_multiplier == expected_gap_multiplier
    assert config.exposure.max_ev_shift == expected_max_ev_shift
    assert config.output.encoding.crf == expected_crf


@pytest.mark.parametrize(
    ("argv_template", "input_directory_name", "create_input", "input_is_file", "error_fragment"),
    [
        pytest.param(
            ("{input}", "--unknown-flag"),
            "photos",
            True,
            False,
            "unrecognized arguments",
            id="unknown-flag",
        ),
        pytest.param(
            ("{input}", "--gap-mode", "sometimes"),
            "photos",
            True,
            False,
            "invalid choice",
            id="invalid-enum-value",
        ),
        pytest.param(
            (),
            None,
            False,
            False,
            r"required.*<input_dir>",
            id="missing-input-directory",
        ),
        pytest.param(
            ("{input}", "--dry-run"),
            "does-not-exist",
            False,
            False,
            "input directory does not exist",
            id="nonexistent-input-directory",
        ),
        pytest.param(
            ("{input}", "--dry-run"),
            "photos.jpg",
            True,
            True,
            "input path must be a directory",
            id="input-path-is-file",
        ),
        pytest.param(
            ("{input}",),
            "photos",
            True,
            False,
            "--output is required unless --dry-run",
            id="missing-output-without-dry-run",
        ),
    ],
)
def test_parse_cli_args_rejects_invalid_input_and_flags(
    tmp_path: pathlib.Path,
    argv_template: tuple[str, ...],
    input_directory_name: str | None,
    create_input: bool,
    input_is_file: bool,
    error_fragment: str,
) -> None:
    input_path = tmp_path / input_directory_name if input_directory_name is not None else None
    if input_path is not None and create_input:
        if input_is_file:
            input_path.write_text("")
        else:
            input_path.mkdir()
    argv = [fragment.format(input=input_path) for fragment in argv_template]

    with pytest.raises(CliValidationError, match=error_fragment) as error_info:
        parse_cli_args(argv)

    assert error_info.value.exit_code == 2


@pytest.mark.parametrize(
    ("raw_input_dir",),
    [
        pytest.param("", id="empty-string"),
        pytest.param("   ", id="whitespace-only"),
    ],
)
def test_empty_input_dir_is_rejected(raw_input_dir: str) -> None:
    with pytest.raises(
        CliValidationError,
        match="<input_dir> must not be empty",
    ) as error_info:
        parse_cli_args([raw_input_dir])

    assert error_info.value.exit_code == 2


@pytest.mark.parametrize(
    (
        "argv_template",
        "output_directory_name",
        "output_is_directory",
        "output_is_file",
        "error_fragment",
    ),
    [
        pytest.param(
            ("{input}", "-o", "{output}"),
            "output-dir",
            True,
            False,
            "must not be an existing directory",
            id="output-path-is-directory",
        ),
        pytest.param(
            ("{input}", "-o", "{output}", "--overwrite"),
            "output-dir",
            True,
            False,
            "must not be an existing directory",
            id="output-directory-with-overwrite",
        ),
        pytest.param(
            ("{input}", "-o", "{output}"),
            "missing/timelapse.mp4",
            False,
            False,
            "parent directory does not exist",
            id="output-parent-missing",
        ),
        pytest.param(
            ("{input}", "-o", "{output}"),
            "timelapse.mp4",
            False,
            True,
            "already exists; pass --overwrite",
            id="existing-output-without-overwrite",
        ),
    ],
)
def test_parse_cli_args_rejects_invalid_output_destination(
    tmp_path: pathlib.Path,
    argv_template: tuple[str, ...],
    output_directory_name: str,
    output_is_directory: bool,
    output_is_file: bool,
    error_fragment: str,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / output_directory_name
    if output_is_directory:
        output_path.mkdir()
    if output_is_file:
        output_path.write_text("existing video")
    argv = [fragment.format(input=input_dir, output=output_path) for fragment in argv_template]

    with pytest.raises(CliValidationError, match=error_fragment) as error_info:
        parse_cli_args(argv)

    assert error_info.value.exit_code == 2


def test_existing_output_with_overwrite_is_accepted(tmp_path: pathlib.Path) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"
    output_path.write_text("existing video")

    config = parse_cli_args([str(input_dir), "-o", str(output_path), "--overwrite"])

    assert config.output.output_path == output_path
    assert config.output.overwrite is True


@pytest.mark.parametrize(
    ("argv_template", "create_output_file", "expected_overwrite", "expected_dry_run"),
    [
        pytest.param(
            ("{input}", "--output", "{output}"),
            False,
            False,
            False,
            id="valid-destination",
        ),
        pytest.param(
            ("{input}", "--output", "{output}", "--overwrite"),
            True,
            True,
            False,
            id="existing-file-with-overwrite",
        ),
        pytest.param(
            ("--dry-run", "--output", "{output}", "{input}"),
            True,
            False,
            True,
            id="dry-run-with-existing-output-file",
        ),
    ],
)
def test_long_output_flag_is_accepted(
    tmp_path: pathlib.Path,
    argv_template: tuple[str, ...],
    create_output_file: bool,
    expected_overwrite: bool,
    expected_dry_run: bool,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"
    if create_output_file:
        output_path.write_text("existing video")
    argv = [fragment.format(input=input_dir, output=output_path) for fragment in argv_template]

    config = parse_cli_args(argv)

    assert config.output.output_path == output_path
    assert config.output.overwrite is expected_overwrite
    assert config.scan.dry_run is expected_dry_run


@pytest.mark.parametrize(
    (
        "argv_template",
        "output_directory_name",
        "output_is_directory",
        "output_is_file",
        "error_fragment",
    ),
    [
        pytest.param(
            ("{input}", "--output", "{output}"),
            "output-dir",
            True,
            False,
            "must not be an existing directory",
            id="existing-directory",
        ),
        pytest.param(
            ("{input}", "--output", "{output}"),
            "missing/timelapse.mp4",
            False,
            False,
            "parent directory does not exist",
            id="missing-parent",
        ),
        pytest.param(
            ("{input}", "--output", "{output}"),
            "timelapse.mp4",
            False,
            True,
            "already exists; pass --overwrite",
            id="existing-file-without-overwrite",
        ),
    ],
)
def test_long_output_flag_raises_cli_validation_error(
    tmp_path: pathlib.Path,
    argv_template: tuple[str, ...],
    output_directory_name: str,
    output_is_directory: bool,
    output_is_file: bool,
    error_fragment: str,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / output_directory_name
    if output_is_directory:
        output_path.mkdir()
    if output_is_file:
        output_path.write_text("existing video")
    argv = [fragment.format(input=input_dir, output=output_path) for fragment in argv_template]

    with pytest.raises(CliValidationError, match=error_fragment) as error_info:
        parse_cli_args(argv)

    assert error_info.value.exit_code == 2


def test_output_parent_that_is_a_file_names_the_actual_problem(
    tmp_path: pathlib.Path,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    parent_file = tmp_path / "not-a-directory"
    parent_file.write_text("")
    output_path = parent_file / "timelapse.mp4"

    with pytest.raises(CliValidationError, match="not a directory"):
        parse_cli_args([str(input_dir), "-o", str(output_path)])


@pytest.mark.parametrize(
    ("raw_output",),
    [
        pytest.param("", id="empty-string"),
        pytest.param("   ", id="whitespace-only"),
        pytest.param("\t\n", id="tab-and-newline-only"),
    ],
)
def test_empty_output_path_is_rejected(
    tmp_path: pathlib.Path,
    raw_output: str,
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()

    with pytest.raises(CliValidationError, match="--output must not be empty") as error_info:
        parse_cli_args([str(input_dir), "-o", raw_output])

    assert error_info.value.exit_code == 2


@pytest.mark.parametrize(
    ("dry_run_args",),
    [
        pytest.param((), id="full-run"),
        pytest.param(("--dry-run",), id="dry-run"),
    ],
)
def test_empty_output_path_is_rejected_in_every_mode(
    tmp_path: pathlib.Path,
    dry_run_args: tuple[str, ...],
) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()

    with pytest.raises(CliValidationError, match="--output must not be empty") as error_info:
        parse_cli_args([*dry_run_args, str(input_dir), "-o", "   "])

    assert error_info.value.exit_code == 2


def test_dangling_output_symlink_without_overwrite_is_rejected(tmp_path: pathlib.Path) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    missing_target = tmp_path / "never-written.mp4"
    output_path = tmp_path / "timelapse.mp4"
    output_path.symlink_to(missing_target)
    assert not output_path.exists()

    with pytest.raises(CliValidationError, match="already exists; pass --overwrite") as error_info:
        parse_cli_args([str(input_dir), "-o", str(output_path)])

    assert error_info.value.exit_code == 2


def test_dangling_output_symlink_with_overwrite_is_accepted(tmp_path: pathlib.Path) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"
    output_path.symlink_to(tmp_path / "never-written.mp4")

    config = parse_cli_args([str(input_dir), "-o", str(output_path), "--overwrite"])

    assert config.output.output_path == output_path
    assert config.output.overwrite is True


def test_dangling_output_symlink_is_accepted_in_dry_run(tmp_path: pathlib.Path) -> None:
    input_dir = tmp_path / "photos"
    input_dir.mkdir()
    output_path = tmp_path / "timelapse.mp4"
    output_path.symlink_to(tmp_path / "never-written.mp4")

    config = parse_cli_args(["--dry-run", str(input_dir), "-o", str(output_path)])

    assert config.output.output_path == output_path
    assert config.output.overwrite is False


@pytest.mark.parametrize(
    ("option_entry",),
    [
        pytest.param("<input_dir>", id="input-dir"),
        pytest.param("-o, --output <path>", id="output"),
        pytest.param("--overwrite", id="overwrite"),
        pytest.param("--no-recursive", id="no-recursive"),
        pytest.param("--skip-invalid", id="skip-invalid"),
        pytest.param("--take-window <expr>", id="take-window"),
        pytest.param("--skip-window <expr>", id="skip-window"),
        pytest.param("--dry-run", id="dry-run"),
        pytest.param("--cadence <duration>", id="cadence"),
        pytest.param("--gap-multiplier <float>", id="gap-multiplier"),
        pytest.param("--gap-mode {slate,none}", id="gap-mode"),
        pytest.param("--gap-slate-seconds <float>", id="gap-slate-seconds"),
        pytest.param("--normalize-exposure", id="normalize-exposure"),
        pytest.param("--max-ev-shift <float>", id="max-ev-shift"),
        pytest.param("--aspect-mismatch {pad,crop,fail}", id="aspect-mismatch"),
        pytest.param("--pad-mode {blur,color}", id="pad-mode"),
        pytest.param("--pad-color <#RRGGBB>", id="pad-color"),
        pytest.param("--resolution <preset|WxH>", id="resolution"),
        pytest.param("--fps <number>", id="fps"),
        pytest.param("--codec {h264,h265}", id="codec"),
        pytest.param("--crf <int>", id="crf"),
        pytest.param("--lang {en,de}", id="lang"),
        pytest.param("--no-timestamp", id="no-timestamp"),
        pytest.param("--no-day-dial", id="no-day-dial"),
        pytest.param(
            "--timestamp-position {bottom-left,bottom-right,top-left,top-right}",
            id="timestamp-position",
        ),
        pytest.param(
            "--dial-position {bottom-left,bottom-right,top-left,top-right}",
            id="dial-position",
        ),
        pytest.param("--timestamp-scale <float>", id="timestamp-scale"),
        pytest.param("--dial-scale <float>", id="dial-scale"),
        pytest.param("--workers <int>", id="workers"),
        pytest.param("--no-progress", id="no-progress"),
    ],
)
def test_help_text_registers_every_documented_option(option_entry: str) -> None:
    # Only a dedicated entry line starts at exactly two spaces with the option itself and
    # then ends or continues with its help text; argparse indents wrapped help prose much
    # further, so prose mentioning another flag can never satisfy this check.
    entry_indent = "  "
    entry_tokens = [
        help_line.removeprefix(entry_indent)
        for help_line in _build_argument_parser().format_help().splitlines()
        if help_line.startswith(entry_indent)
    ]

    assert any(
        entry_token == option_entry or entry_token.startswith(f"{option_entry} ")
        for entry_token in entry_tokens
    )
