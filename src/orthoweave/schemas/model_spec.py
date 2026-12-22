"""Pydantic v2 contract for model configuration (model.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional, Union

import yaml
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from orthoweave.sensors.profiles import (
    SENTINEL2_SCL_DEFAULT_INVALID,
    get_sensor_profile,
)

TaskType = Literal["segmentation", "change_detection", "spectral_index"]

_SINGLE_TEMPORAL_PRESETS = frozenset({"ndvi", "ndwi", "mndwi", "nbr"})
_BI_TEMPORAL_PRESETS = frozenset({"dndvi", "dnbr", "dmndwi", "dndwi"})


class CloudMaskSpec(BaseModel):
    """Cloud / quality mask filtering configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    mode: Literal["sentinel2_scl", "nonzero_invalid", "invalid_values"] = "sentinel2_scl"
    source: Literal["external", "embedded_band"] = "external"
    band_index: int = Field(default=1, ge=1)
    invalid_values: Optional[list[int]] = None

    @model_validator(mode="after")
    def _validate_mask_spec(self) -> CloudMaskSpec:
        if self.enabled and self.mode == "invalid_values":
            if not self.invalid_values:
                raise ValueError(
                    "cloud_mask.mode 'invalid_values' requires a non-empty 'invalid_values' list"
                )
        return self

    def effective_invalid_values(self) -> tuple[int, ...]:
        """Return concrete categorical values treated as invalid/cloudy."""
        if self.invalid_values is not None:
            return tuple(int(v) for v in self.invalid_values)
        if self.mode == "sentinel2_scl":
            return SENTINEL2_SCL_DEFAULT_INVALID
        return ()


class BackendSpec(BaseModel):
    """Inference backend configuration."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["onnx", "torchscript", "spectral_formula", "python_hook", "custom"]
    weights_path: Optional[str] = None
    entrypoint: Optional[str] = None
    formula: Optional[str] = None
    device: Literal["auto", "cpu", "cuda"] = "cpu"
    input_layout: Literal["NCHW", "NHWC"] = "NCHW"
    temporal_mode: Literal["auto", "dual_input", "concat"] = "auto"
    input_names: Optional[list[str]] = None
    output_name: Optional[str] = None
    output_activation: Literal["auto", "none", "sigmoid", "softmax"] = "auto"
    foreground_class: int = Field(default=1, ge=0)
    providers: Optional[list[str]] = None
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("input_layout", mode="before")
    @classmethod
    def _normalize_layout(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value


class InputSpec(BaseModel):
    """Temporal and band mapping specification."""

    model_config = ConfigDict(extra="forbid")

    temporal_inputs: Literal[1, 2] = 1
    band_mapping: dict[str, int] = Field(default_factory=dict)
    input_order: list[str] = Field(default_factory=list)
    bands: Optional[list[Union[str, int]]] = None
    nodata_policy: Literal["mask_any", "mask_all", "ignore"] = "mask_any"

    @field_validator("band_mapping")
    @classmethod
    def _validate_band_mapping(cls, value: dict[str, int]) -> dict[str, int]:
        cleaned: dict[str, int] = {}
        for name, idx in value.items():
            stripped = name.strip()
            if not stripped:
                raise ValueError("band_mapping keys must be non-empty strings")
            if idx < 1:
                raise ValueError(
                    f"band index for '{stripped}' must be >= 1 (1-based), got {idx}"
                )
            cleaned[stripped] = idx
        return cleaned

    @field_validator("input_order")
    @classmethod
    def _validate_input_order(cls, value: list[str]) -> list[str]:
        if value and len(set(value)) != len(value):
            raise ValueError("input_order must not contain duplicate band names")
        return value

    @field_validator("bands")
    @classmethod
    def _validate_bands(cls, value: Optional[list[Union[str, int]]]) -> Optional[list[Union[str, int]]]:
        if value is None:
            return None
        if not value:
            raise ValueError("bands must not be empty when provided")
        seen: set[str] = set()
        cleaned: list[Union[str, int]] = []
        for item in value:
            if isinstance(item, bool):
                raise ValueError(f"bands entry must be str or int, got bool ({item})")
            if isinstance(item, int):
                if item < 1:
                    raise ValueError(f"integer band index must be >= 1, got {item}")
                key = f"int:{item}"
                if key in seen:
                    raise ValueError(f"duplicate band index in bands: {item}")
                seen.add(key)
                cleaned.append(item)
            elif isinstance(item, str):
                s = item.strip()
                if not s:
                    raise ValueError("symbolic band name in bands must be non-empty")
                key = f"str:{s.lower()}"
                if key in seen:
                    raise ValueError(f"duplicate band name in bands: '{s}'")
                seen.add(key)
                cleaned.append(s)
            else:
                raise ValueError(f"bands entry must be str or int, got {type(item).__name__}")
        return cleaned

    @model_validator(mode="after")
    def _validate_order_in_mapping(self) -> InputSpec:
        if not self.band_mapping:
            raise ValueError("band_mapping must not be empty")
        if not self.input_order:
            raise ValueError("input_order must not be empty")
        missing = [name for name in self.input_order if name not in self.band_mapping]
        if missing:
            raise ValueError(
                f"input_order references unmapped band(s): {', '.join(missing)}"
            )
        return self


class NormalizationSpec(BaseModel):
    """Input normalization strategy and parameters."""

    model_config = ConfigDict(extra="forbid")

    strategy: Literal[
        "none",
        "minmax",
        "zscore",
        "scale",
        "scale_clip",
        "percentile_clip",
        "percentile",
        "custom_mean_std",
    ] = "none"
    scale_factor: Optional[float] = Field(default=None, gt=0)
    clip_range: Optional[tuple[float, float]] = None
    mean: Optional[list[float]] = None
    std: Optional[list[float]] = None
    min_values: Optional[list[float]] = None
    max_values: Optional[list[float]] = None
    clip_percentiles: Optional[tuple[float, float]] = None

    @model_validator(mode="after")
    def _validate_strategy_params(self) -> NormalizationSpec:
        if self.clip_range is not None:
            lo, hi = self.clip_range
            if lo >= hi:
                raise ValueError("clip_range must satisfy low < high")

        if self.strategy == "scale":
            if self.scale_factor is None:
                raise ValueError("strategy 'scale' requires 'scale_factor'")
        elif self.strategy == "scale_clip":
            has_scale = self.scale_factor is not None
            has_minmax = self.min_values is not None and self.max_values is not None
            if not has_scale and not has_minmax:
                raise ValueError(
                    "strategy 'scale_clip' requires 'scale_factor' or both 'min_values' and 'max_values'"
                )
            if has_minmax:
                assert self.min_values is not None and self.max_values is not None
                if len(self.min_values) != len(self.max_values) or len(self.min_values) == 0:
                    raise ValueError(
                        "'min_values' and 'max_values' must be non-empty and equal length"
                    )
                if any(hi <= lo for lo, hi in zip(self.min_values, self.max_values)):
                    raise ValueError(
                        "each value in 'max_values' must be strictly greater than 'min_values'"
                    )
        elif self.strategy in ("zscore", "custom_mean_std"):
            if self.mean is None or self.std is None:
                raise ValueError(
                    f"strategy '{self.strategy}' requires both 'mean' and 'std'"
                )
            if len(self.mean) != len(self.std) or len(self.mean) == 0:
                raise ValueError("'mean' and 'std' must be non-empty and equal length")
            if any(s <= 0 for s in self.std):
                raise ValueError("all 'std' values must be > 0")
        elif self.strategy == "minmax":
            if self.min_values is None or self.max_values is None:
                raise ValueError(
                    "strategy 'minmax' requires both 'min_values' and 'max_values'"
                )
            if len(self.min_values) != len(self.max_values) or len(self.min_values) == 0:
                raise ValueError(
                    "'min_values' and 'max_values' must be non-empty and equal length"
                )
            if any(hi <= lo for lo, hi in zip(self.min_values, self.max_values)):
                raise ValueError(
                    "each value in 'max_values' must be strictly greater than 'min_values'"
                )
        elif self.strategy == "percentile_clip":
            if self.clip_percentiles is None:
                raise ValueError(
                    "strategy 'percentile_clip' requires 'clip_percentiles'"
                )
            low, high = self.clip_percentiles
            if not (0.0 <= low < high <= 100.0):
                raise ValueError(
                    "clip_percentiles must satisfy 0.0 <= low < high <= 100.0"
                )
        elif self.strategy == "percentile":
            if self.clip_percentiles is not None:
                low, high = self.clip_percentiles
                if not (0.0 <= low < high <= 100.0):
                    raise ValueError(
                        "clip_percentiles must satisfy 0.0 <= low < high <= 100.0"
                    )
        return self


class TilingSpec(BaseModel):
    """Sliding-window tiling and seam-blending parameters."""

    model_config = ConfigDict(extra="forbid")

    tile_size: int = Field(default=512, ge=32, le=8192)
    overlap: int = Field(default=64, ge=0)
    blend_mode: Literal["hann", "gaussian", "center_crop", "crop_core", "average"] = "crop_core"
    pad_mode: Literal["reflect", "constant", "edge"] = "reflect"
    batch_size: int = Field(default=1, ge=1, le=256)

    @model_validator(mode="after")
    def _validate_overlap(self) -> TilingSpec:
        if self.overlap >= self.tile_size:
            raise ValueError(
                f"overlap ({self.overlap}) must be strictly less than tile_size ({self.tile_size})"
            )
        return self

    @property
    def stride(self) -> int:
        """Effective sliding-window stride in pixels."""
        return self.tile_size - self.overlap


class PostprocessSpec(BaseModel):
    """Vectorization and real-world metric filtering parameters."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    min_area_sqm: float = Field(
        default=0.0,
        ge=0.0,
        validation_alias=AliasChoices("min_area_sqm", "min_area_m2"),
    )
    max_area_sqm: Optional[float] = Field(
        default=None,
        gt=0.0,
        validation_alias=AliasChoices("max_area_sqm", "max_area_m2"),
    )
    simplify_tolerance_m: float = Field(default=0.0, ge=0.0)
    hole_fill_area_sqm: float = Field(
        default=0.0,
        ge=0.0,
        validation_alias=AliasChoices("hole_fill_area_sqm", "hole_fill_area_m2"),
    )
    class_map: dict[int, str] = Field(default_factory=lambda: {1: "target"})

    @property
    def min_area_m2(self) -> float:
        """Alias for min_area_sqm in square meters."""
        return self.min_area_sqm

    @field_validator("class_map")
    @classmethod
    def _validate_class_map(cls, value: dict[int, str]) -> dict[int, str]:
        if not value:
            raise ValueError("class_map must not be empty")
        if any(k < 0 for k in value):
            raise ValueError("class_map keys must be non-negative integers")
        return value

    @model_validator(mode="after")
    def _validate_area_bounds(self) -> PostprocessSpec:
        if self.max_area_sqm is not None and self.max_area_sqm <= self.min_area_sqm:
            raise ValueError(
                f"max_area_sqm ({self.max_area_sqm}) must be > min_area_sqm ({self.min_area_sqm})"
            )
        return self


class ModelSpec(BaseModel):
    """Top-level validated model specification (model.yaml)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["0.1"] = "0.1"
    name: str = Field(..., min_length=1)
    version: str = Field(default="0.1.0", min_length=1)
    description: str = ""
    sensor: Optional[str] = None
    task: TaskType
    backend: BackendSpec
    input: InputSpec
    cloud_mask: Optional[CloudMaskSpec] = None
    normalization: NormalizationSpec = Field(default_factory=NormalizationSpec)
    tiling: TilingSpec = Field(default_factory=TilingSpec)
    postprocess: PostprocessSpec = Field(default_factory=PostprocessSpec)

    @model_validator(mode="before")
    @classmethod
    def _resolve_sensor_and_bands(cls, raw: Any) -> Any:
        if not isinstance(raw, dict):
            return raw

        data = dict(raw)
        sensor_name = data.get("sensor")
        profile = None
        if isinstance(sensor_name, str) and sensor_name.strip():
            profile = get_sensor_profile(sensor_name)

        inp_raw = data.get("input")
        if isinstance(inp_raw, dict):
            inp = dict(inp_raw)
            manual_mapping_raw = inp.get("band_mapping") or {}
            manual_mapping: dict[str, int] = dict(manual_mapping_raw) if isinstance(manual_mapping_raw, dict) else {}
            manual_ci = {str(k).strip().lower(): int(v) for k, v in manual_mapping.items() if isinstance(v, int)}
            sensor_ci = {k.lower(): v for k, v in profile.band_mapping.items()} if profile is not None else {}
            sensor_idx_to_name = {v: k for k, v in profile.band_mapping.items()} if profile is not None else {}

            bands_spec = inp.get("bands")
            if isinstance(bands_spec, list) and len(bands_spec) > 0:
                resolved_mapping: dict[str, int] = dict(manual_mapping)
                resolved_order: list[str] = []
                for item in bands_spec:
                    if isinstance(item, bool):
                        raise ValueError(f"bands entry must be str or int, got bool ({item})")
                    if isinstance(item, int):
                        if item < 1:
                            raise ValueError(f"integer band index must be >= 1, got {item}")
                        sym_name = sensor_idx_to_name.get(item, f"band_{item}")
                        if sym_name in resolved_mapping and resolved_mapping[sym_name] != item:
                            sym_name = f"band_{item}"
                        resolved_mapping[sym_name] = item
                        resolved_order.append(sym_name)
                    elif isinstance(item, str):
                        sym = item.strip()
                        if not sym:
                            raise ValueError("symbolic band name in bands must be non-empty")
                        low = sym.lower()
                        if low in manual_ci:
                            idx = manual_ci[low]
                        elif low in sensor_ci:
                            idx = sensor_ci[low]
                        else:
                            hint = f" for sensor '{profile.name}'" if profile is not None else ""
                            raise ValueError(f"Unmapped symbolic band '{sym}'{hint}")
                        resolved_mapping[sym] = idx
                        resolved_order.append(sym)
                    else:
                        raise ValueError(f"bands entry must be str or int, got {type(item).__name__}")
                inp["band_mapping"] = resolved_mapping
                if not inp.get("input_order"):
                    inp["input_order"] = resolved_order
            elif profile is not None:
                # Merge sensor defaults underneath manual overrides so manual mappings win.
                order_raw = inp.get("input_order")
                if isinstance(order_raw, list) and order_raw:
                    merged_mapping = dict(manual_mapping)
                    for name in order_raw:
                        if isinstance(name, str) and name not in merged_mapping:
                            low = name.strip().lower()
                            if low in sensor_ci:
                                merged_mapping[name] = sensor_ci[low]
                    inp["band_mapping"] = merged_mapping
                elif not manual_mapping:
                    inp["band_mapping"] = dict(profile.band_mapping)
                    inp["input_order"] = list(profile.band_mapping.keys())
            data["input"] = inp

        # Auto-fill default scale_factor from sensor profile if omitted on scale/scale_clip.
        if profile is not None:
            norm_raw = data.get("normalization")
            if isinstance(norm_raw, dict):
                norm = dict(norm_raw)
                strat = norm.get("strategy")
                if strat in ("scale", "scale_clip") and norm.get("scale_factor") is None:
                    has_minmax = norm.get("min_values") is not None and norm.get("max_values") is not None
                    if not has_minmax:
                        norm["scale_factor"] = profile.default_scale_factor
                        data["normalization"] = norm

        return data

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> ModelSpec:
        # Task vs temporal input count
        if self.task == "change_detection" and self.input.temporal_inputs != 2:
            raise ValueError(
                "task 'change_detection' requires input.temporal_inputs == 2"
            )
        if self.task == "segmentation" and self.input.temporal_inputs != 1:
            raise ValueError(
                "task 'segmentation' requires input.temporal_inputs == 1"
            )

        # Task vs backend consistency
        formula_norm = (self.backend.formula or "").strip().lower()
        if self.task == "spectral_index":
            if self.backend.type != "spectral_formula":
                raise ValueError(
                    "task 'spectral_index' requires backend.type == 'spectral_formula'"
                )
            if not formula_norm:
                raise ValueError(
                    "task 'spectral_index' requires a non-empty backend.formula"
                )
            if formula_norm in _BI_TEMPORAL_PRESETS and self.input.temporal_inputs != 2:
                raise ValueError(
                    f"spectral formula '{formula_norm}' requires input.temporal_inputs == 2"
                )
            if formula_norm in _SINGLE_TEMPORAL_PRESETS and self.input.temporal_inputs != 1:
                raise ValueError(
                    f"spectral formula '{formula_norm}' requires input.temporal_inputs == 1"
                )
        elif self.backend.type == "spectral_formula":
            if not formula_norm:
                raise ValueError(
                    "backend.type 'spectral_formula' requires a non-empty backend.formula"
                )
            if formula_norm in _BI_TEMPORAL_PRESETS and self.input.temporal_inputs != 2:
                raise ValueError(
                    f"spectral formula '{formula_norm}' requires input.temporal_inputs == 2"
                )
            if formula_norm in _SINGLE_TEMPORAL_PRESETS and self.input.temporal_inputs != 1:
                raise ValueError(
                    f"spectral formula '{formula_norm}' requires input.temporal_inputs == 1"
                )
        elif self.backend.type == "python_hook":
            if not self.backend.entrypoint or ":" not in self.backend.entrypoint:
                raise ValueError(
                    "backend.type 'python_hook' requires entrypoint in '<path.py>:<symbol>' format"
                )
        elif self.backend.type in ("onnx", "torchscript"):
            if not self.backend.weights_path or not self.backend.weights_path.strip():
                raise ValueError(
                    f"backend.type '{self.backend.type}' requires a non-empty weights_path"
                )

        # Per-channel normalization length checks
        n_channels = len(self.input.input_order)
        for field_name in ("mean", "std", "min_values", "max_values"):
            values = getattr(self.normalization, field_name)
            if values is not None and len(values) != n_channels:
                raise ValueError(
                    f"normalization.{field_name} length ({len(values)}) must match "
                    f"input.input_order length ({n_channels})"
                )

        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelSpec:
        """Load and validate a ModelSpec from a local YAML file."""
        yaml_path = Path(path)
        with yaml_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"Expected YAML mapping in {yaml_path}, got {type(data).__name__}")
        return cls.model_validate(data)
