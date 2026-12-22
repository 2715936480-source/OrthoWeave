"""Built-in offline profiles for mainstream domestic and international satellite sensors."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

SENTINEL2_SCL_DEFAULT_INVALID: tuple[int, ...] = (0, 1, 3, 8, 9, 10)


class SensorProfile(BaseModel):
    """Immutable sensor metadata, canonical 1-based band mapping, and scaling defaults."""

    model_config = ConfigDict(frozen=True)

    name: str
    display_name: str
    resolution_m: str
    bit_depth: int
    default_scale_factor: float
    band_mapping: dict[str, int]
    has_cloud_mask_preset: bool = False
    cloud_mask_mode: Optional[str] = None
    cloud_mask_invalid_values: list[int] = Field(default_factory=list)
    description: str = ""


SENSOR_PROFILES: dict[str, SensorProfile] = {
    "sentinel2_l2a": SensorProfile(
        name="sentinel2_l2a",
        display_name="Sentinel-2 MSI L2A",
        resolution_m="10m / 20m",
        bit_depth=16,
        default_scale_factor=10000.0,
        band_mapping={
            "COASTAL": 1,
            "BLUE": 2,
            "GREEN": 3,
            "RED": 4,
            "RE1": 5,
            "RE2": 6,
            "RE3": 7,
            "NIR": 8,
            "NIR_NARROW": 9,
            "WV": 10,
            "SWIR1": 11,
            "SWIR2": 12,
        },
        has_cloud_mask_preset=True,
        cloud_mask_mode="sentinel2_scl",
        cloud_mask_invalid_values=list(SENTINEL2_SCL_DEFAULT_INVALID),
        description="ESA Sentinel-2 L2A surface reflectance with built-in SCL cloud mask classes.",
    ),
    "landsat8_9_oli": SensorProfile(
        name="landsat8_9_oli",
        display_name="Landsat 8/9 OLI (Collection 2)",
        resolution_m="30m",
        bit_depth=16,
        default_scale_factor=10000.0,
        band_mapping={
            "COASTAL": 1,
            "BLUE": 2,
            "GREEN": 3,
            "RED": 4,
            "NIR": 5,
            "SWIR1": 6,
            "SWIR2": 7,
        },
        description="USGS Landsat 8/9 OLI 7-band optical surface reflectance.",
    ),
    "gf1_wfv": SensorProfile(
        name="gf1_wfv",
        display_name="GF-1 WFV (GaoFen-1 Wide Field of View)",
        resolution_m="16m",
        bit_depth=10,
        default_scale_factor=1023.0,
        band_mapping={
            "BLUE": 1,
            "GREEN": 2,
            "RED": 3,
            "NIR": 4,
        },
        description="China GaoFen-1 16m wide-swath 4-band multispectral sensor.",
    ),
    "gf1_pms": SensorProfile(
        name="gf1_pms",
        display_name="GF-1 PMS (GaoFen-1 Multispectral)",
        resolution_m="8m (MSS) / 2m (PAN)",
        bit_depth=10,
        default_scale_factor=1023.0,
        band_mapping={
            "BLUE": 1,
            "GREEN": 2,
            "RED": 3,
            "NIR": 4,
        },
        description="China GaoFen-1 8m 4-band multispectral sensor (MSS).",
    ),
    "gf2_pms": SensorProfile(
        name="gf2_pms",
        display_name="GF-2 PMS (GaoFen-2 Multispectral)",
        resolution_m="4m (MSS) / 1m (PAN)",
        bit_depth=10,
        default_scale_factor=1023.0,
        band_mapping={
            "BLUE": 1,
            "GREEN": 2,
            "RED": 3,
            "NIR": 4,
        },
        description="China GaoFen-2 sub-meter/4m 4-band multispectral sensor (MSS).",
    ),
    "gf6_wfv": SensorProfile(
        name="gf6_wfv",
        display_name="GF-6 WFV (GaoFen-6 8-band Wide Field of View)",
        resolution_m="16m",
        bit_depth=12,
        default_scale_factor=4095.0,
        band_mapping={
            "BLUE": 1,
            "GREEN": 2,
            "RED": 3,
            "NIR": 4,
            "RE1": 5,
            "RE2": 6,
            "PURPLE": 7,
            "YELLOW": 8,
        },
        description="China GaoFen-6 16m 8-band multispectral sensor with red-edge, purple, and yellow bands.",
    ),
    "zy3_mux": SensorProfile(
        name="zy3_mux",
        display_name="ZY-3 MUX (ZiYuan-3 Multispectral)",
        resolution_m="5.8m",
        bit_depth=10,
        default_scale_factor=1023.0,
        band_mapping={
            "BLUE": 1,
            "GREEN": 2,
            "RED": 3,
            "NIR": 4,
        },
        description="China ZiYuan-3 5.8m 4-band multispectral sensor.",
    ),
    "jl1_kf": SensorProfile(
        name="jl1_kf",
        display_name="JL-1 KF (Jilin-1 Wide-Swath Multispectral)",
        resolution_m="2.0m - 3.0m",
        bit_depth=12,
        default_scale_factor=4095.0,
        band_mapping={
            "BLUE": 1,
            "GREEN": 2,
            "RED": 3,
            "NIR": 4,
        },
        description="Jilin-1 KF wide-swath high-resolution 4-band multispectral sensor.",
    ),
}


def list_sensor_profiles() -> list[SensorProfile]:
    """Return all built-in sensor profiles in deterministic registration order."""
    return list(SENSOR_PROFILES.values())


def get_sensor_profile(name: str) -> SensorProfile:
    """Look up a built-in sensor profile by name (case-insensitive)."""
    key = name.strip().lower()
    if key not in SENSOR_PROFILES:
        available = ", ".join(SENSOR_PROFILES.keys())
        raise ValueError(
            f"Unknown sensor profile '{name}'. Available profiles: {available}."
        )
    return SENSOR_PROFILES[key]
