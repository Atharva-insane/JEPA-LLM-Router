"""Centralized model registry, metadata, capabilities, and version tracking."""

from jepa_router.registry.model_capabilities import CapabilityProfile
from jepa_router.registry.model_metadata import ModelMetadataProfile, build_metadata_matrix
from jepa_router.registry.model_registry import ModelRegistry
from jepa_router.registry.model_spec import ModelSpec
from jepa_router.registry.model_versions import ModelVersionRecord, VersionTracker

__all__ = [
    "CapabilityProfile",
    "ModelMetadataProfile",
    "ModelRegistry",
    "ModelSpec",
    "ModelVersionRecord",
    "VersionTracker",
    "build_metadata_matrix",
]
