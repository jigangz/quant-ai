from __future__ import annotations

"""
Model Artifact Store (Local / S3)

Trained models are saved to the local artifacts directory by the training
service. That is enough for a single long-lived box, but not for stateless
deploys: a restarted pod has an empty disk and every model is gone.

This module adds a durable object-store tier. With STORAGE_BACKEND=s3 the
trained artifact is also uploaded to S3, so any replica — including one that
booted after the training pod died — can serve predictions for it.

Usage:
    store = get_artifact_store()
    uri = store.put(model_id, model.to_zip_bytes())   # after training
    blob = store.get(model_id)                        # on cache miss
"""

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from app.core.settings import settings

logger = logging.getLogger(__name__)

_ARTIFACT_PREFIX = "models"


def _safe_id(model_id: str) -> str:
    """Flatten a model_id into a filename-safe token.

    Keeps behavior identical across backends: a raw id containing "/" would
    nest an S3 key (models/a/b.zip) but blow up LocalArtifactStore (parent dir
    doesn't exist). Sanitizing on both sides keeps the contract honest. Real
    model_ids are UUIDs, so this is defensive, not load-bearing.
    """
    return model_id.replace("/", "_").replace("\\", "_")


class BaseArtifactStore(ABC):
    """Durable storage for trained model artifacts (single zip blob per model)."""

    @abstractmethod
    def put(self, model_id: str, blob: bytes) -> Optional[str]:
        """Store an artifact. Returns a URI, or None if the write was skipped."""
        ...

    @abstractmethod
    def get(self, model_id: str) -> Optional[bytes]:
        """Fetch an artifact, or None if it isn't there."""
        ...


class LocalArtifactStore(BaseArtifactStore):
    """Writes artifact zips under STORAGE_LOCAL_PATH — the default, zero-infra."""

    def __init__(self) -> None:
        self.root = Path(settings.STORAGE_LOCAL_PATH) / _ARTIFACT_PREFIX
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, model_id: str) -> Path:
        return self.root / f"{_safe_id(model_id)}.zip"

    def put(self, model_id: str, blob: bytes) -> Optional[str]:
        path = self._path(model_id)
        path.write_bytes(blob)
        logger.info("Artifact stored locally: %s (%d bytes)", path, len(blob))
        return str(path)

    def get(self, model_id: str) -> Optional[bytes]:
        path = self._path(model_id)
        return path.read_bytes() if path.exists() else None


class S3ArtifactStore(BaseArtifactStore):
    """
    Uploads artifact zips to S3 so stateless replicas can load any model.

    Sync boto3 on purpose: the training path is synchronous (it runs in a worker
    thread), and prediction cache misses are rare enough that a blocking read is
    cheaper than threading an async client through the model cache.
    """

    def __init__(self) -> None:
        self.bucket = settings.S3_BUCKET
        self._client = None

    def _get_client(self):
        if self._client is None:
            import boto3

            self._client = boto3.client(
                "s3", region_name=getattr(settings, "AWS_REGION", "us-east-1")
            )
        return self._client

    def _key(self, model_id: str) -> str:
        return f"{_ARTIFACT_PREFIX}/{_safe_id(model_id)}.zip"

    def put(self, model_id: str, blob: bytes) -> Optional[str]:
        if not self.bucket:
            # ERROR not WARNING: the model is now only on ephemeral pod disk,
            # which is the exact stateless-restart data loss this store exists
            # to prevent. verify_storage_config() should have caught this at boot.
            logger.error(
                "STORAGE_BACKEND=s3 but S3_BUCKET is unset; model %s NOT durably "
                "stored (local disk only)", model_id
            )
            return None
        key = self._key(model_id)
        self._get_client().put_object(
            Bucket=self.bucket,
            Key=key,
            Body=blob,
            ContentType="application/zip",
        )
        uri = f"s3://{self.bucket}/{key}"
        logger.info("Artifact uploaded to S3: %s (%d bytes)", uri, len(blob))
        return uri

    # Error codes that legitimately mean "this model was never stored" — the
    # only case a cache miss should be swallowed into None.
    _MISSING_CODES = {"NoSuchKey", "404", "NoSuchBucket"}

    def get(self, model_id: str) -> Optional[bytes]:
        if not self.bucket:
            return None
        from botocore.exceptions import ClientError

        try:
            resp = self._get_client().get_object(
                Bucket=self.bucket, Key=self._key(model_id)
            )
            return resp["Body"].read()
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            if code in self._MISSING_CODES:
                logger.debug("S3 artifact miss for %s (%s)", model_id, code)
                return None
            # AccessDenied / throttling / etc. are NOT a miss — surface them so a
            # real outage isn't disguised as "model not found".
            logger.error("S3 get failed for %s: %s", model_id, code or e)
            raise
        except Exception as e:
            # Network / credential / endpoint errors — also real failures.
            logger.error("S3 get errored for %s: %s", model_id, e)
            raise


def verify_storage_config() -> None:
    """Fail fast at startup on a misconfigured backend.

    Call this from app startup (FastAPI lifespan) so an s3-mode deploy with an
    empty S3_BUCKET crashes on boot — instead of training 'successfully' and
    silently writing local-only, then losing every model on the next restart.
    """
    backend = getattr(settings, "STORAGE_BACKEND", "local")
    if backend == "s3" and not settings.S3_BUCKET:
        raise RuntimeError(
            "STORAGE_BACKEND=s3 but S3_BUCKET is unset — refusing to start with a "
            "storage config that would silently drop model artifacts."
        )


def get_artifact_store() -> BaseArtifactStore:
    """Return the artifact store for the configured STORAGE_BACKEND.

    Note: "supabase" is NOT a member of this artifact-store family — Supabase
    model blobs persist via the model registry's DB-blob path, not here — so it
    intentionally falls back to local storage in this factory.
    """
    backend = getattr(settings, "STORAGE_BACKEND", "local")
    if backend == "s3":
        return S3ArtifactStore()
    return LocalArtifactStore()
