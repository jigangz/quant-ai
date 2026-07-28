"""
Contract tests for the model artifact store (local / S3).

Both backends must behave identically from the caller's point of view, because
`model_cache` falls back between them: whatever a training run stored, a replica
that never saw that run has to be able to read back byte-for-byte.

The S3 backend runs against an in-memory stand-in for the boto3 client, so the
real `S3ArtifactStore` code path (key layout, put/get, missing-key handling) is
exercised without AWS. `test_s3_real_bucket_roundtrip` is the opt-in version
that talks to a live bucket when QUANT_AI_S3_CONTRACT_BUCKET is set.
"""
from __future__ import annotations

import os

import pytest

from app.infra.storage import LocalArtifactStore, S3ArtifactStore

PAYLOAD = b"PK\x03\x04fake-model-zip\x00\x01\x02binary-safe"
OTHER = b"PK\x03\x04second-version\x00"


def _client_error(code: str, op: str = "GetObject"):
    """Build the real botocore ClientError the code narrows its except on."""
    from botocore.exceptions import ClientError

    return ClientError({"Error": {"Code": code, "Message": code}}, op)


class _FakeS3Client:
    """In-memory stand-in for the boto3 S3 client surface S3ArtifactStore uses.

    Raises the *real* botocore ClientError (matching AWS) rather than a stand-in
    exception, so the store's narrowed `except ClientError` + error-code check is
    genuinely exercised. `deny_code` forces a non-miss error to prove those
    bubble up instead of being swallowed as a cache miss.
    """

    def __init__(self, deny_code: str | None = None) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.content_types: dict[tuple[str, str], str] = {}
        self.deny_code = deny_code

    def put_object(self, Bucket, Key, Body, ContentType=None):  # noqa: N803
        if self.deny_code:
            raise _client_error(self.deny_code, "PutObject")
        self.objects[(Bucket, Key)] = Body
        self.content_types[(Bucket, Key)] = ContentType
        return {"ETag": "fake"}

    def get_object(self, Bucket, Key):  # noqa: N803
        if self.deny_code:
            raise _client_error(self.deny_code, "GetObject")
        if (Bucket, Key) not in self.objects:
            raise _client_error("NoSuchKey")

        class _Body:
            def __init__(self, data: bytes) -> None:
                self._data = data

            def read(self) -> bytes:
                return self._data

        return {"Body": _Body(self.objects[(Bucket, Key)])}


@pytest.fixture
def local_store(tmp_path, monkeypatch):
    from app.core import settings as settings_mod

    monkeypatch.setattr(settings_mod.settings, "STORAGE_LOCAL_PATH", str(tmp_path))
    return LocalArtifactStore()


@pytest.fixture
def s3_store(monkeypatch):
    from app.core import settings as settings_mod

    monkeypatch.setattr(settings_mod.settings, "S3_BUCKET", "contract-test-bucket")
    store = S3ArtifactStore()
    fake = _FakeS3Client()
    monkeypatch.setattr(store, "_get_client", lambda: fake)
    store._fake = fake  # exposed for the S3-specific assertions below
    return store


@pytest.fixture(params=["local", "s3"])
def store(request, local_store, s3_store):
    """Every test using this fixture runs once per backend."""
    return local_store if request.param == "local" else s3_store


# --- shared contract -------------------------------------------------------


def test_put_then_get_roundtrips_exact_bytes(store):
    store.put("model-a", PAYLOAD)
    assert store.get("model-a") == PAYLOAD


def test_put_returns_a_uri(store):
    uri = store.put("model-b", PAYLOAD)
    assert isinstance(uri, str) and uri


def test_get_missing_returns_none_not_raises(store):
    assert store.get("never-stored") is None


def test_put_overwrites_previous_version(store):
    store.put("model-c", PAYLOAD)
    store.put("model-c", OTHER)
    assert store.get("model-c") == OTHER


def test_ids_are_isolated(store):
    store.put("model-d", PAYLOAD)
    store.put("model-e", OTHER)
    assert store.get("model-d") == PAYLOAD
    assert store.get("model-e") == OTHER


def test_empty_blob_roundtrips(store):
    store.put("model-empty", b"")
    assert store.get("model-empty") == b""


def test_unicode_model_id(store):
    store.put("modèle-统一-π", PAYLOAD)
    assert store.get("modèle-统一-π") == PAYLOAD


def test_slash_in_model_id_behaves_identically(store):
    # A raw "/" would nest an S3 key but break a local path — both backends
    # must sanitize it the same way so the contract holds.
    store.put("team/model", PAYLOAD)
    assert store.get("team/model") == PAYLOAD


# --- backend-specific details ---------------------------------------------


def test_s3_key_layout_and_content_type(s3_store):
    uri = s3_store.put("model-f", PAYLOAD)
    key = ("contract-test-bucket", "models/model-f.zip")
    assert key in s3_store._fake.objects
    assert s3_store._fake.content_types[key] == "application/zip"
    assert uri == "s3://contract-test-bucket/models/model-f.zip"


def test_s3_without_bucket_skips_write_instead_of_crashing(monkeypatch):
    from app.core import settings as settings_mod

    monkeypatch.setattr(settings_mod.settings, "S3_BUCKET", None)
    store = S3ArtifactStore()
    assert store.put("model-g", PAYLOAD) is None
    assert store.get("model-g") is None


def test_s3_non_miss_error_bubbles_up_not_swallowed(monkeypatch):
    """AccessDenied / throttling must NOT be disguised as a cache miss."""
    from botocore.exceptions import ClientError
    from app.core import settings as settings_mod

    monkeypatch.setattr(settings_mod.settings, "S3_BUCKET", "contract-test-bucket")
    store = S3ArtifactStore()
    monkeypatch.setattr(store, "_get_client", lambda: _FakeS3Client(deny_code="AccessDenied"))
    with pytest.raises(ClientError):
        store.get("model-x")


def test_s3_missing_key_still_returns_none(monkeypatch):
    """A genuine NoSuchKey is the one case that IS a None miss."""
    from app.core import settings as settings_mod

    monkeypatch.setattr(settings_mod.settings, "S3_BUCKET", "contract-test-bucket")
    store = S3ArtifactStore()
    monkeypatch.setattr(store, "_get_client", lambda: _FakeS3Client())
    assert store.get("never-stored") is None


def test_verify_storage_config_fails_fast_on_s3_without_bucket(monkeypatch):
    from app.core import settings as settings_mod
    from app.infra.storage import verify_storage_config

    monkeypatch.setattr(settings_mod.settings, "STORAGE_BACKEND", "s3")
    monkeypatch.setattr(settings_mod.settings, "S3_BUCKET", None)
    with pytest.raises(RuntimeError):
        verify_storage_config()

    monkeypatch.setattr(settings_mod.settings, "S3_BUCKET", "some-bucket")
    verify_storage_config()  # now passes — no raise


def test_get_artifact_store_honours_backend_setting(monkeypatch):
    from app.core import settings as settings_mod
    from app.infra.storage import get_artifact_store

    monkeypatch.setattr(settings_mod.settings, "STORAGE_BACKEND", "s3")
    assert isinstance(get_artifact_store(), S3ArtifactStore)

    monkeypatch.setattr(settings_mod.settings, "STORAGE_BACKEND", "local")
    assert isinstance(get_artifact_store(), LocalArtifactStore)


@pytest.mark.skipif(
    not os.getenv("QUANT_AI_S3_CONTRACT_BUCKET"),
    reason="set QUANT_AI_S3_CONTRACT_BUCKET to run the live-AWS contract check",
)
def test_s3_real_bucket_roundtrip(monkeypatch):
    from app.core import settings as settings_mod

    monkeypatch.setattr(
        settings_mod.settings, "S3_BUCKET", os.environ["QUANT_AI_S3_CONTRACT_BUCKET"]
    )
    store = S3ArtifactStore()
    model_id = "contract-check"
    assert store.put(model_id, PAYLOAD)
    assert store.get(model_id) == PAYLOAD
