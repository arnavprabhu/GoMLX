# SPDX-License-Identifier: Apache-2.0
"""Focused tests for the durable GDN sidecar file/index layer."""

import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path

import pytest

from omlx.cache import paged_ssd_cache
from omlx.cache.paged_ssd_cache import (
    _READABLE_CACHE_FORMAT_VERSIONS,
    PagedSSDBlockMetadata,
    PagedSSDCacheManager,
    cache_signature_for,
)


def _make_manager(cache_dir: Path, *, max_size: int = 1024 * 1024, **kwargs):
    return PagedSSDCacheManager(
        cache_dir=cache_dir,
        max_size_bytes=max_size,
        **kwargs,
    )


def test_commit_uses_opaque_atomic_sidecar_path_and_api(tmp_path):
    cache_dir = tmp_path / "cache"
    staged = tmp_path / "staged.safetensors"
    payload = b"opaque-safetensors-bytes\x00\x01"
    staged.write_bytes(payload)
    source_hash = b"source-block"
    signature = "signature-v1"

    manager = _make_manager(cache_dir)
    try:
        final_path = manager.commit_gdn_checkpoint_file(
            source_hash,
            staged,
            token_count=2048,
            model_name="model",
            cache_signature=signature,
            block_size=2048,
        )

        digest = hashlib.sha256(signature.encode()).hexdigest()
        expected = (
            cache_dir
            / "_gdn_sidecars"
            / digest
            / f"{source_hash.hex()}.safetensors"
        )
        assert final_path == expected
        assert final_path.exists()
        assert not staged.exists()
        assert final_path.read_bytes() == payload
        assert manager.has_gdn_checkpoint(source_hash, signature)
        assert manager.get_gdn_checkpoint_file(source_hash, signature) == expected
        assert manager._gdn_sidecar_index.total_size == len(payload)
        assert not manager._hot_cache

        assert manager.forget_gdn_checkpoint(source_hash, signature)
        assert not expected.exists()
        assert not manager.has_gdn_checkpoint(source_hash, signature)
        assert manager._gdn_sidecar_index.total_size == 0
    finally:
        manager.close()


def test_failed_replacement_preserves_existing_sidecar(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    source_hash = b"source-block"
    signature = "signature-v1"
    manager = _make_manager(cache_dir, max_size=25)
    try:
        first_stage = tmp_path / "first.stage"
        first_stage.write_bytes(b"o" * 10)
        final_path = manager.commit_gdn_checkpoint_file(
            source_hash,
            first_stage,
            token_count=2048,
            model_name="model",
            cache_signature=signature,
            block_size=2048,
        )
        assert final_path is not None

        # Make replacement pressure evict one LRU entry. The destination is
        # oldest, so an unprotected replacement would unlink it before the
        # promotion attempt and have nothing to restore when os.replace fails.
        other_stage = tmp_path / "other.stage"
        other_stage.write_bytes(b"d" * 11)
        assert manager.commit_gdn_checkpoint_file(
            b"other-block",
            other_stage,
            token_count=2048,
            model_name="model",
            cache_signature=signature,
            block_size=2048,
        ) is not None

        replacement = tmp_path / "replacement.stage"
        replacement.write_bytes(b"n" * 15)

        def fail_replace(_source, _destination):
            raise OSError("simulated promotion failure")

        monkeypatch.setattr(os, "replace", fail_replace)
        assert (
            manager.commit_gdn_checkpoint_file(
                source_hash,
                replacement,
                token_count=4096,
                model_name="model",
                cache_signature=signature,
                block_size=2048,
            )
            is None
        )

        assert final_path.read_bytes() == b"o" * 10
        assert replacement.exists()
        assert manager.has_gdn_checkpoint(source_hash, signature)
        assert manager._gdn_sidecar_index.total_size == 10
    finally:
        manager.close()


def test_commit_refreshes_mtime_for_restart_lru(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    source_hash = b"source-block"
    signature = "signature-v1"
    staged = tmp_path / "old.stage"
    staged.write_bytes(b"checkpoint")
    committed_at = 1_700_000_000.0
    os.utime(staged, (committed_at - 86_400, committed_at - 86_400))

    manager = _make_manager(cache_dir)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(time, "time", lambda: committed_at)
            final_path = manager.commit_gdn_checkpoint_file(
                source_hash,
                staged,
                token_count=2048,
                model_name="model",
                cache_signature=signature,
                block_size=2048,
            )
        assert final_path is not None
        assert final_path.stat().st_mtime == pytest.approx(committed_at)
    finally:
        manager.close()

    restarted = _make_manager(cache_dir)
    try:
        digest = hashlib.sha256(signature.encode()).hexdigest()
        metadata = restarted._gdn_sidecar_index.get(source_hash, digest)
        assert metadata is not None
        assert metadata.last_access == pytest.approx(committed_at)
    finally:
        restarted.close()


def test_commit_rejects_symlink_source_and_destination(tmp_path):
    cache_dir = tmp_path / "cache"
    manager = _make_manager(cache_dir)
    signature = "signature-v1"
    try:
        real_stage = tmp_path / "real.stage"
        real_stage.write_bytes(b"checkpoint")
        linked_stage = tmp_path / "linked.stage"
        linked_stage.symlink_to(real_stage)
        assert (
            manager.commit_gdn_checkpoint_file(
                b"source",
                linked_stage,
                token_count=2048,
                model_name="model",
                cache_signature=signature,
                block_size=2048,
            )
            is None
        )
        assert real_stage.read_bytes() == b"checkpoint"

        sidecar_root = cache_dir / "_gdn_sidecars"
        if sidecar_root.exists():
            sidecar_root.rmdir()
        external = tmp_path / "external"
        external.mkdir()
        sidecar_root.symlink_to(external, target_is_directory=True)
        direct_stage = tmp_path / "direct.stage"
        direct_stage.write_bytes(b"checkpoint")
        assert (
            manager.commit_gdn_checkpoint_file(
                b"source",
                direct_stage,
                token_count=2048,
                model_name="model",
                cache_signature=signature,
                block_size=2048,
            )
            is None
        )
        assert direct_stage.exists()
        assert not list(external.rglob("*.safetensors"))
    finally:
        manager.close()


def test_startup_scan_ignores_symlinked_sidecars(tmp_path):
    cache_dir = tmp_path / "cache"
    signature = "signature-v1"
    digest = hashlib.sha256(signature.encode()).hexdigest()
    signature_dir = cache_dir / "_gdn_sidecars" / digest
    signature_dir.mkdir(parents=True)
    external = tmp_path / "external.safetensors"
    external.write_bytes(b"not-a-cache-sidecar")
    linked = signature_dir / f"{b'source'.hex()}.safetensors"
    linked.symlink_to(external)

    manager = _make_manager(cache_dir)
    try:
        assert manager._gdn_sidecar_index.count == 0
        assert not manager.has_gdn_checkpoint(b"source", signature)
        assert external.exists()
    finally:
        manager.close()


def test_lookup_rejects_sidecar_root_replaced_by_symlink(tmp_path):
    cache_dir = tmp_path / "cache"
    signature = "signature-v1"
    source_hash = b"source"
    manager = _make_manager(cache_dir)
    try:
        staged = tmp_path / "staged"
        staged.write_bytes(b"valid")
        final_path = manager.commit_gdn_checkpoint_file(
            source_hash,
            staged,
            token_count=2048,
            model_name="model",
            cache_signature=signature,
            block_size=2048,
        )
        assert final_path is not None

        sidecar_root = cache_dir / "_gdn_sidecars"
        saved_root = tmp_path / "saved-sidecars"
        sidecar_root.rename(saved_root)
        external_root = tmp_path / "external-sidecars"
        external_file = external_root / final_path.parent.name / final_path.name
        external_file.parent.mkdir(parents=True)
        external_file.write_bytes(b"external")
        sidecar_root.symlink_to(external_root, target_is_directory=True)

        assert manager.get_gdn_checkpoint_file(source_hash, signature) is None
        assert external_file.read_bytes() == b"external"
    finally:
        manager.close()


@pytest.mark.parametrize("operation", ["forget", "lru", "clear"])
def test_sidecar_deletion_rejects_swapped_root_symlink(tmp_path, operation):
    cache_dir = tmp_path / "cache"
    signature = "signature-v1"
    source_hash = b"source"
    payload = b"owned-checkpoint"
    manager = _make_manager(cache_dir)
    try:
        staged = tmp_path / "staged"
        staged.write_bytes(payload)
        final_path = manager.commit_gdn_checkpoint_file(
            source_hash,
            staged,
            token_count=2048,
            model_name="model",
            cache_signature=signature,
            block_size=2048,
        )
        assert final_path is not None

        sidecar_root = cache_dir / "_gdn_sidecars"
        saved_root = tmp_path / "saved-sidecars"
        sidecar_root.rename(saved_root)
        original_file = saved_root / final_path.parent.name / final_path.name
        external_root = tmp_path / "external-sidecars"
        external_file = external_root / final_path.parent.name / final_path.name
        external_file.parent.mkdir(parents=True)
        external_file.write_bytes(b"external-file")
        sidecar_root.symlink_to(external_root, target_is_directory=True)

        if operation == "forget":
            assert not manager.forget_gdn_checkpoint(source_hash, signature)
        elif operation == "lru":
            manager._max_size = 0
            manager._enforce_size_limit_for_new_block(0, unbounded=True)
        else:
            assert manager.clear() == 0

        assert external_file.read_bytes() == b"external-file"
        assert original_file.read_bytes() == payload
        # Unsafe deletion is a failed deletion. Keep conservative accounting
        # until the original cache namespace is restored or restarted.
        assert manager._gdn_sidecar_index.count == 1
        assert manager._gdn_sidecar_index.total_size == len(payload)
    finally:
        manager.close()


@pytest.mark.parametrize("auto_size", [False, True])
def test_sidecars_are_indexed_from_stat_and_lru_survives_restart(
    tmp_path, monkeypatch, auto_size
):
    import shutil

    cache_dir = tmp_path / "cache"

    def disk_usage(path):
        cached = sum(p.stat().st_size for p in cache_dir.rglob("*.safetensors"))
        return shutil._ntuple_diskusage(1000, 964 + cached, 36 - cached)

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    signature = "signature-v1"
    source_a = b"a"
    source_b = b"b"
    manager = _make_manager(cache_dir, auto_size=auto_size)
    try:
        initial_limit = manager.max_size
        paths = []
        for source_hash, content in ((source_a, b"a" * 7), (source_b, b"b" * 11)):
            staged = tmp_path / f"{source_hash.decode()}.stage"
            staged.write_bytes(content)
            paths.append(
                manager.commit_gdn_checkpoint_file(
                    source_hash,
                    staged,
                    token_count=2048,
                    model_name="model",
                    cache_signature=signature,
                    block_size=2048,
                )
            )

        old = time.time() - 10
        new = time.time() - 5
        os.utime(paths[0], (old, old))
        os.utime(paths[1], (new, new))
    finally:
        manager.close()

    restarted = _make_manager(cache_dir, auto_size=auto_size)
    try:
        assert restarted.max_size == initial_limit
        assert restarted._gdn_sidecar_index.count == 2
        assert restarted._gdn_sidecar_index.total_size == 18
        oldest = restarted._gdn_sidecar_index.get_lru_entries(1)[0]
        assert oldest.source_block_hash == source_a

        assert restarted.get_gdn_checkpoint_file(source_a, signature) == paths[0]
        newest_first = restarted._gdn_sidecar_index.get_lru_entries(1)[0]
        assert newest_first.source_block_hash == source_b
    finally:
        restarted.close()


    if auto_size:
        monkeypatch.setattr(
            shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(1000, 996, 4)
        )
        reduced = _make_manager(cache_dir, auto_size=True)
        try:
            assert reduced.max_size == 11
            assert reduced._tracked_ssd_size() == 7
            assert not paths[1].exists()
        finally:
            reduced.close()

@pytest.mark.parametrize("auto_size", [False, True])
def test_sidecar_and_main_block_share_global_lru_budget(
    tmp_path, monkeypatch, auto_size
):
    import shutil

    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(
        shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(1000, 976, 24)
    )
    manager = _make_manager(cache_dir, max_size=12, auto_size=auto_size)
    signature = "signature-v1"
    first_source = b"first"
    second_source = b"second"
    main_hash = b"main-block"
    try:
        first_stage = tmp_path / "first.stage"
        first_stage.write_bytes(b"1" * 6)
        first_path = manager.commit_gdn_checkpoint_file(
            first_source,
            first_stage,
            token_count=2048,
            model_name="model",
            cache_signature=signature,
            block_size=2048,
        )
        assert first_path is not None

        main_path = manager._get_file_path(main_hash)
        main_path.write_bytes(b"m" * 6)
        now = time.time()
        manager._index.add(
            PagedSSDBlockMetadata(
                block_hash=main_hash,
                file_path=main_path,
                file_size=6,
                token_count=2048,
                created_at=now,
                last_access=now + 1,
                num_layers=1,
            )
        )

        second_stage = tmp_path / "second.stage"
        second_stage.write_bytes(b"2" * 6)
        second_path = manager.commit_gdn_checkpoint_file(
            second_source,
            second_stage,
            token_count=4096,
            model_name="model",
            cache_signature=signature,
            block_size=2048,
        )

        assert second_path is not None
        assert not first_path.exists()
        assert main_path.exists()
        assert manager.has_gdn_checkpoint(second_source, signature)
        assert manager._tracked_ssd_size() == 12
    finally:
        manager.close()


def test_hot_cache_only_rejects_all_sidecar_operations(tmp_path):
    manager = _make_manager(tmp_path / "cache", hot_cache_only=True)
    staged = tmp_path / "staged.safetensors"
    staged.write_bytes(b"opaque")
    try:
        assert (
            manager.commit_gdn_checkpoint_file(
                b"source",
                staged,
                token_count=1,
                model_name="model",
                cache_signature="signature",
                block_size=1,
            )
            is None
        )
        assert manager.get_gdn_checkpoint_file(b"source", "signature") is None
        assert not manager.has_gdn_checkpoint(b"source", "signature")
        assert not manager.forget_gdn_checkpoint(b"source", "signature")
        assert staged.exists()
    finally:
        manager.close()


def test_public_and_manager_signatures_stamp_expected_layout_settings(tmp_path):
    layer_types = ["KVCache", "ArraysCache"]
    stateless = cache_signature_for(
        model_name="model",
        num_layers=2,
        block_size=2048,
        layer_cache_types=layer_types,
        turboquant_kv_bits=6,
        cachelist_subtypes={"1": ["ArraysCache:1"]},
    )
    stateless_payload = json.loads(stateless)
    assert stateless_payload["turboquant_kv_bits"] == 6.0
    assert "payload_layout" not in stateless_payload

    manager = _make_manager(
        tmp_path / "cache",
        expected_layer_cache_types=layer_types,
        gdn_ssd_split_enabled=True,
    )
    try:
        manager.set_expected_layer_signature(
            layer_types,
            turboquant_kv_bits=6,
            cachelist_subtypes={"1": ["ArraysCache:1"]},
        )
        split_signature = manager.cache_signature_for(
            model_name="model",
            num_layers=2,
            block_size=2048,
            layer_cache_types=layer_types,
        )
        split_payload = json.loads(split_signature)
        assert split_payload["payload_layout"] == "split_recurrent_v1"
        assert split_payload["turboquant_kv_bits"] == 6.0
        assert split_payload["cachelist_subtypes"] == {"1": ["ArraysCache:1"]}

        embedded = _make_manager(
            tmp_path / "embedded-cache",
            expected_layer_cache_types=layer_types,
        )
        try:
            embedded_signature = embedded.cache_signature_for(
                model_name="model",
                num_layers=2,
                block_size=2048,
                layer_cache_types=layer_types,
            )
        finally:
            embedded.close()
        assert json.loads(embedded_signature)["payload_layout"] == "embedded"
        assert embedded_signature != split_signature

        embedded_probe = _make_manager(
            tmp_path / "embedded-probe",
            expected_model_name="model",
            expected_num_layers=2,
            expected_block_size=2048,
            expected_layer_cache_types=layer_types,
        )
        try:
            assert not embedded_probe._is_compatible_block(
                PagedSSDBlockMetadata(
                    block_hash=b"probe",
                    file_path=tmp_path / "probe.safetensors",
                    file_size=1,
                    token_count=1,
                    created_at=1.0,
                    last_access=1.0,
                    num_layers=2,
                    model_name="model",
                    block_size=2048,
                    cache_signature=split_signature,
                    layer_cache_types=layer_types,
                )
            )
        finally:
            embedded_probe.close()
    finally:
        manager.close()


def test_split_save_writes_format_five_and_payload_layout_metadata(tmp_path):
    import mlx.core as mx

    manager = _make_manager(
        tmp_path / "cache",
        expected_model_name="model",
        expected_layer_cache_types=["KVCache"],
        gdn_ssd_split_enabled=True,
    )
    block_hash = b"block-hash"
    try:
        assert manager.save_block(
            block_hash,
            [(mx.zeros((1, 1)), mx.zeros((1, 1)))],
            token_count=1,
            model_name="model",
            layer_cache_types=["KVCache"],
            layer_meta_states=[(0,)],
        )
        file_path = manager._get_file_path(block_hash)
        deadline = time.time() + 5
        while not file_path.exists() and time.time() < deadline:
            time.sleep(0.01)
        assert file_path.exists()
        _, metadata = mx.load(str(file_path), return_metadata=True)
        assert metadata["omlx_cache_format_version"] == "5"
        assert metadata["payload_layout"] == "split_recurrent_v1"
        signature_payload = json.loads(metadata["cache_signature"])
        assert signature_payload["payload_layout"] == "split_recurrent_v1"
        assert {"2", "3", "4", "5"}.issubset(_READABLE_CACHE_FORMAT_VERSIONS)
        assert manager.load_block(block_hash) is not None
    finally:
        manager.close()


def test_sidecar_signature_canonicalizes_wrapper_class_names(tmp_path):
    """Warm-restored requests extract SizedArraysCache; cold stores and block
    metadata say ArraysCache. Both spellings must address the same sidecar
    directory or commits from resumed requests become unrestorable."""
    cold_types = ["ArraysCache", "ArraysCache", "ArraysCache", "KVCache"]
    resumed_types = [
        "SizedArraysCache",
        "SizedArraysCache",
        "SizedArraysCache",
        "KVCache",
    ]

    manager = _make_manager(tmp_path / "cache", gdn_ssd_split_enabled=True)
    try:
        cold_signature = manager.cache_signature_for(
            model_name="model",
            num_layers=4,
            block_size=2048,
            layer_cache_types=cold_types,
        )
        resumed_signature = manager.cache_signature_for(
            model_name="model",
            num_layers=4,
            block_size=2048,
            layer_cache_types=resumed_types,
        )
        assert cold_signature == resumed_signature

        staged = tmp_path / "staged.safetensors"
        staged.write_bytes(b"checkpoint")
        assert (
            manager.commit_gdn_checkpoint_file(
                b"source",
                staged,
                token_count=2048,
                model_name="model",
                cache_signature=resumed_signature,
                block_size=2048,
            )
            is not None
        )
        assert manager.has_gdn_checkpoint(b"source", cold_signature)
    finally:
        manager.close()


def _make_gdn_metadata(
    source_hash: bytes,
    *,
    signature_digest: str = "sig-v1",
    last_access: float = 1.0,
    file_size: int = 16,
) -> paged_ssd_cache.GDNCheckpointMetadata:
    return paged_ssd_cache.GDNCheckpointMetadata(
        source_block_hash=source_hash,
        cache_signature_digest=signature_digest,
        file_path=Path(f"/tmp/{signature_digest}_{source_hash.hex()}.safetensors"),
        file_size=file_size,
        token_count=2048,
        model_name="model",
        block_size=2048,
        created_at=last_access,
        last_access=last_access,
    )


def test_gdn_checkpoint_index_get_lru_entries_order_and_bounds():
    index = paged_ssd_cache.GDNCheckpointIndex(max_size_bytes=1024)

    assert index.get_lru_entries(-5) == []
    assert index.get_lru_entries(0) == []
    assert index.get_lru_entries(1) == []
    assert index.get_lru_entries(10) == []

    meta_a = _make_gdn_metadata(b"a", last_access=10.0)
    meta_b = _make_gdn_metadata(b"b", last_access=20.0)
    meta_c = _make_gdn_metadata(b"c", last_access=30.0)
    index.add(meta_a)
    index.add(meta_b)
    index.add(meta_c)

    assert index.get_lru_entries(0) == []
    assert index.get_lru_entries(-1) == []
    assert [e.source_block_hash for e in index.get_lru_entries(1)] == [b"a"]
    assert [e.source_block_hash for e in index.get_lru_entries(2)] == [b"a", b"b"]
    assert [e.source_block_hash for e in index.get_lru_entries(10)] == [
        b"a",
        b"b",
        b"c",
    ]

    index.touch(b"a", "sig-v1")
    assert [e.source_block_hash for e in index.get_lru_entries(3)] == [
        b"b",
        b"c",
        b"a",
    ]

    removed = index.remove_key(meta_b.key)
    assert removed is meta_b
    assert [e.source_block_hash for e in index.get_lru_entries(3)] == [b"c", b"a"]

    meta_d = _make_gdn_metadata(b"d", last_access=5.0)
    meta_e = _make_gdn_metadata(b"e", last_access=5.0, signature_digest="sig-a")
    index.add(meta_d)
    index.add(meta_e)
    index.sort_lru_by_last_access()
    assert [
        (e.cache_signature_digest, e.source_block_hash)
        for e in index.get_lru_entries(4)
    ] == [
        ("sig-a", b"e"),
        ("sig-v1", b"d"),
        ("sig-v1", b"c"),
        ("sig-v1", b"a"),
    ]


def test_gdn_checkpoint_index_get_lru_entries_thread_safety():
    index = paged_ssd_cache.GDNCheckpointIndex(max_size_bytes=1024 * 1024)
    for i in range(64):
        index.add(_make_gdn_metadata(f"init-{i}".encode(), last_access=float(i)))

    stop_event = threading.Event()
    errors: list[BaseException] = []

    def reader() -> None:
        try:
            while not stop_event.is_set():
                entries = index.get_lru_entries(1)
                assert len(entries) <= 1
                batch = index.get_lru_entries(5)
                assert len(batch) <= 5
        except BaseException as exc:
            errors.append(exc)

    def writer(worker_id: int) -> None:
        try:
            for step in range(200):
                key_bytes = f"w{worker_id}-{step % 32}".encode()
                index.add(_make_gdn_metadata(key_bytes, last_access=float(step)))
                index.touch(key_bytes, "sig-v1")
                if step % 3 == 0:
                    index.remove_key(("sig-v1", key_bytes))
                if step % 25 == 0:
                    index.sort_lru_by_last_access()
        except BaseException as exc:
            errors.append(exc)

    readers = [threading.Thread(target=reader) for _ in range(2)]
    writers = [threading.Thread(target=writer, args=(i,)) for i in range(2)]
    for t in readers + writers:
        t.start()
    for t in writers:
        t.join()
    stop_event.set()
    for t in readers:
        t.join()

    assert errors == []


def test_gdn_checkpoint_index_get_lru_entries_does_not_scan_full_lru():
    class CountingOrderedDict(OrderedDict[tuple[str, bytes], float]):
        def __init__(self) -> None:
            super().__init__()
            self.iter_steps = 0

        def __iter__(self) -> Iterator[tuple[str, bytes]]:
            for key in super().__iter__():
                self.iter_steps += 1
                yield key

    index = paged_ssd_cache.GDNCheckpointIndex(max_size_bytes=1024 * 1024)
    counting_lru = CountingOrderedDict()
    index._lru = counting_lru
    for i in range(1000):
        index.add(_make_gdn_metadata(i.to_bytes(4, "big"), last_access=float(i)))

    counting_lru.iter_steps = 0
    one = index.get_lru_entries(1)
    assert [e.source_block_hash for e in one] == [(0).to_bytes(4, "big")]
    assert counting_lru.iter_steps == 1

    counting_lru.iter_steps = 0
    five = index.get_lru_entries(5)
    assert [e.source_block_hash for e in five] == [
        i.to_bytes(4, "big") for i in range(5)
    ]
    assert counting_lru.iter_steps == 5
