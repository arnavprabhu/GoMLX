# SPDX-License-Identifier: Apache-2.0
"""Runs a stage worker that knows the fake family (tests only)."""

import sys
from pathlib import Path
from typing import Any

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent)]

from omlx_cuda_helper import families, worker  # noqa: E402


class FakeStream:
    waited = unpack_seconds = 0.0

    def __init__(self, model_dir, resident, in_ram, on_disk):
        self.layers, self.loaded, self.held = {*in_ram, *on_disk}, set(), in_ram[:1]


worker_mod: Any = worker
worker_mod.LayerStream = FakeStream
families.FAMILIES["fake"] = families.Family(contract=7, module="fake_family")
sys.exit(worker.main())
