# SPDX-License-Identifier: Apache-2.0
"""Tests for omlx.utils.formatting module."""

import pytest

from omlx.utils.formatting import format_bytes


class TestFormatBytes:
    """Test cases for format_bytes function."""

    def test_format_gigabytes(self):
        """Test formatting values in GB range."""
        # Exact GB values
        assert format_bytes(1024**3) == "1.00 GB"
        assert format_bytes(2 * 1024**3) == "2.00 GB"
        assert format_bytes(16 * 1024**3) == "16.00 GB"

    def test_format_gigabytes_with_decimals(self):
        """Test formatting GB values with decimal places."""
        # 1.5 GB
        assert format_bytes(int(1.5 * 1024**3)) == "1.50 GB"
        # 2.75 GB
        assert format_bytes(int(2.75 * 1024**3)) == "2.75 GB"

    def test_format_megabytes(self):
        """Test formatting values in MB range."""
        # Exact MB values
        assert format_bytes(1024**2) == "1.00 MB"
        assert format_bytes(256 * 1024**2) == "256.00 MB"
        assert format_bytes(512 * 1024**2) == "512.00 MB"

    def test_format_megabytes_with_decimals(self):
        """Test formatting MB values with decimal places."""
        # 1.5 MB
        assert format_bytes(int(1.5 * 1024**2)) == "1.50 MB"
        # 100.25 MB
        assert format_bytes(int(100.25 * 1024**2)) == "100.25 MB"

    def test_format_kilobytes(self):
        """Test formatting values in KB range."""
        # Exact KB values
        assert format_bytes(1024) == "1.00 KB"
        assert format_bytes(512 * 1024) == "512.00 KB"

    def test_format_kilobytes_with_decimals(self):
        """Test formatting KB values with decimal places."""
        # 1.5 KB
        assert format_bytes(int(1.5 * 1024)) == "1.50 KB"

    def test_format_bytes_small(self):
        """Test formatting values in bytes range (< 1 KB)."""
        assert format_bytes(0) == "0 B"
        assert format_bytes(1) == "1 B"
        assert format_bytes(512) == "512 B"
        assert format_bytes(1023) == "1023 B"

    def test_boundary_values(self):
        """Test boundary values between units."""
        # Just under 1 KB
        assert format_bytes(1023) == "1023 B"
        # Exactly 1 KB
        assert format_bytes(1024) == "1.00 KB"

        # Just under 1 MB
        assert format_bytes(1024**2 - 1) == "1024.00 KB"
        # Exactly 1 MB
        assert format_bytes(1024**2) == "1.00 MB"

        # Just under 1 GB
        assert format_bytes(1024**3 - 1) == "1024.00 MB"
        # Exactly 1 GB
        assert format_bytes(1024**3) == "1.00 GB"

    def test_large_values(self):
        """Test very large values (TB+ range)."""
        # 1 TB in bytes - should still show as GB
        assert format_bytes(1024**4) == "1024.00 GB"
        # 2 TB
        assert format_bytes(2 * 1024**4) == "2048.00 GB"

    def test_realistic_memory_sizes(self):
        """Test realistic Apple Silicon memory sizes."""
        # Common Mac memory configurations
        assert format_bytes(8 * 1024**3) == "8.00 GB"   # M1 base
        assert format_bytes(16 * 1024**3) == "16.00 GB"  # M1 Pro
        assert format_bytes(32 * 1024**3) == "32.00 GB"  # M1 Max
        assert format_bytes(64 * 1024**3) == "64.00 GB"  # M1 Ultra
        assert format_bytes(128 * 1024**3) == "128.00 GB"  # M2 Ultra
        assert format_bytes(192 * 1024**3) == "192.00 GB"  # M4 Ultra max

    def test_one_decimal_profile(self):
        """Test 1-decimal profile used by quant_preflight and oq."""
        assert format_bytes(0, decimals=1) == "0 B"
        assert format_bytes(1023, decimals=1) == "1023 B"
        assert format_bytes(1024, decimals=1) == "1.0 KB"
        assert format_bytes(int(1.5 * 1024**2), decimals=1) == "1.5 MB"
        assert format_bytes(5 * 1024**3, decimals=1) == "5.0 GB"
        assert format_bytes(1024**4, decimals=1) == "1024.0 GB"

    def test_min_unit_kb_profile(self):
        """Test min_unit='KB' profile used by hf_uploader and hf_downloader."""
        assert format_bytes(0, decimals=1, min_unit="KB") == "0.0 KB"
        assert format_bytes(512, decimals=1, min_unit="KB") == "0.5 KB"
        assert format_bytes(512 * 1024, decimals=1, min_unit="KB") == "512.0 KB"
        assert format_bytes(100 * 1024**2, decimals=1, min_unit="KB") == "100.0 MB"
        assert format_bytes(5 * 1024**3, decimals=1, min_unit="KB") == "5.0 GB"

    def test_admin_routes_mixed_precision_profile(self):
        """Test TB-ceiling mixed-precision profile used by admin routes."""
        opts = {"max_unit": "TB", "unit_decimals": {"KB": 1, "MB": 1}}
        assert format_bytes(512, **opts) == "512 B"
        assert format_bytes(1024, **opts) == "1.0 KB"
        assert format_bytes(1024**2, **opts) == "1.0 MB"
        assert format_bytes(1024**3, **opts) == "1.00 GB"
        assert format_bytes(1024**4, **opts) == "1.00 TB"
        assert format_bytes(2 * 1024**5, **opts) == "2048.00 TB"

    def test_compact_pb_profile(self):
        """Test no-space PB-ceiling profile used by model_discovery and cli_models."""
        opts = {"max_unit": "PB", "space": False, "unit_decimals": {"B": 2}}
        assert format_bytes(0, **opts) == "0.00B"
        assert format_bytes(500, **opts) == "500.00B"
        assert format_bytes(1024, **opts) == "1.00KB"
        assert format_bytes(1024**2, **opts) == "1.00MB"
        assert format_bytes(1024**3, **opts) == "1.00GB"
        assert format_bytes(1024**4, **opts) == "1.00TB"
        assert format_bytes(1024**5, **opts) == "1.00PB"
        assert format_bytes(-2048, **opts) == "-2.00KB"

    def test_invalid_unit_bounds_raise(self):
        """Test invalid or inverted min_unit/max_unit values raise ValueError."""
        with pytest.raises(ValueError):
            format_bytes(1024, min_unit="GB", max_unit="MB")
        with pytest.raises(ValueError):
            format_bytes(1024, min_unit="XB")
        with pytest.raises(ValueError):
            format_bytes(1024, max_unit="XB")

    def test_public_reexports_share_canonical_function(self):
        """Verify omlx.utils and omlx.utils.hardware re-export format_bytes."""
        from omlx.utils import format_bytes as utils_format_bytes
        from omlx.utils.hardware import format_bytes as hardware_format_bytes

        assert utils_format_bytes is format_bytes
        assert hardware_format_bytes is format_bytes

    def test_formatting_import_does_not_eagerly_import_hardware_or_mlx(self):
        """Verify importing omlx.utils.formatting stays free of mlx and hardware."""
        import subprocess
        import sys

        code = (
            "import sys; "
            "from omlx.utils.formatting import format_bytes; "
            "assert format_bytes(1024) == '1.00 KB'; "
            "assert 'mlx' not in sys.modules; "
            "assert 'mlx.core' not in sys.modules; "
            "assert 'omlx.utils.hardware' not in sys.modules; "
            "from omlx.utils import DEFAULT_MEMORY_BYTES, HardwareInfo; "
            "assert DEFAULT_MEMORY_BYTES > 0; "
            "assert HardwareInfo is not None; "
            "assert 'omlx.utils.hardware' in sys.modules"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 0, result.stderr
