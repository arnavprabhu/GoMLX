# SPDX-License-Identifier: Apache-2.0
"""CLI commands for managing model profiles, global templates, and API aliases."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

from tabulate import tabulate

from .cli_models import CLIError, CLIModelClient, _run_with_error_handling
from .model_profiles import (
    PROFILE_FIELDS_SET,
    InvalidProfileNameError,
    validate_profile_name,
)

_INT_RE = re.compile(r"^[+-]?\d+$")


def validate_cli_profile_name(name: str) -> str:
    """Validate a profile or template slug client-side, raising CLIError on failure."""
    try:
        validate_profile_name(name)
    except InvalidProfileNameError as exc:
        raise CLIError(str(exc), exit_code=2) from exc
    return name


def coerce_setting_value(raw: str) -> Any:
    """Coerce a CLI --set string value into bool, None, int, float, dict, list, or str."""
    stripped = raw.strip()
    lowered = stripped.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in ("null", "none"):
        return None
    if stripped and stripped[0] in ("{", "["):
        try:
            parsed = json.loads(stripped)
        except ValueError:
            return raw
        if isinstance(parsed, (dict, list)):
            return parsed
        return raw
    if _INT_RE.match(stripped):
        return int(stripped)
    try:
        as_float = float(stripped)
    except ValueError:
        return raw
    if math.isfinite(as_float):
        return as_float
    return raw


def parse_set_entries(entries: list[str] | None) -> dict[str, Any]:
    """Parse repeatable --set KEY=VALUE entries into a typed dict."""
    if not entries:
        return {}
    result: dict[str, Any] = {}
    for item in entries:
        if "=" not in item:
            raise CLIError(
                f"Invalid --set value {item!r}: expected KEY=VALUE.",
                exit_code=2,
            )
        key, _, raw_value = item.partition("=")
        key = key.strip()
        if not key:
            raise CLIError(
                f"Invalid --set value {item!r}: key cannot be empty.",
                exit_code=2,
            )
        result[key] = coerce_setting_value(raw_value)
    return result


def load_settings_file(path_str: str) -> dict[str, Any]:
    """Load a settings JSON object from disk."""
    path = Path(path_str).expanduser()
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CLIError(f"Failed to read settings file '{path_str}': {exc}") from exc
    try:
        payload = json.loads(raw_text)
    except ValueError as exc:
        raise CLIError(
            f"Invalid JSON in settings file '{path_str}': {exc}",
            exit_code=2,
        ) from exc
    if not isinstance(payload, dict):
        raise CLIError(
            f"Settings file '{path_str}' must contain a JSON object.",
            exit_code=2,
        )
    inner = payload.get("settings")
    if isinstance(inner, dict) and not (payload.keys() & PROFILE_FIELDS_SET):
        return dict(inner)
    return dict(payload)


def merge_profile_settings(
    from_file: str | None, set_entries: list[str] | None
) -> dict[str, Any] | None:
    """Combine --from-file and --set entries, with --set overriding file keys."""
    if from_file is None and not set_entries:
        return None
    merged: dict[str, Any] = {}
    if from_file is not None:
        merged.update(load_settings_file(from_file))
    if set_entries:
        merged.update(parse_set_entries(set_entries))
    return merged


def _format_setting_value(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, separators=(",", ":"))
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _print_settings_block(settings: dict[str, Any]) -> None:
    if not settings:
        print("Settings:       (none)")
        return
    print("Settings:")
    for key in sorted(settings):
        print(f"  {key} = {_format_setting_value(settings[key])}")


def _profile_api_identifier(model_id: str, profile: dict[str, Any]) -> str | None:
    profile_model_id = profile.get("model_id")
    if isinstance(profile_model_id, str) and profile_model_id:
        return profile_model_id
    api_name = profile.get("api_name") or profile.get("name")
    if isinstance(api_name, str) and api_name:
        return f"{model_id}:{api_name}"
    return None


def _build_common_update_payload(args) -> tuple[str, dict[str, Any]]:
    name = validate_cli_profile_name(args.name)
    new_name = getattr(args, "new_name", None)
    if new_name is not None:
        validate_cli_profile_name(new_name)
    settings = merge_profile_settings(
        getattr(args, "from_file", None), getattr(args, "set_values", None)
    )
    payload: dict[str, Any] = {}
    if new_name is not None:
        payload["new_name"] = new_name
    if getattr(args, "display_name", None) is not None:
        payload["display_name"] = args.display_name
    if getattr(args, "description", None) is not None:
        payload["description"] = args.description
    if settings is not None:
        payload["settings"] = settings
    return name, payload


def _profile_list(args, client: CLIModelClient) -> int:
    encoded_model = quote(args.model_id, safe="")
    _, data = client.request_json("GET", f"/admin/api/models/{encoded_model}/profiles")
    if getattr(args, "json", False):
        print(json.dumps(data, indent=2))
        return 0
    profiles = data.get("profiles") or []
    if not profiles:
        print(f"No profiles found for {args.model_id}.")
        return 0
    rows = []
    for p in profiles:
        exposed = (
            _profile_api_identifier(args.model_id, p) or "yes"
            if p.get("expose_as_model")
            else "-"
        )
        rows.append(
            [
                p.get("name", ""),
                p.get("display_name") or "-",
                p.get("api_name") or "-",
                exposed,
                len(p.get("settings") or {}),
            ]
        )
    print(
        tabulate(
            rows,
            headers=["NAME", "DISPLAY NAME", "API NAME", "EXPOSED", "FIELDS"],
            tablefmt="plain",
        )
    )
    return 0


def _profile_show(args, client: CLIModelClient) -> int:
    name = validate_cli_profile_name(args.name)
    encoded_model = quote(args.model_id, safe="")
    _, data = client.request_json("GET", f"/admin/api/models/{encoded_model}/profiles")
    profiles = data.get("profiles") or []
    match = next((p for p in profiles if p.get("name") == name), None)
    if match is None:
        raise CLIError(f"Profile '{name}' not found for model '{args.model_id}'.")
    if getattr(args, "json", False):
        print(json.dumps(match, indent=2))
        return 0
    print(f"Name:           {match.get('name', name)}")
    print(f"Display Name:   {match.get('display_name') or '-'}")
    print(f"API Name:       {match.get('api_name') or '-'}")
    if match.get("expose_as_model"):
        ident = _profile_api_identifier(args.model_id, match) or "yes"
        print(f"Exposed As:     {ident}")
    else:
        print("Exposed As:     -")
    if match.get("description"):
        print(f"Description:    {match['description']}")
    if match.get("source_template"):
        print(f"Source Template:{' '}{match['source_template']}")
    _print_settings_block(match.get("settings") or {})
    return 0


def _profile_create(args, client: CLIModelClient) -> int:
    name = validate_cli_profile_name(args.name)
    settings = merge_profile_settings(
        getattr(args, "from_file", None), getattr(args, "set_values", None)
    )
    payload: dict[str, Any] = {
        "name": name,
        "display_name": getattr(args, "display_name", None) or name,
        "settings": settings if settings is not None else {},
        "expose_as_model": bool(getattr(args, "expose_as_model", False)),
        "also_save_as_template": bool(getattr(args, "save_as_template", False)),
    }
    if getattr(args, "description", None) is not None:
        payload["description"] = args.description
    if getattr(args, "api_name", None) is not None:
        payload["api_name"] = args.api_name

    encoded_model = quote(args.model_id, safe="")
    _, data = client.request_json(
        "POST",
        f"/admin/api/models/{encoded_model}/profiles",
        json_body=payload,
    )
    if getattr(args, "json", False):
        print(json.dumps(data, indent=2))
        return 0
    profile = data.get("profile") or {}
    saved_name = profile.get("name") or name
    api_ident = _profile_api_identifier(args.model_id, profile)
    if profile.get("expose_as_model") and api_ident:
        print(
            f"Created profile '{saved_name}' for {args.model_id} "
            f"(exposed as {api_ident})."
        )
    elif profile.get("api_name"):
        print(
            f"Created profile '{saved_name}' for {args.model_id} "
            f"(api_name: {profile['api_name']})."
        )
    else:
        print(f"Created profile '{saved_name}' for {args.model_id}.")
    return 0


def _profile_update(args, client: CLIModelClient) -> int:
    name, payload = _build_common_update_payload(args)
    if getattr(args, "expose_as_model", None) is not None:
        payload["expose_as_model"] = args.expose_as_model
    if getattr(args, "api_name", None) is not None:
        payload["api_name"] = args.api_name
    if getattr(args, "save_as_template", False):
        payload["also_save_as_template"] = True

    if not payload:
        raise CLIError(
            "No update fields specified. Pass --set, --from-file, or metadata flags.",
            exit_code=2,
        )

    encoded_model = quote(args.model_id, safe="")
    encoded_name = quote(name, safe="")
    _, data = client.request_json(
        "PUT",
        f"/admin/api/models/{encoded_model}/profiles/{encoded_name}",
        json_body=payload,
    )
    if getattr(args, "json", False):
        print(json.dumps(data, indent=2))
        return 0
    profile = data.get("profile") or {}
    updated_name = profile.get("name") or payload.get("new_name") or name
    api_ident = _profile_api_identifier(args.model_id, profile)
    if profile.get("expose_as_model") and api_ident:
        print(
            f"Updated profile '{updated_name}' for {args.model_id} "
            f"(exposed as {api_ident})."
        )
    else:
        print(f"Updated profile '{updated_name}' for {args.model_id}.")
    return 0


def _profile_delete(args, client: CLIModelClient) -> int:
    name = validate_cli_profile_name(args.name)
    encoded_model = quote(args.model_id, safe="")
    encoded_name = quote(name, safe="")
    _, data = client.request_json(
        "DELETE",
        f"/admin/api/models/{encoded_model}/profiles/{encoded_name}",
    )
    if getattr(args, "json", False):
        print(json.dumps(data, indent=2))
        return 0
    print(f"Deleted profile '{name}' from {args.model_id}.")
    return 0


def _profile_apply(args, client: CLIModelClient) -> int:
    name = validate_cli_profile_name(args.name)
    encoded_model = quote(args.model_id, safe="")
    encoded_name = quote(name, safe="")
    _, data = client.request_json(
        "POST",
        f"/admin/api/models/{encoded_model}/profiles/{encoded_name}/apply",
    )
    if getattr(args, "json", False):
        print(json.dumps(data, indent=2))
        return 0
    print(f"Applied profile '{name}' to {args.model_id}.")
    return 0


def _profile_impl(args) -> int:
    action = getattr(args, "profile_action", None)
    # Validate local arguments before connecting to the server where applicable.
    if action in {"show", "create", "update", "delete", "apply"}:
        validate_cli_profile_name(args.name)
    if action == "update" and getattr(args, "new_name", None) is not None:
        validate_cli_profile_name(args.new_name)
    if action in {"create", "update"}:
        merge_profile_settings(
            getattr(args, "from_file", None), getattr(args, "set_values", None)
        )

    client = CLIModelClient.from_args(args)
    client.check_health()
    dispatch = {
        "list": _profile_list,
        "show": _profile_show,
        "create": _profile_create,
        "update": _profile_update,
        "delete": _profile_delete,
        "apply": _profile_apply,
    }
    handler = dispatch.get(action) if isinstance(action, str) else None
    if handler is None:
        raise CLIError(f"Unknown profile action: {action}", exit_code=2)
    return handler(args, client)


def profile_command(args) -> int:
    """Manage per-model profiles on the running oMLX server."""
    return _run_with_error_handling(_profile_impl, args)


def _template_list(args, client: CLIModelClient) -> int:
    _, data = client.request_json("GET", "/admin/api/profile-templates")
    if getattr(args, "json", False):
        print(json.dumps(data, indent=2))
        return 0
    templates = data.get("templates") or []
    if not templates:
        print("No global templates found.")
        return 0
    rows = [
        [
            t.get("name", ""),
            t.get("display_name") or "-",
            len(t.get("settings") or {}),
            t.get("description") or "-",
        ]
        for t in templates
    ]
    print(
        tabulate(
            rows,
            headers=["NAME", "DISPLAY NAME", "FIELDS", "DESCRIPTION"],
            tablefmt="plain",
        )
    )
    return 0


def _template_show(args, client: CLIModelClient) -> int:
    name = validate_cli_profile_name(args.name)
    _, data = client.request_json("GET", "/admin/api/profile-templates")
    templates = data.get("templates") or []
    match = next((t for t in templates if t.get("name") == name), None)
    if match is None:
        raise CLIError(f"Template '{name}' not found.")
    if getattr(args, "json", False):
        print(json.dumps(match, indent=2))
        return 0
    print(f"Name:           {match.get('name', name)}")
    print(f"Display Name:   {match.get('display_name') or '-'}")
    if match.get("description"):
        print(f"Description:    {match['description']}")
    _print_settings_block(match.get("settings") or {})
    return 0


def _template_create(args, client: CLIModelClient) -> int:
    name = validate_cli_profile_name(args.name)
    settings = merge_profile_settings(
        getattr(args, "from_file", None), getattr(args, "set_values", None)
    )
    payload: dict[str, Any] = {
        "name": name,
        "display_name": getattr(args, "display_name", None) or name,
        "settings": settings if settings is not None else {},
    }
    if getattr(args, "description", None) is not None:
        payload["description"] = args.description

    _, data = client.request_json(
        "POST",
        "/admin/api/profile-templates",
        json_body=payload,
    )
    if getattr(args, "json", False):
        print(json.dumps(data, indent=2))
        return 0
    template = data.get("template") or {}
    saved_name = template.get("name") or name
    print(f"Created template '{saved_name}'.")
    return 0


def _template_update(args, client: CLIModelClient) -> int:
    name, payload = _build_common_update_payload(args)
    if not payload:
        raise CLIError(
            "No update fields specified. Pass --set, --from-file, or metadata flags.",
            exit_code=2,
        )

    encoded_name = quote(name, safe="")
    _, data = client.request_json(
        "PUT",
        f"/admin/api/profile-templates/{encoded_name}",
        json_body=payload,
    )
    if getattr(args, "json", False):
        print(json.dumps(data, indent=2))
        return 0
    template = data.get("template") or {}
    updated_name = template.get("name") or payload.get("new_name") or name
    print(f"Updated template '{updated_name}'.")
    return 0


def _template_delete(args, client: CLIModelClient) -> int:
    name = validate_cli_profile_name(args.name)
    encoded_name = quote(name, safe="")
    _, data = client.request_json(
        "DELETE",
        f"/admin/api/profile-templates/{encoded_name}",
    )
    if getattr(args, "json", False):
        print(json.dumps(data, indent=2))
        return 0
    print(f"Deleted template '{name}'.")
    return 0


def _template_apply(args, client: CLIModelClient) -> int:
    name = validate_cli_profile_name(args.name)
    encoded_model = quote(args.model_id, safe="")
    encoded_name = quote(name, safe="")
    _, data = client.request_json(
        "POST",
        f"/admin/api/models/{encoded_model}/profile-templates/{encoded_name}/apply",
    )
    if getattr(args, "json", False):
        print(json.dumps(data, indent=2))
        return 0
    print(f"Applied template '{name}' to {args.model_id}.")
    return 0


def _template_impl(args) -> int:
    action = getattr(args, "template_action", None)
    if action in {"show", "create", "update", "delete", "apply"}:
        validate_cli_profile_name(args.name)
    if action == "update" and getattr(args, "new_name", None) is not None:
        validate_cli_profile_name(args.new_name)
    if action in {"create", "update"}:
        merge_profile_settings(
            getattr(args, "from_file", None), getattr(args, "set_values", None)
        )

    client = CLIModelClient.from_args(args)
    client.check_health()
    dispatch = {
        "list": _template_list,
        "show": _template_show,
        "create": _template_create,
        "update": _template_update,
        "delete": _template_delete,
        "apply": _template_apply,
    }
    handler = dispatch.get(action) if isinstance(action, str) else None
    if handler is None:
        raise CLIError(f"Unknown template action: {action}", exit_code=2)
    return handler(args, client)


def template_command(args) -> int:
    """Manage global profile templates on the running oMLX server."""
    return _run_with_error_handling(_template_impl, args)


def _alias_list(args, client: CLIModelClient) -> int:
    _, data = client.request_json("GET", "/admin/api/models")
    models = data.get("models") or []
    aliases: list[dict[str, str]] = []
    for model in models:
        if not isinstance(model, dict):
            continue
        settings = model.get("settings")
        alias = settings.get("model_alias") if isinstance(settings, dict) else None
        if isinstance(alias, str) and alias.strip():
            aliases.append(
                {
                    "alias": alias.strip(),
                    "model_id": str(model.get("id", "")),
                }
            )
    aliases.sort(key=lambda item: (item["alias"], item["model_id"]))
    if getattr(args, "json", False):
        print(json.dumps({"aliases": aliases}, indent=2))
        return 0
    if not aliases:
        print("No model aliases configured.")
        return 0
    rows = [[item["alias"], item["model_id"]] for item in aliases]
    print(tabulate(rows, headers=["ALIAS", "MODEL ID"], tablefmt="plain"))
    return 0


def _alias_set(args, client: CLIModelClient) -> int:
    alias = (args.alias or "").strip()
    if not alias:
        raise CLIError("Alias cannot be empty.", exit_code=2)
    encoded_model = quote(args.model_id, safe="")
    _, data = client.request_json(
        "PUT",
        f"/admin/api/models/{encoded_model}/settings",
        json_body={"model_alias": alias},
    )
    if getattr(args, "json", False):
        print(json.dumps(data, indent=2))
        return 0
    print(f"Set alias '{alias}' for {args.model_id}.")
    return 0


def _alias_unset(args, client: CLIModelClient) -> int:
    encoded_model = quote(args.model_id, safe="")
    _, data = client.request_json(
        "PUT",
        f"/admin/api/models/{encoded_model}/settings",
        json_body={"model_alias": None},
    )
    if getattr(args, "json", False):
        print(json.dumps(data, indent=2))
        return 0
    print(f"Cleared alias for {args.model_id}.")
    return 0


def _alias_impl(args) -> int:
    action = getattr(args, "alias_action", None)
    if action == "set" and not (args.alias or "").strip():
        raise CLIError("Alias cannot be empty.", exit_code=2)
    client = CLIModelClient.from_args(args)
    client.check_health()
    dispatch = {
        "list": _alias_list,
        "set": _alias_set,
        "unset": _alias_unset,
    }
    handler = dispatch.get(action) if isinstance(action, str) else None
    if handler is None:
        raise CLIError(f"Unknown alias action: {action}", exit_code=2)
    return handler(args, client)


def alias_command(args) -> int:
    """Manage model API aliases on the running oMLX server."""
    return _run_with_error_handling(_alias_impl, args)
