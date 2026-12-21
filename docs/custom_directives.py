# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

# This implementation is adapted from https://github.com/pytorch/audio/blob/fa44bdab1fe49bab58389e7b6a33061ffced9bc7/docs/source/custom_directives.py#L4
# which is released under BSD license

import hashlib
import html
import os
import tempfile
from pathlib import Path
from typing import List
from urllib.parse import quote, urlencode, urlparse

import requests
from docutils import nodes
from docutils.parsers.rst import Directive, directives
from docutils.parsers.rst.directives.images import Image
from sphinx.util.docutils import SphinxDirective

_THIS_DIR = Path(__file__).parent
_ALLOWED_SHIELD_HOSTS = frozenset({"img.shields.io"})
_DOWNLOAD_TIMEOUT_SECONDS = 15
_MAX_SHIELD_BYTES = 1024 * 1024

# Color palette from PyTorch Developer Day 2021 Presentation Template
YELLOW = "F9DB78"
GREEN = "70AD47"
BLUE = "00B0F0"
PINK = "FF71DA"
ORANGE = "FF8300"
TEAL = "00E5D1"
GRAY = "7F7F7F"


def _validate_safe_url(url: str, *, field_name: str, allow_relative: bool) -> str:
    """Allow only safe relative paths or HTTPS URLs (blocks javascript:/data:/http:)."""
    cleaned = url.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError(f"{field_name} must not contain control characters.")
    if "\\" in cleaned or cleaned.startswith("//"):
        raise ValueError(
            f"{field_name} must not contain backslashes or protocol-relative URLs."
        )

    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme == "https":
        if parsed.username is not None or parsed.password is not None:
            raise ValueError(f"{field_name} HTTPS URL must not contain credentials.")
        try:
            port = parsed.port
        except ValueError as exc:
            raise ValueError(
                f"{field_name} HTTPS URL contains an invalid port."
            ) from exc
        if port is not None and not (1 <= port <= 65535):
            raise ValueError(f"{field_name} HTTPS URL port out of range: {port}.")
        if not parsed.hostname:
            raise ValueError(f"{field_name} HTTPS URL must include a valid host.")
        return cleaned
    if allow_relative and scheme == "" and parsed.netloc == "":
        return cleaned
    raise ValueError(
        f"Unsafe URL scheme {parsed.scheme!r} for {field_name}; "
        f"only {'relative paths or ' if allow_relative else ''}HTTPS URLs are allowed."
    )


def _get_cache_path(key, ext):
    filename = f"{hashlib.sha256(key).hexdigest()}{ext}"
    cache_dir = _THIS_DIR / "gen_images"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / filename


def _download(url, path):
    validated_url = _validate_safe_url(url, field_name="url", allow_relative=False)
    hostname = (urlparse(validated_url).hostname or "").lower()
    if hostname not in _ALLOWED_SHIELD_HOSTS:
        raise ValueError(
            f"Host {hostname!r} is not in allowed shield hosts {sorted(_ALLOWED_SHIELD_HOSTS)}."
        )

    with requests.get(
        validated_url,
        timeout=_DOWNLOAD_TIMEOUT_SECONDS,
        stream=True,
        allow_redirects=False,
    ) as response:
        response.raise_for_status()
        if response.status_code != 200:
            raise ValueError(
                f"Expected HTTP 200 for shield download, got {response.status_code}."
            )
        content_type = (
            response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        )
        if content_type != "image/svg+xml":
            raise ValueError(
                f"Expected Content-Type 'image/svg+xml' for shield download, got {content_type!r}."
            )
        chunks = []
        total = 0
        for chunk in response.iter_content(chunk_size=8192):
            if not chunk:
                continue
            total += len(chunk)
            if total > _MAX_SHIELD_BYTES:
                raise ValueError(
                    f"Shield download exceeded maximum allowed size ({_MAX_SHIELD_BYTES} bytes)."
                )
            chunks.append(chunk)

    payload = b"".join(chunks)
    payload_lower = payload.lower()
    if (
        b"<svg" not in payload_lower
        or b"<script" in payload_lower
        or b"<!doctype html" in payload_lower
        or b"<html" in payload_lower
    ):
        raise ValueError("Shield download payload is not a safe SVG document.")

    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as tmp_file:
            tmp_file.write(payload)
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _fetch_image(url):
    path = _get_cache_path(url.encode("utf-8"), ext=".svg")
    if not path.exists():
        _download(url, path)
    return os.sep + str(path.relative_to(_THIS_DIR))


def _get_relpath(target, base):
    target = os.sep + target
    base = os.sep + base
    target_path, filename = os.path.split(target)
    rel_path = os.path.relpath(target_path, os.path.dirname(base))
    return os.path.normpath(os.path.join(rel_path, filename))


class BaseShield(Image, SphinxDirective):
    def run(self, params, alt, section) -> List[nodes.Node]:
        url = f"https://img.shields.io/static/v1?{urlencode(params, quote_via=quote)}"
        path = _fetch_image(url)
        self.arguments = [path]
        self.options["alt"] = alt
        if "class" not in self.options:
            self.options["class"] = []
        self.options["class"].append("shield-badge")
        target = _get_relpath("supported_features.html", self.env.docname)
        self.options["target"] = f"{target}#{section}"
        return super().run()


def _parse_devices(arg: str):
    devices = sorted(arg.strip().split())

    valid_values = {"CPU", "CUDA"}
    if any(val not in valid_values for val in devices):
        raise ValueError(
            f"One or more device values are not valid. The valid values are {valid_values}. Given value: '{arg}'"
        )
    return ", ".join(sorted(devices))


def _parse_properties(arg: str):
    properties = sorted(arg.strip().split())

    valid_values = {"Autograd", "TorchScript"}
    if any(val not in valid_values for val in properties):
        raise ValueError(
            "One or more property values are not valid. "
            f"The valid values are {valid_values}. "
            f"Given value: '{arg}'"
        )
    return ", ".join(sorted(properties))


class SupportedDevices(BaseShield):
    """List the supported devices"""

    required_arguments = 1
    final_argument_whitespace = True

    def run(self) -> List[nodes.Node]:
        devices = _parse_devices(self.arguments[0])
        alt = f"This feature supports the following devices: {devices}"
        params = {
            "label": "Devices",
            "message": devices,
            "labelColor": GRAY,
            "color": BLUE,
            "style": "flat-square",
        }
        return super().run(params, alt, "devices")


class SupportedProperties(BaseShield):
    """List the supported properties"""

    required_arguments = 1
    final_argument_whitespace = True

    def run(self) -> List[nodes.Node]:
        properties = _parse_properties(self.arguments[0])
        alt = f"This API supports the following properties: {properties}"
        params = {
            "label": "Properties",
            "message": properties,
            "labelColor": GRAY,
            "color": GREEN,
            "style": "flat-square",
        }
        return super().run(params, alt, "properties")


_CARDLIST_START_HTML = """\
<div id="tutorial-cards-container">
  <nav class="navbar navbar-expand-lg navbar-light tutorials-nav col-12">
    <div class="tutorial-tags-container">
      <div id="dropdown-filter-tags">
        <div class="tutorial-filter-menu">
          <div class="tutorial-filter filter-btn all-tag-selected" data-tag="all"></div>
        </div>
      </div>
    </div>
  </nav>

  <hr class="tutorials-hr">

  <div class="row">
    <div id="tutorial-cards">
      <div class="list">
"""

_CARD_HTML_TEMPLATE = """\
<div class="col-md-12 tutorials-card-container" data-tags="{tags}">
  <div class="card tutorials-card">
    <a href="{link}">
      <div class="card-body">
        <div class="card-title-container">
          <h4>{header}</h4>
        </div>
        <p class="card-summary">{card_description}</p>
        <div class="tutorials-image">{image}</div>
      </div>
    </a>
  </div>
</div>
"""

_CARDLIST_END_HTML = """\
      </div>
      <div class="pagination d-flex justify-content-center"></div>
    </div>
  </div>
</div>
"""


class CustomCardStart(Directive):
    def run(self):
        return [nodes.raw("", _CARDLIST_START_HTML, format="html")]


class CustomCardItem(Directive):
    option_spec = {
        "header": directives.unchanged,
        "image": directives.unchanged,
        "link": directives.unchanged,
        "card_description": directives.unchanged,
        "tags": directives.unchanged,
    }

    def run(self):
        for key in ["header", "card_description", "link"]:
            if key not in self.options:
                raise ValueError(f"Key: `{key}` is missing")

        header = html.escape(self.options["header"], quote=True)
        safe_link = _validate_safe_url(
            self.options["link"], field_name="link", allow_relative=True
        )
        link = html.escape(safe_link, quote=True)
        card_description = html.escape(self.options["card_description"], quote=True)
        tags = html.escape(self.options.get("tags", ""), quote=True)

        raw_image = self.options.get("image", "_static/img/thumbnails/default.png")
        safe_image = _validate_safe_url(
            raw_image, field_name="image", allow_relative=True
        )
        image = f'<img src="{html.escape(safe_image, quote=True)}">'

        card_html = _CARD_HTML_TEMPLATE.format(
            header=header,
            image=image,
            link=link,
            card_description=card_description,
            tags=tags,
        )
        return [nodes.raw("", card_html, format="html")]


class CustomCardEnd(Directive):
    def run(self):
        return [nodes.raw("", _CARDLIST_END_HTML, format="html")]
