"""The ``/docs`` page: the service's API description, shown with Swagger UI.

FastAPI can serve such a page itself, but it loads the newest 5.x release of Swagger
UI and cannot give the browser a checksum for it. This page names one exact release,
and the browser refuses a file that does not match its checksum.

The page needs two files from outside, which the policy of every other page
blocks, so it comes with a policy of its own. Page and policy are built from the
same constants, so a file the page loads is always one the policy allows.
"""

from __future__ import annotations

import base64
import hashlib

__all__ = ["DOCS_CONTENT_SECURITY_POLICY", "docs_page"]

#: To move to another release, change the version and both checksums. The
#: development guide shows how to compute them.
_SWAGGER_UI_VERSION = "5.36.0"
_SWAGGER_UI_URL = f"https://cdn.jsdelivr.net/npm/swagger-ui-dist@{_SWAGGER_UI_VERSION}"

_SCRIPT_URL = f"{_SWAGGER_UI_URL}/swagger-ui-bundle.js"
_SCRIPT_CHECKSUM = "sha384-fUpRgC19yPykTqzdrUbdAg8NTiu16NEKf9U12J+IJWCg8/1mEI8f2+PEIz60Wyd+"

_STYLE_URL = f"{_SWAGGER_UI_URL}/swagger-ui.css"
_STYLE_CHECKSUM = "sha384-z/AtSaOHGn5MJ5auAHXUypohywlIWLBZo1jeGmhdpVIbCnFhxAH92cwdV41oyINc"

#: The address of the description is relative, so it stays right behind a path
#: prefix. ``validatorUrl: null`` turns off a badge that would send the service's
#: address to validator.swagger.io.
_START_SCRIPT = """
SwaggerUIBundle({
  url: "openapi.json",
  dom_id: "#swagger-ui",
  deepLinking: true,
  validatorUrl: null,
});
"""

#: Swagger UI replaces the text inside ``#swagger-ui`` once it has started.
_PAGE = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>tulip API</title>
<link rel="icon" href="data:,">
<link rel="stylesheet" href="{_STYLE_URL}" integrity="{_STYLE_CHECKSUM}" crossorigin="anonymous">
</head>
<body>
<div id="swagger-ui">
<p>This page loads Swagger UI from cdn.jsdelivr.net, so it needs JavaScript and internet access.
The API description itself is at <a href="openapi.json">openapi.json</a>.</p>
</div>
<script src="{_SCRIPT_URL}" integrity="{_SCRIPT_CHECKSUM}" crossorigin="anonymous"></script>
<script>{_START_SCRIPT}</script>
</body>
</html>
"""


def _source_hash(script: str) -> str:
    """Return the policy source that allows exactly this inline script."""
    digest = hashlib.sha256(script.encode("utf-8")).digest()
    return f"'sha256-{base64.b64encode(digest).decode('ascii')}'"


#: The ``Content-Security-Policy`` for the page. Swagger UI sets inline styles, so
#: those stay allowed. ``connect-src`` covers the description and "Try it out".
DOCS_CONTENT_SECURITY_POLICY = "; ".join(
    (
        "default-src 'none'",
        f"script-src {_SCRIPT_URL} {_source_hash(_START_SCRIPT)}",
        f"style-src {_STYLE_URL} 'unsafe-inline'",
        "img-src 'self' data:",
        "connect-src 'self'",
        "base-uri 'none'",
        "form-action 'self'",
    )
)


def docs_page() -> str:
    """Return the complete HTML of the ``/docs`` page."""
    return _PAGE
