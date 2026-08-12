"""Verified TLS context using Certifi plus the Windows trusted root store."""
from __future__ import annotations

import ssl

import certifi


def create_verified_ssl_context() -> ssl.SSLContext:
    context = ssl.create_default_context(cafile=certifi.where())
    enum_certificates = getattr(ssl, "enum_certificates", None)
    if enum_certificates is not None:
        for certificate, encoding, _trust in enum_certificates("ROOT"):
            if encoding == "x509_asn":
                context.load_verify_locations(cadata=ssl.DER_cert_to_PEM_cert(certificate))
    # Python 3.13 enables OpenSSL's strict RFC checks. Some certificates in the
    # Windows trusted-root store predate the requirement that Basic Constraints
    # be marked critical. Keep chain and hostname verification mandatory while
    # allowing those OS-trusted roots.
    strict_flag = getattr(ssl, "VERIFY_X509_STRICT", 0)
    if strict_flag:
        context.verify_flags &= ~strict_flag
    return context
