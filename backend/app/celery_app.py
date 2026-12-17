"""
Celery Application Configuration for SURFACE.

Authoritative specification: SURFACE_Master_Prompt.md Section 4.2.
Configures broker and backend from REDIS_URL with late acknowledgments,
pre-fetch tuning, task timeouts, and JSON serialization.
"""

from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

from celery import Celery
from . import settings


def with_tls_defaults(url: str) -> str:
    """
    Managed Redis hosts (Redis Cloud, Upstash, Aiven...) use ``rediss://`` (TLS). Celery refuses such a URL
    unless ``ssl_cert_reqs`` is present, so default it to full certificate verification.
    Append ``?ssl_cert_reqs=none`` yourself only for self-signed certificates.
    """
    parts = urlsplit(url)
    if parts.scheme != "rediss":
        return url
    query = parse_qs(parts.query)
    if "ssl_cert_reqs" not in query:
        query["ssl_cert_reqs"] = ["required"]
    return urlunsplit(parts._replace(query=urlencode({k: v[0] for k, v in query.items()})))


_REDIS_URL = with_tls_defaults(settings.get_redis_url())

# Instantiate Celery app
celery_app = Celery(
    "surface",
    broker=_REDIS_URL,
    backend=_REDIS_URL,
    include=["app.tasks"],
)

# Apply authoritative production configurations
celery_app.conf.update(
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    # Keepalives matter for remote brokers: free hosts drop idle TCP connections.
    broker_transport_options={"visibility_timeout": 900, "socket_keepalive": True, "health_check_interval": 25},
    broker_connection_retry_on_startup=True,
    task_time_limit=600,
    task_soft_time_limit=540,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    result_accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
)
