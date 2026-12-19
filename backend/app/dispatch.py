"""
Queue routing for the distributed cluster.

Two Celery queues:
  * ``celery`` (Celery's default) - everything that CPU workers can do: SGBM reconstruction, meshing, deviations.
  * ``gpu``                       - jobs that ask for the RAFT-Stereo matcher.

A worker chooses what it serves with ``-Q``:
  CPU worker      : -Q celery
  GPU worker      : -Q celery,gpu   (serves everything; the Kaggle setup uses this)
  GPU-only worker : -Q gpu

Why: the master on a small free host has no PyTorch. Without routing, a RAFT job could be picked up by a CPU
worker that cannot run it and would simply fail.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

QUEUE_DEFAULT = "celery"
QUEUE_GPU = "gpu"


def queue_for_options(options: Optional[Dict[str, Any]]) -> str:
    """Queue a job belongs to, from its stored PipelineOptions dict (None/legacy => default queue)."""
    if options and options.get("matcher") == "raft":
        return QUEUE_GPU
    return QUEUE_DEFAULT


def publish_inspection(inspection_id: str, lease_token: int, options: Optional[Dict[str, Any]]) -> str:
    """Enqueue the coordinator task on the right queue. Returns the queue name used."""
    from .tasks import run_inspection_task

    queue = queue_for_options(options)
    if queue == QUEUE_DEFAULT:
        # .delay() already targets Celery's default queue; keeping it means existing behaviour (and every
        # test that intercepts .delay) is unchanged for all non-RAFT jobs.
        run_inspection_task.delay(inspection_id, lease_token)
    else:
        run_inspection_task.apply_async(args=(inspection_id, lease_token), queue=queue)
    return queue
