"""Keep background tasks reachable until done; callers own errors and shutdown."""


def track_task(task, owned) -> None:
    """Register immediately and remove on completion, without retrieving the result.

    Task creation, additional callbacks and cancellation stay with the caller.
    Accept futures too, so an ensure_future caller keeps its existing semantics.
    """
    owned.add(task)
    task.add_done_callback(owned.discard)
