from collections.abc import Sequence
from math import isfinite


def modeled_federated_delay_seconds(
    clients: Sequence[tuple[int, float, float, int, float]],
    *,
    aggregation_cycles_per_bit: float,
    server_cycles_per_second: float,
) -> float:
    """Return seconds from the start of client training through server aggregation.

    Each client tuple contains (actual training-example presentations, cycles per
    presentation, compute cycles per second, uploaded bits, upload bits per second).
    Clients start together. Each uploads after training, and aggregation starts
    once all uploads finish.
    """
    if len(clients) == 0:
        raise ValueError("At least one participating client is required.")
    if not isfinite(server_cycles_per_second) or server_cycles_per_second <= 0:
        raise ValueError("The server compute rate must be finite and positive.")
    if not isfinite(aggregation_cycles_per_bit) or aggregation_cycles_per_bit < 0:
        raise ValueError("Aggregation cycles per bit must be finite and nonnegative.")

    slowest_client_seconds = 0.0
    total_uploaded_bits = 0
    for presentations, cycles_per_presentation, compute_rate, uploaded_bits, upload_rate in clients:
        if not all(isfinite(rate) and rate > 0 for rate in (compute_rate, upload_rate)):
            raise ValueError("Client compute and upload rates must be finite and positive.")
        if not all(isfinite(work) and work >= 0 for work in (presentations, cycles_per_presentation, uploaded_bits)):
            raise ValueError("Client work and uploaded bits must be finite and nonnegative.")
        train_seconds = cycles_per_presentation * presentations / compute_rate
        upload_seconds = uploaded_bits / upload_rate
        slowest_client_seconds = max(slowest_client_seconds, train_seconds + upload_seconds)
        total_uploaded_bits += uploaded_bits

    return slowest_client_seconds + aggregation_cycles_per_bit * total_uploaded_bits / server_cycles_per_second
