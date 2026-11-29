
# ModelPilot Performance Monitoring

metrics = {
    "total_requests": 0,
    "successful_predictions": 0,
    "failed_predictions": 0,
    "total_latency": 0.0,
    "average_latency": 0.0
}


def record_request():
    metrics["total_requests"] += 1


def record_success(latency):
    metrics["successful_predictions"] += 1
    metrics["total_latency"] += latency

    metrics["average_latency"] = (
        metrics["total_latency"]
        / metrics["successful_predictions"]
    )


def record_failure():
    metrics["failed_predictions"] += 1


def get_metrics():
    return metrics.copy()
