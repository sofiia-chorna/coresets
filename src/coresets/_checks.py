# the last level needs 2 to the max_level points
def check_max_level(max_level: int, n_points: int) -> None:
    if 2**max_level > n_points:
        raise ValueError(
            f"max_level={max_level} needs {2**max_level} points, but there are only {n_points}"
        )
