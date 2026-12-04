"""Table status gate: live / shadow / unprofiled / avoid."""


def check_status(profile, allow_unprofiled=False, arm=False):
    st = (profile or {}).get("status")
    if st == "avoid":
        return False, "status avoid"
    if st == "unprofiled":
        if not allow_unprofiled:
            return False, "status unprofiled"
        if arm:
            return False, "status unprofiled"
        return True, "unprofiled"
    if st == "shadow":
        if arm:
            return False, "status shadow"
        return True, "shadow"
    if st == "live":
        return True, "ok"
    return False, f"status {st}"
