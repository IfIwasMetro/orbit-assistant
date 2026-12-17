import platform

_orig_wmi_query = platform._wmi_query


def _safe_wmi_query(table: str, *args, **kwargs):
    try:
        res = _orig_wmi_query(table, *args, **kwargs)
    except Exception:
        res = ()

    if table == "Win32_OperatingSystem" and (not isinstance(res, tuple) or len(res) != 5):
        return ("10.0.26100", 1, "", 0, 0)
    return res


platform._wmi_query = _safe_wmi_query