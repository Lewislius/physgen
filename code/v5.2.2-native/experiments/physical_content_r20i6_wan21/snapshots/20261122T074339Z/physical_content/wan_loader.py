"""Select the configured official Wan2.1 operators before any model imports."""
from .wan21_runtime import install_wan21_namespace

def ensure_wan_namespace(cfg):
    return install_wan21_namespace(cfg["paths"]["wan_code"])
