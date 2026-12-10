"""MkDocs hook: put the package version from pyproject.toml into the site footer."""
import re
from pathlib import Path


def on_config(config, **kwargs):
    text = (Path(config['config_file_path']).parent/'pyproject.toml').read_text()
    version = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M).group(1)
    config['copyright'] = (f'HelioLinC3D_GPU <a href="{config["site_url"] or ""}changelog/">v{version}</a>'
                           f' · <a href="{config["site_url"] or ""}references/">How to cite</a>')
    config.setdefault('extra', {})['version_string'] = version
    return config
