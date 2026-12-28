import os
import shutil
from pathlib import Path


def resolve_helper(environment_name: str, executable_name: str, repository_path: Path) -> Path:
    configured = os.environ.get(environment_name)
    if configured:
        return Path(configured)
    if repository_path.is_file():
        return repository_path
    installed = shutil.which(executable_name)
    return Path(installed) if installed else repository_path
