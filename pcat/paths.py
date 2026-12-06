"""Repository-local runtime paths for PCAT."""

from pathlib import Path

from tdpy.paths import RepositoryPaths


PATH_ENV_VAR = "PCAT_PATH"
_REPOSITORY_PATHS = RepositoryPaths(PATH_ENV_VAR)

get_repository_path = _REPOSITORY_PATHS.get_repository_path
get_data_path = _REPOSITORY_PATHS.get_data_path
get_visuals_path = _REPOSITORY_PATHS.get_visuals_path


def prefix_visual_filename(path, prefix="pcat"):
	"""Return a visual output path whose basename starts with ``prefix_``."""
	return_string = isinstance(path, str)
	path = Path(path)
	if not path.name.startswith(f"{prefix}_"):
		path = path.with_name(f"{prefix}_{path.name}")
	return str(path) if return_string else path