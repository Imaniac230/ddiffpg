from pathlib import Path

from ddiffpg.utils.common import list_class_names
from ddiffpg import force_pip_installed_matplotlib

force_pip_installed_matplotlib()

cur_path = Path(__file__).resolve().parent
alg_name_to_path = list_class_names(cur_path)
