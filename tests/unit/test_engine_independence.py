"""Shared algorithms load without either engine installed."""

import subprocess
import sys


def test_shared_modules_do_not_import_engine_adapters():
    subprocess.run([sys.executable, "-c", """
import importlib
import importlib.abc
import pkgutil
import sys
import torch

class NoEngines(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        for prefix in ('sglang', 'dynamo', 'nebula.integrations'):
            if fullname == prefix or fullname.startswith(prefix + '.'):
                raise AssertionError('Shared module imported ' + fullname)

sys.meta_path.insert(0, NoEngines())
for name in ('nebula.algorithms',):
    package = importlib.import_module(name)
    for module in pkgutil.walk_packages(package.__path__, name + '.'):
        importlib.import_module(module.name)

from nebula.algorithms import get_algorithm
assert callable(get_algorithm('a3').select)
"""], check=True)
