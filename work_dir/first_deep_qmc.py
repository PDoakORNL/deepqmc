import os
import deepqmc

import haiku as hk
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from deepqmc.app import instantiate_ansatz

from deepqmc.molecule import Molecule
from deepqmc.hamil import MolecularHamiltonian

mol = Molecule.from_name('He')
mol = Molecule( coords=[[0.0, 0.0, 0.0]],
                charges=[2],
                charge=0,
                spin = 0,
                unit='bohr')

H = MolecularHamiltonian(mol=mol)



deepqmc_dir = os.path.dirname(deepqmc.__file__)
config_dir = os.path.join(deepqmc_dir, 'conf/ansatz')

with initialize_config_dir(version_base=None, config_dir=config_dir):
    cfg = compose(config_name='default')

_ansatz = instantiate(cfg, _recursive_=True, _convert_='all')

ansatz = instantiate_ansatz(H, _ansatz)

from deepqmc.sampling import initialize_sampling, MetropolisSampler, DecorrSampler, combine_samplers
from functools import partial

elec_sampler = partial(combine_samplers, samplers=[DecorrSampler(length=20), MetropolisSampler])
sampler_factory = partial(initialize_sampling, elec_sampler=elec_sampler)

config_dir = os.path.join(deepqmc_dir, 'conf/task/opt')

with initialize_config_dir(version_base=None, config_dir=config_dir):
    cfg = compose(config_name='kfac')

kfac = instantiate(cfg, _recursive_=True, _convert_='all')

#train(H, ansatz, kfac, sampler_factory, steps=10000,
#electron_batch_size=2000, seed=42, workdir='runs/01')

from deepqmc.observable import SpinMonitor
observable_monitors = [SpinMonitor(period=1, save_samples=True)]
train(H, ansatz, kfac, sampler_factory, steps=10000, electron_batch_size=1000, seed=42, workdir='runs/02', observable_monitors=observable_monitors)
