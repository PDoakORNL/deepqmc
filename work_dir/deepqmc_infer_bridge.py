import os
# it is not an accident that deepqmc is imported before jax, there is
# an initialization issue here, leave this alone and don't reorder it
import deepqmc
import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
from pathlib import Path
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from deepqmc.app import instantiate_ansatz
from deepqmc.molecule import Molecule
from deepqmc.hamil import MolecularHamiltonian
from deepqmc.log import CheckpointStore
from deepqmc.types import PhysicalConfiguration
from deepqmc.physics import laplacian

class DeepQMCInferBridge:
    def __init__(self, model_path):
        # 1. Setup Molecule and Hamiltonian
        self.mol = Molecule(coords=[[0.0, 0.0, 0.0]], charges=[2], charge=0, spin=0, unit='bohr')
        self.H = MolecularHamiltonian(mol=self.mol)

        # 2. Setup Ansatz
        deepqmc_dir = os.path.dirname(deepqmc.__file__)
        config_dir = os.path.join(deepqmc_dir, 'conf/ansatz')
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            cfg = compose(config_name='default')

        _ansatz = instantiate(cfg, _recursive_=True, _convert_='all')
        self.ansatz = instantiate_ansatz(self.H, _ansatz)

        # 3. Load Weights
        step, train_state = CheckpointStore.load(Path(model_path))
        params = train_state.params

        def drop_first_two_dims(x):
            if hasattr(x, 'ndim') and x.ndim >= 2:
                return x[0, 0]
            return x

        self.params = jax.tree_util.tree_map(drop_first_two_dims, params)

    def _get_phys_conf(self, nuclear_coords, electron_coords, mol_idx, batch_size):
        # nuclear_coords: list/array [3]
        # electron_coords: list/array [batch * n_elec * 3]
        R = jnp.tile(jnp.array(nuclear_coords), (batch_size, 1, 1))
        r = jnp.array(electron_coords).reshape(batch_size, -1, 3)
        return PhysicalConfiguration(
            R=R,
            r=r,
            mol_idx=jnp.full((batch_size,), mol_idx)
        )

    def evaluate_many(self, nuclear_coords, electron_coords, mol_idx, batch_size, n_elec):
        phys_conf = self._get_phys_conf(nuclear_coords, electron_coords, mol_idx, batch_size)
        psi = jax.vmap(lambda pc: self.ansatz.apply(self.params, pc))(phys_conf)
        res = psi.sign * jnp.exp(psi.log)
        return jnp.array(res).tolist()

    def gradient_many(self, nuclear_coords, electron_coords, mol_idx, batch_size, n_elec):
        electron_coords_arr = jnp.array(electron_coords).reshape(batch_size, n_elec, 3)

        def single_grad(r_single):
            phys_conf = PhysicalConfiguration(
                R=jnp.array(nuclear_coords),
                r=r_single,
                mol_idx=jnp.array([mol_idx])
            )
            def log_psi_fn(r_flat):
                return self.ansatz.apply(self.params, jdc.replace(phys_conf, r=r_flat.reshape(-1, 3))).log
            _, quantum_force = laplacian(log_psi_fn)(r_single.flatten())
            return -quantum_force

        grad_log_psi_batch = jax.vmap(single_grad)(electron_coords_arr)
        psi_vals = self.evaluate_many(nuclear_coords, electron_coords, mol_idx, batch_size, n_elec)
        psi_vals = jnp.array(psi_vals)

        res = psi_vals[:, None, None] * grad_log_psi_batch
        return jnp.array(res).flatten().tolist()

    def laplacian_many(self, nuclear_coords, electron_coords, mol_idx, batch_size, n_elec):
        electron_coords_arr = jnp.array(electron_coords).reshape(batch_size, n_elec, 3)

        def single_lap(r_single):
            phys_conf = PhysicalConfiguration(
                R=jnp.array(nuclear_coords),
                r=r_single,
                mol_idx=jnp.array([mol_idx])
            )
            def log_psi_fn(r_flat):
                return self.ansatz.apply(self.params, jdc.replace(phys_conf, r=r_flat.reshape(-1, 3))).log
            lap_log_psi, quantum_force = laplacian(log_psi_fn)(r_single.flatten())
            return lap_log_psi + jnp.sum(quantum_force**2)

        lap_sum_batch = jax.vmap(single_lap)(electron_coords_arr)
        psi_vals = jnp.array(self.evaluate_many(nuclear_coords, electron_coords, mol_idx, batch_size, n_elec))
        res = psi_vals * lap_sum_batch
        return jnp.array(res).tolist()
