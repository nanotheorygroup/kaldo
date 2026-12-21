import numpy as np
import os
import warnings
import h5py
from kaldo.storable import FOLDER_NAME, resolve_hdf5_location
from kaldo.helpers.logger import get_logger
logging = get_logger()


class Observable:
    def __init__(self, folder: str = FOLDER_NAME, *args, **kwargs):
        if args or kwargs:
            unknown = []
            if args:
                noun = "argument" if len(args) == 1 else "arguments"
                unknown.append(f"{len(args)} positional {noun}")
            if kwargs:
                unknown.append(f"keyword arguments {sorted(kwargs)}")
            warnings.warn(
                f"{type(self).__name__} ignores unknown {' and '.join(unknown)}; "
                "passing them will raise TypeError in a future release.",
                FutureWarning,
                stacklevel=2,
            )
        self.folder = folder

    @classmethod
    def load(cls, *kargs, **kwargs):
        pass

    def save(self, property_name: str | None = None, format: str = 'numpy'):
        folder = self.folder
        loaded_attr = self.value
        if property_name is None:
            property_name = str(self)
        name = os.path.join(folder, property_name)

        match format:
            case 'numpy':
                os.makedirs(folder, exist_ok=True)
                np.save(name + '.npy', loaded_attr)
                logging.info(name + ' stored')

            case 'hdf5':
                hdf5_file, dataset_key = resolve_hdf5_location(property_name, folder)
                parent_dir = os.path.dirname(hdf5_file)
                if parent_dir:
                    os.makedirs(parent_dir, exist_ok=True)
                with h5py.File(hdf5_file, 'a') as storage:
                    if dataset_key not in storage:
                        storage.create_dataset(dataset_key, data=loaded_attr, chunks=True, compression='gzip',
                                               compression_opts=9)
                logging.info(hdf5_file + ':' + dataset_key + ' stored')

            case 'formatted':
                # loaded_attr = np.nan_to_num(loaded_attr)
                os.makedirs(folder, exist_ok=True)
                np.savetxt(name + '.dat', loaded_attr, fmt="%.18e", header=str(loaded_attr.shape))

            case 'memory':
                logging.warning('Property ' + str(property_name) + ' will be lost when calculation is over.')

            case _:
                raise ValueError('Storing format' + format + ' not implemented')
