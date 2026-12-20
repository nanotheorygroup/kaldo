import numpy as np
import os
import h5py
from typing import Any, Callable, Optional, Union
from kaldo.helpers.logger import get_logger
logging = get_logger()


LAZY_PREFIX = '_lazy__'
FOLDER_NAME = 'data'


def frequency_filter_components(owner):
    """Return clean path segments for non-default ``min_frequency`` / ``max_frequency`` bounds."""
    parts = []
    if hasattr(owner, "min_frequency"):
        min_freq = owner.min_frequency
        if min_freq is None:
            parts.append("fmin_none")
        elif float(min_freq) != 0.0:
            parts.append("fmin_" + repr(float(min_freq)))
    if hasattr(owner, "max_frequency") and owner.max_frequency is not None:
        parts.append("fmax_" + repr(float(owner.max_frequency)))
    return parts


def pbc_components(owner):
    """Return a clean path segment when periodic boundary conditions are non-default (not all True)."""
    second = getattr(getattr(owner, "forceconstants", None), "second", None)
    if second is None:
        second = getattr(owner, "second", None)
    atoms = getattr(second, "atoms", None)
    if atoms is None:
        atoms = getattr(owner, "atoms", None)
    pbc = getattr(atoms, "pbc", None)
    if pbc is None:
        return []
    pbc_flags = tuple(bool(p) for p in pbc)
    if len(pbc_flags) == 3 and not all(pbc_flags):
        return ["pbc_" + "".join("1" if p else "0" for p in pbc_flags)]
    return []


def _hdf5_file_for_base(base_path):
    """Return a bijective ``.hdf5`` file path corresponding to ``base_path``.

    Relative or absolute directory names map to ``<base_path>.hdf5``.
    Dot and parent references (``.``, ``..``, ``../..``) resolve to their
    canonical absolute directory path plus ``.hdf5`` so distinct folders never
    collide. Filesystem roots (such as ``/`` or ``C:\\``) have no sibling path
    and raise :class:`ValueError`.
    """
    norm_base = os.path.normpath(base_path)
    if os.path.basename(norm_base) in ('', '.', '..'):
        abs_base = os.path.abspath(norm_base)
        if os.path.dirname(abs_base) == abs_base:
            raise ValueError(
                f"Cannot resolve an HDF5 file path for filesystem root folder {base_path!r}; "
                "specify a subdirectory."
            )
        return abs_base + '.hdf5'
    return norm_base + '.hdf5'


def resolve_hdf5_location(property_name, folder, base_folder=None):
    """Resolve ``(hdf5_filename, dataset_key)`` from a target and optional base folder."""
    raw_folder = str(folder)
    norm_folder = os.path.normpath(raw_folder)
    if base_folder:
        raw_base = str(base_folder)
        norm_base = os.path.normpath(raw_base)
        contained = False
        if norm_base == '.':
            # Treat paths anchored at base_folder (including equivalent CWD
            # spellings like '.' or 'kaldo/..') as belonging to this base folder,
            # while keeping unrelated relative destinations like 'other/2_2_2'
            # in their own HDF5 file.
            raw_base_stripped = raw_base.rstrip('/' + os.sep) or '.'
            contained = (
                norm_folder == '.'
                or raw_folder == raw_base_stripped
                or raw_folder.startswith(raw_base_stripped + '/')
                or raw_folder.startswith(raw_base_stripped + os.sep)
                or raw_folder.startswith('./')
                or raw_folder.startswith('.' + os.sep)
            )
        else:
            try:
                abs_base = os.path.abspath(norm_base)
                abs_folder = os.path.abspath(norm_folder)
                contained = os.path.commonpath([abs_base, abs_folder]) == abs_base
            except ValueError:
                contained = False
        if contained:
            hdf5_file = _hdf5_file_for_base(norm_base)
            rel = os.path.relpath(os.path.abspath(norm_folder), os.path.abspath(norm_base))
            dataset_key = property_name if rel == '.' else rel.replace(os.sep, '/') + '/' + property_name
            return hdf5_file, dataset_key
    return _hdf5_file_for_base(norm_folder), property_name


class Storable:
    """
    Mixin class that provides storage functionality to classes using lazy_property.
    Classes should inherit from this and define their own _store_formats.
    """
    
    def _load_property(self, property_name, folder, format='formatted'):
        """
        Load a property from storage. Override this method in subclasses for 
        property-specific loading behavior.
        
        Parameters
        ----------
        property_name : str
            Name of the property to load
        folder : str
            Folder path where the property is stored
        format : str
            Storage format ('numpy', 'hdf5', 'formatted', 'memory')
            
        Returns
        -------
        loaded_data : any
            The loaded property data
        """
        name = folder + '/' + property_name
        
        if format == 'numpy':
            return np.load(name + '.npy', allow_pickle=False)
            
        elif format == 'hdf5':
            hdf5_file, dataset_key = self._get_hdf5_location(property_name, folder)
            with h5py.File(hdf5_file, 'r') as storage:
                loaded = storage[dataset_key]
                return loaded[()]
                
        elif format == 'formatted':
            return self._load_formatted_property(property_name, name)
            
        elif format == 'memory':
            if hasattr(self, LAZY_PREFIX + property_name):
                logging.info('Loading from memory ' + str(property_name) + ' property.')
                return getattr(self, LAZY_PREFIX + property_name)
            else:
                logging.info(str(property_name) + ' not found.')
                raise KeyError('Property not found')
        else:
            raise ValueError(f'Storage format {format} not implemented')
    
    @staticmethod
    def _read_formatted_file(filename):
        """Read a single .dat file, returning (data, shape) with dtype inferred from header."""
        with open(filename, 'r') as f:
            header = f.readline().strip()
        dtype = complex if 'complex' in header.lower() else float
        data = np.loadtxt(filename, skiprows=1, dtype=dtype)
        shape = None
        if '(' in header and ')' in header:
            shape_str = header[header.find('(') + 1:header.find(')')]
            try:
                shape = tuple(int(x.strip()) for x in shape_str.split(',') if x.strip())
            except ValueError:
                pass
        return data, shape

    def _load_formatted_property(self, property_name, name):
        """Load a property from formatted .dat files.

        Handles both single files and split files (3D arrays with spatial
        last dimension stored as name_0.dat, name_1.dat, name_2.dat).
        Restores original array shape from the header written by _save_formatted_property.
        """
        # Split files (3D array with last dim = 3)
        if os.path.exists(name + '_0.dat'):
            slices = [self._read_formatted_file(f'{name}_{a}.dat') for a in range(3)]
            data = np.array([s[0] for s in slices])
            shape = slices[0][1]
            if shape is not None and np.prod(shape) == data[0].size:
                return np.stack([d.reshape(shape) for d in data], axis=-1)
            return np.moveaxis(data, 0, -1)

        # Single file
        data, shape = self._read_formatted_file(name + '.dat')
        if shape is not None and np.prod(shape) == data.size:
            data = data.reshape(shape)
        return data
    
    def _save_property(self, property_name, folder, data, format='formatted'):
        """
        Save a property to storage. Override this method in subclasses for 
        property-specific saving behavior.
        
        Parameters
        ----------
        property_name : str
            Name of the property to save
        folder : str
            Folder path where to save the property
        data : any
            The property data to save
        format : str
            Storage format ('numpy', 'hdf5', 'formatted', 'memory')
        """
        name = folder + '/' + property_name
        
        if format == 'numpy':
            os.makedirs(folder, exist_ok=True)
            np.save(name + '.npy', data)
            logging.info(name + ' stored')
            
        elif format == 'hdf5':
            hdf5_file, dataset_key = self._get_hdf5_location(property_name, folder)
            parent_dir = os.path.dirname(hdf5_file)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            with h5py.File(hdf5_file, 'a') as storage:
                if dataset_key not in storage:
                    storage.create_dataset(dataset_key, data=data, chunks=True, compression='gzip', compression_opts=9)
            logging.info(hdf5_file + ':' + dataset_key + ' stored')
            
        elif format == 'formatted':
            os.makedirs(folder, exist_ok=True)
            self._save_formatted_property(property_name, name, data)
            
        elif format == 'memory':
            logging.warning('Property ' + str(property_name) + ' will be lost when calculation is over.')
        else:
            raise ValueError(f'Storage format {format} not implemented')
    
    def _save_formatted_property(self, property_name, name, data):
        """
        Save a property to formatted files. Handles multi-dimensional arrays
        by splitting along the last dimension when it equals 3 (spatial coords).

        Parameters
        ----------
        property_name : str
            Name of the property
        name : str
            Full file path without extension
        data : any
            The property data to save
        """
        fmt = '%.18e'

        # Handle 3D+ arrays with last dimension = 3 (spatial coordinates)
        if data.ndim >= 3 and data.shape[-1] == 3:
            for alpha in range(3):
                slice_data = data[..., alpha]
                # Flatten if still > 2D after slicing
                if slice_data.ndim > 2:
                    slice_data = slice_data.reshape(-1, slice_data.shape[-1]) if slice_data.ndim > 1 else slice_data.flatten()
                np.savetxt(name + '_' + str(alpha) + '.dat', slice_data, fmt=fmt,
                          header=str(data[..., 0].shape))
        elif data.ndim > 2:
            # Generic fallback: flatten to 2D, store original shape in header
            flat_data = data.reshape(-1, data.shape[-1]) if data.shape[-1] > 1 else data.flatten()
            np.savetxt(name + '.dat', flat_data, fmt=fmt, header=str(data.shape))
        elif np.iscomplexobj(data):
            # Complex arrays (e.g. diffusivity) need numpy's default (real+imagj)
            # format; a float format cannot represent them. The 'complex' header
            # tag tells _read_formatted_file to load them back as complex.
            np.savetxt(name + '.dat', data, header='complex ' + str(data.shape))
        else:
            # Default: 1D or 2D array
            np.savetxt(name + '.dat', data, fmt=fmt, header=str(data.shape))
    
    def get_folder_from_label(self, label='', base_folder=None):
        """
        Generate folder path from label template and instance attributes.
        """
        if base_folder is None:
            if hasattr(self, 'folder') and self.folder:
                base_folder = self.folder
            else:
                base_folder = FOLDER_NAME
        
        # Add k-point or q-point structure
        base_folder = self._add_grid_components(base_folder)
        
        # Add label-specific components
        if label != '':
            components = self._get_folder_path_components(label)
            for component in components:
                if component:  # Only add non-empty components
                    base_folder += '/' + component
        
        return base_folder
    
    def _get_hdf5_location(self, property_name, folder):
        """Resolve ``(hdf5_filename, dataset_key)`` from the configured base folder."""
        return resolve_hdf5_location(property_name, folder, getattr(self, 'folder', None))

    def _add_grid_components(self, base_folder):
        """Add reciprocal-grid and non-default physical model path components."""
        # Check if this is a multi-kpoint system
        if hasattr(self, 'kpts') and np.prod(self.kpts) > 1:
            kpts = self.kpts
            base_folder += '/' + str(kpts[0]) + '_' + str(kpts[1]) + '_' + str(kpts[2])
        # Otherwise check if it's a single q-point system
        elif hasattr(self, 'q_point'):
            q_point = self.q_point
            base_folder += '/single_q/' + str(q_point[0]) + '_' + str(q_point[1]) + '_' + str(q_point[2])
        # Resolve non-default physical model flags through the owning Phonons
        # instance so Conductivity and other wrappers share one clean hierarchy.
        cache_owner = getattr(self, "phonons", None)
        if cache_owner is None:
            cache_owner = self
        if getattr(cache_owner, "_grid_type", "C") != "C":
            base_folder += "/grid_" + str(cache_owner._grid_type)
        if getattr(cache_owner, "_nac_requested", None) is False:
            base_folder += "/nac_off"
        for pbc_part in pbc_components(cache_owner):
            base_folder += "/" + pbc_part
        ifc_interp = getattr(cache_owner, "ifc_interpolation", "auto")
        if ifc_interp == "periodic":
            base_folder += "/periodic"
        elif ifc_interp == "wigner-seitz":
            base_folder += "/wigner_seitz"
        for freq_part in frequency_filter_components(cache_owner):
            base_folder += "/" + freq_part
        return base_folder
    
    def _get_folder_path_components(self, label):
        """
        Get folder path components based on label template.
        Override in subclasses to provide class-specific components.
        
        Parameters
        ----------
        label : str
            Label template with placeholders like '<temperature>'
            
        Returns
        -------
        list of str
            List of folder path components to append
        """
        return []



def lazy_property(label: str = '', format: Optional[str] = None) -> Callable[[Callable], property]:
    """
    Decorator for lazy evaluation of properties with storage support.
    
    Parameters
    ----------
    label : str
        Label for folder structure generation (e.g., '<temperature>/<statistics>')
    format : str, optional
        Storage format for this specific property. If None, uses object's format hierarchy.
    
    Returns
    -------
    property
        A property that lazy loads and caches data with storage support
    """
    def _lazy_property(fn: Callable) -> property:
        @property
        def __lazy_property(self) -> Any:
            # Determine storage format using hierarchy
            storage_format = _get_storage_format(self, fn.__name__, format)
            
            if storage_format != 'memory':
                folder = self.get_folder_from_label(label)
                property_name = fn.__name__
                try:
                    loaded_attr = self._load_property(property_name, folder, format=storage_format)
                    logging.info('Loading ' + folder + '/' + str(property_name))
                except (FileNotFoundError, KeyError):
                    logging.info(folder + '/' + str(property_name) + ' not found in ' + storage_format + ' format, calculating ' + str(fn.__name__))
                    loaded_attr = fn(self)
                    self._save_property(property_name, folder, loaded_attr, format=storage_format)
            else:
                # Memory storage
                attr = LAZY_PREFIX + fn.__name__
                if not hasattr(self, attr):
                    loaded_attr = fn(self)
                    setattr(self, attr, loaded_attr)
                else:
                    loaded_attr = getattr(self, attr)
            return loaded_attr
        __lazy_property.__doc__ = fn.__doc__
        return __lazy_property
    return _lazy_property


def _get_storage_format(instance, property_name, format_override=None):
    """
    Determine storage format using hierarchical approach:
    1. format_override (decorator parameter)
    2. instance._store_formats[property_name] (object-level, only when storage == 'formatted')
    3. instance.storage (general setting)
    4. 'memory' (final fallback)
    
    Parameters
    ----------
    instance : object
        The object instance
    property_name : str
        Name of the property
    format_override : str, optional
        Format specified in decorator
        
    Returns
    -------
    str
        Storage format to use
    """
    # 1. Decorator override has highest priority
    if format_override is not None:
        return format_override
    
    # Check if we should use formatted-specific formats
    use_formatted_formats = hasattr(instance, 'storage') and instance.storage == 'formatted'
    
    # 2. Object-level store formats (only when storage == 'formatted')
    if use_formatted_formats and hasattr(instance, '_store_formats'):
        if property_name in instance._store_formats:
            return instance._store_formats[property_name]
    
    # 3. General storage setting
    if hasattr(instance, 'storage'):
        return instance.storage
    
    # 4. Final fallback
    return 'memory'


def is_calculated(property_name, instance, label='', format='formatted'):
    """
    Check if a property has been calculated and cached, or can be loaded from storage.
    
    Parameters
    ----------
    property_name : str
        Name of the property to check
    instance : Storable
        Instance that should have the property
    label : str
        Label for folder generation
    format : str
        Storage format to check
        
    Returns
    -------
    bool
        True if property is calculated/available, False otherwise
    """
    # Check if already cached in memory
    attr = LAZY_PREFIX + property_name
    try:
        is_calculated_val = not getattr(instance, attr) is None
        if is_calculated_val:
            return True
    except AttributeError:
        pass
    
    # Try to load from storage if instance is a StorageMixin
    if hasattr(instance, '_load_property') and hasattr(instance, 'get_folder_from_label'):
        try:
            folder = instance.get_folder_from_label(label)
            loaded_attr = instance._load_property(property_name, folder, format=format)
            setattr(instance, attr, loaded_attr)
            return loaded_attr is not None
        except (FileNotFoundError, KeyError):
            return False
    
    return False