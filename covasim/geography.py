"""
Geography: where agents live, which region and sewershed they are in.

Nothing in this file is specific to any one place. The caller supplies, as sim parameters:

- ``boundary_shapefile``: region polygons (GeoJSON or shapefile, with ``region_code``, ``region_name``, and optionally ``population``)
- ``density_raster``: a population-density raster (a GeoTIFF of people per pixel, in longitude/latitude, for example from WorldPop), and optionally ``density_bbox``, the window of it to read
- ``people_coords``: the location of each agent, as an (N, 2) array of longitude and latitude
- ``sewershed_file``: sewershed polygons (with a ``sid`` property); see sewersheds.py

``assign_geography()`` uses these to set the people's states ``x`` and ``y`` (their home
location, in degrees of longitude and latitude), ``region``, and ``sewershed``, when the
people are initialized (before the networks are made, so a network such as ``cv.RankNet``
can use the locations):

1. With a boundary file, people are placed inside its polygons: following the density raster,
   if given, with ``pop_type='rank'`` (each person's region is then the polygon they land in);
   otherwise, the regions are chosen in proportion to the ``population`` column (or the area),
   and people are placed uniformly within them.
2. Otherwise, the locations are ``people_coords``, if given; or, for ``pop_type='rank'``, drawn
   from the density raster, or (with no raster) spread uniformly over a 10 x 10 km square,
   which is only useful for testing.
3. With a sewershed file, each person's sewershed is the polygon they live in.

Region codes and sewershed IDs are stored as integers (see ``integer_ids()``); the original
codes are in ``sim.region_labels`` and ``sim.sewershed_labels``.

The raster library (rasterio) is an optional dependency, only needed by
load_density_raster(): pip install rasterio
"""

import numpy as np
import pandas as pd
from . import misc as cvm
from . import sewersheds as cvsew

__all__ = ['geo_pars', 'load_density_raster', 'sample_coords_from_density', 'sample_coords_within_boundaries', 'assign_regions_from_coords',
           'lonlat_to_km', 'lonlat_to_xyz_km', 'assign_density_based_coords', 'load_population_regions', 'assign_regions', 'assign_coords',
           'assign_geography']

# The sim parameters that say where agents live (see cv.make_pars())
geo_pars = ['boundary_shapefile', 'sewershed_file', 'people_coords', 'density_raster', 'density_bbox']

km_per_deg_lon = 111.320 # At the equator; multiply by cos(latitude) elsewhere
km_per_deg_lat = 110.574


def load_density_raster(path, bbox=None):
    """
    Read a population-count GeoTIFF (people per pixel) in longitude/latitude.

    Args:
        path (str): path to the .tif
        bbox (tuple): optional (lon_min, lat_min, lon_max, lat_max) window to read; None reads the whole file

    Returns:
        dict with 'counts' (2D array of people per pixel), 'lons' (1D pixel-centre longitudes),
        'lats' (1D pixel-centre latitudes), 'dlon', 'dlat' (pixel size in degrees)
    """
    try:
        import rasterio # Optional dependency
        from rasterio.windows import from_bounds
    except ModuleNotFoundError as E: # pragma: no cover
        errormsg = 'Reading a density raster needs the optional rasterio package: pip install rasterio'
        raise ModuleNotFoundError(errormsg) from E

    with rasterio.open(path) as src:
        if src.crs is not None and not src.crs.is_geographic: # The coordinate conversion below assumes degrees
            errormsg = f'The raster must use longitude/latitude (e.g. EPSG:4326), but its CRS is {src.crs}'
            raise ValueError(errormsg)
        if bbox is not None:
            window = from_bounds(*bbox, transform=src.transform)
            window = window.round_offsets().round_lengths()
        else:
            window = rasterio.windows.Window(0, 0, src.width, src.height)
        counts = src.read(1, window=window).astype(float)
        transform = src.window_transform(window)
        nodata = src.nodata

    if nodata is not None:
        counts[counts == nodata] = 0
    counts[~np.isfinite(counts)] = 0
    counts[counts < 0] = 0

    nrows, ncols = counts.shape
    dlon, dlat = transform.a, transform.e # dlat is negative for north-up rasters
    lons = transform.c + dlon*(np.arange(ncols) + 0.5)
    lats = transform.f + dlat*(np.arange(nrows) + 0.5)
    return dict(counts=counts, lons=lons, lats=lats, dlon=dlon, dlat=dlat)


def sample_coords_from_density(raster, pop_size):
    """
    Draw pop_size (lon, lat) points: pick a pixel with probability proportional
    to its population count, then place the agent uniformly within the pixel.

    Args:
        raster   (dict): as returned by load_density_raster()
        pop_size (int):  number of agents to place

    Returns:
        (pop_size, 2) array of longitude, latitude in degrees
    """
    counts = raster['counts']
    probs = counts.ravel()/counts.sum()
    pix = np.random.choice(probs.size, size=pop_size, p=probs)
    rows, cols = np.unravel_index(pix, counts.shape)
    lon = raster['lons'][cols] + (np.random.random(pop_size) - 0.5)*abs(raster['dlon'])
    lat = raster['lats'][rows] + (np.random.random(pop_size) - 0.5)*abs(raster['dlat'])
    return np.column_stack((lon, lat))


def sample_coords_within_boundaries(raster, boundaries, pop_size, max_tries=100):
    """
    Draw pop_size (lon, lat) points from a population-density raster, but only inside the boundary polygons.

    Pixels whose centre is outside every polygon get zero weight; the rest are chosen in proportion to
    their population, and the agent is placed at a random spot in the pixel. A spot that falls just outside
    the boundary (pixels on the edge) is redrawn until it is inside.

    Args:
        raster     (dict):         as returned by load_density_raster(), in longitude/latitude
        boundaries (GeoDataFrame): region polygons in longitude/latitude (EPSG:4326)
        pop_size   (int):          number of agents to place
        max_tries  (int):          maximum number of redraws for agents that land outside the boundary

    Returns:
        (pop_size, 2) array of longitude, latitude in degrees
    """
    import shapely # Imported here since only the boundary-based placement needs it

    boundary = shapely.union_all(boundaries.geometry.values) # All regions as one shape
    lon_grid, lat_grid = np.meshgrid(raster['lons'], raster['lats'])
    inside = shapely.contains_xy(boundary, lon_grid.ravel(), lat_grid.ravel()).reshape(lon_grid.shape)
    masked = dict(raster, counts=raster['counts']*inside) # People per pixel, zero outside the boundary
    if masked['counts'].sum() <= 0:
        errormsg = 'The density raster has no population inside the boundary polygons; check that they overlap and use the same coordinates (longitude/latitude)'
        raise ValueError(errormsg)

    pop_size = int(pop_size)
    coords = sample_coords_from_density(masked, pop_size)
    for _ in range(max_tries):
        outside = ~shapely.contains_xy(boundary, coords[:, 0], coords[:, 1])
        if not outside.any():
            return coords
        coords[outside] = sample_coords_from_density(masked, int(outside.sum())) # Redraw only those outside
    errormsg = f'Could not place all agents inside the boundary polygons after {max_tries} tries'
    raise RuntimeError(errormsg)


def assign_regions_from_coords(lonlat, boundaries):
    """
    Give each agent the region_code of the boundary polygon that contains its location.
    Points on a shared edge count as inside both polygons. Where polygons overlap, an agent in
    several polygons is assigned to one of them at random (equal probability) and a warning
    reports how many agents were affected, since regions are normally expected not to overlap.

    Args:
        lonlat     (array):        (N, 2) array of longitude, latitude in degrees
        boundaries (GeoDataFrame): region polygons (EPSG:4326) with a region_code column

    Returns:
        array of region_code values, one per agent
    """
    import shapely
    labels = boundaries['region_code'].to_numpy()
    lonlat = np.asarray(lonlat, dtype=float)

    # inside[i, j] is True if agent i is in polygon j
    inside = np.column_stack([shapely.intersects_xy(geom, lonlat[:, 0], lonlat[:, 1]) for geom in boundaries.geometry.values])
    n_matches = inside.sum(axis=1)
    if (n_matches == 0).any():
        errormsg = f'{int((n_matches == 0).sum())} agents are outside all boundary polygons'
        raise ValueError(errormsg)

    index = inside.argmax(axis=1) # The polygon each agent is in (for the usual case of exactly one)
    overlap = np.nonzero(n_matches > 1)[0]
    if len(overlap):
        # Pick uniformly among the matching polygons: give each a random score and take the highest of those that match
        scores = np.random.random(inside[overlap].shape)*inside[overlap]
        index[overlap] = scores.argmax(axis=1)
        warnmsg = f'{len(overlap)} of {len(lonlat)} agents are in more than one boundary polygon; each was assigned to one of them at random. Check the boundary file for overlapping regions.'
        cvm.warn(warnmsg)
    return labels[index]


def lonlat_to_km(lonlat):
    """
    Convert (lon, lat) in degrees to (x, y) in km, using an equirectangular projection
    about the mean latitude. This is accurate for areas of city to county size, so that
    straight-line distance between two rows is a good distance in km. It is not suitable
    for areas spanning many degrees of latitude or reaching the poles.

    Args:
        lonlat (array): (N, 2) array of longitude, latitude in degrees

    Returns:
        (N, 2) array of x, y in km, centred on the mean location
    """
    lonlat = np.asarray(lonlat, dtype=float)
    lon0, lat0 = lonlat[:, 0].mean(), lonlat[:, 1].mean()
    kx = 111.320*np.cos(np.radians(lat0)) # km per degree of longitude at this latitude
    ky = 110.574 # km per degree of latitude
    return np.column_stack(((lonlat[:, 0]-lon0)*kx, (lonlat[:, 1]-lat0)*ky))


def _get_par(pars, key, default=None):
    ''' Read a parameter from either a dict or a Sim (which supports sim[key] but not .get()) '''
    try:
        return pars[key]
    except (KeyError, AttributeError): # sciris' KeyNotFoundError is a KeyError
        return default

def assign_density_based_coords(pars):
    '''
    Assign each agent an (x, y) location in km, sampled from a population-density raster.

    Steps:
        1. Read the raster path and optional window from pars.
        2. Load the raster (a grid of people per cell).
        3. Sample a (longitude, latitude) for each agent from the raster.
        4. Convert those degrees to km.

    Args:
        pars (dict or Sim): needs 'pop_size'; optionally 'density_raster' (path to the .tif)
                            and 'density_bbox' (lon_min, lat_min, lon_max, lat_max)

    Returns:
        (N, 2) array of x, y in km. If no raster is given, agents are spread uniformly over
        a 10 x 10 km square, which is only useful for testing.
    '''

    # 1. Read the inputs
    pop_size = int(pars['pop_size'])                  # Number of agents to place
    path     = _get_par(pars, 'density_raster')       # Path to the raster file (None if not supplied)
    bbox     = _get_par(pars, 'density_bbox')         # Optional (lon_min, lat_min, lon_max, lat_max) window

    # No raster: fall back to a 10 x 10 km test square
    if path is None:
        return np.random.uniform(0, 10, size=(pop_size, 2))

    # 2. Load the raster: a grid of people per cell, plus the longitude/latitude of each cell
    raster = load_density_raster(path, bbox)

    # 3. Sample a (longitude, latitude) for each agent: a cell chosen in proportion to its population,
    #    then a random spot inside that cell
    lonlat = sample_coords_from_density(raster, pop_size)

    # 4. Convert degrees to km, so that straight-line distance between agents is a real distance
    xy = lonlat_to_km(lonlat)

    return xy
