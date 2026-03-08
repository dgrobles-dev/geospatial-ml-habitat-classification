import os
import glob
import geopandas as gpd
from rasterstats import zonal_stats
import rasterio
import pandas as pd
from shapely.geometry import box
import numpy as np

# ------------------ CONFIG ------------------
VECTOR_ORIGINAL = r'D:/DANIELGONZ/Proyecto_SCP/vectorial/HIC_PON_100.shp'
RASTER_DIR = r'D:/DANIELGONZ/Proyecto_SCP/raster'   # carpeta con varios .tif
OUTPUT_DIR = r'D:/DANIELGONZ/Proyecto_SCP/resultados_multitiff'

ID_FIELD = 'id_pol'   # campo único por polígono
STATS_TO_CALC = ['min', 'max', 'mean', 'std', 'count']  # count nos permitirá ponderar correctamente
ALL_TOUCHED = True
# --------------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- 1) Cargar vector y normalizar / validar geometry ---
print("Cargando shapefile...")
gdf = gpd.read_file(VECTOR_ORIGINAL)
if ID_FIELD not in gdf.columns:
    raise ValueError(f"El campo {ID_FIELD} no existe en el shapefile.")
gdf = gdf.copy()
gdf['geometry'] = gdf.geometry.buffer(0)  # arregla geometrías problemáticas
gdf = gdf.reset_index(drop=True)
gdf[ID_FIELD] = gdf[ID_FIELD].astype(str)

# Lista de rasters
tif_list = sorted(glob.glob(os.path.join(RASTER_DIR, '*.tif')) + glob.glob(os.path.join(RASTER_DIR, '*.tiff')))
if len(tif_list) == 0:
    raise FileNotFoundError(f"No se encontraron .tif en {RASTER_DIR}")

partial_results = []

# --- 2) Procesar cada TIFF ---
for raster_path in tif_list:
    raster_name = os.path.basename(raster_path)
    print(f"\nProcesando raster: {raster_name}")

    with rasterio.open(raster_path) as src:
        rast_crs = src.crs
        rast_bounds = src.bounds
        num_bands = src.count

        if num_bands < 3:
            print(f"  ⚠️ {raster_name} tiene solo {num_bands} bandas. Se procesarán las disponibles.")

        # reproyectar vector al CRS del raster
        gdf_r = gdf.to_crs(rast_crs)

        # intersección con el bounding box del raster
        rast_extent_geom = box(rast_bounds.left, rast_bounds.bottom, rast_bounds.right, rast_bounds.top)
        intersects_mask = gdf_r.intersects(rast_extent_geom)
        if not intersects_mask.any():
            print(f"  -> Ningún polígono intersecta con {raster_name}. Se omite.")
            continue

        gdf_inter = gdf_r[intersects_mask].copy()
        gdf_inter['geometry_inter'] = gdf_inter.geometry.intersection(rast_extent_geom)
        gdf_inter = gdf_inter[~gdf_inter['geometry_inter'].is_empty].copy()
        if len(gdf_inter) == 0:
            print(f"  -> No hay geometrías válidas tras la intersección.")
            continue

        gdf_for_stats = gdf_inter.set_geometry('geometry_inter')

        # calcular zonal stats por banda
        band_map = {1: 'R_', 2: 'G_', 3: 'B_'}
        band_results_list = []
        for band_idx in range(1, num_bands + 1):
            print(f"   Calculando estadísticas banda {band_idx}...")
            zs = zonal_stats(
                gdf_for_stats,
                raster_path,
                stats=STATS_TO_CALC,
                all_touched=ALL_TOUCHED,
                geojson_out=False,
                band=band_idx
            )
            df_band = pd.DataFrame(zs)
            prefix = band_map.get(band_idx, f'B{band_idx}_')
            df_band = df_band.rename(columns={k: f"{prefix}{k.capitalize()}" for k in df_band.columns})
            band_results_list.append(df_band)

        # unir resultados
        df_bands = pd.concat(band_results_list, axis=1)
        df_bands[ID_FIELD] = gdf_for_stats[ID_FIELD].values
        df_bands['area_parcial'] = gdf_for_stats.geometry_inter.area.values
        df_bands['raster'] = raster_name

        cols_order = [ID_FIELD, 'raster', 'area_parcial'] + [c for c in df_bands.columns if c not in [ID_FIELD, 'raster', 'area_parcial']]
        df_bands = df_bands[cols_order]

        # guardar CSV parcial
        partial_csv_path = os.path.join(OUTPUT_DIR, f"partial_{os.path.splitext(raster_name)[0]}.csv")
        df_bands.to_csv(partial_csv_path, index=False)
        print(f"   -> CSV parcial guardado: {partial_csv_path}")

        partial_results.append(df_bands)

if len(partial_results) == 0:
    print("No se obtuvieron resultados de ningún raster. Terminando.")
    raise SystemExit

df_all_parts = pd.concat(partial_results, axis=0, ignore_index=True)
df_all_parts[ID_FIELD] = df_all_parts[ID_FIELD].astype(str)

# --- 3) Combinar resultados de todos los TIFFs ---
print("\nAgregando resultados por polígono...")

def aggregate_band(df_group, band_prefix):
    mean_col = f"{band_prefix}Mean"
    std_col = f"{band_prefix}Std"
    count_col = f"{band_prefix}Count"
    min_col = f"{band_prefix}Min"
    max_col = f"{band_prefix}Max"

    if mean_col not in df_group.columns:
        return pd.Series({f"{band_prefix}{suf}": np.nan for suf in ["Min","Max","Mean","Std"]})

    counts = df_group[count_col].fillna(0).astype(float).values
    means = df_group[mean_col].fillna(0).astype(float).values
    stds = df_group[std_col].fillna(0).astype(float).values

    total_count = counts.sum()
    min_val = df_group[min_col].min()
    max_val = df_group[max_col].max()

    if total_count == 0:
        return pd.Series({f"{band_prefix}{suf}": np.nan for suf in ["Min","Max","Mean","Std"]})

    mean_total = np.sum(means * counts) / total_count
    if total_count <= 1:
        std_total = 0.0
    else:
        sum_within = np.sum((counts - 1) * stds ** 2)
        sum_between = np.sum(counts * (means - mean_total) ** 2)
        var_total = (sum_within + sum_between) / (total_count - 1)
        std_total = np.sqrt(max(var_total, 0.0))

    return pd.Series({
        f"{band_prefix}Min": min_val,
        f"{band_prefix}Max": max_val,
        f"{band_prefix}Mean": mean_total,
        f"{band_prefix}Std": std_total
    })

groups = df_all_parts.groupby(ID_FIELD)
agg_records = []
for pol_id, grp in groups:
    rec = {ID_FIELD: pol_id}
    rec['area_total_suma'] = grp['area_parcial'].sum()
    for prefix in ['R_', 'G_', 'B_']:
        rec.update(aggregate_band(grp, prefix).to_dict())
    agg_records.append(rec)

df_final = pd.DataFrame(agg_records)

# --- 4) Guardar CSV final ---
final_csv = os.path.join(OUTPUT_DIR, 'estadisticas_combinadas_por_poligono.csv')
df_final.to_csv(final_csv, index=False)
print(f"\n✅ CSV final guardado: {final_csv}")
