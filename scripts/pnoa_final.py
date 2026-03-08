"""
Descripcion:
    Calcula estadisticas (min, max, mean, std) de bandas RGB
    sobre polígonos de un shapefile .shp, usando imagenes .tif del PNOA
    y combinando los resultados mediante ponderacion.
    Estructura modular con funciones auxiliares para mayor claridad.
"""

import geopandas as gpd # type: ignore
from rasterstats import zonal_stats # type inorgore
import rasterio # type: ignore
import pandas as pd # type: ignore
import os
import glob
from shapely.geometry import box # type: ignore
import numpy as np # type: ignore
import config

# === 1 CONFIGURACIÓN GLOBAL DE ENTRADA DE DATOS ===

VECTOR_PATH = config.VECTOR_PATH
RASTER_DIR = config.RASTER_DIR
OUTPUT_DIR = config.OUTPUT_DIR
ID_FIELD = config.ID_FIELD
CODE_FIELD = config.CODE_FIELD
STATS_TO_CALC = config.STATS_TO_CALC
ALL_TOUCHED = config.ALL_TOUCHED
GEOMETRY_BUFFER = config.GEOMETRY_BUFFER # Nueva variable


# === 2 FUNCIONES AUXILIARES ===

#2.1
def get_unique_filename(base_name, directory, extension='.csv'):
    """
    Función de gestión de archivos que garantiza que no se sobrescriban resultados previos.
    """
    
    file_name = f"{base_name}{extension}"
    full_path = os.path.join(directory, file_name)
    counter = 1
    while os.path.exists(full_path):
        file_name = f"{base_name}_{counter}{extension}"
        full_path = os.path.join(directory, file_name)
        counter += 1
    return full_path


#2.2
def aggregate_band(df_group, band_prefix):
    """
    Función que implementa la lógica de agregación ponderada de las estadísticas parciales 
    (Mean, Std, Min, Max) para una banda específica.
    """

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

#2.3
def load_and_prepare_vectorial():
    """
    Función de lectura y preprocesamiento inicial del shapefile. 
    Asegura IDs únicos, estandariza el campo CODE_FIELD y aplica un buffer negativo (-10m).
    """
    print("1. Cargando y preparando shapefile...")
    try:
        gdf = gpd.read_file(VECTOR_PATH)
    except Exception as e:
        raise Exception(f"No se pudo cargar el shapefile en {VECTOR_PATH}. Error: {e}")

    # Asegurar el campo de ID único
    if ID_FIELD not in gdf.columns:
        print(f"  Columna '{ID_FIELD}' no encontrada. Creando nueva columna de índice.")
        gdf[ID_FIELD] = range(1, len(gdf) + 1)

    # Asegurar CODE_FIELD ignorando mayúsculas/minúsculas
    found_code_field = False
    for col in gdf.columns:
        if col.lower() == CODE_FIELD.lower():
            if col != CODE_FIELD:
                gdf = gdf.rename(columns={col: CODE_FIELD})
                print(f"  -> Columna '{col}' renombrada a '{CODE_FIELD}' para estandarizar.")
            found_code_field = True
            break
            
    if not found_code_field:
        print(f"  ⚠ Columna '{CODE_FIELD}' no encontrada. Se creará vacía.")
        gdf[CODE_FIELD] = np.nan
    
    
    gdf[ID_FIELD] = gdf[ID_FIELD].astype(str)
    # Aplicar buffer negativo para mitigar el efecto borde
    # Ahora usa la variable GEOMETRY_BUFFER que se asume es -10
    gdf['geometry'] = gdf.geometry.buffer(GEOMETRY_BUFFER) 
    gdf = gdf.reset_index(drop=True)
    
    return gdf

#2.4
def process_single_raster(raster_path, gdf):
    """
    Realiza el procesamiento geoespacial (reproyección, intersección, zonal_stats) 
    para un único archivo ráster.
    """

    raster_name = os.path.basename(raster_path)
    print(f"\n2. Procesando raster: {raster_name}")

    try:
        with rasterio.open(raster_path) as src:
            rast_crs = src.crs
            rast_bounds = src.bounds
            num_bands = src.count
    except rasterio.RasterioIOError as e:
        print(f" ERROR al abrir raster: {e}. Se omite {raster_name}.")
        return None
    
    if num_bands < 3:
        print(f" El {raster_name} tiene solo {num_bands} bandas. Se esperan 3 (R, G, B). Se procesaran las disponibles.")
    
    # Reproyectar y obtener la intersección
    gdf_r = gdf.to_crs(rast_crs)
    rast_extent_geom = box(rast_bounds.left, rast_bounds.bottom, rast_bounds.right, rast_bounds.top)
    
    # Intersección y clipping
    gdf_inter = gdf_r.intersection(rast_extent_geom)
    gdf_inter = gdf_r.set_geometry(gdf_inter)
    gdf_for_stats = gdf_inter[~gdf_inter.is_empty].copy()
    
    if len(gdf_for_stats) == 0:
        print(f"  -> Ningún polígono válido intersecta con {raster_name}. Se omite.")
        return None
    
    # Calcular Estadísticas Zonales
    band_map = {1: 'R_', 2: 'G_', 3: 'B_'}
    band_results_list = []
    for band_idx in range(1, num_bands + 1):
        print(f" Calculando estadísticas banda {band_idx}...")
        zs = zonal_stats(
            gdf_for_stats.geometry, # Solo pasar la geometría para zonal_stats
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

    # Unir resultados de bandas y añadir metadatos y datos del shp de origen
    df_bands = pd.concat(band_results_list, axis=1)
    df_bands[ID_FIELD] = gdf_for_stats[ID_FIELD].values
    df_bands[CODE_FIELD] = gdf_for_stats[CODE_FIELD].values
    df_bands['area_parcial'] = gdf_for_stats.geometry.area.values 
    df_bands['raster'] = raster_name

    return df_bands

#2.5
def aggregate_all_results(df_all_parts):
    """
    Combina todos los resultados parciales obtenidos de múltiples rásteres 
    mediante la agregación ponderada.
    """

    print("\n3. Agregando resultados por polígono (Ponderación)...")
    groups = df_all_parts.groupby(ID_FIELD)
    agg_records = []
    
    # Iterar por cada polígono y aplicar la agregación ponderada
    for pol_id, grp in groups:
        rec = {ID_FIELD: pol_id}
        # Obtener el código de clase (asumiendo que es constante dentro del grupo)
        rec[CODE_FIELD] = grp[CODE_FIELD].iloc[0] 
        rec['area_total_suma'] = grp['area_parcial'].sum()
        for prefix in ['R_', 'G_', 'B_']:
            # Aplica la función de agregación ponderada
            rec.update(aggregate_band(grp, prefix).to_dict()) 
        agg_records.append(rec)

    df_final = pd.DataFrame(agg_records)
    
    # Reordenar las columnas
    if ID_FIELD in df_final.columns and CODE_FIELD in df_final.columns:
        column_order = [ID_FIELD, CODE_FIELD] + [col for col in df_final.columns if col not in [ID_FIELD, CODE_FIELD]]
        df_final = df_final[column_order]
        
    return df_final

#2.6
def export_final_csv(df_final):
    """
    Produce el archivo CSV final con un nombre único y devuelve su ruta.
    """
    
    final_csv = get_unique_filename('estadisticas_combinadas_por_poligono', OUTPUT_DIR)
    
    df_final.to_csv(final_csv, index=False)
    print(f"\n4. Exportando resultados a CSV...")
    print(f" CSV final guardado: {final_csv}")
    
    return final_csv

# FINAL DE METODOS
#=============================================================================================================


# === 3 FUNCIÓN PRINCIPAL EXPORTABLE ===

def run_pnoafinal():
    """
    Orquesta el flujo de extracción de características y devuelve la ruta del CSV generado.
    """
    print("=== INICIO DEL PROCESO DE EXTRACCIÓN DE CARACTERÍSTICAS (pnoafinal) ===")
    
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        # A) Cargar Vectorial y Preparación
        gdf = load_and_prepare_vectorial()

        # B) Obtener la lista de Rásters
        tif_list = sorted(glob.glob(os.path.join(RASTER_DIR, '*.tif')) + glob.glob(os.path.join(RASTER_DIR, '*.tiff')))
        if len(tif_list) == 0:
            raise FileNotFoundError(f"No se encontraron archivos .tif o .tiff en {RASTER_DIR}")

        partial_results = []
        
        # C) Procesar cada TIF individualmente y acumular resultados parciales
        for raster_path in tif_list:
            df_bands = process_single_raster(raster_path, gdf)
            if df_bands is not None:
                partial_results.append(df_bands)
        
        # D) Verificacion de resultados
        if len(partial_results) == 0:
            raise Exception("No se obtuvieron resultados válidos de ningún ráster. Terminando.")
            
        df_all_parts = pd.concat(partial_results, axis=0, ignore_index=True)

        # E) Combinar resultados de todos los TIFFs (Agregacion Ponderada)
        df_final = aggregate_all_results(df_all_parts)
        
        # F) Guardar CSV final y DEVOLVER la ruta
        final_csv_path = export_final_csv(df_final)

        print("\n=== PROCESO DE EXTRACCIÓN COMPLETADO EXITOSAMENTE ===")
        
        # **RETORNA LA RUTA QUE NECESITA EL SIGUIENTE SCRIPT**
        return final_csv_path 

    except Exception as e:
        print(f"\n ❌ ERROR CRÍTICO EN pnoafinal.py: {e}")
        # Retorna None en caso de fallo crítico
        return None


# El script no se ejecuta por sí mismo, sino que debe ser llamado
# por la función `run_pnoafinal()` desde otro script.
