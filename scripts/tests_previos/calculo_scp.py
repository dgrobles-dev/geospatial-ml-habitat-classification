import geopandas as gpd
from rasterstats import zonal_stats
import rasterio
import pandas as pd
import os

# --- 1. CONFIGURACIÓN DE ARCHIVOS ---
# ¡IMPORTANTE! VERIFICA ESTAS 3 RUTAS
VECTOR_ORIGINAL = 'D:/DANIELGONZ/Proyecto_SCP/vectorial/HIC_PON_100.shp' 
RASTER_PATH = 'D:/DANIELGONZ/Proyecto_SCP/raster/pnoa_combinar.tiff'
OUTPUT_DIR = 'D:/DANIELGONZ/Proyecto_SCP/resultados'

# --- Función para generar un nombre de archivo único (VERSIONADO) ---
def get_unique_filename(base_name, directory, extension='.csv'):
    """Genera un nombre de archivo único añadiendo un número si ya existe."""
    file_name = f"{base_name}{extension}"
    full_path = os.path.join(directory, file_name)
    counter = 1
    
    # Mientras el archivo exista, intentamos con un contador (BASE_NAME1.csv, BASE_NAME2.csv, etc.)
    while os.path.exists(full_path):
        file_name = f"{base_name}{counter}{extension}"
        full_path = os.path.join(directory, file_name)
        counter += 1
    return full_path

# --- GENERACIÓN DEL NOMBRE BASE DEL CSV ---
# 1. Obtener el nombre del archivo ráster (ej: Ponga_Raster.tiff)
raster_filename = os.path.basename(RASTER_PATH)
# 2. Quitar la extensión (.tiff)
raster_name_no_ext = os.path.splitext(raster_filename)[0]

# 3. Crear el nombre base para el CSV: "estadisticas_" + Nombre del Ráster
BASE_SALIDA = f"estadisticas_{raster_name_no_ext}" 

# --- 2. PREPARACIÓN VECTORIAL Y RÁSTER ---
print("1. Verificando archivos y corrigiendo geometrías...")
try:
    # Carga el vector
    gdf = gpd.read_file(VECTOR_ORIGINAL)
    
    # Obtiene la información del ráster y el número de bandas
    with rasterio.open(RASTER_PATH) as src:
        raster_crs = src.crs
        num_bands = src.count
        raster_bounds = src.bounds
    
    if num_bands < 3:
        raise ValueError(f"❌ ERROR: El ráster solo tiene {num_bands} banda(s). Se esperan 3 (R, G, B) para el cálculo SCP.")

    # Reproyecta y corrige geometrías
    gdf['geometry'] = gdf.geometry.buffer(0) 
    gdf = gdf.to_crs(raster_crs)
    print(f"   Ráster verificado: {num_bands} bandas encontradas.")

except FileNotFoundError:
    print(f"❌ ERROR CRÍTICO: Archivo no encontrado. Verifica las rutas del RÁSTER o VECTOR.")
    exit()
except Exception as e:
    print(f"❌ ERROR en la carga o verificación inicial: {e}")
    exit()

# --- 3. EXTRACCIÓN DE EXTENSIÓN Y CLIP ---
print("2. Recortando polígonos a la extensión del ráster...")
try:
    xmin, ymin, xmax, ymax = raster_bounds
    raster_extent_poly = gpd.GeoSeries.from_wkt([f'POLYGON (({xmin} {ymin}, {xmin} {ymax}, {xmax} {ymax}, {xmax} {ymin}, {xmin} {ymin}))'], crs=raster_crs)

    gdf_clipped = gpd.clip(gdf, raster_extent_poly)
    print(f"   Polígonos finales después del clip: {len(gdf_clipped)}")

except Exception as e:
    print(f"❌ ERROR en el recorte (clip): {e}")
    exit()

# --- 4. CÁLCULO DE ESTADÍSTICAS ZONALES (R, G, B) ---
print("\n3. Calculando estadísticas zonales (Media, Desv. Tip., Min, Max) para las 3 bandas...")
try:
    stats_to_calc = ['min', 'max', 'mean', 'std']
    all_band_stats = []
    band_map = {1: 'R_', 2: 'G_', 3: 'B_'}

    # Iterar sobre las bandas para evitar el error 'must be 2D'
    for band_num in range(1, num_bands + 1):
        print(f"   Calculando estadísticas para la Banda {band_num}...")
        
        # 4.1 Ejecutar zonal_stats SÓLO para la banda actual
        band_results = zonal_stats(
            gdf_clipped,
            RASTER_PATH,
            stats=stats_to_calc,
            all_touched=True,
            geojson_out=False,
            band=band_num
        )

        # 4.2 Convertir a DataFrame y renombrar
        df_band = pd.DataFrame(band_results)
        prefix = band_map.get(band_num, f'B{band_num}_')
        
        # Renombrar columnas a R_Min, G_Mean, etc.
        df_band.columns = [f'{prefix}{col.capitalize()}' for col in df_band.columns]
        
        all_band_stats.append(df_band)
        
    # 4.3 Unir todos los DataFrames de las bandas
    df_stats_combined = pd.concat(all_band_stats, axis=1)

    # 4.4 Unir con los atributos originales
    df_original_attributes = gdf_clipped.drop(columns='geometry').reset_index(drop=True)
    df_final = pd.concat([df_original_attributes, df_stats_combined], axis=1)

    # CONTROL: Verificar que la columna de la banda 3 (B_Mean) exista
    if 'B_Mean' not in df_final.columns:
        raise ValueError("Error al combinar los DataFrames. La columna B_Mean no se generó.")

except Exception as e:
    print(f"❌ ERROR en el cálculo o renombrado zonal: {e}")
    exit()

# --- 5. EXPORTAR A CSV ---
print("4. Exportando a CSV...")
try:
    # 5.1 Determinar el nombre de archivo final (Único)
    final_output_path = get_unique_filename(BASE_SALIDA, OUTPUT_DIR)
    
    # 5.2 Crear el directorio de salida si no existe
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 5.3 Exportar el resultado final
    df_final.to_csv(final_output_path, index=False)
    print(f"✅ Proceso COMPLETADO fuera de QGIS. CSV generado en: {final_output_path}")

except Exception as e:
    print(f"❌ ERROR: No se pudo guardar el archivo CSV: {e}")
    exit()