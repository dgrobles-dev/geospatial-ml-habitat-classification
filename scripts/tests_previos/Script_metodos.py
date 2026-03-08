"""
Script: calculo_pnoas.py
Descripcion:
    Calcula estadísticas (min, max, mean, std) de bandas RGB
    sobre polígonos de un shapefile .shp, usando imágenes .tif del PNOA.
"""

import geopandas as gpd
from rasterstats import zonal_stats
import rasterio
import pandas as pd
import os



# ===  PRINCIPAL (MAIN) ===


def main():
    print("=== INICIO DEL PROCESO SCP ===")

    # --- Configuracion de rutas de carpetas de los archivos ---
    VECTOR_PATH = 'D:/DANIELGONZ/Proyecto_SCP/vectorial/HIC_PON_100.shp'
    RASTER_PATH = 'D:/DANIELGONZ/Proyecto_SCP/raster/pnoa_combinar.tiff'
    OUTPUT_DIR = 'D:/DANIELGONZ/Proyecto_SCP/resultados'

    try:
        # 1º Carga vectorial y rásters
        gdf, raster_crs, raster_bounds, num_bands = load_vector_and_raster(VECTOR_PATH, RASTER_PATH)

        # 2º Recorta el vector al área del ráster
        gdf_clipped = clip_vector_to_raster_extent(gdf, raster_bounds, raster_crs)

        # 3º Calcula estadísticas zonales RGB
        df_final = calculate_zonal_stats(gdf_clipped, RASTER_PATH, num_bands)

        # 4º Exporta a CSV
        export_to_csv(df_final, RASTER_PATH, OUTPUT_DIR)

        print("=== ✅ PROCESO COMPLETADO EXITOSAMENTE ===")

    except Exception as e:
        print(f"❌ ERROR CRÍTICO: {e}")


# === 2 EJECUCIÓN DEL SCRIPT ===

# === Buena práctica universal en Python. Si este archivo se está ejecutando directamente (no importado desde otro), ejecuta la función main().

if __name__ == "__main__":
    main()

# === 3 METODOS DE CALCULO ===



def get_unique_filename(base_name, directory, extension='.csv'):
    """Genera un nombre de archivo único (si ya existe, añade un número incremental 1,2,3,...)."""
    file_name = f"{base_name}{extension}"
    full_path = os.path.join(directory, file_name)
    counter = 1
    while os.path.exists(full_path):
        file_name = f"{base_name}_{counter}{extension}"
        full_path = os.path.join(directory, file_name)
        counter += 1
    return full_path


def load_vector_and_raster(vector_path, raster_path):
    """
    Carga el shapefile y el ráster que toque en ese momento, verifica número de bandas,
    corrige geometrías y ajusta CRS entre ellos para asegurar compatibilidad.
    """
    print("1. Cargando y verificando archivos...")

    gdf = gpd.read_file(vector_path)

    with rasterio.open(raster_path) as src:
        raster_crs = src.crs
        num_bands = src.count
        raster_bounds = src.bounds

    if num_bands < 3:
        raise ValueError(f"El ráster tiene solo {num_bands} banda(s); se esperan al menos 3 (R,G,B).")

    gdf['geometry'] = gdf.geometry.buffer(0)
    gdf = gdf.to_crs(raster_crs)

    print(f"   ✔ Ráster con {num_bands} bandas cargado correctamente.")
    return gdf, raster_crs, raster_bounds, num_bands


def clip_vector_to_raster_extent(gdf, raster_bounds, raster_crs):
    """
    Recorta el vectorial al área de cobertura del ráster.
    Solo mantiene los polígonos que intersectan el ráster(dentro).
    """
    print("2. Recortando polígonos a la extensión del ráster...")
    xmin, ymin, xmax, ymax = raster_bounds
    extent_poly = gpd.GeoSeries.from_wkt(
        [f'POLYGON (({xmin} {ymin}, {xmin} {ymax}, {xmax} {ymax}, {xmax} {ymin}, {xmin} {ymin}))'],
        crs=raster_crs
    )
    gdf_clipped = gpd.clip(gdf, extent_poly)
    print(f"   ✔ {len(gdf_clipped)} polígonos dentro del ráster.")
    return gdf_clipped



def calculate_zonal_stats(gdf, raster_path, num_bands):
    """
    Calcula las estadísticas zonales (min, max, mean, std)
    de cada banda del ráster (R,G,B) sobre los polígonos.
    """
    print("3. Calculando estadísticas zonales...")
    stats_to_calc = ['min', 'max', 'mean', 'std'] # lo que va a calcular en cada banda
    all_band_stats = [] #guarda dataframes de los resultados de cada banda
    band_map = {1: 'R_', 2: 'G_', 3: 'B_'} #nombrar cada banda

    for band_num in range(1, num_bands + 1): #empieza en banda 1
        print(f"   Banda {band_num}...")
        band_results = zonal_stats(
            gdf, #el geodataframe
            raster_path, #ruta dle raster
            stats=stats_to_calc, #aplicar los calculos estadisticos
            all_touched=True, #pixel que toca el poligono, pixel que se calcula
            geojson_out=False, #no saca json
            band=band_num #banda actual
        )
        df_band = pd.DataFrame(band_results) #dataframe de pandas libreria
        prefix = band_map.get(band_num, f'B{band_num}_') #prefijo a la banda (R,G,B)
        df_band.columns = [f'{prefix}{col.capitalize()}' for col in df_band.columns]
        all_band_stats.append(df_band) #añade a la lista
    #combinado final de dataframes, saca los datos originales y los une en las estadisticas calculadas df_final
    df_combined = pd.concat(all_band_stats, axis=1)
    df_attributes = gdf.drop(columns='geometry').reset_index(drop=True) #añade las columnas al inicio en el mismo orden
    df_final = pd.concat([df_attributes, df_combined], axis=1) #añade los resultados segun el indie de la fila

    if 'B_Mean' not in df_final.columns:
        raise ValueError("No se generó correctamente la columna de la banda azul (B_Mean).")

    print("   ✔ Estadísticas calculadas correctamente.")
    return df_final


def export_to_csv(df, raster_path, output_dir):
    """
    Exporta el DataFrame con los resultados a un archivo CSV,
    creando automáticamente un nombre único si ya existe otro.
    """
    print("4. Exportando resultados a CSV...")
    os.makedirs(output_dir, exist_ok=True)
    raster_name = os.path.splitext(os.path.basename(raster_path))[0]
    base_name = f"estadisticas_{raster_name}"
    output_path = get_unique_filename(base_name, output_dir)
    df.to_csv(output_path, index=False)
    print(f"✅ CSV generado en: {output_path}")
    return output_path
