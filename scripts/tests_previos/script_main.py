"""

Descripcion:

    Calcula estadísticas (min, max, mean, std) de bandas RGB

    sobre polígonos de un shapefile .shp, usando MÚLTIPLES imágenes .tif del PNOA

    y combinando los resultados mediante ponderación.

    Estructura modular con funciones auxiliares para mayor claridad.

"""



import geopandas as gpd

from rasterstats import zonal_stats

import rasterio

import pandas as pd

import os

import glob

from shapely.geometry import box

import numpy as np



# === 1 CONFIGURACIÓN GLOBAL DE ENTRADA DE DATOS ===



VECTOR_PATH = 'D:/DANIELGONZ/Proyecto_SCP/vectorial/HIC_PON_100.shp' #  File donde esta el .shp del oligono

RASTER_DIR = 'D:/DANIELGONZ/Proyecto_SCP/raster'  #  Directorio donde están todos los TIFs

OUTPUT_DIR = 'D:/DANIELGONZ/Proyecto_SCP/resultados' #  directorio de salida del archivo .csv





ID_FIELD = 'id_pol'                     #  Campo de ID único por polígono.

STATS_TO_CALC = ['min', 'max', 'mean', 'std', 'count'] #  Estadisticas a calcular (incluido 'count').

ALL_TOUCHED = True                      # Incluir pixeles que tocan el borde del polígono.







# === 2 FUNCIONES AUXILIARES ===







#2.1

def get_unique_filename(base_name, directory, extension='.csv'):

    """

    Función de gestión de archivos que garantiza que no se sobrescriban resultados previos.

   

    Propósito:

        Generar un nombre de archivo único en el directorio indicado.

        Si el archivo generado inicialmente existe (por ejemplo 'estadisticas.csv'),

        se añaden sufijos incrementales (_1, _2, _3...) hasta encontrar un nombre libre.



    Args:

        base_name (str): Nombre base del archivo sin extensión.

        directory (str): Carpeta donde se guardará el archivo.

        extension (str): Extensión del archivo (por defecto '.csv').



    Return:

        str: Ruta completa del archivo garantizado como único.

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

"""

Función de lectura y preprocesamiento inicial del archivo vectorial (.shp).



Propósito:

    Cargar el shapefile que contiene los polígonos.

    Verificar y/o crear el campo ID único (id_pol).

    Arreglar geometrías potencialmente inválidas mediante buffer(0),

    lo cual evita errores posteriores en las operaciones espaciales.



Args:

    No recibe argumentos porque utiliza la ruta global VECTOR_PATH.



Return:

    GeoDataFrame: Conjunto de polígonos corregidos, con ID único y geometrías válidas.

"""



def aggregate_band(df_group, band_prefix):

    """Calcula la media y desviacion estandar ponderada de una banda (R G O B) para un poligono."""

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

"""

Función de lectura y preprocesamiento inicial del archivo vectorial (.shp).



Propósito:

    Cargar el shapefile que contiene los polígonos.

    Verificar y/o crear el campo ID único (id_pol).

    Arreglar geometrías potencialmente inválidas mediante buffer(0),

    lo cual evita errores posteriores en las operaciones espaciales.



Args:

    No recibe argumentos porque utiliza la ruta global VECTOR_PATH.



Return:

    GeoDataFrame: Conjunto de polígonos corregidos, con ID único y geometrías válidas.

"""



def load_and_prepare_vectorial():

    print("1. Cargando y preparando shapefile...")

    try:

        gdf = gpd.read_file(VECTOR_PATH)

    except Exception as e:

        raise Exception(f"No se pudo cargar el shapefile en {VECTOR_PATH}. Error: {e}")



    #  Asegurar el campo de ID único,

    if ID_FIELD not in gdf.columns:

        print(f"   ⚠ Columna '{ID_FIELD}' no encontrada. Creando nueva columna de índice.")

        gdf[ID_FIELD] = range(1, len(gdf) + 1)

   

    gdf[ID_FIELD] = gdf[ID_FIELD].astype(str)

    gdf['geometry'] = gdf.geometry.buffer(0) # Arregla geometrías

    gdf = gdf.reset_index(drop=True)

   

    return gdf



#2.4

"""

Función que realiza el procesamiento geoespacial para un único archivo ráster (.tif).



Propósito:

    - Abrir el ráster y leer información fundamental (CRS, número de bandas, bounds).

    - Reproyectar los polígonos al CRS del ráster para asegurar compatibilidad espacial.

    - Calcular la intersección entre cada polígono y la extensión del ráster,

      permitiendo manejar rásteres parciales o teselados.

    - Aplicar estadísticas zonales (min, max, mean, std, count) banda por banda.

    - Devolver un DataFrame con resultados parciales listos para agregar.



Args:

    raster_path (str): Ruta al archivo ráster.

    gdf (GeoDataFrame): Polígonos vectoriales reproyectables y listos para procesar.



Return:

    pandas.DataFrame | None:

        - DataFrame con las estadísticas parciales del ráster para cada polígono intersectado.

        - None si ningún polígono intersecta con el ráster o si ocurre un error.

"""

def process_single_raster(raster_path, gdf):

    """Procesa un unico raster, calcula estadisticas zonales y devuelve resultados parciales."""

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

        print(f"   -> Ningún polígono válido intersecta con {raster_name}. Se omite.")

        return None

   

    # Calcular Estadísticas Zonales

    band_map = {1: 'R_', 2: 'G_', 3: 'B_'}

    band_results_list = []

    for band_idx in range(1, num_bands + 1):

        print(f"      Calculando estadísticas banda {band_idx}...")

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



    # Unir resultados de bandas y añadir metadatos

    df_bands = pd.concat(band_results_list, axis=1)

    df_bands[ID_FIELD] = gdf_for_stats[ID_FIELD].values

    # Usamos la nueva geometria de interseccion para el calculo del area

    df_bands['area_parcial'] = gdf_for_stats.geometry.area.values

    df_bands['raster'] = raster_name



    return df_bands



#2.5

"""

Función encargada de combinar todos los resultados parciales obtenidos

de múltiples archivos ráster.



Propósito:

    - Agrupar los resultados por polígono usando el identificador único (id_pol).

    - Para cada grupo (polígono), combinar sus estadísticas parciales mediante

      la función auxiliar aggregate_band(), generando estadísticas finales

      correctas y ponderadas.

    - Construir el DataFrame final con un registro por polígono.



Args:

    df_all_parts (DataFrame): Resultados parciales concatenados provenientes

                              de todos los rásteres procesados.



Return:

    pandas.DataFrame: Tabla final con estadísticas combinadas por cada polígono.

"""



def aggregate_all_results(df_all_parts):

    """Agrega resultados parciales de todos los rásters por polígono usando ponderación."""

    print("\n3. Agregando resultados por polígono (Ponderación)...")



    groups = df_all_parts.groupby(ID_FIELD)

    agg_records = []

   

    # Iterar por cada polígono y aplicar la agregación ponderada

    for pol_id, grp in groups:

        rec = {ID_FIELD: pol_id}

        rec['area_total_suma'] = grp['area_parcial'].sum()

        for prefix in ['R_', 'G_', 'B_']:

            # Aplica la función de agregación ponderada

            rec.update(aggregate_band(grp, prefix).to_dict())

        agg_records.append(rec)



    df_final = pd.DataFrame(agg_records)

   

    # Reordenar las columnas para poner ID_FIELD al inicio

    if ID_FIELD in df_final.columns:

        column_order = [ID_FIELD] + [col for col in df_final.columns if col != ID_FIELD]

        df_final = df_final[column_order]

       

    return df_final



#2.6

"""

Función encargada de producir el archivo CSV final con los resultados.



Propósito:

    - Construir un nombre de archivo único usando get_unique_filename().

    - Guardar el DataFrame final con todas las estadísticas combinadas.

    - Dejar disponible la ruta del archivo exportado.



Args:

    df_final (DataFrame): DataFrame con las estadísticas finales de cada polígono.



Return:

    str: Ruta absoluta del archivo CSV creado.

"""



def export_final_csv(df_final):

    """Guarda el DataFrame final en un archivo CSV único.

    """

    final_csv = get_unique_filename('estadisticas_combinadas_por_poligono', OUTPUT_DIR)

   

    df_final.to_csv(final_csv, index=False)

    print(f"\n4. Exportando resultados a CSV...")

    print(f"✅ CSV final guardado: {final_csv}")

   

    return final_csv



# FINAL DE METODOS

#=============================================================================================================





# === 3 PRINCIPAL (MAIN) ===



def main():

    print("=== INICIO DEL PROCESO SCP (MODULAR) ===")



    try:

        os.makedirs(OUTPUT_DIR, exist_ok=True)

       

        #PASO A PASO LLAMADA A FUNCIONES



        # A) Cargar Vectorial y Preparación

        gdf = load_and_prepare_vectorial()



        # B) Obtener la lsta de Rásters, .glob devuelve la lista de files con esa terminacion,

        # (TIFF y TIF) ambas son extensiones para el mismo formato de archivo, Tagged Image File Format.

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

       

        # F) Guardar CSV final

        export_final_csv(df_final)



        print("\n===  PROCESO COMPLETADO EXITOSAMENTE ===")



    except Exception as e:

        print(f"\n ERROR CRÍTICO: {e}")

       



# ===  ===

# ===  ===





# === 4 EJECUCIÓN DEL SCRIPT ===

if __name__ == "__main__":

    main()