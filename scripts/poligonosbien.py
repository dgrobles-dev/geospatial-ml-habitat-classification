import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score
import rasterio
from rasterio.windows import Window
from rasterio.transform import from_bounds
import rasterio.features
import fiona
import os
import sys
import time
import warnings
import geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon

import config

# Ignorar advertencias de GeoPandas
warnings.filterwarnings('ignore', 'GeoSeries.isna', UserWarning)
warnings.filterwarnings('ignore', 'The CRS is of type geographic', UserWarning)

# Aumentar la recursión para evitar errores de memoria en numpy/sklearn
sys.setrecursionlimit(2000)


# === 1. CONFIGURACIÓN Y MAPPING ===

CSV_INPUT_PATH = config.CSV_INPUT_PATH
RASTER_INPUT_PATH = config.RASTER_INPUT_PATH
OUTPUT_DIR = config.OUTPUT_DIR
RASTER_OUTPUT_PATH_CROP = config.RASTER_OUTPUT_PATH_CROP
SHAPEFILE_OUTPUT_PATH_INTERMEDIATE = config.SHAPEFILE_OUTPUT_PATH_INTERMEDIATE
SHAPEFILE_FINAL_OUTPUT_PATH = config.SHAPEFILE_FINAL_OUTPUT_PATH

# Parámetros del Proceso

RUN_AS_CROP_TEST = config.RUN_AS_CROP_TEST
TILE_SIZE = config.TILE_SIZE
CROP_WIDTH = config.CROP_WIDTH
CROP_HEIGHT = config.CROP_HEIGHT
CLEANUP_THRESHOLD_SQM = config.CLEANUP_THRESHOLD_SQM
ID_FIELD = config.ID_FIELD
CODE_FIELD = config.CODE_FIELD
FUNCTIONAL_CLASS_FIELD = config.FUNCTIONAL_CLASS_FIELD

# Características y Modelo

STATS_FEATURES = config.STATS_FEATURES
INDICES_TO_CALCULATE = config.INDICES_TO_CALCULATE
MIN_SAMPLES_THRESHOLD = config.MIN_SAMPLES_THRESHOLD
XGB_PARAMS = config.XGB_PARAMS
DEFAULT_CLASS = config.DEFAULT_CLASS
PREFIX_TO_FUNCTIONAL_GROUP = config.PREFIX_TO_FUNCTIONAL_GROUP

ALL_FEATURES = STATS_FEATURES + INDICES_TO_CALCULATE # 9 características

# === 2. FUNCIONES DE INGENIERÍA DE CARACTERÍSTICAS ===

def calculate_indices(df):
    """
    Calcula los SEIS índices espectrales para cada fila del DataFrame.
    Asume que las columnas 'R_Mean', 'G_Mean', 'B_Mean' existen.
    """

    R = df['R_Mean']
    G = df['G_Mean']
    B = df['B_Mean']
    
    # Manejo de sum_rgb
    sum_rgb = R + G + B
    # Reemplazar 0 con un valor muy pequeño (epsilon) para evitar ZeroDivisionWarning en índices
    sum_rgb_safe = np.where(sum_rgb == 0, 1e-6, sum_rgb) 

    # Índices
    df['ExG'] = 2 * G - R - B
    
    # Saturación (adaptación simplificada de IHS o similar para reflectancia)
    df['Saturation'] = 1 - (3 * np.minimum.reduce([R, G, B]) / sum_rgb_safe)
    df['Brightness'] = sum_rgb / 3
    
    ex_red = 1.4 * R - G
    df['ExGR'] = df['ExG'] - ex_red
    
    # VARI: Denominador (G + R - B)
    denominator_vari = G + R - B
    df['VARI'] = np.where(denominator_vari != 0, (G - R) / denominator_vari, 0)
    
    # NDI: Denominador (G + R)
    denominator_ndi = G + R
    df['NDI'] = np.where(denominator_ndi != 0, (G - R) / denominator_ndi, 0)

    return df

# === 3. FUNCIONES DE ENTRENAMIENTO Y PREDICCIÓN ===

def load_prepare_train_model():
    """Carga, prepara los datos de polígonos, CALCULA LOS ÍNDICES y entrena el modelo XGBoost."""

    # Carga y limpieza
    df = pd.read_csv(CSV_INPUT_PATH)

    # Aseguramos que las columnas de estadística existan antes de calcular índices
    required_stats = ['R_Mean', 'G_Mean', 'B_Mean', CODE_FIELD]
    df_clean = df.dropna(subset=required_stats).copy()

    # Calcular los índices para el conjunto de entrenamiento
    df_clean = calculate_indices(df_clean)

    # Convertir el código HIC a string para la clasificación multiclase
    df_clean[CODE_FIELD] = df_clean[CODE_FIELD].astype(str)

    # Filtrado de clases (< 5 muestras)
    counts = df_clean[CODE_FIELD].value_counts()
    valid_codes = counts[counts >= MIN_SAMPLES_THRESHOLD].index
    df_final = df_clean[df_clean[CODE_FIELD].isin(valid_codes)].copy()

    print(f"1. ⚙️ Entrenamiento XGBoost: {len(valid_codes)} clases validadas (HIC > {MIN_SAMPLES_THRESHOLD} muestras).")
    print(f"   -> El modelo se entrenará con {len(ALL_FEATURES)} características: {', '.join(ALL_FEATURES)}")

    # X ahora solo contendrá las 9 características definidas en ALL_FEATURES
    X = df_final[ALL_FEATURES].values
    y = df_final[CODE_FIELD].values

    # Escalado de Datos
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X) # El escalador aprende de estos datos

    # --- DEBUG: Comprobar la media y desviación estándar de la primera característica (R_Mean) del training set ---
    print(
        f"   -> DEBUG (Training): R_Mean después de fit_transform: Media={np.mean(X_scaled[:, 0]):.4f}, Std={np.std(X_scaled[:, 0]):.4f}"
    )

    # División Train/Test (Para obtener métricas)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, stratify=y, random_state=42
    )

    # Ponderación de Muestras (CLAVE para clases pequeñas)
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)

    # Mapeo de etiquetas string a enteros (Requisito de XGBoost)
    unique_labels = np.unique(y_train)
    label_mapping = {label: i for i, label in enumerate(unique_labels)}
    y_train_encoded = np.array([label_mapping[label] for label in y_train])

    # Entrenamiento
    xgb_model = XGBClassifier(
        n_jobs=-1,
        num_class=len(unique_labels),
        **XGB_PARAMS
    )
    xgb_model.fit(X_train, y_train_encoded, sample_weight=sample_weights)

    # Evaluación (Opcional, solo para verificación)
    # Solo se evalúan las etiquetas que existen en el conjunto de prueba
    test_labels_encoded = []
    for label in y_test:
        if label in label_mapping:
            test_labels_encoded.append(label_mapping[label])
        else:
            # Esto no debería pasar si stratify=y funciona correctamente en train_test_split
            print(f"Advertencia: Etiqueta '{label}' en el test set no está en el mapping.")
    
    if test_labels_encoded:
        X_test_valid = X_test[np.isin(y_test, unique_labels)]
        y_test_valid = y_test[np.isin(y_test, unique_labels)]
        y_test_encoded_valid = np.array(test_labels_encoded)
        
        y_pred_encoded = xgb_model.predict(X_test_valid)

        reverse_mapping = {i: label for label, i in label_mapping.items()}
        y_pred = np.array([reverse_mapping[i] for i in y_pred_encoded])

        acc = accuracy_score(y_test_valid, y_pred)
        print(f"   -> ✅ XGBoost Precisión en Test Set (HIC {len(unique_labels)} Clases): {acc*100:.2f}%")
    else:
        print("   -> ⚠️ ADVERTENCIA: No hay etiquetas válidas en el conjunto de prueba para evaluar la precisión.")
        reverse_mapping = {i: label for label, i in label_mapping.items()}


    # Devolver el mapeo inverso (de índice numérico a código HIC string)
    return xgb_model, scaler, reverse_mapping

# === 4. FUNCIONES DE RECLASIFICACIÓN Y CLASIFICACIÓN (CROP) ===

def get_functional_class(hic_code):
    """Obtiene el grupo funcional basándose en el primer dígito del código HIC."""
    if not isinstance(hic_code, str) or not hic_code:
        return DEFAULT_CLASS

    # El código HIC es un string como '6510.0'. Tomamos el primer carácter.
    first_digit = hic_code[0]

    # Asignar el ID numérico del grupo funcional (3, 4, 6, 7, 8, 9)
    return PREFIX_TO_FUNCTIONAL_GROUP.get(first_digit, DEFAULT_CLASS)

def _get_functional_map(hic_array):
    """Aplica el mapeo basado en el primer dígito del HIC a la matriz de predicción."""
    # Usar np.vectorize para aplicar la función a cada elemento de la matriz
    vectorized_map = np.vectorize(get_functional_class)
    functional_map = vectorized_map(hic_array)
    # Convertir el resultado a np.uint8 para guardarlo eficientemente en GeoTIFF
    return functional_map.astype(np.uint8)

def find_data_start_point(raster_path, crop_width, crop_height, tile_size=512):
    """
    Busca la posición (col_off, row_off) más cercana al centro del GeoTIFF
    que contenga datos (no ceros) para comenzar el corte.
    """
    print("   -> Buscando el punto inicial con datos (no-cero) en el ráster...")
    try:
        with rasterio.open(raster_path) as src:

            # 1. Definir la zona de búsqueda: una cuadrícula de 10x10 alrededor del centro.
            num_samples = 10
            
            # Máximo offset permitido para que quepa el tile completo
            max_col_start = max(0, src.width - tile_size)
            max_row_start = max(0, src.height - tile_size)
            
            # Crear los puntos de inicio (offset) para la búsqueda (de 0 hasta el máximo offset)
            search_range_cols = np.unique(np.clip(np.linspace(0, max_col_start, num=num_samples, dtype=int), 0, max_col_start))
            search_range_rows = np.unique(np.clip(np.linspace(0, max_row_start, num=num_samples, dtype=int), 0, max_row_start))
            
            # Centro ideal del GeoTIFF
            center_col = src.width // 2
            center_row = src.height // 2

            best_col_off = -1
            best_row_off = -1
            min_distance = float('inf')

            # 2. Buscar en la cuadrícula 10x10 el tile con datos más cercano al centro
            for r in search_range_rows:
                for c in search_range_cols:

                    window = Window(c, r, tile_size, tile_size)
                    # Leer solo la primera banda para verificar si hay datos
                    bands_data = src.read(1, window=window)

                    if bands_data.size > 0 and np.max(bands_data) > 0:

                        # Calculamos la distancia al centro del ráster
                        tile_center_c = c + tile_size // 2
                        tile_center_r = r + tile_size // 2
                        distance = np.sqrt(
                            (tile_center_c - center_col)**2 + (tile_center_r - center_row)**2
                        )

                        if distance < min_distance:
                            min_distance = distance

                            # Calculamos el offset para centrar el crop de 4000x4000 en el tile encontrado
                            col_start = tile_center_c - crop_width // 2
                            row_start = tile_center_r - crop_height // 2

                            # Asegurar límites: el offset no puede ser negativo y el final no puede exceder el ráster
                            best_col_off = max(0, min(src.width - crop_width, col_start))
                            best_row_off = max(0, min(src.height - crop_height, row_start))

            if best_col_off != -1:
                print(
                    "   -> ✅ Datos encontrados y centrado alrededor del punto de datos más cercano al centro."
                )
                return best_col_off, best_row_off
            else:
                # Si no se encontró nada, usar el centro del ráster original como último recurso.
                default_col = max(0, min(src.width - crop_width, src.width // 2 - crop_width // 2))
                default_row = max(0, min(src.height - crop_height, src.height // 2 - crop_height // 2))
                print(
                    "   -> ⚠️ ADVERTENCIA: No se encontraron datos. Usando el centro geométrico por defecto."
                )
                return default_col, default_row

    except Exception as e:
        print(f"❌ ERROR buscando el punto inicial de datos: {e}")
        return None, None


def classify_and_map_raster_crop(model, scaler, mapping):
    """
    Procesa una zona de prueba (CROP) del GeoTIFF usando Tiling y guarda el GeoTIFF de salida.
    """
    print("2. 🏞️ Iniciando clasificación a nivel de píxel del GeoTIFF (Modo CROP TILING de prueba)...")

    # 0. Encontrar las coordenadas de inicio con datos reales
    input_start_col, input_start_row = find_data_start_point(
        RASTER_INPUT_PATH, CROP_WIDTH, CROP_HEIGHT, TILE_SIZE
    )

    if input_start_col is None:
        print(
            "❌ ERROR CRÍTICO: No se encontró ninguna zona de inicio válida en el GeoTIFF."
        )
        return

    try:
        with rasterio.open(RASTER_INPUT_PATH) as src:

            print(f"   -> Ráster original: {src.width} x {src.height} píxeles. CRS: {src.crs.to_string()}")

            crop_width = CROP_WIDTH
            crop_height = CROP_HEIGHT

            # 1. Definir la ventana (Window) de LECTURA inicial (en el ráster de entrada)
            crop_window_base = Window(
                input_start_col, input_start_row, crop_width, crop_height
            )

            # 2. Obtener los límites geográficos reales del crop (left, bottom, right, top)
            crop_bounds_tuple = src.window_bounds(crop_window_base)
            west, south, east, north = crop_bounds_tuple

            # 3. CREAR la nueva transformación Affine (CRUCIAL para la georreferenciación)
            # Se usa from_bounds que requiere bounds, width, y height.
            crop_transform = from_bounds(
                west=west,
                south=south,
                east=east,
                north=north,
                width=crop_width,
                height=crop_height
            )

            # 4. Preparar metadatos para el archivo de salida
            out_meta = src.meta.copy()
            out_meta.update({
                "driver": "GTiff",
                "count": 1,
                "dtype": rasterio.uint8,
                "nodata": DEFAULT_CLASS,
                "width": crop_width,
                "height": crop_height,
                "transform": crop_transform, # La transformación CORRECTA para el área recortada
                "crs": src.crs,
                "compress": 'lzw'
            })

            print(
                f"3. 🧩 Procesando la zona de prueba ({crop_width}x{crop_height}) en bloques de {TILE_SIZE}x{TILE_SIZE}..."
            )
            print(
                "4. 🔄 Aplicando Reclasificación HIC a Grupos Funcionales por Prefijo..."
            )

            # Calcular cuántos tiles necesitamos en X e Y
            num_cols = (crop_width + TILE_SIZE - 1) // TILE_SIZE
            num_rows = (crop_height + TILE_SIZE - 1) // TILE_SIZE
            total_tiles = num_cols * num_rows
            tile_count = 0

            # 5. Escribir el GeoTIFF de destino (con el tamaño del crop)
            with rasterio.open(RASTER_OUTPUT_PATH_CROP, "w", **out_meta) as dest:

                # Bucle de procesamiento por tiles
                for i in range(num_rows):
                    for j in range(num_cols):
                        tile_count += 1

                        # --- 1. Definir la ventana de LECTURA (en coordenadas del ráster original) ---
                        read_col_off = input_start_col + j * TILE_SIZE
                        read_row_off = input_start_row + i * TILE_SIZE

                        # Calcular el tamaño real del tile (para los bordes)
                        tile_width = min(TILE_SIZE, crop_width - j * TILE_SIZE)
                        tile_height = min(TILE_SIZE, crop_height - i * TILE_SIZE)

                        read_window = Window(
                            read_col_off, read_row_off, tile_width, tile_height
                        )

                        # A. Leer el bloque (solo 3 primeras bandas: RGB)
                        bands_data = src.read(range(1, 4), window=read_window)

                        # Verificar si el bloque tiene datos o está completo
                        if (
                            bands_data.size == 0
                            or bands_data.shape[0] < 3
                            or np.max(bands_data) == 0
                        ):
                            # Si no hay datos, llenar con la clase por defecto (0)
                            predicted_map = np.full(
                                (tile_height, tile_width), DEFAULT_CLASS, dtype=np.uint8
                            )
                        else:
                            R_band = bands_data[0, :, :]
                            G_band = bands_data[1, :, :]
                            B_band = bands_data[2, :, :]

                            # B. Preparar la matriz de características (RGB)
                            pixel_features = np.stack(
                                [
                                    R_band.ravel().astype(np.float32),
                                    G_band.ravel().astype(np.float32),
                                    B_band.ravel().astype(np.float32)
                                ],
                                axis=1
                            )

                            df_pixels = pd.DataFrame(
                                pixel_features, columns=['R_Mean', 'G_Mean', 'B_Mean']
                            )

                            # C. Ingeniería de Características (cálculo de 6 índices)
                            df_processed = calculate_indices(df_pixels.copy()) # Usar copy para evitar SettingWithCopyWarning

                            # D. Seleccionar y escalar las 9 características
                            X_pixels = df_processed[ALL_FEATURES].values
                            # USANDO EL SCALER ENTRENADO EN load_prepare_train_model
                            X_pixels_scaled = scaler.transform(X_pixels)

                            # E. Predicción y Mapeo
                            y_pred_encoded = model.predict(X_pixels_scaled)
                            # Convertir predicciones numéricas a código HIC string usando el mapeo inverso
                            y_pred_hic = np.array([mapping[i] for i in y_pred_encoded])
                            # Reclasificar el código HIC string al Grupo Funcional numérico
                            predicted_map_flat = _get_functional_map(y_pred_hic)
                            predicted_map = predicted_map_flat.reshape(
                                tile_height, tile_width
                            )

                        # --- 2. Definir la ventana de ESCRITURA (en coordenadas del ráster de SALIDA) ---
                        write_col_off = j * TILE_SIZE
                        write_row_off = i * TILE_SIZE
                        write_window = Window(
                            write_col_off, write_row_off, tile_width, tile_height
                        )

                        # F. Escribir el resultado
                        dest.write(predicted_map, 1, window=write_window)

                        # --- ACTUALIZACIÓN DE PROGRESO ---
                        percent = (tile_count / total_tiles) * 100
                        print(
                            f"   -> Progreso: {percent:.2f}% completado [{tile_count}/{total_tiles}]",
                            end='\r',
                            flush=True
                        )

                # Imprimir la línea final de progreso al 100%
                print(
                    f"   -> Progreso: 100.00% completado [{total_tiles}/{total_tiles}] [FIN]"
                )

            print(
                "\n=== 🏆 CLASIFICACIÓN Y GENERACIÓN DE GEOTIFF COMPLETADA (CROP TILING) ==="
            )
            print(
                f"5. 💾 GeoTIFF clasificado de la ZONA DE PRUEBA guardado en: {RASTER_OUTPUT_PATH_CROP}"
            )

    except Exception as e:
        print(
            f"\n❌ ERROR CRÍTICO durante el procesamiento del GeoTIFF (CROP TILING): {e}"
        )
        print("Asegúrate de que 'rasterio' está instalado y la ruta del GeoTIFF es correcta.")
        import traceback
        traceback.print_exc()

# --- MODIFICACIÓN EN VECTORIZACIÓN PARA EVITAR ERROR DE TRUNCAMIENTO DE SHAPEFILE ---

def vectorize_and_save_shapefile(raster_input_path, shapefile_output_path):
    """
    Lee el GeoTIFF clasificado y lo vectoriza a un Shapefile (.shp),
    excluyendo la clase NoData (0). Esta es la salida INTERMEDIA.
    Se usa el campo de nombre corto 'fclass'.
    """
    print("\n6. 🗺️ Iniciando Vectorización del GeoTIFF Clasificado (Salida Intermedia)...")
    try:
        # 1. Abrir el GeoTIFF clasificado
        with rasterio.open(raster_input_path) as src:
            image = src.read(1)
            # El valor nodata debe coincidir con DEFAULT_CLASS (0)
            nodata_value = src.nodata if src.nodata is not None else DEFAULT_CLASS

            # Definir la máscara (solo píxeles que no son NoData)
            mask = image != nodata_value

            # 2. Generar geometrías a partir del ráster
            # rasterio.features.shapes devuelve (geometría, valor de píxel)
            results = (
                # USAMOS 'fclass' EN LUGAR DE 'functional_c'
                {'properties': {FUNCTIONAL_CLASS_FIELD: int(v)}, 'geometry': s}
                for s, v in rasterio.features.shapes(
                    image, mask=mask, transform=src.transform
                )
            )

            # 3. Definir el esquema para el Shapefile (obligatorio para fiona)
            schema = {
                'geometry': 'Polygon',
                'properties': {
                    # USAMOS 'fclass' EN LUGAR DE 'functional_c'
                    FUNCTIONAL_CLASS_FIELD: 'int:3'
                } 
            }
            
            # 4. Convertir el generador 'results' a una lista para filtrar e identificar las geometrías válidas
            features_list = []
            for feature in results:
                # Excluir la clase por defecto (NoData/0) del Shapefile
                if feature['properties'][FUNCTIONAL_CLASS_FIELD] != DEFAULT_CLASS:
                    features_list.append(feature)


            # 5. Escribir las geometrías en un nuevo Shapefile
            with fiona.open(
                shapefile_output_path,
                'w',
                driver='ESRI Shapefile',
                crs=src.crs, # Usar el CRS del GeoTIFF
                schema=schema
            ) as sink:
                for feature in features_list:
                    sink.write(feature)

            print(
                f"   -> ✅ Vectorización completada. Shapefile intermedio en: {shapefile_output_path}"
            )

    except Exception as e:
        print(f"\n❌ ERROR CRÍTICO durante la Vectorización a Shapefile: {e}")
        print("Asegúrate de que 'fiona' está instalada y el archivo clasificado existe.")
        import traceback
        traceback.print_exc()


# === 6. FUNCIÓN DE LIMPIEZA Y FUSIÓN DE POLÍGONOS PEQUEÑOS (CORREGIDO) ===

def clean_shapefile_post_processing(filepath, area_threshold_sqm, output_filepath):
    """
    Carga el Shapefile intermedio, identifica polígonos pequeños por área
    y los fusiona con el polígono vecino más grande (misma clase).
    """
    print(
        f"\n7. 🧹 Iniciando Post-Procesamiento (Limpieza de Polígonos < {area_threshold_sqm} m²)..."
    )
    start_time = time.time()

    try:
        # Cargar el GeoDataFrame
        gdf = gpd.read_file(filepath)
    except Exception as e:
        print(f"❌ ERROR al cargar el Shapefile intermedio para la limpieza: {e}")
        return

    # Verificar si el GeoDataFrame está vacío
    if gdf.empty:
        print("   ADVERTENCIA: GeoDataFrame vacío. Limpieza omitida.")
        return

    # Proyección (se asume que el CRS es métrico, heredado del ráster)
    if not gdf.crs or not gdf.crs.is_projected:
        print(
            "   ADVERTENCIA: CRS no métrico. Las áreas (m²) podrían no ser precisas. Continúo..."
        )

    # Calcular el área de cada polígono
    # Aplicar .buffer(0.0) a las geometrías para corregir posibles errores de topología
    gdf['geometry'] = gdf.geometry.apply(lambda x: x.buffer(0.0))
    gdf['area_sqm'] = gdf.geometry.area

    # 1. Identificar polígonos grandes y pequeños
    large_polygons_mask = gdf['area_sqm'] >= area_threshold_sqm
    small_polygons = gdf[~large_polygons_mask].copy()
    large_polygons = gdf[large_polygons_mask].copy()
    
    # Reiniciar índices para un acceso más rápido a los polígonos grandes
    # y asegurar que el sindex se basa en un rango simple (0..N-1)
    large_polygons = large_polygons.reset_index(drop=True).copy()
    
    total_small_polygons = len(small_polygons)
    print(
        f"   -> Polígonos iniciales a disolver/descartar: {total_small_polygons}"
    )
    if total_small_polygons == 0:
        print("   -> No hay polígonos pequeños para fusionar.")
        final_gdf = large_polygons.drop(columns=['area_sqm'])
        final_gdf.to_file(output_filepath, driver='ESRI Shapefile')
        return

    merges_completed = 0

    # 2. Crear un índice espacial para acelerar las consultas de vecinos grandes
    sindex = large_polygons.sindex

    # 3. Iterar sobre los polígonos pequeños para fusionarlos
    for index_small, small_poly in small_polygons.iterrows():
        
        small_geom = small_poly.geometry
        # ERROR CORREGIDO: Usar FUNCTIONAL_CLASS_FIELD (que es 'fclass')
        small_class = small_poly[FUNCTIONAL_CLASS_FIELD]
        
        # Encontrar posibles vecinos grandes que intersectan o tocan (mediante el bounding box)
        possible_neighbors_indices = list(
            sindex.intersection(small_geom.bounds)
        )

        if not possible_neighbors_indices:
            continue

        # Obtener los vecinos potenciales grandes
        potential_neighbors = large_polygons.loc[possible_neighbors_indices]

        # Filtrar: 1) misma clase funcional, 2) intersección geométrica real
        # ERROR CORREGIDO: Usar FUNCTIONAL_CLASS_FIELD (que es 'fclass')
        touching_neighbors = potential_neighbors[
            (potential_neighbors[FUNCTIONAL_CLASS_FIELD] == small_class) &
            (potential_neighbors.geometry.intersects(small_geom) | potential_neighbors.geometry.touches(small_geom))
        ].copy()

        if not touching_neighbors.empty:
            # Identificar el vecino más grande (por área inicial)
            # idxmax() devuelve el índice local de large_polygons (0..N-1)
            largest_neighbor_index = touching_neighbors['area_sqm'].idxmax()

            # Realizar la fusión geométrica
            large_geom_current = large_polygons.loc[largest_neighbor_index, 'geometry']
            
            # Unión
            merged_geometry = large_geom_current.union(small_geom)
            
            # Manejar MultiPolygons resultantes (si la fusión crea huecos/partes desconectadas)
            if isinstance(merged_geometry, MultiPolygon):
                # Solo tomamos el polígono más grande para mantener la continuidad
                largest_part = max(merged_geometry.geoms, key=lambda p: p.area)
                merged_geometry = largest_part

            # Actualizar el polígono grande
            large_polygons.loc[largest_neighbor_index, 'geometry'] = merged_geometry
            large_polygons.loc[largest_neighbor_index, 'area_sqm'] = merged_geometry.area # Recalcular el área
            
            merges_completed += 1

    # 4. Crear el GeoDataFrame final (solo polígonos grandes/fusionados)
    final_gdf = large_polygons.copy()
    
    # 5. Guardar el resultado limpio
    # Eliminar la columna de área temporal y guardar el GeoDataFrame final
    final_gdf = final_gdf.drop(columns=['area_sqm'])
    
    # Guardar el GeoDataFrame final
    final_gdf.to_file(output_filepath, driver='ESRI Shapefile')

    print(
        f"   -> Fusión completada. Total de polígonos pequeños absorbidos: {merges_completed}"
    )
    print(f"   -> Número final de polígonos: {len(final_gdf)}")
    print(f"   -> ✅ Shapefile FINAL LIMPIO guardado en: {output_filepath}")
    print(
        f"   -> Tiempo total de limpieza: {time.time() - start_time:.2f} segundos"
    )


# === 7. MAIN EXECUTION ===

def main():
    """Función principal para ejecutar el flujo completo de entrenamiento, clasificación (CROP) y vectorización."""

    # Crear el directorio de salida si no existe
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    mode = "CROP TILING" if RUN_AS_CROP_TEST else "FULL TILING"
    print(
        f"================================================================================"
    )
    print(
        f"INICIO DEL PROCESO: CLASIFICACIÓN CON XGBOOST (Modo {mode} + Vectorización + Limpieza)"
    )
    print(f"RUTA DE SALIDA: {OUTPUT_DIR}")
    print(
        f"================================================================================"
    )

    # Comprobación de existencia de archivos de entrada
    if not os.path.exists(RASTER_INPUT_PATH):
        print(
            f"❌ ERROR: El archivo GeoTIFF de entrada no se encontró en la ruta: {RASTER_INPUT_PATH}"
        )
    elif not os.path.exists(CSV_INPUT_PATH):
        print(
            f"❌ ERROR: El archivo CSV de entrenamiento no se encontró en la ruta: {CSV_INPUT_PATH}"
        )
    else:
        try:
            # 1. Entrenar el modelo
            xgb_model, scaler, mapping = load_prepare_train_model()

            # 2. Clasificar y generar el GeoTIFF (Modo CROP TILING)
            classify_and_map_raster_crop(xgb_model, scaler, mapping)

            # 3. Vectorización y Limpieza (solo si se creó el GeoTIFF)
            if RUN_AS_CROP_TEST and os.path.exists(RASTER_OUTPUT_PATH_CROP):
                # Paso 3a: Vectorización inicial a un archivo intermedio
                vectorize_and_save_shapefile(
                    RASTER_OUTPUT_PATH_CROP, SHAPEFILE_OUTPUT_PATH_INTERMEDIATE
                )

                # Paso 3b: Limpieza de polígonos del archivo intermedio al archivo final
                # Solo procedemos si el Shapefile intermedio se creó correctamente
                try:
                    # Fiona escribe archivos con múltiples extensiones, debemos verificar si el .shp existe
                    if os.path.exists(SHAPEFILE_OUTPUT_PATH_INTERMEDIATE):
                        clean_shapefile_post_processing(
                            SHAPEFILE_OUTPUT_PATH_INTERMEDIATE,
                            CLEANUP_THRESHOLD_SQM,
                            SHAPEFILE_FINAL_OUTPUT_PATH
                        )
                    else:
                        print("\n❌ AVISO: No se encontró el Shapefile intermedio. Limpieza omitida.")
                finally:
                    # Opcional: Eliminar archivos intermedios (shp, shx, dbf, etc.) si es necesario
                    # Esto se deja al criterio del usuario para evitar borrar datos accidentalmente.
                    pass 
            else:
                print(
                    "\n❌ AVISO: El paso de vectorización y limpieza fue omitido porque el GeoTIFF clasificado no existe o no se detectó el modo CROP."
                )

        except ImportError:
            print(
                "\n❌ ERROR: Una librería necesaria no está instalada (numpy, pandas, xgboost, rasterio, fiona o geopandas)."
            )
            print(
                "Asegúrate de ejecutar: pip install pandas scikit-learn numpy xgboost rasterio fiona geopandas"
            )
        except Exception as e:
            print(f"\n❌ ERROR CRÍTICO durante el MAIN: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()