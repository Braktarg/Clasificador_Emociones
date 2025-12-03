"""
Script para ejecutar el preprocesamiento de datos (equivalente al notebook 02).
"""

import os
import sys
import glob
import pandas as pd
from pathlib import Path

# Agregar src al path
sys.path.append('.')
from src.preprocessing import preprocesar_completo

def cargar_datos_imdb(data_dir='data/raw/imdb/aclImdb'):
    """
    Carga los datos de IMDb desde archivos de texto.
    
    Args:
        data_dir: Directorio base de los datos de IMDb
        
    Returns:
        tuple: (df_train, df_test) DataFrames con texto y etiquetas
    """
    textos = []
    etiquetas = []
    splits = []
    
    # Cargar datos de entrenamiento
    for split in ['train', 'test']:
        for sentimiento in ['pos', 'neg']:
            ruta = os.path.join(data_dir, split, sentimiento, '*.txt')
            archivos = glob.glob(ruta)
            
            print(f" Cargando {split}/{sentimiento}: {len(archivos)} archivos")
            
            for archivo in archivos:
                with open(archivo, 'r', encoding='utf-8') as f:
                    texto = f.read()
                    textos.append(texto)
                    etiquetas.append(sentimiento)
                    splits.append(split)
    
    # Crear DataFrame
    df = pd.DataFrame({
        'text': textos,
        'label': etiquetas,
        'split': splits
    })
    
    # Separar en train y test
    df_train = df[df['split'] == 'train'].drop('split', axis=1).reset_index(drop=True)
    df_test = df[df['split'] == 'test'].drop('split', axis=1).reset_index(drop=True)
    
    return df_train, df_test

def main():
    """Función principal."""
    print("=" * 60)
    print(" PREPROCESAMIENTO DE DATOS - CLASIFICADOR DE EMOCIONES")
    print("=" * 60)
    
    # 1. Cargar datos
    print("\n Paso 1: Cargando datos de IMDb...")
    try:
        df_train_raw, df_test_raw = cargar_datos_imdb()
        print(f"\n Datos cargados:")
        print(f"   - Entrenamiento: {len(df_train_raw)} muestras")
        print(f"   - Prueba: {len(df_test_raw)} muestras")
        print(f"\n Distribución de etiquetas (train):")
        print(df_train_raw['label'].value_counts())
    except Exception as e:
        print(f" Error cargando datos: {e}")
        print(" Verifica que el dataset de IMDb esté en data/raw/imdb/aclImdb/")
        return
    
    # 2. Preprocesar
    print("\n Paso 2: Preprocesando textos...")
    print("   Esto puede tardar varios minutos...\n")
    
    # Guardar ejemplo original
    ejemplo_original = df_train_raw['text'].iloc[0] if len(df_train_raw) > 0 else ""
    
    # Preprocesar textos de entrenamiento
    print(" Preprocesando datos de entrenamiento...")
    df_train = df_train_raw.copy()
    
    # Usar tqdm para mostrar progreso
    try:
        from tqdm import tqdm
        tqdm.pandas(desc="Procesando textos de entrenamiento")
        df_train['text'] = df_train['text'].progress_apply(preprocesar_completo)
    except:
        # Si no hay tqdm, usar apply normal
        df_train['text'] = df_train['text'].apply(preprocesar_completo)
    
    # Preprocesar textos de prueba
    print(" Preprocesando datos de prueba...")
    df_test = df_test_raw.copy()
    
    try:
        from tqdm import tqdm
        tqdm.pandas(desc="Procesando textos de prueba")
        df_test['text'] = df_test['text'].progress_apply(preprocesar_completo)
    except:
        df_test['text'] = df_test['text'].apply(preprocesar_completo)
    
    print("\n Preprocesamiento completado")
    if len(df_train) > 0:
        print(f"\n Ejemplo de texto preprocesado:")
        print(f"   Original: {ejemplo_original[:100] if len(ejemplo_original) > 0 else 'N/A'}...")
        print(f"   Preprocesado: {df_train['text'].iloc[0][:100] if len(df_train['text'].iloc[0]) > 0 else 'N/A'}...")
    
    # 3. Guardar datos
    print("\n Paso 3: Guardando datos preprocesados...")
    os.makedirs('data/processed', exist_ok=True)
    
    df_train.to_csv('data/processed/train_processed.csv', index=False)
    df_test.to_csv('data/processed/test_processed.csv', index=False)
    
    print(" Datos preprocesados guardados:")
    print(f"   - data/processed/train_processed.csv ({len(df_train)} muestras)")
    print(f"   - data/processed/test_processed.csv ({len(df_test)} muestras)")
    
    print("\n Resumen:")
    print(f"   - Total entrenamiento: {len(df_train)}")
    print(f"   - Total prueba: {len(df_test)}")
    print(f"\n   Distribución entrenamiento:")
    print(df_train['label'].value_counts())
    print(f"\n   Distribución prueba:")
    print(df_test['label'].value_counts())
    
    print("\n" + "=" * 60)
    print(" PREPROCESAMIENTO COMPLETADO")
    print("=" * 60)
    print("\n Próximo paso: Ejecuta el notebook 03_Modelos_Basicos.ipynb")

if __name__ == "__main__":
    main()

