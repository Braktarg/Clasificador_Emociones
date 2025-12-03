"""
Script para descargar datasets del Clasificador de Emociones.
"""

import os
import urllib.request
import tarfile
import zipfile
from pathlib import Path

def crear_directorios():
    """Crea los directorios necesarios."""
    os.makedirs("data/raw/imdb", exist_ok=True)
    os.makedirs("data/raw/twitter", exist_ok=True)
    print(" Directorios creados")

def descargar_imdb():
    """Descarga el dataset de IMDb."""
    print("\n Descargando IMDb Movie Reviews...")
    url = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
    output_path = "data/raw/imdb/aclImdb_v1.tar.gz"
    
    try:
        print("   Descargando archivo (esto puede tardar varios minutos)...")
        urllib.request.urlretrieve(url, output_path)
        print("    Descarga completada")
        
        print("   Extrayendo archivo...")
        with tarfile.open(output_path, "r:gz") as tar:
            tar.extractall("data/raw/imdb/")
        print("    Extracción completada")
        
        # Eliminar archivo comprimido para ahorrar espacio
        os.remove(output_path)
        print("    Dataset IMDb listo en data/raw/imdb/aclImdb/")
        
    except Exception as e:
        print(f"    Error al descargar IMDb: {e}")
        print("    Intenta descargar manualmente desde:")
        print("   https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz")

def descargar_twitter():
    """Descarga el dataset de Twitter usando kagglehub."""
    print("\n Descargando Twitter Sentiment Dataset...")
    
    try:
        import kagglehub
        
        print("   Descargando dataset desde Kaggle (esto puede tardar varios minutos)...")
        path = kagglehub.dataset_download("kazanova/sentiment140")
        
        print(f"    Dataset descargado en: {path}")
        
        # Buscar el archivo CSV principal
        import glob
        csv_files = glob.glob(os.path.join(path, "*.csv"))
        
        if csv_files:
            # Mover el archivo principal a nuestro directorio
            import shutil
            archivo_principal = csv_files[0]  # Generalmente es el único CSV
            destino = "data/raw/twitter/training.1600000.processed.noemoticon.csv"
            os.makedirs("data/raw/twitter", exist_ok=True)
            shutil.copy2(archivo_principal, destino)
            print(f"    Archivo copiado a: {destino}")
        else:
            print("     No se encontró archivo CSV en el dataset descargado")
            print(f"    Revisa manualmente el contenido en: {path}")
            
    except ImportError:
        print("     kagglehub no está instalado")
        print("    Instálalo con: pip install kagglehub")
        print("\n   Alternativa manual:")
        print("   1. Crea una cuenta en https://www.kaggle.com/")
        print("   2. Ve a: https://www.kaggle.com/datasets/kazanova/sentiment140")
        print("   3. Descarga el dataset")
        print("   4. Coloca 'training.1600000.processed.noemoticon.csv' en data/raw/twitter/")
    except Exception as e:
        print(f"    Error al descargar Twitter dataset: {e}")
        print("    Intenta descargar manualmente desde Kaggle")

def main():
    """Función principal."""
    print("=" * 60)
    print("DESCARGANDO DATASETS - CLASIFICADOR DE EMOCIONES")
    print("=" * 60)
    
    crear_directorios()
    descargar_imdb()
    descargar_twitter()
    
    print("\n" + "=" * 60)
    print(" Proceso completado")
    print("=" * 60)
    print("\n Notas:")
    print("   - IMDb: Descargado y listo para usar")
    print("   - Twitter: Requiere descarga manual desde Kaggle")

if __name__ == "__main__":
    main()




