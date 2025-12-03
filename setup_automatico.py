"""
Script de configuración automática (sin preguntas).
Descarga e instala todo lo necesario automáticamente.
"""

import os
import sys
import subprocess
import nltk

def instalar_dependencias():
    """Instala las dependencias del proyecto."""
    print(" Instalando dependencias...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], 
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(" Dependencias instaladas")
        return True
    except:
        print("  Error instalando dependencias (puede que ya estén instaladas)")
        return False

def descargar_recursos_nltk():
    """Descarga los recursos necesarios de NLTK."""
    print(" Descargando recursos de NLTK...")
    recursos = ['punkt', 'stopwords', 'wordnet', 'omw-1.4']
    
    for recurso in recursos:
        try:
            nltk.download(recurso, quiet=True)
        except:
            pass
    
    print(" Recursos de NLTK listos")

def crear_directorios():
    """Crea los directorios necesarios."""
    directorios = [
        'data/raw/imdb',
        'data/raw/twitter',
        'data/processed',
        'data/external',
        'models/saved_models',
    ]
    
    for directorio in directorios:
        os.makedirs(directorio, exist_ok=True)

def main():
    """Configuración automática."""
    print("=" * 60)
    print(" CONFIGURACIÓN AUTOMÁTICA")
    print("=" * 60)
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    crear_directorios()
    instalar_dependencias()
    descargar_recursos_nltk()
    
    print("\n Configuración completada")
    print(" Ejecuta: python download_datasets.py (si necesitas el dataset)")

if __name__ == "__main__":
    main()

