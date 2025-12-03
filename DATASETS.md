#  Datasets - Clasificador de Emociones

Este proyecto requiere datasets de análisis de sentimientos para entrenar los modelos.

## Datasets Recomendados

### 1. IMDb Movie Reviews
- **Fuente**: [Stanford AI Lab](https://ai.stanford.edu/~amaas/data/sentiment/)
- **Descripción**: 50,000 reseñas de películas etiquetadas como positivas o negativas
- **Tamaño**: ~80MB
- **Formato**: Texto plano

**Descarga Manual:**
```bash
# Crear directorio para datos
mkdir -p data/raw/imdb

# Descargar desde: https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz
# Extraer en data/raw/imdb/
```

**Descarga con Python:**
```python
import urllib.request
import tarfile
import os

url = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
output_path = "data/raw/imdb/aclImdb_v1.tar.gz"

os.makedirs("data/raw/imdb", exist_ok=True)
urllib.request.urlretrieve(url, output_path)

# Extraer
with tarfile.open(output_path, "r:gz") as tar:
    tar.extractall("data/raw/imdb/")
```

### 2. Twitter Sentiment Analysis Dataset
- **Fuente**: [Kaggle](https://www.kaggle.com/datasets/kazanova/sentiment140)
- **Descripción**: 1.6 millones de tweets etiquetados (0=negativo, 2=neutro, 4=positivo)
- **Tamaño**: ~80MB
- **Formato**: CSV

**Descarga desde Kaggle:**
1. Crear cuenta en Kaggle
2. Descargar dataset: `sentiment140`
3. Colocar en `data/raw/twitter/`

**Estructura esperada:**
```
data/raw/
 imdb/
    aclImdb/
        train/
           pos/
           neg/
        test/
            pos/
            neg/
 twitter/
     training.1600000.processed.noemoticon.csv
```

## Datasets Alternativos

### Sentiment140
- **Kaggle**: https://www.kaggle.com/datasets/kazanova/sentiment140
- **Comando**: `kaggle datasets download -d kazanova/sentiment140 -p data/raw/twitter/`

### Amazon Product Reviews
- **Fuente**: Varios datasets en Kaggle
- **Búsqueda**: "amazon reviews sentiment"

## Notas

- Los datasets pueden ser grandes, asegúrate de tener espacio suficiente
- Algunos datasets requieren registro en Kaggle
- Verifica las licencias de uso de cada dataset






