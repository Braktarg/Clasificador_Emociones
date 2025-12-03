# Clasificador de Emociones en Texto

Proyecto de análisis de sentimientos usando Machine Learning. Clasifica textos como positivos o negativos, con posibilidad de extender a emociones más específicas.

## Objetivo

El objetivo es crear un modelo que pueda identificar el sentimiento en diferentes tipos de texto:
- Clasificación básica: positivo vs negativo (implementado)
- Extensión futura: emociones específicas (ira, alegría, miedo, etc.)
- Aplicable a reviews, tweets, comentarios

## Datasets

- **IMDb Reviews**: Dataset de reseñas de películas con etiquetas positivas/negativas
- **Twitter Sentiment**: Dataset de tweets con análisis de sentimientos
- **Emotion Dataset**: Dataset extendido con emociones más finas

**Ver [DATASETS.md](DATASETS.md) para instrucciones de descarga**

## Características

- Clasificación binaria: positivo/negativo (implementado)
- Preprocesamiento de texto: limpieza, tokenización, lematización
- Múltiples modelos: Naive Bayes, SVM, Random Forest, Logistic Regression
- Modelos avanzados: LSTM y BERT (opcionales, requieren más recursos)
- Evaluación completa con métricas estándar

## Requisitos

- Python 3.8+
- Jupyter Notebook o Google Colab
- Datasets: IMDb Reviews, Twitter Sentiment

## Instalación

### Configuración Rápida (Recomendado)

```bash
# Configuración automática (instala dependencias y descarga recursos)
python setup_automatico.py

# Verificar que todo esté listo
python verificar_setup.py
```

### Instalación Manual

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Descargar recursos de NLTK (se hace automáticamente, pero puedes ejecutarlo manualmente)
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"

# 3. Descargar datasets (opcional, solo si no tienes el dataset IMDb)
python download_datasets.py
```

## Dependencias

Ver `requirements.txt` para la lista completa de dependencias.

## Estructura del Proyecto

```
Clasificador_Emociones/
 notebooks/
    01_Exploracion_Datos.ipynb
    02_Preprocesamiento.ipynb
    03_Modelos_Basicos.ipynb
    04_Modelos_Avanzados.ipynb
    05_Evaluacion_Comparacion.ipynb
 data/
    raw/          # Datos originales
    processed/    # Datos preprocesados
    external/     # Datasets externos
 models/
    saved_models/ # Modelos entrenados
 src/
    preprocessing.py
    models.py
    evaluation.py
 requirements.txt
 README.md
```

## Uso

### Flujo de Trabajo Completo

1. **Configuración Inicial** (solo la primera vez):
   ```bash
   python setup_automatico.py
   python verificar_setup.py
   ```

2. **Exploración de Datos**: Ejecuta `01_Exploracion_Datos.ipynb` para entender los datasets

3. **Preprocesamiento**: Ejecuta `02_Preprocesamiento.ipynb` para limpiar y preparar los datos
   - Carga los datos de IMDb
   - Aplica preprocesamiento (limpieza, stopwords, lematización)
   - Guarda datos procesados en CSV

4. **Entrenamiento Básico**: Ejecuta `03_Modelos_Basicos.ipynb` para modelos simples
   - Entrena: Naive Bayes, SVM, Random Forest, Logistic Regression
   - Guarda modelos y vectorizador

5. **Entrenamiento Avanzado** (Opcional): Ejecuta `04_Modelos_Avanzados.ipynb` para modelos deep learning
   - LSTM, BERT, DistilBERT
   - Requiere más tiempo y recursos

6. **Evaluación**: Ejecuta `05_Evaluacion_Comparacion.ipynb` para comparar todos los modelos

## Modelos Implementados

### Modelos Básicos
- **Naive Bayes**: Clasificador probabilístico rápido
- **SVM (Support Vector Machine)**: Clasificador de margen máximo
- **Random Forest**: Ensemble de árboles de decisión
- **Logistic Regression**: Regresión logística para clasificación

### Modelos Avanzados
- **LSTM**: Red neuronal recurrente para secuencias
- **BERT**: Transformer pre-entrenado para NLP
- **DistilBERT**: Versión ligera de BERT
- **RoBERTa**: Optimización de BERT

## Métricas de Evaluación

- Accuracy (Precisión)
- Precision (Precisión por clase)
- Recall (Sensibilidad)
- F1-Score (Media armónica)
- Matriz de Confusión
- Reporte de Clasificación

## Extensiones Futuras

- [ ] Análisis de emociones más finas (8 emociones básicas)
- [ ] Análisis de sentimientos en tiempo real
- [ ] API REST para clasificación
- [ ] Interfaz web con Gradio/Streamlit
- [ ] Análisis de emociones en múltiples idiomas
- [ ] Visualización interactiva de resultados

## Autor

**Eduardo Troncoso** - Estudiante de Ingeniería Informática

- LinkedIn: [eduardo-tr](https://www.linkedin.com/in/eduardo-tr/)
- GitHub: [Braktarg](https://github.com/Braktarg)

## Licencia

Este proyecto es de código abierto y está disponible para fines educativos.

