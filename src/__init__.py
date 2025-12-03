"""
Módulo src para el Clasificador de Emociones.
"""

from .preprocessing import (
    limpiar_texto,
    eliminar_stopwords,
    lematizar_texto,
    preprocesar_completo
)

from .models import (
    entrenar_naive_bayes,
    entrenar_svm,
    entrenar_random_forest,
    entrenar_logistic_regression,
    evaluar_modelo,
    guardar_modelo,
    cargar_modelo
)

from .evaluation import (
    calcular_metricas_completas,
    visualizar_matriz_confusion,
    generar_reporte_detallado,
    comparar_modelos,
    visualizar_comparacion_modelos,
    visualizar_curva_roc,
    evaluar_modelo_completo,
    guardar_resultados
)

__all__ = [
    'limpiar_texto',
    'eliminar_stopwords',
    'lematizar_texto',
    'preprocesar_completo',
    'entrenar_naive_bayes',
    'entrenar_svm',
    'entrenar_random_forest',
    'entrenar_logistic_regression',
    'evaluar_modelo',
    'guardar_modelo',
    'cargar_modelo',
    'calcular_metricas_completas',
    'visualizar_matriz_confusion',
    'generar_reporte_detallado',
    'comparar_modelos',
    'visualizar_comparacion_modelos',
    'visualizar_curva_roc',
    'evaluar_modelo_completo',
    'guardar_resultados'
]

