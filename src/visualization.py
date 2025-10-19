"""
Módulo de Visualización de Métricas para Comparación de Sistemas

Este módulo genera gráficas profesionales para:
- Comparar diferentes sistemas de búsqueda
- Analizar evolución temporal de métricas
- Visualizar distribuciones de scores
- Generar dashboards de evaluación

Requiere: matplotlib, seaborn, pandas
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from pathlib import Path


class MetricsVisualizer:
    """Generador de visualizaciones para métricas de evaluación"""

    def __init__(self, style='seaborn-v0_8-darkgrid', figsize=(12, 6)):
        """
        Args:
            style: Estilo de matplotlib
            figsize: Tamaño por defecto de figuras
        """
        self.style = style
        self.figsize = figsize
        self.colors = sns.color_palette("husl", 10)

        # Configurar estilo
        plt.style.use(style)
        sns.set_palette("husl")

    # ==================== COMPARACIÓN DE SISTEMAS ====================

    def plot_system_comparison(self,
                               system_metrics: Dict[str, Dict[str, float]],
                               metrics_to_plot: List[str] = None,
                               title: str = "Comparación de Sistemas",
                               save_path: Optional[str] = None):
        """
        Gráfica de barras comparando múltiples sistemas

        Args:
            system_metrics: Dict {system_name: {metric_name: value}}
            metrics_to_plot: Lista de métricas a graficar (None = todas)
            title: Título de la gráfica
            save_path: Ruta para guardar (opcional)

        Example:
            system_metrics = {
                "Sistema A": {"precision@5": 0.8, "recall@5": 0.6, "f1@5": 0.69},
                "Sistema B": {"precision@5": 0.9, "recall@5": 0.7, "f1@5": 0.79},
            }
        """
        # Convertir a DataFrame
        df = pd.DataFrame(system_metrics).T

        if metrics_to_plot:
            df = df[metrics_to_plot]

        # Crear figura
        fig, ax = plt.subplots(figsize=self.figsize)

        # Gráfica de barras agrupadas
        df.plot(kind='bar', ax=ax, width=0.8, rot=45)

        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Sistema', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.legend(title='Métricas', bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim(0, 1.0)

        # Añadir valores sobre las barras
        for container in ax.containers:
            ax.bar_label(container, fmt='%.3f', padding=3, fontsize=9)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Gráfica guardada en: {save_path}")

        plt.show()

    def plot_radar_comparison(self,
                              system_metrics: Dict[str, Dict[str, float]],
                              metrics: List[str],
                              title: str = "Comparación Multi-dimensional",
                              save_path: Optional[str] = None):
        """
        Gráfica de radar (spider chart) para comparación multi-dimensional

        Args:
            system_metrics: Dict {system_name: {metric_name: value}}
            metrics: Lista de métricas a incluir en el radar
            title: Título
            save_path: Ruta para guardar
        """
        num_vars = len(metrics)
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        angles += angles[:1]  # Cerrar el círculo

        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

        for idx, (system_name, system_data) in enumerate(system_metrics.items()):
            values = [system_data.get(metric, 0) for metric in metrics]
            values += values[:1]  # Cerrar el círculo

            ax.plot(angles, values, 'o-', linewidth=2,
                    label=system_name, color=self.colors[idx])
            ax.fill(angles, values, alpha=0.15, color=self.colors[idx])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, size=11)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], size=9)
        ax.grid(True, linestyle='--', alpha=0.7)

        plt.title(title, size=16, fontweight='bold', pad=20)
        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Gráfica guardada en: {save_path}")

        plt.show()

    # ==================== EVOLUCIÓN TEMPORAL ====================

    def plot_metric_evolution(self,
                              evolution_data: Dict[str, List[float]],
                              x_labels: List[str],
                              title: str = "Evolución de Métricas",
                              xlabel: str = "Iteración",
                              ylabel: str = "Score",
                              save_path: Optional[str] = None):
        """
        Gráfica de líneas mostrando evolución temporal de métricas

        Args:
            evolution_data: Dict {metric_name: [values_over_time]}
            x_labels: Etiquetas del eje X
            title: Título
            xlabel: Etiqueta eje X
            ylabel: Etiqueta eje Y
            save_path: Ruta para guardar

        Example:
            evolution_data = {
                "Precision@5": [0.6, 0.65, 0.7, 0.75, 0.8],
                "Recall@5": [0.5, 0.55, 0.6, 0.65, 0.7]
            }
            x_labels = ["v1", "v2", "v3", "v4", "v5"]
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        for idx, (metric_name, values) in enumerate(evolution_data.items()):
            ax.plot(x_labels, values, marker='o', linewidth=2,
                    label=metric_name, color=self.colors[idx])

        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.0)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Gráfica guardada en: {save_path}")

        plt.show()

    # ==================== DISTRIBUCIONES ====================

    def plot_score_distribution(self,
                                relevant_scores: List[float],
                                non_relevant_scores: List[float],
                                title: str = "Distribución de Scores: Relevantes vs No Relevantes",
                                save_path: Optional[str] = None):
        """
        Histogramas superpuestos mostrando distribución de scores

        Args:
            relevant_scores: Scores de documentos relevantes
            non_relevant_scores: Scores de documentos no relevantes
            title: Título
            save_path: Ruta para guardar
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        # Histogramas superpuestos
        ax.hist(relevant_scores, bins=30, alpha=0.6, label='Relevantes',
                color='green', edgecolor='black')
        ax.hist(non_relevant_scores, bins=30, alpha=0.6, label='No Relevantes',
                color='red', edgecolor='black')

        # Líneas de media
        ax.axvline(np.mean(relevant_scores), color='darkgreen',
                   linestyle='--', linewidth=2, label=f'Media Relevantes: {np.mean(relevant_scores):.3f}')
        ax.axvline(np.mean(non_relevant_scores), color='darkred',
                   linestyle='--', linewidth=2, label=f'Media No Relevantes: {np.mean(non_relevant_scores):.3f}')

        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Similarity Score', fontsize=12, fontweight='bold')
        ax.set_ylabel('Frecuencia', fontsize=12, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Gráfica guardada en: {save_path}")

        plt.show()

    # ==================== LATENCIA ====================

    def plot_latency_distribution(self,
                                  latencies: List[float],
                                  title: str = "Distribución de Latencia",
                                  save_path: Optional[str] = None):
        """
        Visualización de distribución de latencias con percentiles

        Args:
            latencies: Lista de latencias en ms
            title: Título
            save_path: Ruta para guardar
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Histograma
        ax1.hist(latencies, bins=50, edgecolor='black', alpha=0.7, color='skyblue')
        ax1.axvline(np.percentile(latencies, 50), color='orange',
                    linestyle='--', linewidth=2, label=f'P50: {np.percentile(latencies, 50):.1f}ms')
        ax1.axvline(np.percentile(latencies, 95), color='red',
                    linestyle='--', linewidth=2, label=f'P95: {np.percentile(latencies, 95):.1f}ms')
        ax1.axvline(np.percentile(latencies, 99), color='darkred',
                    linestyle='--', linewidth=2, label=f'P99: {np.percentile(latencies, 99):.1f}ms')

        ax1.set_xlabel('Latencia (ms)', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Frecuencia', fontsize=12, fontweight='bold')
        ax1.set_title('Histograma de Latencias', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)

        # Box plot
        ax2.boxplot(latencies, vert=True, patch_artist=True,
                    boxprops=dict(facecolor='lightblue', color='black'),
                    whiskerprops=dict(color='black'),
                    capprops=dict(color='black'),
                    medianprops=dict(color='red', linewidth=2))

        ax2.set_ylabel('Latencia (ms)', fontsize=12, fontweight='bold')
        ax2.set_title('Box Plot de Latencias', fontsize=14, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)

        fig.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Gráfica guardada en: {save_path}")

        plt.show()

    # ==================== DASHBOARD COMPLETO ====================

    def create_evaluation_dashboard(self,
                                    system_metrics: Dict[str, Dict[str, float]],
                                    latency_data: Optional[Dict[str, List[float]]] = None,
                                    save_path: Optional[str] = None):
        """
        Crea un dashboard completo con múltiples visualizaciones

        Args:
            system_metrics: Métricas de cada sistema
            latency_data: Dict {system_name: [latencies]} (opcional)
            save_path: Ruta para guardar
        """
        # Métricas clave
        key_metrics = ['precision@5', 'recall@5', 'f1@5', 'mrr', 'ndcg@5']

        # Determinar layout
        if latency_data:
            fig = plt.figure(figsize=(18, 12))
            gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        else:
            fig = plt.figure(figsize=(16, 10))
            gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

        # 1. Comparación de barras
        ax1 = fig.add_subplot(gs[0, :])
        df = pd.DataFrame(system_metrics).T
        df_filtered = df[[m for m in key_metrics if m in df.columns]]
        df_filtered.plot(kind='bar', ax=ax1, width=0.8)
        ax1.set_title('Comparación General de Sistemas', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Score')
        ax1.set_ylim(0, 1.0)
        ax1.legend(title='Métricas', bbox_to_anchor=(1.02, 1))
        ax1.grid(axis='y', alpha=0.3)

        # 2. Radar chart (si hay suficientes sistemas)
        if len(system_metrics) >= 2:
            ax2 = fig.add_subplot(gs[1, 0], projection='polar')
            radar_metrics = [m for m in key_metrics if m in df.columns]
            angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=False).tolist()
            angles += angles[:1]

            for idx, (system_name, data) in enumerate(system_metrics.items()):
                values = [data.get(m, 0) for m in radar_metrics]
                values += values[:1]
                ax2.plot(angles, values, 'o-', linewidth=2, label=system_name, color=self.colors[idx])
                ax2.fill(angles, values, alpha=0.15, color=self.colors[idx])

            ax2.set_xticks(angles[:-1])
            ax2.set_xticklabels(radar_metrics, size=9)
            ax2.set_ylim(0, 1)
            ax2.set_title('Vista Multi-dimensional', fontsize=12, fontweight='bold', pad=15)
            ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=9)

        # 3. Heatmap de métricas
        ax3 = fig.add_subplot(gs[1, 1])
        df_heatmap = df[[m for m in key_metrics if m in df.columns]]
        sns.heatmap(df_heatmap.T, annot=True, fmt='.3f', cmap='RdYlGn',
                    vmin=0, vmax=1, ax=ax3, cbar_kws={'label': 'Score'})
        ax3.set_title('Heatmap de Métricas', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Sistema')
        ax3.set_ylabel('Métrica')

        # 4. Latencia (si disponible)
        if latency_data:
            ax4 = fig.add_subplot(gs[2, :])
            latency_means = {name: np.mean(lats) for name, lats in latency_data.items()}
            latency_p95 = {name: np.percentile(lats, 95) for name, lats in latency_data.items()}

            x = np.arange(len(latency_means))
            width = 0.35

            ax4.bar(x - width/2, list(latency_means.values()), width, label='Media', alpha=0.8)
            ax4.bar(x + width/2, list(latency_p95.values()), width, label='P95', alpha=0.8)

            ax4.set_xlabel('Sistema')
            ax4.set_ylabel('Latencia (ms)')
            ax4.set_title('Comparación de Latencia', fontsize=12, fontweight='bold')
            ax4.set_xticks(x)
            ax4.set_xticklabels(list(latency_means.keys()), rotation=45)
            ax4.legend()
            ax4.grid(axis='y', alpha=0.3)

        fig.suptitle('🎯 Dashboard de Evaluación de Sistemas', fontsize=18, fontweight='bold', y=0.98)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Dashboard guardado en: {save_path}")

        plt.show()

    # ==================== UTILIDADES ====================

    @staticmethod
    def create_output_dir(base_path: str = "results/visualizations"):
        """Crea directorio para guardar visualizaciones"""
        path = Path(base_path)
        path.mkdir(parents=True, exist_ok=True)
        return path


# ==================== FUNCIONES DE CONVENIENCIA ====================

def quick_comparison_plot(system_metrics: Dict[str, Dict[str, float]],
                          save_path: Optional[str] = None):
    """Función rápida para comparar sistemas con gráfica de barras"""
    viz = MetricsVisualizer()
    viz.plot_system_comparison(system_metrics, save_path=save_path)


def create_full_report(system_metrics: Dict[str, Dict[str, float]],
                       latency_data: Optional[Dict[str, List[float]]] = None,
                       output_dir: str = "results/visualizations"):
    """
    Crea un reporte visual completo con múltiples gráficas

    Args:
        system_metrics: Métricas de cada sistema
        latency_data: Datos de latencia (opcional)
        output_dir: Directorio de salida
    """
    viz = MetricsVisualizer()
    output_path = viz.create_output_dir(output_dir)

    # 1. Dashboard completo
    viz.create_evaluation_dashboard(
        system_metrics,
        latency_data,
        save_path=str(output_path / "dashboard_completo.png")
    )

    # 2. Comparación de barras detallada
    viz.plot_system_comparison(
        system_metrics,
        title="Comparación Detallada de Sistemas",
        save_path=str(output_path / "comparacion_barras.png")
    )

    # 3. Radar chart (si hay métricas suficientes)
    key_metrics = ['precision@5', 'recall@5', 'f1@5', 'mrr']
    available_metrics = [m for m in key_metrics
                         if all(m in sys_data for sys_data in system_metrics.values())]

    if len(available_metrics) >= 3:
        viz.plot_radar_comparison(
            system_metrics,
            available_metrics,
            save_path=str(output_path / "radar_comparison.png")
        )

    print(f"\n✅ Reporte completo generado en: {output_path}")
