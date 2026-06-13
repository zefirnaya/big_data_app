import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, when, isnan
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.classification import RandomForestClassifier, LogisticRegression
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, RegressionEvaluator
from pyspark.ml import Pipeline
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import io
import base64

class SparkDataProcessor:
    def __init__(self):
        """Инициализация сессии Spark"""
        os.environ["PYARROW_IGNORE_TIMEZONE"] = "1"
        self.spark = SparkSession.builder \
            .appName("BigDataApp") \
            .config("spark.driver.memory", "1g") \
            .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
            .getOrCreate()
        self.df = None
        self.model = None
        
    def load_data(self, file_path, infer_schema=True):
        """Загрузка данных из CSV"""
        try:
            self.df = self.spark.read.csv(
                file_path, 
                header=True, 
                inferSchema=infer_schema
            )
            return {
                "status": "success",
                "rows": self.df.count(),
                "columns": self.df.columns,
                "schema": str(self.df.schema)
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    def get_summary_stats(self):
        """Описательная статистика"""
        if self.df is None:
            return None
        # Преобразуем в pandas для статистики (через pandas_api)
        pdf = self.df.pandas_api().describe()
        return pdf.to_html(classes='table table-striped')
    
    def get_missing_values(self):
        """Анализ пропущенных значений"""
        if self.df is None:
            return None
        
        missing = self.df.pandas_api().isna().mean() * 100
        missing_df = missing.reset_index()
        missing_df.columns = ['Column', 'Missing_Percentage']
        
        fig = px.bar(
            missing_df, 
            x='Column', 
            y='Missing_Percentage',
            title='Процент пропущенных значений по столбцам',
            color='Missing_Percentage',
            color_continuous_scale='Reds'
        )
        
        return fig.to_html(full_html=False)
    
    def get_correlation_matrix(self):
        """Матрица корреляции"""
        if self.df is None:
            return None
        
        # Берем только числовые столбцы
        numeric_cols = [field.name for field in self.df.schema.fields 
                       if str(field.dataType) in ['IntegerType', 'DoubleType', 'FloatType', 'LongType']]
        
        if len(numeric_cols) < 2:
            return "<p>Недостаточно числовых столбцов для корреляции</p>"
        
        # Ограничим количество столбцов для визуализации
        cols_to_use = numeric_cols[:10]
        
        pdf = self.df.select(cols_to_use).toPandas()
        corr_matrix = pdf.corr()
        
        fig = px.imshow(
            corr_matrix,
            text_auto=".2f",
            color_continuous_scale='RdBu_r',
            title='Матрица корреляции',
            aspect='auto'
        )
        
        return fig.to_html(full_html=False)
    
    def get_data_distribution(self, column):
        """Распределение значений в столбце"""
        if self.df is None:
            return None
        
        pdf = self.df.select(column).toPandas()
        
        fig = px.histogram(
            pdf, 
            x=column,
            title=f'Распределение: {column}',
            nbins=50
        )
        
        return fig.to_html(full_html=False)
    
    def train_model(self, target_col, model_type='classification'):
        """Обучение модели машинного обучения"""
        if self.df is None:
            return {"status": "error", "message": "Данные не загружены"}
        
        try:
            # Удаляем строки с пропусками в целевой переменной
            df_clean = self.df.na.drop(subset=[target_col])
            
            # Определяем числовые столбцы (кроме целевого)
            numeric_cols = [field.name for field in df_clean.schema.fields 
                          if str(field.dataType) in ['IntegerType', 'DoubleType', 'FloatType', 'LongType']
                          and field.name != target_col]
            
            if not numeric_cols:
                return {"status": "error", "message": "Нет числовых признаков"}
            
            # VectorAssembler для создания вектора признаков
            assembler = VectorAssembler(inputCols=numeric_cols, outputCol='features')
            
            # Выбираем модель
            if model_type == 'classification':
                # Индексируем целевую переменную если она строковая
                indexer = StringIndexer(inputCol=target_col, outputCol='label')
                
                model = RandomForestClassifier(
                    featuresCol='features',
                    labelCol='label',
                    numTrees=50,
                    maxDepth=10
                )
                
                pipeline = Pipeline(stages=[indexer, assembler, model])
                
                # Разделяем на train/test
                train_data, test_data = df_clean.randomSplit([0.8, 0.2], seed=42)
                
                # Обучаем
                pipeline_model = pipeline.fit(train_data)
                predictions = pipeline_model.transform(test_data)
                
                # Оценка
                evaluator = MulticlassClassificationEvaluator(
                    labelCol='label',
                    predictionCol='prediction',
                    metricName='accuracy'
                )
                accuracy = evaluator.evaluate(predictions)
                
                self.model = pipeline_model
                
                return {
                    "status": "success",
                    "accuracy": round(accuracy * 100, 2),
                    "model_type": "RandomForestClassifier",
                    "features": numeric_cols,
                    "train_size": train_data.count(),
                    "test_size": test_data.count()
                }
                
            else:  # regression
                model = RandomForestRegressor(
                    featuresCol='features',
                    labelCol=target_col,
                    numTrees=50,
                    maxDepth=10
                )
                
                pipeline = Pipeline(stages=[assembler, model])
                
                train_data, test_data = df_clean.randomSplit([0.8, 0.2], seed=42)
                
                pipeline_model = pipeline.fit(train_data)
                predictions = pipeline_model.transform(test_data)
                
                evaluator = RegressionEvaluator(
                    labelCol=target_col,
                    predictionCol='prediction',
                    metricName='rmse'
                )
                rmse = evaluator.evaluate(predictions)
                
                self.model = pipeline_model
                
                return {
                    "status": "success",
                    "rmse": round(rmse, 2),
                    "model_type": "RandomForestRegressor",
                    "features": numeric_cols,
                    "train_size": train_data.count(),
                    "test_size": test_data.count()
                }
                
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    def get_feature_importance(self):
        """Важность признаков"""
        if self.model is None:
            return None
        
        try:
            # Получаем последнюю стадию (модель)
            rf_model = self.model.stages[-1]
            importances = rf_model.featureImportances.toArray()
            
            # Получаем названия признаков
            if len(self.model.stages) > 2:
                # Был StringIndexer, значит features на 2 индексе раньше
                assembler = self.model.stages[-2]
            else:
                assembler = self.model.stages[-2]
            
            features = assembler.getInputCols()
            
            # Создаем DataFrame
            imp_df = pd.DataFrame({
                'Feature': features,
                'Importance': importances
            }).sort_values('Importance', ascending=False)
            
            fig = px.bar(
                imp_df,
                x='Importance',
                y='Feature',
                orientation='h',
                title='Важность признаков (Feature Importance)',
                color='Importance',
                color_continuous_scale='Viridis'
            )
            
            return fig.to_html(full_html=False)
        except:
            return None
    
    def close(self):
        """Закрытие сессии Spark"""
        if self.spark:
            self.spark.stop()