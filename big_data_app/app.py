from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
import os
from werkzeug.utils import secure_filename
from spark_processor import SparkDataProcessor

app = Flask(__name__)
app.secret_key = 'big_data_app_secret_key_2026'

# Настройки
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'csv'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500 MB

# Создаем папки если их нет
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs('static/plots', exist_ok=True)

# Глобальный процессор
processor = SparkDataProcessor()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    """Главная страница"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Загрузка файла"""
    if 'file' not in request.files:
        flash('Файл не выбран', 'error')
        return redirect(url_for('index'))
    
    file = request.files['file']
    
    if file.filename == '':
        flash('Файл не выбран', 'error')
        return redirect(url_for('index'))
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Загружаем данные в Spark
        result = processor.load_data(filepath)
        
        if result['status'] == 'success':
            flash(f"Файл {filename} успешно загружен! Строк: {result['rows']}", 'success')
            return redirect(url_for('analyze'))
        else:
            flash(f"Ошибка загрузки: {result['message']}", 'error')
            return redirect(url_for('index'))
    
    flash('Недопустимый формат файла. Используйте CSV.', 'error')
    return redirect(url_for('index'))

@app.route('/analyze')
def analyze():
    """Страница анализа данных"""
    if processor.df is None:
        flash('Сначала загрузите данные', 'error')
        return redirect(url_for('index'))
    
    # Получаем базовую информацию
    info = {
        'rows': processor.df.count(),
        'columns': processor.df.columns,
        'schema': processor.df.schema
    }
    
    # Получаем визуализации
    stats_html = processor.get_summary_stats()
    missing_html = processor.get_missing_values()
    corr_html = processor.get_correlation_matrix()
    
    # Распределения для первых 3 числовых столбцов
    distributions = []
    numeric_cols = [field.name for field in processor.df.schema.fields 
                   if str(field.dataType) in ['IntegerType', 'DoubleType', 'FloatType', 'LongType']]
    
    for col in numeric_cols[:3]:
        dist_html = processor.get_data_distribution(col)
        distributions.append({'column': col, 'plot': dist_html})
    
    return render_template('results.html', 
                         info=info,
                         stats_html=stats_html,
                         missing_html=missing_html,
                         corr_html=corr_html,
                         distributions=distributions)

@app.route('/model')
def model_page():
    """Страница обучения модели"""
    if processor.df is None:
        flash('Сначала загрузите данные', 'error')
        return redirect(url_for('index'))
    
    columns = processor.df.columns
    return render_template('model.html', columns=columns)

@app.route('/train', methods=['POST'])
def train_model():
    """Обучение модели"""
    target_col = request.form.get('target')
    model_type = request.form.get('model_type', 'classification')
    
    if not target_col:
        flash('Выберите целевую переменную', 'error')
        return redirect(url_for('model_page'))
    
    result = processor.train_model(target_col, model_type)
    
    if result['status'] == 'success':
        feature_importance = processor.get_feature_importance()
        
        return render_template('model.html',
                             columns=processor.df.columns,
                             result=result,
                             feature_importance=feature_importance,
                             target=target_col)
    else:
        flash(f"Ошибка обучения: {result['message']}", 'error')
        return redirect(url_for('model_page'))

@app.route('/api/info')
def api_info():
    """API endpoint с информацией о данных"""
    if processor.df is None:
        return jsonify({'error': 'Данные не загружены'}), 404
    
    return jsonify({
        'rows': processor.df.count(),
        'columns': processor.df.columns,
        'schema': str(processor.df.schema)
    })

@app.route('/api/schema')
def api_schema():
    """API endpoint со схемой данных"""
    if processor.df is None:
        return jsonify({'error': 'Данные не загружены'}), 404
    
    schema_info = []
    for field in processor.df.schema.fields:
        schema_info.append({
            'name': field.name,
            'type': str(field.dataType),
            'nullable': field.nullable
        })
    
    return jsonify({'schema': schema_info})

@app.route('/clear')
def clear_data():
    """Очистка данных"""
    processor.df = None
    processor.model = None
    
    # Удаляем загруженные файлы
    for file in os.listdir(UPLOAD_FOLDER):
        filepath = os.path.join(UPLOAD_FOLDER, file)
        if os.path.isfile(filepath):
            os.remove(filepath)
    
    flash('Данные очищены', 'success')
    return redirect(url_for('index'))

if __name__ == '__main__':
    try:
        app.run(debug=True, host='0.0.0.0', port=5000)
    finally:
        processor.close()