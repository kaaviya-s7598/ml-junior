from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
import os
from werkzeug.utils import secure_filename
import traceback
import io
import base64
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, r2_score, confusion_matrix, roc_auc_score,
    silhouette_score, classification_report, roc_curve, auc
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import plot_tree
import json
import plotly.graph_objs as go
import plotly
from xgboost import XGBClassifier, XGBRegressor
import shap
from flask_bootstrap import Bootstrap

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'csv', 'xlsx'}
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

Bootstrap(app)

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

app.json_encoder = NumpyEncoder

current_df = None

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def get_data_info(df):
    """Extract information about the DataFrame for the frontend"""
    missing_values = []
    for col in df.columns:
        missing_count = int(df[col].isnull().sum())
        missing_percent = float(round(missing_count / len(df) * 100, 2))
        missing_values.append({
            'column': col,
            'count': missing_count,
            'percent': missing_percent
        })
    
    dtypes = {col: str(df[col].dtype) for col in df.columns}
    
    data_preview = []
    for _, row in df.head(10).iterrows():
        row_dict = {}
        for col in df.columns:
            val = row[col]
            if pd.isna(val):
                row_dict[col] = None
            elif isinstance(val, (np.integer, np.int64)):
                row_dict[col] = int(val)
            elif isinstance(val, np.floating):
                row_dict[col] = float(val)
            else:
                row_dict[col] = str(val)
        data_preview.append(row_dict)
    
    return {
        'columns': list(df.columns),
        'dtypes': dtypes,
        'missing_values': missing_values,
        'data': data_preview,
        'needs_cleaning': any(mv['count'] > 0 for mv in missing_values),
        'recommended_models': get_recommended_models(df)
    }

def get_recommended_models(df):
    recommendations = {
        'supervised': [],
        'unsupervised': [],
        'deep': []
    }
    
    numeric_cols = [col for col in df.columns if df[col].dtype in ['int64', 'float64']]
    categorical_cols = [col for col in df.columns if df[col].dtype == 'object']
    
    # Basic checks for supervised models
    if len(numeric_cols) >= 2:
        recommendations['supervised'].append('linear')
        recommendations['supervised'].append('logistic')
        recommendations['supervised'].append('decision-tree')
        recommendations['supervised'].append('random-forest')
        recommendations['supervised'].append('xgboost')
        
        if len(df) < 10000:  # SVM doesn't scale well to large datasets
            recommendations['supervised'].append('svm')
            
        recommendations['supervised'].append('knn')
        
        if len(categorical_cols) > 0:
            recommendations['supervised'].append('naive-bayes')
    
    # Unsupervised recommendations
    if len(numeric_cols) >= 2:
        recommendations['unsupervised'].append('kmeans')
        
        if len(numeric_cols) >= 3:  # PCA needs multiple features
            recommendations['unsupervised'].append('pca')
    
    # Deep learning recommendations
    if len(numeric_cols) >= 3 and len(df) > 1000:
        recommendations['deep'].append('mlp')
    
    return recommendations

def generate_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title('Confusion Matrix', fontsize=14)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Actual', fontsize=12)
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight')
    buf.seek(0)
    image_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    return image_base64

def generate_feature_importance(model, feature_names):
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importance = np.abs(model.coef_[0])
    else:
        return None
        
    indices = np.argsort(importance)[::-1]
    
    plt.figure(figsize=(12, 6))
    plt.title("Feature Importance", fontsize=14)
    bars = plt.bar(range(len(feature_names)), importance[indices], 
                  color=sns.color_palette("husl", len(feature_names)))
    plt.xticks(range(len(feature_names)), [feature_names[i] for i in indices], rotation=90)
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight')
    buf.seek(0)
    image_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    return image_base64

def generate_roc_curve(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='#4361ee', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='#f72585', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic', fontsize=14)
    plt.legend(loc="lower right")
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight')
    buf.seek(0)
    image_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    return image_base64

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    global current_df
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'File type not allowed. Only CSV and XLSX files are supported.'}), 400

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            if filename.endswith('.xlsx'):
                df = pd.read_excel(filepath, engine='openpyxl')
            else:
                df = pd.read_csv(filepath)
        except Exception as e:
            os.remove(filepath)
            return jsonify({'error': f'Error reading file: {str(e)}'}), 400
        
        os.remove(filepath)
        current_df = df
        return jsonify(get_data_info(current_df))
    
    except Exception as e:
        return jsonify({'error': f'Upload failed: {str(e)}'}), 500

@app.route('/clean', methods=['POST'])
def clean_data():
    global current_df
    try:
        if current_df is None:
            return jsonify({'error': 'No data available. Please upload a file first.'}), 400
            
        data_info = get_data_info(current_df)
        
        if not data_info['needs_cleaning']:
            return jsonify({
                'status': 'already_clean',
                'message': 'Data contains no missing values',
                'data_info': data_info
            })
            
        data = request.json
        df = current_df.copy()
        
        if data['action'] == 'remove-na':
            df_cleaned = df.dropna()
        else:
            method = data['method']
            for col in df.columns:
                if df[col].isnull().any():
                    if method == 'mean' and pd.api.types.is_numeric_dtype(df[col]):
                        df[col].fillna(df[col].mean(), inplace=True)
                    elif method == 'median' and pd.api.types.is_numeric_dtype(df[col]):
                        df[col].fillna(df[col].median(), inplace=True)
                    else:
                        mode_values = df[col].mode()
                        if not mode_values.empty:
                            df[col].fillna(mode_values[0], inplace=True)
                        else:
                            df[col].fillna('Unknown', inplace=True)
            
            df_cleaned = df
        
        current_df = df_cleaned
        return jsonify(get_data_info(current_df))
    
    except Exception as e:
        return jsonify({'error': f'Data cleaning failed: {str(e)}'}), 500

@app.route('/train', methods=['POST'])
def train_model():
    global current_df
    try:
        if current_df is None:
            return jsonify({'error': 'No data available. Please upload a file first.'}), 400
            
        data = request.json
        df = current_df
        
        # Validate input
        if 'features' not in data or len(data['features']) == 0:
            return jsonify({'error': 'No features selected'}), 400
            
        if df[data['features']].isnull().any().any():
            return jsonify({'error': 'Selected features contain missing values'}), 400
        
        results = {
            'metrics': {},
            'visualization': None,
            'feature_importance': None,
            'predictions': None,
            'model_summary': None
        }
        
        # Standardize features
        scaler = StandardScaler()
        X = scaler.fit_transform(df[data['features']])
        feature_names = data['features']
        
        # Handle supervised models
        if data['model_type'] in ['linear', 'logistic', 'decision-tree', 'random-forest', 
                                 'xgboost', 'svm', 'knn', 'naive-bayes']:
            if 'target' not in data or data['target'] not in df.columns:
                return jsonify({'error': 'No target variable selected'}), 400
                
            y = df[data['target']]
            
            # Encode categorical target for classification
            if data['model_type'] in ['logistic', 'decision-tree', 'random-forest', 
                                     'xgboost', 'svm', 'knn', 'naive-bayes']:
                le = LabelEncoder()
                y = le.fit_transform(y)
                class_names = le.classes_
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            if data['model_type'] == 'linear':
                model = LinearRegression()
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                results['metrics']['R² Score'] = r2_score(y_test, y_pred)
                results['metrics']['MSE'] = mean_squared_error(y_test, y_pred)
                
                # Visualization
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=y_test, y=y_pred, 
                    mode='markers', 
                    name='Actual vs Predicted',
                    marker=dict(color='#4361ee')
                ))
                fig.add_trace(go.Scatter(
                    x=[min(y_test), max(y_test)], 
                    y=[min(y_test), max(y_test)], 
                    mode='lines', 
                    name='Ideal Fit',
                    line=dict(color='#f72585', dash='dash'))
                )
                fig.update_layout(
                    title='Actual vs Predicted Values',
                    xaxis_title='Actual',
                    yaxis_title='Predicted',
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)'
                )
                results['visualization'] = {
                    'type': 'plotly',
                    'data': json.loads(fig.to_json())
                }
                
                # Store predictions
                results['predictions'] = {
                    'actual': y_test.tolist(),
                    'predicted': y_pred.tolist()
                }
                
                results['model_summary'] = (
                    f"Linear Regression model trained on {len(feature_names)} features. "
                    f"The model explains {results['metrics']['R² Score']:.2%} of the variance in the target variable."
                )
                
            elif data['model_type'] == 'logistic':
                model = LogisticRegression(max_iter=1000)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_prob = model.predict_proba(X_test)[:, 1]
                
                results['metrics']['Accuracy'] = accuracy_score(y_test, y_pred)
                results['metrics']['Precision'] = precision_score(y_test, y_pred, average='weighted')
                results['metrics']['Recall'] = recall_score(y_test, y_pred, average='weighted')
                results['metrics']['F1 Score'] = f1_score(y_test, y_pred, average='weighted')
                results['metrics']['AUC-ROC'] = roc_auc_score(y_test, y_prob)
                
                # ROC Curve
                results['visualization'] = {
                    'type': 'image',
                    'data': generate_roc_curve(y_test, y_prob)
                }
                
                # Confusion Matrix
                results['confusion_matrix'] = {
                    'type': 'image',
                    'data': generate_confusion_matrix(y_test, y_pred)
                }
                
                # Store predictions
                results['predictions'] = {
                    'actual': y_test.tolist(),
                    'predicted': y_pred.tolist(),
                    'probability': y_prob.tolist()
                }
                
                results['model_summary'] = (
                    f"Logistic Regression model trained on {len(feature_names)} features. "
                    f"Accuracy: {results['metrics']['Accuracy']:.2%}, AUC-ROC: {results['metrics']['AUC-ROC']:.3f}"
                )
                
            elif data['model_type'] == 'decision-tree':
                max_depth = data.get('params', {}).get('max_depth', 5)
                model = DecisionTreeClassifier(max_depth=max_depth)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                results['metrics']['Accuracy'] = accuracy_score(y_test, y_pred)
                results['metrics']['Precision'] = precision_score(y_test, y_pred, average='weighted')
                results['metrics']['Recall'] = recall_score(y_test, y_pred, average='weighted')
                results['metrics']['F1 Score'] = f1_score(y_test, y_pred, average='weighted')
                
                # Tree Visualization
                plt.figure(figsize=(20,10))
                plot_tree(model, filled=True, feature_names=feature_names, 
                         class_names=list(map(str, np.unique(y))),
                         proportion=True, rounded=True)
                buf = io.BytesIO()
                plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
                buf.seek(0)
                image_base64 = base64.b64encode(buf.read()).decode('utf-8')
                plt.close()
                results['visualization'] = {
                    'type': 'image',
                    'data': image_base64
                }
                
                # Feature Importance
                fi_img = generate_feature_importance(model, feature_names)
                if fi_img:
                    results['feature_importance'] = {
                        'type': 'image',
                        'data': fi_img
                    }
                
                # Store predictions
                results['predictions'] = {
                    'actual': y_test.tolist(),
                    'predicted': y_pred.tolist()
                }
                
                results['model_summary'] = (
                    f"Decision Tree classifier with max depth {max_depth}. "
                    f"Accuracy: {results['metrics']['Accuracy']:.2%}. "
                    f"Top important features: {', '.join(feature_names[:3])}"
                )
                
            elif data['model_type'] == 'random-forest':
                n_estimators = data.get('params', {}).get('n_estimators', 100)
                max_depth = data.get('params', {}).get('max_depth', 5)
                model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                results['metrics']['Accuracy'] = accuracy_score(y_test, y_pred)
                results['metrics']['Precision'] = precision_score(y_test, y_pred, average='weighted')
                results['metrics']['Recall'] = recall_score(y_test, y_pred, average='weighted')
                results['metrics']['F1 Score'] = f1_score(y_test, y_pred, average='weighted')
                
                # Feature Importance
                fi_img = generate_feature_importance(model, feature_names)
                results['visualization'] = {
                    'type': 'image',
                    'data': fi_img
                }
                
                # Confusion Matrix
                results['confusion_matrix'] = {
                    'type': 'image',
                    'data': generate_confusion_matrix(y_test, y_pred)
                }
                
                # Store predictions
                results['predictions'] = {
                    'actual': y_test.tolist(),
                    'predicted': y_pred.tolist()
                }
                
                results['model_summary'] = (
                    f"Random Forest with {n_estimators} trees (max depth {max_depth}). "
                    f"Accuracy: {results['metrics']['Accuracy']:.2%}. "
                    f"Top important features: {', '.join(feature_names[:3])}"
                )
                
            elif data['model_type'] == 'xgboost':
                model = XGBClassifier()
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                results['metrics']['Accuracy'] = accuracy_score(y_test, y_pred)
                results['metrics']['Precision'] = precision_score(y_test, y_pred, average='weighted')
                results['metrics']['Recall'] = recall_score(y_test, y_pred, average='weighted')
                results['metrics']['F1 Score'] = f1_score(y_test, y_pred, average='weighted')
                
                # SHAP Summary Plot
                try:
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(X_train)
                    plt.figure()
                    shap.summary_plot(shap_values, X_train, feature_names=feature_names, show=False)
                    buf = io.BytesIO()
                    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
                    buf.seek(0)
                    image_base64 = base64.b64encode(buf.read()).decode('utf-8')
                    plt.close()
                    results['visualization'] = {
                        'type': 'image',
                        'data': image_base64
                    }
                except Exception as e:
                    print(f"SHAP error: {str(e)}")
                    fi_img = generate_feature_importance(model, feature_names)
                    if fi_img:
                        results['visualization'] = {
                            'type': 'image',
                            'data': fi_img
                        }
                
                # Store predictions
                results['predictions'] = {
                    'actual': y_test.tolist(),
                    'predicted': y_pred.tolist()
                }
                
                results['model_summary'] = (
                    "XGBoost classifier trained with default parameters. "
                    f"Accuracy: {results['metrics']['Accuracy']:.2%}. "
                    "SHAP values show feature importance and direction of effect."
                )
                
            elif data['model_type'] == 'svm':
                kernel = data.get('params', {}).get('kernel', 'rbf')
                C = data.get('params', {}).get('C', 1.0)
                model = SVC(kernel=kernel, C=C, probability=True)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_prob = model.predict_proba(X_test)[:, 1]
                
                results['metrics']['Accuracy'] = accuracy_score(y_test, y_pred)
                results['metrics']['Precision'] = precision_score(y_test, y_pred, average='weighted')
                results['metrics']['Recall'] = recall_score(y_test, y_pred, average='weighted')
                results['metrics']['F1 Score'] = f1_score(y_test, y_pred, average='weighted')
                results['metrics']['AUC-ROC'] = roc_auc_score(y_test, y_prob)
                
                # ROC Curve
                results['visualization'] = {
                    'type': 'image',
                    'data': generate_roc_curve(y_test, y_prob)
                }
                
                # Store predictions
                results['predictions'] = {
                    'actual': y_test.tolist(),
                    'predicted': y_pred.tolist(),
                    'probability': y_prob.tolist()
                }
                
                results['model_summary'] = (
                    f"SVM classifier with {kernel} kernel (C={C}). "
                    f"Accuracy: {results['metrics']['Accuracy']:.2%}, AUC-ROC: {results['metrics']['AUC-ROC']:.3f}"
                )
                
            elif data['model_type'] == 'knn':
                n_neighbors = data.get('params', {}).get('n_neighbors', 5)
                model = KNeighborsClassifier(n_neighbors=n_neighbors)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                results['metrics']['Accuracy'] = accuracy_score(y_test, y_pred)
                results['metrics']['Precision'] = precision_score(y_test, y_pred, average='weighted')
                results['metrics']['Recall'] = recall_score(y_test, y_pred, average='weighted')
                results['metrics']['F1 Score'] = f1_score(y_test, y_pred, average='weighted')
                
                # Confusion Matrix
                results['visualization'] = {
                    'type': 'image',
                    'data': generate_confusion_matrix(y_test, y_pred)
                }
                
                # Store predictions
                results['predictions'] = {
                    'actual': y_test.tolist(),
                    'predicted': y_pred.tolist()
                }
                
                results['model_summary'] = (
                    f"k-NN classifier with k={n_neighbors}. "
                    f"Accuracy: {results['metrics']['Accuracy']:.2%}"
                )
                
            elif data['model_type'] == 'naive-bayes':
                model = GaussianNB()
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                results['metrics']['Accuracy'] = accuracy_score(y_test, y_pred)
                results['metrics']['Precision'] = precision_score(y_test, y_pred, average='weighted')
                results['metrics']['Recall'] = recall_score(y_test, y_pred, average='weighted')
                results['metrics']['F1 Score'] = f1_score(y_test, y_pred, average='weighted')
                
                # Confusion Matrix
                results['visualization'] = {
                    'type': 'image',
                    'data': generate_confusion_matrix(y_test, y_pred)
                }
                
                # Store predictions
                results['predictions'] = {
                    'actual': y_test.tolist(),
                    'predicted': y_pred.tolist()
                }
                
                results['model_summary'] = (
                    "Gaussian Naive Bayes classifier. "
                    f"Accuracy: {results['metrics']['Accuracy']:.2%}"
                )
        
        # Handle unsupervised models
        elif data['model_type'] in ['kmeans', 'pca']:
            if data['model_type'] == 'kmeans':
                n_clusters = data.get('params', {}).get('n_clusters', 3)
                model = KMeans(n_clusters=n_clusters)
                clusters = model.fit_predict(X)
                
                results['metrics']['Inertia'] = model.inertia_
                if len(np.unique(clusters)) > 1:  # Silhouette score needs at least 2 clusters
                    results['metrics']['Silhouette Score'] = silhouette_score(X, clusters)
                
                # Visualization (for 2D data)
                if len(feature_names) >= 2:
                    plt.figure(figsize=(10, 6))
                    scatter = plt.scatter(X[:, 0], X[:, 1], c=clusters, cmap='viridis')
                    plt.title('K-Means Clustering', fontsize=14)
                    plt.xlabel(feature_names[0], fontsize=12)
                    plt.ylabel(feature_names[1], fontsize=12)
                    plt.colorbar(scatter)
                    
                    buf = io.BytesIO()
                    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight')
                    buf.seek(0)
                    image_base64 = base64.b64encode(buf.read()).decode('utf-8')
                    plt.close()
                    results['visualization'] = {
                        'type': 'image',
                        'data': image_base64
                    }
                
                results['predictions'] = {
                    'clusters': clusters.tolist()
                }
                
                results['model_summary'] = (
                    f"K-Means clustering with {n_clusters} clusters. "
                    f"Inertia: {results['metrics']['Inertia']:.2f}"
                )
                    
            elif data['model_type'] == 'pca':
                n_components = data.get('params', {}).get('n_components', 2)
                model = PCA(n_components=n_components)
                components = model.fit_transform(X)
                
                results['metrics']['Explained Variance Ratio'] = model.explained_variance_ratio_.tolist()
                results['metrics']['Total Explained Variance'] = sum(model.explained_variance_ratio_)
                
                # Visualization (for 2D PCA)
                if n_components >= 2:
                    plt.figure(figsize=(10, 6))
                    plt.scatter(components[:, 0], components[:, 1], alpha=0.5)
                    plt.title('PCA Components', fontsize=14)
                    plt.xlabel('Principal Component 1', fontsize=12)
                    plt.ylabel('Principal Component 2', fontsize=12)
                    
                    buf = io.BytesIO()
                    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight')
                    buf.seek(0)
                    image_base64 = base64.b64encode(buf.read()).decode('utf-8')
                    plt.close()
                    results['visualization'] = {
                        'type': 'image',
                        'data': image_base64
                    }
                
                results['predictions'] = {
                    'components': components.tolist()
                }
                
                results['model_summary'] = (
                    f"PCA with {n_components} components. "
                    f"Explains {results['metrics']['Total Explained Variance']:.1%} of variance."
                )
        
        # Handle deep learning models (simplified implementations)
        elif data['model_type'] in ['mlp', 'cnn', 'rnn']:
            if 'target' not in data or data['target'] not in df.columns:
                return jsonify({'error': 'No target variable selected'}), 400
                
            y = df[data['target']]
            le = LabelEncoder()
            y = le.fit_transform(y)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            if data['model_type'] == 'mlp':
                hidden_layer_size = data.get('params', {}).get('hidden_layer_size', 50)
                n_layers = data.get('params', {}).get('n_layers', 2)
                
                hidden_layers = tuple([hidden_layer_size] * n_layers)
                model = MLPClassifier(hidden_layer_sizes=hidden_layers, max_iter=1000)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                results['metrics']['Accuracy'] = accuracy_score(y_test, y_pred)
                results['metrics']['Precision'] = precision_score(y_test, y_pred, average='weighted')
                results['metrics']['Recall'] = recall_score(y_test, y_pred, average='weighted')
                results['metrics']['F1 Score'] = f1_score(y_test, y_pred, average='weighted')
                
                # Training Loss Curve
                plt.figure(figsize=(10, 5))
                plt.plot(model.loss_curve_)
                plt.title('Training Loss Curve', fontsize=14)
                plt.xlabel('Epochs', fontsize=12)
                plt.ylabel('Loss', fontsize=12)
                
                buf = io.BytesIO()
                plt.savefig(buf, format='png', dpi=120, bbox_inches='tight')
                buf.seek(0)
                image_base64 = base64.b64encode(buf.read()).decode('utf-8')
                plt.close()
                results['visualization'] = {
                    'type': 'image',
                    'data': image_base64
                }
                
                # Store predictions
                results['predictions'] = {
                    'actual': y_test.tolist(),
                    'predicted': y_pred.tolist()
                }
                
                results['model_summary'] = (
                    f"MLP with {n_layers} hidden layers ({hidden_layer_size} neurons each). "
                    f"Accuracy: {results['metrics']['Accuracy']:.2%}"
                )
                
            elif data['model_type'] in ['cnn', 'rnn']:
                # Note: CNN/RNN typically require image/sequence data which we don't have here
                # This is a simplified version that just uses MLP
                results['metrics']['Warning'] = 'CNN/RNN require specialized data. Using MLP instead.'
                
                model = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                results['metrics']['Accuracy'] = accuracy_score(y_test, y_pred)
                results['metrics']['Precision'] = precision_score(y_test, y_pred, average='weighted')
                results['metrics']['Recall'] = recall_score(y_test, y_pred, average='weighted')
                results['metrics']['F1 Score'] = f1_score(y_test, y_pred, average='weighted')
                
                # Store predictions
                results['predictions'] = {
                    'actual': y_test.tolist(),
                    'predicted': y_pred.tolist()
                }
                
                results['model_summary'] = (
                    "Note: CNN/RNN models require specialized data structures. "
                    "A simple MLP was used instead. "
                    f"Accuracy: {results['metrics']['Accuracy']:.2%}"
                )
        
        return jsonify(results)
    
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Model training failed: {str(e)}'}), 500

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True)