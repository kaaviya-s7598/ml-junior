document.addEventListener('DOMContentLoaded', function() {
    // DOM Elements
    const fileUpload = document.getElementById('file-upload');
    const fileName = document.getElementById('file-name');
    const uploadBtn = document.getElementById('upload-btn');
    const cleanBtn = document.getElementById('clean-btn');
    const continueBtn = document.getElementById('continue-btn');
    const selectModelBtn = document.getElementById('select-model-btn');
    const runModelBtn = document.getElementById('run-model-btn');
    const downloadResultsBtn = document.getElementById('download-results-btn');
    const newAnalysisBtn = document.getElementById('new-analysis-btn');
    
    const steps = document.querySelectorAll('.step');
    const stepContents = document.querySelectorAll('.step-content');
    
    const categoryBtns = document.querySelectorAll('.category-btn');
    const modelOptions = document.querySelectorAll('.model-options');
    
    // Current state
    let currentStep = 1;
    let uploadedData = null;
    let cleanedData = null;
    let selectedModel = null;
    let modelResults = null;
    
    // Event Listeners
    fileUpload.addEventListener('change', function(e) {
        fileName.textContent = e.target.files[0] ? e.target.files[0].name : 'No file chosen';
    });
    
    uploadBtn.addEventListener('click', uploadFile);
    cleanBtn.addEventListener('click', cleanData);
    continueBtn.addEventListener('click', proceedToModelSelection);
    selectModelBtn.addEventListener('click', selectModel);
    runModelBtn.addEventListener('click', runModel);
    downloadResultsBtn.addEventListener('click', downloadResults);
    newAnalysisBtn.addEventListener('click', resetAnalysis);
    
    categoryBtns.forEach(btn => {
        btn.addEventListener('click', function() {
            categoryBtns.forEach(b => b.classList.remove('active'));
            this.classList.add('active');
            
            const category = this.dataset.category;
            modelOptions.forEach(opt => opt.classList.add('hidden'));
            document.querySelector(`.model-options.${category}`).classList.remove('hidden');
        });
    });
    
    // Handle NA action radio buttons
    document.querySelectorAll('input[name="na-action"]').forEach(radio => {
        radio.addEventListener('change', function() {
            document.getElementById('impute-method').disabled = this.id !== 'impute-na';
        });
    });
    
    // Functions
    function uploadFile() {
        if (!fileUpload.files[0]) {
            alert('Please select a file first');
            return;
        }
        
        const formData = new FormData();
        formData.append('file', fileUpload.files[0]);

        showLoading();
        
        fetch('/upload', {
            method: 'POST',
            body: formData
        })
        .then(response => {
            if (!response.ok) {
                return response.json().then(err => { throw new Error(err.error || 'Upload failed'); });
            }
            return response.json();
        })
        .then(data => {
            uploadedData = data;
            displayDataPreview(data);
            handleDataCleaningStep(data);
            updateStep(2);
        })
        .catch(error => {
            console.error('Error:', error);
            alert(`Upload failed: ${error.message}`);
        })
        .finally(() => {
            hideLoading();
        });
    }
    
    function handleDataCleaningStep(dataInfo) {
        const cleaningOptions = document.getElementById('cleaning-options');
        const noCleaningNeeded = document.getElementById('no-cleaning-needed');
        const cleanBtn = document.getElementById('clean-btn');
        
        if (dataInfo.needs_cleaning) {
            cleaningOptions.style.display = 'block';
            noCleaningNeeded.style.display = 'none';
            cleanBtn.disabled = false;
        } else {
            cleaningOptions.style.display = 'none';
            noCleaningNeeded.style.display = 'block';
            cleanBtn.disabled = true;
        }
    }
    
    function proceedToModelSelection() {
        updateStep(3);
        displayModelRecommendations(uploadedData.recommended_models);
    }
    
    function displayModelRecommendations(recommendations) {
        const recommendationBox = document.createElement('div');
        recommendationBox.className = 'alert alert-info model-recommendations';
        recommendationBox.innerHTML = `
            <h4><i class="fas fa-lightbulb"></i> Recommended Models</h4>
            <div class="recommendation-category">
                <h5>Supervised:</h5>
                <div class="model-tags">
                    ${recommendations.supervised.map(model => `<span class="model-tag">${getModelName(model)}</span>`).join('')}
                </div>
            </div>
            <div class="recommendation-category">
                <h5>Unsupervised:</h5>
                <div class="model-tags">
                    ${recommendations.unsupervised.map(model => `<span class="model-tag">${getModelName(model)}</span>`).join('')}
                </div>
            </div>
            <div class="recommendation-category">
                <h5>Deep Learning:</h5>
                <div class="model-tags">
                    ${recommendations.deep.map(model => `<span class="model-tag">${getModelName(model)}</span>`).join('')}
                </div>
            </div>
        `;
        
        const modelSelectionDiv = document.querySelector('#step3-content .model-selection');
        const existingRec = document.querySelector('.model-recommendations');
        if (existingRec) {
            existingRec.replaceWith(recommendationBox);
        } else {
            modelSelectionDiv.insertBefore(recommendationBox, modelSelectionDiv.firstChild);
        }
    }
    
    function getModelName(modelType) {
        const modelNames = {
            'linear': 'Linear Regression',
            'logistic': 'Logistic Regression',
            'decision-tree': 'Decision Tree',
            'random-forest': 'Random Forest',
            'xgboost': 'XGBoost',
            'svm': 'SVM',
            'knn': 'k-NN',
            'naive-bayes': 'Naive Bayes',
            'kmeans': 'K-Means',
            'pca': 'PCA',
            'mlp': 'Neural Network',
            'cnn': 'CNN',
            'rnn': 'RNN'
        };
        return modelNames[modelType] || modelType;
    }
    
    function displayDataPreview(data) {
        const table = document.getElementById('data-preview-table');
        table.innerHTML = '';
        
        // Create header row
        const headerRow = document.createElement('tr');
        data.columns.forEach(col => {
            const th = document.createElement('th');
            th.textContent = col;
            headerRow.appendChild(th);
        });
        table.appendChild(headerRow);
        
        // Create data rows (first 10 rows)
        data.data.forEach(row => {
            const tr = document.createElement('tr');
            data.columns.forEach(col => {
                const td = document.createElement('td');
                td.textContent = row[col] !== null ? row[col] : 'NA';
                if (row[col] === null) td.style.color = 'red';
                tr.appendChild(td);
            });
            table.appendChild(tr);
        });
        
        // Display missing values
        const missingDiv = document.getElementById('missing-values');
        missingDiv.innerHTML = '<h4>Missing Values:</h4>';
        
        data.missing_values.forEach(item => {
            const p = document.createElement('p');
            p.textContent = `${item.column}: ${item.count} missing (${item.percent}%)`;
            if (item.count > 0) p.style.color = 'red';
            missingDiv.appendChild(p);
        });
    }
    
    function cleanData() {
        const naAction = document.querySelector('input[name="na-action"]:checked').id;
        let imputeMethod = null;
        
        if (naAction === 'impute-na') {
            imputeMethod = document.getElementById('impute-method').value;
        }
        
        showLoading();
        
        fetch('/clean', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                action: naAction,
                method: imputeMethod
            })
        })
        .then(response => {
            if (!response.ok) {
                return response.json().then(err => { throw new Error(err.error || 'Cleaning failed'); });
            }
            return response.json();
        })
        .then(data => {
            if (data.status === 'already_clean') {
                cleanedData = data.data_info;
                displayModelRecommendations(data.data_info.recommended_models);
                updateStep(3);
                return;
            }
            
            cleanedData = data;
            displayDataPreview(data);
            displayModelRecommendations(data.recommended_models);
            updateStep(3);
        })
        .catch(error => {
            console.error('Error:', error);
            alert('Error cleaning data: ' + error.message);
        })
        .finally(() => {
            hideLoading();
        });
    }
    
    function selectModel() {
        const activeCategory = document.querySelector('.category-btn.active').dataset.category;
        let modelSelect;
        
        if (activeCategory === 'supervised') {
            modelSelect = document.getElementById('supervised-models');
        } else if (activeCategory === 'unsupervised') {
            modelSelect = document.getElementById('unsupervised-models');
        } else {
            modelSelect = document.getElementById('deep-models');
        }
        
        selectedModel = {
            category: activeCategory,
            type: modelSelect.value,
            name: modelSelect.options[modelSelect.selectedIndex].text
        };
        
        configureModel();
        updateStep(4);
    }
    
    function configureModel() {
        const configOptions = document.getElementById('model-config-options');
        configOptions.innerHTML = '';
        
        document.getElementById('config-model-name').textContent = `Configure ${selectedModel.name}`;
        
        // Common options for all models
        const columns = cleanedData ? cleanedData.columns : uploadedData.columns;
        const numericColumns = columns.filter(col => 
            (cleanedData ? cleanedData.dtypes : uploadedData.dtypes)[col] === 'int64' || 
            (cleanedData ? cleanedData.dtypes : uploadedData.dtypes)[col] === 'float64'
        );
        
        // Add feature selection for all models except some unsupervised
        if (selectedModel.type !== 'pca') {
            const featuresDiv = document.createElement('div');
            featuresDiv.className = 'config-option';
            featuresDiv.innerHTML = `
                <label>Select Features:</label>
                <select id="selected-features" multiple>
                    ${numericColumns.map(col => `<option value="${col}" selected>${col}</option>`).join('')}
                </select>
                <p class="hint">Hold Ctrl/Cmd to select multiple</p>
            `;
            configOptions.appendChild(featuresDiv);
        }
        
        // Add target selection for supervised models
        if (selectedModel.category === 'supervised') {
            const targetDiv = document.createElement('div');
            targetDiv.className = 'config-option';
            targetDiv.innerHTML = `
                <label>Select Target Variable:</label>
                <select id="selected-target">
                    ${numericColumns.map(col => `<option value="${col}">${col}</option>`).join('')}
                </select>
            `;
            configOptions.appendChild(targetDiv);
        }
        
        // Model-specific parameters
        switch(selectedModel.type) {
            case 'linear':
            case 'logistic':
                // No additional parameters needed
                break;
                
            case 'decision-tree':
                addSliderOption(configOptions, 'Max Depth', 'max-depth', 1, 20, 5);
                addSliderOption(configOptions, 'Min Samples Split', 'min-samples-split', 2, 20, 2);
                break;
                
            case 'random-forest':
                addSliderOption(configOptions, 'Number of Trees', 'n-estimators', 10, 200, 100);
                addSliderOption(configOptions, 'Max Depth', 'max-depth', 1, 20, 5);
                break;
                
            case 'svm':
                addSelectOption(configOptions, 'Kernel', 'kernel', [
                    {value: 'linear', text: 'Linear'},
                    {value: 'rbf', text: 'RBF'},
                    {value: 'poly', text: 'Polynomial'}
                ]);
                addSliderOption(configOptions, 'C (Regularization)', 'c-value', 0.1, 10, 1, 0.1);
                break;
                
            case 'knn':
                addSliderOption(configOptions, 'Number of Neighbors (k)', 'n-neighbors', 1, 20, 5);
                break;
                
            case 'kmeans':
                addSliderOption(configOptions, 'Number of Clusters (k)', 'n-clusters', 2, 10, 3);
                break;
                
            case 'pca':
                addSliderOption(configOptions, 'Number of Components', 'n-components', 1, numericColumns.length, 2);
                break;
                
            case 'mlp':
                addSliderOption(configOptions, 'Hidden Layer Size', 'hidden-layer-size', 1, 100, 50);
                addSliderOption(configOptions, 'Number of Layers', 'n-layers', 1, 5, 2);
                break;
        }
    }
    
    function addSliderOption(container, label, id, min, max, value, step = 1) {
        const div = document.createElement('div');
        div.className = 'config-option';
        div.innerHTML = `
            <label>${label}:</label>
            <div class="slider-container">
                <span>${min}</span>
                <input type="range" id="${id}" min="${min}" max="${max}" value="${value}" step="${step}">
                <span>${max}</span>
                <span class="slider-value">${value}</span>
            </div>
        `;
        container.appendChild(div);
        
        const slider = document.getElementById(id);
        const valueDisplay = div.querySelector('.slider-value');
        
        slider.addEventListener('input', function() {
            valueDisplay.textContent = this.value;
        });
    }
    
    function addSelectOption(container, label, id, options) {
        const div = document.createElement('div');
        div.className = 'config-option';
        
        let selectHTML = `<label>${label}:</label><select id="${id}">`;
        options.forEach(opt => {
            selectHTML += `<option value="${opt.value}">${opt.text}</option>`;
        });
        selectHTML += '</select>';
        
        div.innerHTML = selectHTML;
        container.appendChild(div);
    }
    
    function runModel() {
        const config = {
            model_type: selectedModel.type,
            features: [],
            target: null,
            params: {}
        };
        
        // Get selected features
        if (selectedModel.type !== 'pca') {
            const featuresSelect = document.getElementById('selected-features');
            config.features = Array.from(featuresSelect.selectedOptions).map(opt => opt.value);
            
            if (config.features.length === 0) {
                alert('Please select at least one feature');
                return;
            }
        }
        
        // Get target for supervised models
        if (selectedModel.category === 'supervised') {
            const targetSelect = document.getElementById('selected-target');
            config.target = targetSelect.value;
        }
        
        // Get model-specific parameters
        switch(selectedModel.type) {
            case 'decision-tree':
                config.params.max_depth = parseInt(document.getElementById('max-depth').value);
                config.params.min_samples_split = parseInt(document.getElementById('min-samples-split').value);
                break;
                
            case 'random-forest':
                config.params.n_estimators = parseInt(document.getElementById('n-estimators').value);
                config.params.max_depth = parseInt(document.getElementById('max-depth').value);
                break;
                
            case 'svm':
                config.params.kernel = document.getElementById('kernel').value;
                config.params.C = parseFloat(document.getElementById('c-value').value);
                break;
                
            case 'knn':
                config.params.n_neighbors = parseInt(document.getElementById('n-neighbors').value);
                break;
                
            case 'kmeans':
                config.params.n_clusters = parseInt(document.getElementById('n-clusters').value);
                break;
                
            case 'pca':
                config.params.n_components = parseInt(document.getElementById('n-components').value);
                break;
                
            case 'mlp':
                config.params.hidden_layer_size = parseInt(document.getElementById('hidden-layer-size').value);
                config.params.n_layers = parseInt(document.getElementById('n-layers').value);
                break;
        }
        
        showLoading();
        
        fetch('/train', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(config)
        })
        .then(response => {
            if (!response.ok) {
                return response.json().then(err => { throw new Error(err.error || 'Model training failed'); });
            }
            return response.json();
        })
        .then(data => {
            modelResults = data;
            displayResults();
            updateStep(5);
        })
        .catch(error => {
            console.error('Error:', error);
            alert('Error training model: ' + error.message);
        })
        .finally(() => {
            hideLoading();
        });
    }
    
    function displayResults() {
        const metricsDisplay = document.getElementById('metrics-display');
        const visualization = document.getElementById('visualization');
        
        metricsDisplay.innerHTML = '';
        visualization.innerHTML = '';
        
        // Display model summary
        if (modelResults.model_summary) {
            const summaryDiv = document.createElement('div');
            summaryDiv.className = 'alert alert-primary model-summary';
            summaryDiv.innerHTML = `
                <h4><i class="fas fa-info-circle"></i> Model Summary</h4>
                <p>${modelResults.model_summary}</p>
            `;
            metricsDisplay.appendChild(summaryDiv);
        }
        
        // Display metrics
        if (modelResults.metrics) {
            const metricsDiv = document.createElement('div');
            metricsDiv.className = 'metrics-grid';
            
            for (const [name, value] of Object.entries(modelResults.metrics)) {
                const metricCard = document.createElement('div');
                metricCard.className = 'metric-card';
                metricCard.innerHTML = `
                    <div class="metric-header">
                        <h4>${name}</h4>
                        <i class="fas fa-chart-line"></i>
                    </div>
                    <div class="metric-value">
                        ${typeof value === 'number' ? value.toFixed(4) : value}
                    </div>
                `;
                metricsDiv.appendChild(metricCard);
            }
            metricsDisplay.appendChild(metricsDiv);
        }
        
        // Display visualization
        if (modelResults.visualization) {
            if (modelResults.visualization.type === 'plotly') {
                Plotly.newPlot('visualization', modelResults.visualization.data.data, modelResults.visualization.data.layout);
            } else if (modelResults.visualization.type === 'image') {
                const img = document.createElement('img');
                img.src = `data:image/png;base64,${modelResults.visualization.data}`;
                img.style.maxWidth = '100%';
                img.style.borderRadius = '8px';
                img.style.boxShadow = '0 2px 10px rgba(0,0,0,0.1)';
                visualization.appendChild(img);
            }
        }
        
        // Display confusion matrix if exists
        if (modelResults.confusion_matrix) {
            const cmDiv = document.createElement('div');
            cmDiv.className = 'confusion-matrix-container';
            cmDiv.innerHTML = `
                <h4>Confusion Matrix</h4>
                <img src="data:image/png;base64,${modelResults.confusion_matrix.data}" style="max-width: 100%; border-radius: 8px;">
            `;
            visualization.appendChild(cmDiv);
        }
        
        // Display feature importance if exists
        if (modelResults.feature_importance) {
            const fiDiv = document.createElement('div');
            fiDiv.className = 'feature-importance-container';
            fiDiv.innerHTML = `
                <h4>Feature Importance</h4>
                <img src="data:image/png;base64,${modelResults.feature_importance.data}" style="max-width: 100%; border-radius: 8px;">
            `;
            visualization.appendChild(fiDiv);
        }
        
        // Display predictions if available
        if (modelResults.predictions) {
            const predictionsDiv = document.createElement('div');
            predictionsDiv.className = 'predictions-container';
            
            let predictionsHTML = '<h4><i class="fas fa-table"></i> Predictions</h4><div class="table-responsive"><table class="predictions-table"><thead><tr>';
            
            // Create headers
            for (const key in modelResults.predictions) {
                predictionsHTML += `<th>${key.charAt(0).toUpperCase() + key.slice(1)}</th>`;
            }
            predictionsHTML += '</tr></thead><tbody>';
            
            // Create rows (show first 10 predictions)
            const maxRows = Math.min(10, modelResults.predictions[Object.keys(modelResults.predictions)[0]].length);
            for (let i = 0; i < maxRows; i++) {
                predictionsHTML += '<tr>';
                for (const key in modelResults.predictions) {
                    predictionsHTML += `<td>${modelResults.predictions[key][i]}</td>`;
                }
                predictionsHTML += '</tr>';
            }
            
            predictionsHTML += '</tbody></table></div>';
            
            if (maxRows < modelResults.predictions[Object.keys(modelResults.predictions)[0]].length) {
                predictionsHTML += `<p>Showing first ${maxRows} of ${modelResults.predictions[Object.keys(modelResults.predictions)[0]].length} predictions</p>`;
            }
            
            predictionsDiv.innerHTML = predictionsHTML;
            visualization.appendChild(predictionsDiv);
        }
    }
    
    function downloadResults() {
        if (!modelResults) {
            alert('No results to download');
            return;
        }
        
        // Create a JSON blob
        const blob = new Blob([JSON.stringify(modelResults, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        
        // Create a temporary link and trigger download
        const a = document.createElement('a');
        a.href = url;
        a.download = 'ml_junior_results.json';
        document.body.appendChild(a);
        a.click();
        
        // Clean up
        setTimeout(() => {
            document.body.removeChild(a);
            URL.revokeObjectURL(url);
        }, 100);
    }
    
    function resetAnalysis() {
        // Reset the entire workflow
        currentStep = 1;
        uploadedData = null;
        cleanedData = null;
        selectedModel = null;
        modelResults = null;
        
        // Reset UI
        fileUpload.value = '';
        fileName.textContent = 'No file chosen';
        document.getElementById('data-preview-table').innerHTML = '';
        document.getElementById('missing-values').innerHTML = '';
        document.getElementById('model-config-options').innerHTML = '';
        document.getElementById('metrics-display').innerHTML = '';
        document.getElementById('visualization').innerHTML = '';
        
        // Reset radio buttons
        document.getElementById('remove-na').checked = true;
        document.getElementById('impute-method').disabled = true;
        
        // Reset model selection
        document.querySelector('.category-btn.active').classList.remove('active');
        document.querySelector('.category-btn[data-category="supervised"]').classList.add('active');
        document.querySelectorAll('.model-options').forEach(opt => opt.classList.add('hidden'));
        document.querySelector('.model-options.supervised').classList.remove('hidden');
        
        // Remove recommendations
        const existingRec = document.querySelector('.model-recommendations');
        if (existingRec) existingRec.remove();
        
        // Hide "no cleaning needed" message
        document.getElementById('no-cleaning-needed').style.display = 'none';
        document.getElementById('cleaning-options').style.display = 'block';
        
        // Update steps
        updateStep(1);
    }
    
    function updateStep(step) {
        currentStep = step;
        
        // Update step indicators
        steps.forEach((s, index) => {
            if (index + 1 <= step) {
                s.classList.add('active');
            } else {
                s.classList.remove('active');
            }
        });
        
        // Update content visibility
        stepContents.forEach((content, index) => {
            if (index + 1 === step) {
                content.classList.remove('hidden');
            } else {
                content.classList.add('hidden');
            }
        });
    }
    
    function showLoading() {
        document.body.style.cursor = 'wait';
    }
    
    function hideLoading() {
        document.body.style.cursor = 'default';
    }
});