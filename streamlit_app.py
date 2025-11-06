import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

from random_forest_from_scratch import (
    RandomForestClassifier,
    DecisionTreeClassifier,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)


def load_sample_datasets():
    """Load built-in classification datasets for demonstration."""
    datasets = {}
    
    try:
        from sklearn.datasets import load_iris
        iris = load_iris()
        datasets['Iris'] = {
            'data': pd.DataFrame(iris.data, columns=iris.feature_names),
            'target': iris.target,
            'target_names': iris.target_names,
            'description': 'Iris dataset - 3 classes, 4 features'
        }
        
        datasets['Iris (Binary)'] = {
            'data': pd.DataFrame(iris.data[iris.target != 2], columns=iris.feature_names),
            'target': iris.target[iris.target != 2],
            'target_names': iris.target_names[:2],
            'description': 'Iris dataset (setosa vs versicolor) - 2 classes, 4 features'
        }
    except ImportError:
        pass
    
    try:
        from sklearn.datasets import load_breast_cancer
        cancer = load_breast_cancer()
        datasets['Breast Cancer'] = {
            'data': pd.DataFrame(cancer.data, columns=cancer.feature_names),
            'target': cancer.target,
            'target_names': cancer.target_names,
            'description': 'Breast cancer diagnostic dataset - binary classification'
        }
    except ImportError:
        pass
    
    try:
        from sklearn.datasets import load_wine
        wine = load_wine()
        datasets['Wine'] = {
            'data': pd.DataFrame(wine.data, columns=wine.feature_names),
            'target': wine.target,
            'target_names': wine.target_names,
            'description': 'Wine dataset - 3 classes, 13 features'
        }
    except ImportError:
        pass
    
    try:
        from sklearn.datasets import load_digits
        digits = load_digits(n_class=3)
        datasets['Digits (3 classes)'] = {
            'data': pd.DataFrame(digits.data),
            'target': digits.target,
            'target_names': digits.target_names,
            'description': 'Handwritten digits dataset - 3 classes (0, 1, 2)'
        }
    except ImportError:
        pass
    
    try:
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=500, n_features=10, n_informative=6,
                                   n_redundant=2, n_classes=3, n_clusters_per_class=1,
                                   random_state=42)
        feature_names = [f'Feature_{i+1}' for i in range(10)]
        datasets['Synthetic Data'] = {
            'data': pd.DataFrame(X, columns=feature_names),
            'target': y,
            'target_names': np.array(['Class 0', 'Class 1', 'Class 2']),
            'description': 'Synthetic multi-class classification dataset with 10 features'
        }
    except ImportError:
        pass
    
    return datasets


def create_confusion_matrix_plot(cm, class_names):
    """Create confusion matrix heatmap."""
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=[str(c) for c in class_names],
        y=[str(c) for c in class_names],
        colorscale='Blues',
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 16},
        showscale=True
    ))
    
    fig.update_layout(
        title='Confusion Matrix',
        xaxis_title='Predicted Label',
        yaxis_title='True Label',
        width=500,
        height=500
    )
    
    return fig


def create_feature_importance_plot(importances, feature_names, title):
    """Create bar plot of feature importances."""
    df_plot = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    })
    df_plot = df_plot.sort_values('Importance', ascending=True)
    
    fig = px.bar(
        df_plot, x='Importance', y='Feature',
        orientation='h',
        title=title,
        labels={'Importance': 'Importance Score', 'Feature': 'Feature Name'}
    )
    
    fig.update_layout(width=700, height=max(400, len(feature_names) * 30))
    return fig


def create_probability_distribution_plot(y_true, y_proba, n_classes):
    """Create probability distribution plot for the predicted class."""
    if n_classes == 2:
        df_plot = pd.DataFrame({
            'Probability': y_proba[:, 1],
            'True Class': [f'Class {y}' for y in y_true]
        })
        
        fig = px.histogram(
            df_plot, x='Probability', color='True Class',
            nbins=30, barmode='overlay',
            title='Predicted Probability Distribution (Class 1)',
            labels={'Probability': 'Predicted Probability for Class 1'}
        )
        
        fig.add_vline(x=0.5, line_dash="dash", line_color="red",
                      annotation_text="Decision Threshold")
    else:
        max_proba = np.max(y_proba, axis=1)
        df_plot = pd.DataFrame({
            'Max Probability': max_proba,
            'True Class': [f'Class {y}' for y in y_true]
        })
        
        fig = px.histogram(
            df_plot, x='Max Probability', color='True Class',
            nbins=30, barmode='overlay',
            title='Maximum Predicted Probability Distribution',
            labels={'Max Probability': 'Maximum Predicted Probability'}
        )
    
    fig.update_layout(width=700, height=500)
    return fig


def create_roc_curve_plot(y_true, y_proba, n_classes):
    """Create ROC curve plot for binary classification."""
    if n_classes != 2:
        return None
    
    thresholds = np.linspace(0, 1, 100)
    tpr_list = []
    fpr_list = []
    
    for threshold in thresholds:
        y_pred = (y_proba[:, 1] >= threshold).astype(int)
        
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        tpr_list.append(tpr)
        fpr_list.append(fpr)
    
    auc = np.trapz(tpr_list, fpr_list)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=fpr_list, y=tpr_list,
        mode='lines',
        name=f'ROC Curve (AUC = {abs(auc):.3f})',
        line=dict(color='blue', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(color='red', dash='dash')
    ))
    
    fig.update_layout(
        title='ROC Curve',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        width=700,
        height=500
    )
    
    return fig


def create_tree_stats_plot(stats):
    """Create visualization of tree statistics."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Tree Depth Statistics', 'Number of Leaves Statistics')
    )
    
    fig.add_trace(
        go.Bar(
            x=['Min', 'Avg', 'Max'],
            y=[stats['min_depth'], stats['avg_depth'], stats['max_depth']],
            name='Depth',
            marker_color='lightblue'
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Bar(
            x=['Min', 'Avg', 'Max'],
            y=[stats['min_leaves'], stats['avg_leaves'], stats['max_leaves']],
            name='Leaves',
            marker_color='lightgreen'
        ),
        row=1, col=2
    )
    
    fig.update_layout(
        title='Random Forest Tree Statistics',
        showlegend=False,
        height=400,
        width=800
    )
    
    return fig


def create_class_distribution_plot(y_train, y_test, target_names):
    """Create bar plot showing class distribution in train and test sets."""
    train_counts = np.bincount(y_train)
    test_counts = np.bincount(y_test)
    
    df_plot = pd.DataFrame({
        'Class': list(target_names) * 2,
        'Count': list(train_counts) + list(test_counts),
        'Set': ['Train'] * len(train_counts) + ['Test'] * len(test_counts)
    })
    
    fig = px.bar(
        df_plot, x='Class', y='Count', color='Set',
        barmode='group',
        title='Class Distribution in Train and Test Sets'
    )
    
    fig.update_layout(width=600, height=400)
    return fig


def create_decision_boundary_plot(X, y, model, feature_names):
    """Create decision boundary plot for 2D data."""
    if X.shape[1] != 2:
        return None
    
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    fig = go.Figure()
    
    fig.add_trace(go.Contour(
        x=np.arange(x_min, x_max, h),
        y=np.arange(y_min, y_max, h),
        z=Z,
        colorscale='Viridis',
        showscale=True,
        opacity=0.5,
        colorbar=dict(title="Predicted Class")
    ))
    
    unique_classes = np.unique(y)
    for class_val in unique_classes:
        mask = y == class_val
        fig.add_trace(go.Scatter(
            x=X[mask, 0],
            y=X[mask, 1],
            mode='markers',
            name=f'Class {class_val}',
            marker=dict(size=8, line=dict(width=1, color='white'))
        ))
    
    fig.update_layout(
        title='Decision Boundary',
        xaxis_title=feature_names[0],
        yaxis_title=feature_names[1],
        width=700,
        height=500
    )
    
    return fig


def main():
    st.set_page_config(
        page_title="Random Forest from Scratch",
        page_icon="🌲",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🌲 Random Forest from Scratch")
    st.markdown("An implementation of Random Forest classification algorithm built from scratch using NumPy")
    
    st.sidebar.header("Data Selection")
    
    data_source = st.sidebar.radio(
        "Choose data source:",
        ["Built-in Datasets", "Upload CSV"]
    )
    
    df = None
    target = None
    target_names = None
    dataset_name = ""
    
    if data_source == "Built-in Datasets":
        datasets = load_sample_datasets()
        
        if not datasets:
            st.error("No built-in datasets available. Please install scikit-learn.")
            return
        
        dataset_choice = st.sidebar.selectbox(
            "Select dataset:",
            list(datasets.keys())
        )
        
        if dataset_choice:
            dataset = datasets[dataset_choice]
            df = dataset['data']
            target = dataset['target']
            target_names = dataset['target_names']
            dataset_name = dataset_choice
            
            st.sidebar.info(f"**{dataset_choice}**\n\n{dataset['description']}")
    
    elif data_source == "Upload CSV":
        uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=['csv'])
        
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            dataset_name = uploaded_file.name
            
            if len(df.columns) > 1:
                target_col = st.sidebar.selectbox(
                    "Select target column:",
                    list(df.columns)
                )
                
                if target_col:
                    target = df[target_col].values
                    df = df.drop(columns=[target_col])
                    unique_classes = np.unique(target)
                    target_names = unique_classes
    
    if df is not None and target is not None:
        st.header(f"Dataset: {dataset_name}")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Samples", df.shape[0])
        with col2:
            st.metric("Features", df.shape[1])
        with col3:
            n_classes = len(np.unique(target))
            st.metric("Classes", n_classes)
        
        with st.expander("Dataset Preview"):
            preview_df = df.copy()
            preview_df['Target'] = target
            st.dataframe(preview_df.head(10))
        
        st.subheader("Model Configuration")
        
        feature_selection = st.multiselect(
            "Select features (leave empty for all):",
            list(df.columns),
            default=[]
        )
        
        if len(feature_selection) == 0:
            feature_selection = list(df.columns)
        
        X = df[feature_selection].values
        y = target
        
        from sklearn.model_selection import train_test_split
        test_size = st.slider("Test set size", 0.1, 0.5, 0.2, 0.05)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        st.markdown("#### Random Forest Parameters")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            n_estimators = st.number_input(
                "Number of Trees",
                min_value=1,
                max_value=500,
                value=100,
                step=10,
                help="Number of trees in the forest"
            )
        
        with col2:
            max_depth = st.number_input(
                "Max Depth",
                min_value=1,
                max_value=50,
                value=10,
                step=1,
                help="Maximum depth of each tree"
            )
        
        with col3:
            max_features_option = st.selectbox(
                "Max Features",
                ["sqrt", "log2", "all"],
                help="Number of features to consider for best split"
            )
            
            if max_features_option == "all":
                max_features = None
            else:
                max_features = max_features_option
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            min_samples_split = st.number_input(
                "Min Samples Split",
                min_value=2,
                max_value=20,
                value=2,
                step=1,
                help="Minimum samples required to split a node"
            )
        
        with col2:
            min_samples_leaf = st.number_input(
                "Min Samples Leaf",
                min_value=1,
                max_value=20,
                value=1,
                step=1,
                help="Minimum samples required at a leaf node"
            )
        
        with col3:
            criterion = st.selectbox(
                "Criterion",
                ["gini", "entropy"],
                help="Function to measure split quality"
            )
        
        if st.button("Train Model", type="primary"):
            with st.spinner("Training Random Forest..."):
                model = RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    min_samples_leaf=min_samples_leaf,
                    max_features=max_features,
                    criterion=criterion,
                    bootstrap=True,
                    random_state=42
                )
                
                model.fit(X_train, y_train, verbose=False)
                
                y_train_pred = model.predict(X_train)
                y_test_pred = model.predict(X_test)
                y_train_proba = model.predict_proba(X_train)
                y_test_proba = model.predict_proba(X_test)
                
                st.session_state['model'] = model
                st.session_state['X_train'] = X_train
                st.session_state['X_test'] = X_test
                st.session_state['y_train'] = y_train
                st.session_state['y_test'] = y_test
                st.session_state['y_train_pred'] = y_train_pred
                st.session_state['y_test_pred'] = y_test_pred
                st.session_state['y_train_proba'] = y_train_proba
                st.session_state['y_test_proba'] = y_test_proba
                st.session_state['feature_names'] = feature_selection
                st.session_state['target_names'] = target_names
                st.session_state['n_classes'] = n_classes
                
                st.success("Model trained successfully!")
        
        if 'model' in st.session_state:
            model = st.session_state['model']
            X_train = st.session_state['X_train']
            X_test = st.session_state['X_test']
            y_train = st.session_state['y_train']
            y_test = st.session_state['y_test']
            y_train_pred = st.session_state['y_train_pred']
            y_test_pred = st.session_state['y_test_pred']
            y_train_proba = st.session_state['y_train_proba']
            y_test_proba = st.session_state['y_test_proba']
            feature_names = st.session_state['feature_names']
            target_names = st.session_state['target_names']
            n_classes = st.session_state['n_classes']
            
            st.header("Model Results")
            
            average_type = 'binary' if n_classes == 2 else 'macro'
            
            train_acc = accuracy_score(y_train, y_train_pred)
            train_precision = precision_score(y_train, y_train_pred, average=average_type)
            train_recall = recall_score(y_train, y_train_pred, average=average_type)
            train_f1 = f1_score(y_train, y_train_pred, average=average_type)
            
            test_acc = accuracy_score(y_test, y_test_pred)
            test_precision = precision_score(y_test, y_test_pred, average=average_type)
            test_recall = recall_score(y_test, y_test_pred, average=average_type)
            test_f1 = f1_score(y_test, y_test_pred, average=average_type)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Training Metrics")
                met_col1, met_col2 = st.columns(2)
                with met_col1:
                    st.metric("Accuracy", f"{train_acc:.4f}")
                    st.metric("Precision", f"{train_precision:.4f}")
                with met_col2:
                    st.metric("Recall", f"{train_recall:.4f}")
                    st.metric("F1 Score", f"{train_f1:.4f}")
            
            with col2:
                st.subheader("Test Metrics")
                met_col1, met_col2 = st.columns(2)
                with met_col1:
                    st.metric("Accuracy", f"{test_acc:.4f}")
                    st.metric("Precision", f"{test_precision:.4f}")
                with met_col2:
                    st.metric("Recall", f"{test_recall:.4f}")
                    st.metric("F1 Score", f"{test_f1:.4f}")
            
            st.markdown("---")
            
            with st.expander("Random Forest Statistics"):
                stats = model.get_tree_stats()
                
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Tree Depth:**")
                    st.write(f"- Average: {stats['avg_depth']:.2f}")
                    st.write(f"- Min: {stats['min_depth']}")
                    st.write(f"- Max: {stats['max_depth']}")
                
                with col2:
                    st.write("**Number of Leaves:**")
                    st.write(f"- Average: {stats['avg_leaves']:.2f}")
                    st.write(f"- Min: {stats['min_leaves']}")
                    st.write(f"- Max: {stats['max_leaves']}")
                
                st.write(f"**Total Trees:** {len(model.trees)}")
            
            st.subheader("Visualizations")
            
            tab_names = ["Confusion Matrix", "Feature Importance", "Probability Distribution", "Tree Statistics", "Class Distribution"]
            
            if n_classes == 2:
                tab_names.append("ROC Curve")
            
            if len(feature_names) == 2:
                tab_names.append("Decision Boundary")
            
            viz_tabs = st.tabs(tab_names)
            
            tab_idx = 0
            
            with viz_tabs[tab_idx]:
                cm = confusion_matrix(y_test, y_test_pred)
                fig_cm = create_confusion_matrix_plot(cm, target_names)
                st.plotly_chart(fig_cm, use_container_width=True)
                
                st.info("""
                **Confusion Matrix:**
                - Shows the distribution of actual vs predicted classifications
                - Diagonal elements show correct predictions
                - Off-diagonal elements show misclassifications
                """)
            tab_idx += 1
            
            with viz_tabs[tab_idx]:
                fig_importance = create_feature_importance_plot(
                    model.feature_importances_,
                    feature_names,
                    "Feature Importance"
                )
                st.plotly_chart(fig_importance, use_container_width=True)
                
                st.info("""
                **Feature Importance:**
                - Shows the relative importance of each feature
                - Based on how frequently features are used for splitting across all trees
                - Higher values indicate more important features
                """)
            tab_idx += 1
            
            with viz_tabs[tab_idx]:
                fig_prob = create_probability_distribution_plot(y_test, y_test_proba, n_classes)
                st.plotly_chart(fig_prob, use_container_width=True)
                
                st.info("""
                **Probability Distribution:**
                - Shows the distribution of predicted probabilities
                - Good separation indicates confident predictions
                - Overlap indicates uncertain predictions
                """)
            tab_idx += 1
            
            with viz_tabs[tab_idx]:
                stats = model.get_tree_stats()
                fig_stats = create_tree_stats_plot(stats)
                st.plotly_chart(fig_stats, use_container_width=True)
                
                st.info("""
                **Tree Statistics:**
                - Shows statistics about the trees in the forest
                - Depth indicates how deep the trees grow
                - Number of leaves indicates tree complexity
                """)
            tab_idx += 1
            
            with viz_tabs[tab_idx]:
                fig_class = create_class_distribution_plot(y_train, y_test, target_names)
                st.plotly_chart(fig_class, use_container_width=True)
                
                st.info("""
                **Class Distribution:**
                - Shows the distribution of classes in train and test sets
                - Should be balanced for best results
                - Stratified split helps maintain class proportions
                """)
            tab_idx += 1
            
            if n_classes == 2:
                with viz_tabs[tab_idx]:
                    fig_roc = create_roc_curve_plot(y_test, y_test_proba, n_classes)
                    if fig_roc:
                        st.plotly_chart(fig_roc, use_container_width=True)
                        
                        st.info("""
                        **ROC Curve:**
                        - Shows trade-off between true positive rate and false positive rate
                        - Area Under Curve (AUC) summarizes overall performance
                        - AUC = 0.5 is random, AUC = 1.0 is perfect
                        - Closer to top-left corner is better
                        """)
                tab_idx += 1
            
            if len(feature_names) == 2:
                with viz_tabs[tab_idx]:
                    fig_boundary = create_decision_boundary_plot(
                        X_test, y_test, model, feature_names
                    )
                    if fig_boundary:
                        st.plotly_chart(fig_boundary, use_container_width=True)
                        
                        st.info("""
                        **Decision Boundary:**
                        - Shows how the Random Forest separates different classes
                        - Colors represent predicted regions
                        - Points show actual data samples
                        - Complex boundaries show ensemble nature of Random Forest
                        """)
    
    else:
        st.info("Please select a data source from the sidebar to get started!")
        
        st.markdown("""
        ### About Random Forest
        
        Random Forest is an ensemble learning method that:
        - Builds multiple decision trees during training
        - Uses bootstrap sampling (bagging) to create diverse trees
        - Randomly selects features at each split to reduce correlation
        - Makes predictions by aggregating votes from all trees
        
        **Advantages:**
        - High accuracy and robust to overfitting
        - Works well with high-dimensional data
        - Provides feature importance rankings
        - Handles missing values and maintains accuracy for missing data
        - Can handle both classification and regression tasks
        
        **Key Parameters:**
        - **n_estimators**: Number of trees in the forest
        - **max_depth**: Maximum depth of each tree
        - **max_features**: Number of features to consider for best split
        - **min_samples_split**: Minimum samples required to split a node
        - **min_samples_leaf**: Minimum samples required at a leaf node
        - **criterion**: Function to measure split quality (gini or entropy)
        """)


if __name__ == "__main__":
    main()

