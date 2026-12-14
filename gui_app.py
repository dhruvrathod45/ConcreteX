"""
Concrete Compressive Strength Prediction - Desktop GUI Application
Professional interface for engineers and researchers
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import pandas as pd
import joblib
import json
from datetime import datetime
import os
import sys
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.patches as mpatches
from scipy import stats
try:
    import seaborn as sns
    sns.set_style("whitegrid")
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


def resource_path(relative_path):
    """Get absolute path to resource, works for dev and for PyInstaller"""
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    
    return os.path.join(base_path, relative_path)


class ConcreteStrengthApp:
    """Desktop application for concrete strength prediction"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Concrete Strength Predictor")
        self.root.geometry("1600x950")
        self.root.resizable(True, True)
        self.root.state('zoomed')  # Start maximized on Windows
        
        # Modern color scheme
        self.colors = {
            'primary': '#1e88e5',      # Modern blue
            'secondary': '#43a047',    # Green accent
            'accent': '#e53935',       # Red accent
            'bg_light': '#f5f7fa',     # Light background
            'bg_card': '#ffffff',      # Card background
            'text_dark': '#2c3e50',    # Dark text
            'text_light': '#7f8c8d',   # Light text
            'border': '#e0e0e0',       # Border color
            'success': '#4caf50',      # Success green
            'warning': '#ff9800',      # Warning orange
            'danger': '#f44336'        # Danger red
        }
        
        # Configure root background
        self.root.configure(bg=self.colors['bg_light'])
        
        # Load model and artifacts
        self.load_model_artifacts()
        
        # Configure styles
        self.setup_styles()
        
        # Create GUI
        self.create_widgets()
        
        # Prediction history
        self.prediction_history = []
        self.batch_results = None  # Store batch prediction results
        
        # Load test data for validation visualizations
        self.load_test_data()
        
        # Store SHAP explainer if available
        self.shap_explainer = None
        if HAS_SHAP:
            try:
                self.initialize_shap()
            except:
                pass
        
    def load_model_artifacts(self):
        """Load trained model and preprocessing artifacts"""
        try:
            # Load the best model as default (using resource_path for PyInstaller)
            self.model = joblib.load(resource_path('models/best_model.joblib'))
            self.scaler = joblib.load(resource_path('models/scaler.joblib'))
            
            with open(resource_path('models/feature_names.json'), 'r') as f:
                self.feature_names = json.load(f)
            
            with open(resource_path('models/model_metadata.json'), 'r') as f:
                self.metadata = json.load(f)
            
            # Try to load all individual models if available
            self.all_models = {}
            self.available_models = []
            
            # Load individual model files if they exist
            model_files = {
                'Random Forest': 'models/random_forest.joblib',
                'Gradient Boosting': 'models/gradient_boosting.joblib',
                'XGBoost': 'models/xgboost.joblib',
                'CatBoost': 'models/catboost.joblib',
                'Neural Network': 'models/neural_network.joblib'
            }
            
            for name, filepath in model_files.items():
                try:
                    self.all_models[name] = joblib.load(resource_path(filepath))
                    self.available_models.append(name)
                    print(f"  ✓ Loaded {name}")
                except Exception as e:
                    print(f"  ✗ Could not load {name}: {e}")
                    pass
            
            # If individual models not found, use the best model only
            if not self.all_models:
                best_name = self.metadata.get('model_type', 'Best Model')
                self.all_models[best_name] = self.model
                self.available_models = [best_name]
            
            # Set current model to best model
            self.current_model_name = self.metadata.get('model_type', list(self.all_models.keys())[0])
            self.current_model = self.all_models.get(self.current_model_name, self.model)
            
            print(f"✓ Model artifacts loaded successfully")
            print(f"✓ Available models: {', '.join(self.available_models)}")
            print(f"✓ Current model: {self.current_model_name}")
            
        except FileNotFoundError:
            messagebox.showerror(
                "Error",
                "Model files not found!\n\nPlease run 'train_model.py' first to train the model."
            )
            self.root.destroy()
            
    def setup_styles(self):
        """Configure modern UI styles"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Modern labels
        style.configure('Title.TLabel', 
                       font=('Segoe UI', 20, 'bold'), 
                       foreground=self.colors['primary'],
                       background=self.colors['bg_light'])
        
        style.configure('Subtitle.TLabel', 
                       font=('Segoe UI', 11), 
                       foreground=self.colors['text_light'],
                       background=self.colors['bg_light'])
        
        style.configure('Header.TLabel', 
                       font=('Segoe UI', 11, 'bold'), 
                       foreground=self.colors['text_dark'],
                       background=self.colors['bg_card'])
        
        style.configure('Info.TLabel', 
                       font=('Segoe UI', 9), 
                       foreground=self.colors['text_light'],
                       background=self.colors['bg_card'])
        
        style.configure('Result.TLabel', 
                       font=('Segoe UI', 12, 'bold'), 
                       foreground=self.colors['success'])
        
        # Modern buttons with gradient-like effect
        style.configure('Predict.TButton', 
                       font=('Segoe UI', 11, 'bold'), 
                       padding=12,
                       background=self.colors['primary'],
                       foreground='white')
        style.map('Predict.TButton',
                 background=[('active', '#1976d2'), ('pressed', '#1565c0')])
        
        style.configure('Action.TButton', 
                       font=('Segoe UI', 10), 
                       padding=10,
                       background=self.colors['secondary'])
        style.map('Action.TButton',
                 background=[('active', '#388e3c'), ('pressed', '#2e7d32')])
        
        # Notebook (tabs) styling
        style.configure('TNotebook', 
                       background=self.colors['bg_light'],
                       borderwidth=0)
        style.configure('TNotebook.Tab', 
                       font=('Segoe UI', 10, 'bold'),
                       padding=[20, 10],
                       background=self.colors['bg_card'])
        style.map('TNotebook.Tab',
                 background=[('selected', self.colors['primary'])],
                 foreground=[('selected', 'white'), ('!selected', self.colors['text_dark'])])
        
        # LabelFrame styling
        style.configure('TLabelframe', 
                       background=self.colors['bg_card'],
                       borderwidth=2,
                       relief='flat')
        style.configure('TLabelframe.Label', 
                       font=('Segoe UI', 11, 'bold'),
                       foreground=self.colors['primary'],
                       background=self.colors['bg_card'])
        
        # Frame styling
        style.configure('TFrame', background=self.colors['bg_light'])
        style.configure('Card.TFrame', background=self.colors['bg_card'])
        
        # Entry styling
        style.configure('TEntry', 
                       fieldbackground='white',
                       borderwidth=1,
                       relief='solid')
        
    def create_widgets(self):
        """Create all GUI widgets"""
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        
        # Header
        self.create_header(main_frame)
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=10)
        main_frame.rowconfigure(1, weight=1)
        main_frame.columnconfigure(0, weight=1)
        
        # Tab 1: Prediction
        prediction_tab = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(prediction_tab, text="Prediction")
        self.create_prediction_tab(prediction_tab)
        
        # Tab 2: Results
        results_tab = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(results_tab, text="Results & Analysis")
        self.create_results_tab(results_tab)
        
        # Tab 3: Model Info
        info_tab = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(info_tab, text="Model Information")
        self.create_info_tab(info_tab)
        
        # Tab 4: Advanced Visualizations
        viz_tab = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(viz_tab, text="📊 Advanced Charts")
        self.create_advanced_viz_tab(viz_tab)
        
        # Tab 5: History
        history_tab = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(history_tab, text="Prediction History")
        self.create_history_tab(history_tab)
        
    def create_header(self, parent):
        """Create application header"""
        header_frame = ttk.Frame(parent)
        header_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        header_frame.columnconfigure(0, weight=1)
        
        ttk.Label(
            header_frame,
            text="Concrete Compressive Strength Predictor",
            style='Title.TLabel'
        ).grid(row=0, column=0, sticky=tk.W)
        
        # Help button in top-right corner
        help_button = tk.Button(
            header_frame,
            text="❓ Help",
            command=self.show_help,
            font=('Segoe UI', 10, 'bold'),
            bg=self.colors['primary'],
            fg='white',
            bd=0,
            padx=15,
            pady=8,
            cursor='hand2',
            relief='flat'
        )
        help_button.grid(row=0, column=1, sticky=tk.E, padx=5)
        
        # Hover effect for help button
        def on_enter(e):
            help_button.config(bg='#1976d2')
        
        def on_leave(e):
            help_button.config(bg=self.colors['primary'])
        
        help_button.bind('<Enter>', on_enter)
        help_button.bind('<Leave>', on_leave)
        
    def create_prediction_tab(self, parent):
        """Create prediction input tab"""
        # Main container with modern padding
        main_container = ttk.Frame(parent, style='TFrame')
        main_container.grid(row=0, column=0, sticky='nsew', padx=15, pady=15)
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        main_container.columnconfigure(0, weight=1)
        main_container.rowconfigure(0, weight=1)
        
        # Input panel with card design
        left_frame = ttk.Frame(main_container, style='Card.TFrame', padding="25")
        left_frame.grid(row=0, column=0, sticky='nsew')
        
        # Card title
        title_label = ttk.Label(left_frame, text="📊 Mix Design Parameters", style='Title.TLabel')
        title_label.grid(row=0, column=0, columnspan=4, sticky=tk.W, pady=(0, 10))
        
        # Model selector
        model_frame = ttk.Frame(left_frame, style='Card.TFrame')
        model_frame.grid(row=1, column=0, columnspan=4, sticky=(tk.W, tk.E), pady=(0, 20))
        
        ttk.Label(model_frame, text="🤖 Select Prediction Algorithm:", 
                 font=('Segoe UI', 10, 'bold')).grid(row=0, column=0, sticky=tk.W, padx=5)
        
        self.model_selector = ttk.Combobox(model_frame, state='readonly', width=25,
                                           font=('Segoe UI', 10))
        self.model_selector['values'] = self.available_models
        self.model_selector.current(self.available_models.index(self.current_model_name))
        self.model_selector.grid(row=0, column=1, padx=10, sticky=tk.W)
        self.model_selector.bind('<<ComboboxSelected>>', self.on_model_change)
        
        # Show model performance
        if self.current_model_name in self.metadata.get('all_results', {}):
            perf = self.metadata['all_results'][self.current_model_name]
            perf_text = f"R² = {perf['R2']:.4f} | RMSE = {perf['RMSE']:.2f} MPa"
            self.model_perf_label = ttk.Label(model_frame, text=perf_text,
                                             font=('Segoe UI', 9), foreground='#666')
            self.model_perf_label.grid(row=0, column=2, padx=10, sticky=tk.W)
        
        # Input fields with modern styling
        self.input_vars = {}
        input_specs = [
            ("Cement", "kg/m³", 0, 600, 350),
            ("Blast Furnace Slag", "kg/m³", 0, 400, 0),
            ("Fly Ash", "kg/m³", 0, 300, 0),
            ("Silica Fume", "kg/m³", 0, 50, 0),
            ("Water", "kg/m³", 100, 250, 180),
            ("Superplasticizer", "kg/m³", 0, 20, 0),
            ("Coarse Aggregate", "kg/m³", 800, 1200, 1000),
            ("Fine Aggregate", "kg/m³", 600, 900, 750),
            ("Age", "days", 1, 365, 28)
        ]
        
        for idx, (name, unit, min_val, max_val, default) in enumerate(input_specs):
            row = idx + 2  # Start from row 2 (0 is title, 1 is model selector)
            # Label with icon
            icon = "🏗️" if "Aggregate" in name else "⚡" if name == "Age" else "🧱"
            ttk.Label(left_frame, text=f"{icon} {name}:", style='Header.TLabel').grid(
                row=row, column=0, sticky=tk.W, pady=8
            )
            
            # Entry with modern border
            var = tk.DoubleVar(value=default)
            self.input_vars[name] = var
            
            entry_frame = tk.Frame(left_frame, bg='white', bd=1, relief='solid', highlightthickness=0)
            entry_frame.grid(row=row, column=1, padx=8, pady=8, sticky='ew')
            
            entry = tk.Entry(entry_frame, textvariable=var, width=15, font=('Segoe UI', 10),
                           bd=0, highlightthickness=0, bg='white', fg=self.colors['text_dark'])
            entry.pack(padx=8, pady=6)
            
            # Unit label
            ttk.Label(left_frame, text=unit, style='Info.TLabel').grid(
                row=row, column=2, sticky=tk.W, padx=5
            )
            
            # Range label
            ttk.Label(left_frame, text=f"({min_val}-{max_val})", style='Info.TLabel').grid(
                row=row, column=3, sticky=tk.W
            )
        
        # Modern button section
        button_section = ttk.Frame(left_frame, style='Card.TFrame')
        button_section.grid(row=len(input_specs)+1, column=0, columnspan=4, pady=(25, 0), sticky='ew')
        
        # Separator line
        separator = tk.Frame(left_frame, height=2, bg=self.colors['border'])
        separator.grid(row=len(input_specs)+1, column=0, columnspan=4, sticky='ew', pady=(20, 15))
        
        button_frame = ttk.Frame(button_section, style='Card.TFrame')
        button_frame.pack(fill='both', expand=True)
        
        # Row 1: Primary actions with modern styling
        predict_btn = tk.Button(
            button_frame,
            text="🎯 PREDICT STRENGTH",
            command=self.predict_strength,
            font=('Segoe UI', 11, 'bold'),
            bg=self.colors['primary'],
            fg='white',
            activebackground='#1976d2',
            activeforeground='white',
            bd=0,
            padx=20,
            pady=12,
            cursor='hand2',
            relief='flat'
        )
        predict_btn.grid(row=0, column=0, padx=5, pady=5, sticky='ew')
        
        reset_btn = tk.Button(
            button_frame,
            text="🔄 Reset Values",
            command=self.reset_inputs,
            font=('Segoe UI', 10),
            bg=self.colors['text_light'],
            fg='white',
            activebackground='#5a6c7d',
            activeforeground='white',
            bd=0,
            padx=20,
            pady=12,
            cursor='hand2',
            relief='flat'
        )
        reset_btn.grid(row=0, column=1, padx=5, pady=5, sticky='ew')
        
        preset_btn = tk.Button(
            button_frame,
            text="📋 Load Preset",
            command=self.load_preset,
            font=('Segoe UI', 10),
            bg=self.colors['secondary'],
            fg='white',
            activebackground='#388e3c',
            activeforeground='white',
            bd=0,
            padx=20,
            pady=12,
            cursor='hand2',
            relief='flat'
        )
        preset_btn.grid(row=0, column=2, padx=5, pady=5, sticky='ew')
        
        # Row 2: File operations
        upload_btn = tk.Button(
            button_frame,
            text="📂 Upload Batch File",
            command=self.upload_batch_file,
            font=('Segoe UI', 10),
            bg='#5e35b1',
            fg='white',
            activebackground='#512da8',
            activeforeground='white',
            bd=0,
            padx=20,
            pady=12,
            cursor='hand2',
            relief='flat'
        )
        upload_btn.grid(row=1, column=0, padx=5, pady=5, sticky='ew')
        
        download_results_btn = tk.Button(
            button_frame,
            text="💾 Download Results",
            command=self.download_results,
            font=('Segoe UI', 10),
            bg='#00897b',
            fg='white',
            activebackground='#00796b',
            activeforeground='white',
            bd=0,
            padx=20,
            pady=12,
            cursor='hand2',
            relief='flat'
        )
        download_results_btn.grid(row=1, column=1, padx=5, pady=5, sticky='ew')
        
        download_charts_btn = tk.Button(
            button_frame,
            text="📊 Download Charts",
            command=self.download_charts,
            font=('Segoe UI', 10),
            bg='#fb8c00',
            fg='white',
            activebackground='#f57c00',
            activeforeground='white',
            bd=0,
            padx=20,
            pady=12,
            cursor='hand2',
            relief='flat'
        )
        download_charts_btn.grid(row=1, column=2, padx=5, pady=5, sticky='ew')
        
        # Configure button columns for equal width
        for i in range(3):
            button_frame.columnconfigure(i, weight=1, uniform='btn')
        
    def create_results_tab(self, parent):
        """Create results display tab with modern styling"""
        # Configure parent
        parent.rowconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)
        parent.columnconfigure(0, weight=1)
        
        # Results card
        results_container = ttk.Frame(parent, style='Card.TFrame', padding="25")
        results_container.grid(row=0, column=0, sticky='nsew', padx=15, pady=(15, 8))
        
        title_label = ttk.Label(results_container, text="📊 Prediction Results", style='Title.TLabel')
        title_label.grid(row=0, column=0, sticky=tk.W, pady=(0, 15))
        
        text_frame = tk.Frame(results_container, bg='white', bd=1, relief='solid')
        text_frame.grid(row=1, column=0, sticky='nsew')
        results_container.rowconfigure(1, weight=1)
        results_container.columnconfigure(0, weight=1)
        
        self.results_text = tk.Text(text_frame, 
                                   font=('Consolas', 10), 
                                   wrap=tk.WORD,
                                   bg='white',
                                   fg=self.colors['text_dark'],
                                   bd=0,
                                   padx=15,
                                   pady=15)
        self.results_text.pack(side=tk.LEFT, fill='both', expand=True)
        
        # Scrollbar
        scrollbar = ttk.Scrollbar(text_frame, command=self.results_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill='y')
        self.results_text.config(yscrollcommand=scrollbar.set)
        
        # Visualization card
        viz_container = ttk.Frame(parent, style='Card.TFrame', padding="25")
        viz_container.grid(row=1, column=0, sticky='nsew', padx=15, pady=(8, 15))
        
        title_label2 = ttk.Label(viz_container, text="📈 Visual Analysis", style='Title.TLabel')
        title_label2.grid(row=0, column=0, sticky=tk.W, pady=(0, 15))
        
        viz_frame = tk.Frame(viz_container, bg='white', bd=1, relief='solid')
        viz_frame.grid(row=1, column=0, sticky='nsew')
        viz_container.rowconfigure(1, weight=1)
        viz_container.columnconfigure(0, weight=1)
        
        self.canvas_frame = viz_frame
        
    def create_info_tab(self, parent):
        """Create model information tab"""
        # Store parent for refreshing
        self.info_tab_parent = parent
        
        # Create text widget
        self.info_text_widget = tk.Text(parent, width=100, height=35, font=('Consolas', 9), 
                             wrap=tk.WORD, bg='#f8f9fa')
        self.info_text_widget.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        scrollbar = ttk.Scrollbar(parent, command=self.info_text_widget.yview)
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.info_text_widget.config(yscrollcommand=scrollbar.set)
        
        parent.rowconfigure(0, weight=1)
        parent.columnconfigure(0, weight=1)
        
        # Initial content
        self.update_info_tab()
    
    def update_info_tab(self):
        """Update model information tab with currently selected model"""
        # Get current model's performance
        current_perf = self.metadata['all_results'].get(self.current_model_name, self.metadata['performance'])
        
        info_text = f"""
CURRENTLY SELECTED MODEL
{'='*80}

Model Type: {self.current_model_name}
Training Date: {self.metadata.get('training_date', 'N/A')}

PERFORMANCE METRICS (Selected Model)
{'='*80}
R2 Score:  {current_perf['R2']:.4f}
RMSE:      {current_perf['RMSE']:.4f} MPa
MAE:       {current_perf['MAE']:.4f} MPa
CV R² Mean: {current_perf.get('CV_R2_Mean', 0):.4f}
CV R² Std:  {current_perf.get('CV_R2_Std', 0):.4f}

FEATURES ({len(self.feature_names)})
{'='*80}
{chr(10).join(f"  {i+1}. {name}" for i, name in enumerate(self.feature_names))}

ALL MODELS COMPARISON
{'='*80}
"""
        
        # Sort models by R2 score
        sorted_models = sorted(self.metadata['all_results'].items(), 
                              key=lambda x: x[1]['R2'], reverse=True)
        
        for idx, (model_name, metrics) in enumerate(sorted_models):
            marker = "⭐ SELECTED" if model_name == self.current_model_name else f"  #{idx+1}"
            best_marker = " (BEST)" if idx == 0 else ""
            info_text += f"\n{marker} {model_name}{best_marker}:\n"
            info_text += f"  R2 Score:    {metrics['R2']:.4f}\n"
            info_text += f"  RMSE:        {metrics['RMSE']:.4f} MPa\n"
            info_text += f"  MAE:         {metrics['MAE']:.4f} MPa\n"
            info_text += f"  CV R² Mean:  {metrics.get('CV_R2_Mean', 0):.4f}\n"
        
        info_text += f"""

ABOUT THIS APPLICATION
{'='*80}
This application predicts concrete compressive strength based on mix design
parameters and curing age using machine learning models trained on the UCI
Concrete Compressive Strength dataset.

The model considers material quantities, supplementary cementitious materials
(SCMs), chemical admixtures, and curing time to provide accurate predictions
for research and engineering applications.

You can select different algorithms from the dropdown in the Prediction tab
to compare their performance and predictions.

For technical support or feedback, please refer to the documentation.
"""
        
        # Update text widget
        self.info_text_widget.config(state=tk.NORMAL)
        self.info_text_widget.delete(1.0, tk.END)
        self.info_text_widget.insert(1.0, info_text)
        self.info_text_widget.config(state=tk.DISABLED)
        
    def create_history_tab(self, parent):
        """Create prediction history tab"""
        # History table
        table_frame = ttk.Frame(parent)
        table_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        parent.rowconfigure(0, weight=1)
        parent.columnconfigure(0, weight=1)
        
        columns = ('Time', 'Cement', 'Water', 'Age', 'Predicted Strength', 'W/C Ratio')
        self.history_tree = ttk.Treeview(table_frame, columns=columns, show='headings', height=20)
        
        for col in columns:
            self.history_tree.heading(col, text=col)
            self.history_tree.column(col, width=120)
        
        self.history_tree.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Scrollbars
        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.history_tree.yview)
        vsb.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.history_tree.configure(yscrollcommand=vsb.set)
        
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)
        
        # Buttons
        button_frame = ttk.Frame(parent)
        button_frame.grid(row=1, column=0, pady=10)
        
        ttk.Button(button_frame, text="Export to CSV", command=self.export_history).grid(row=0, column=0, padx=5)
        ttk.Button(button_frame, text="Clear History", command=self.clear_history).grid(row=0, column=1, padx=5)
    
    def on_model_change(self, event=None):
        """Handle model selection change"""
        selected_model = self.model_selector.get()
        if selected_model in self.all_models:
            self.current_model_name = selected_model
            self.current_model = self.all_models[selected_model]
            
            # Update performance label
            if hasattr(self, 'model_perf_label'):
                if selected_model in self.metadata.get('all_results', {}):
                    perf = self.metadata['all_results'][selected_model]
                    perf_text = f"R² = {perf['R2']:.4f} | RMSE = {perf['RMSE']:.2f} MPa"
                    self.model_perf_label.config(text=perf_text)
            
            # Update Model Information tab
            if hasattr(self, 'info_text_widget'):
                self.update_info_tab()
            
            print(f"✓ Switched to {selected_model} model")
            print(f"✓ Switched to {selected_model} model")
        
    def predict_strength(self):
        """Perform prediction"""
        try:
            # Get input values
            inputs = {}
            for name, var in self.input_vars.items():
                inputs[name] = var.get()
            
            # Validate inputs
            if any(v < 0 for v in inputs.values()):
                messagebox.showerror("Error", "All values must be non-negative!")
                return
            
            # Create and scale feature vector
            feature_vector = self.create_feature_vector(inputs)
            X_scaled = self.scaler.transform([feature_vector])
            
            # Predict using selected model
            prediction = self.current_model.predict(X_scaled)[0]
            
            # Calculate additional metrics
            wc_ratio = inputs['Water'] / (inputs['Cement'] + 1e-6)
            total_binder = inputs['Cement'] + inputs['Blast Furnace Slag'] + inputs['Fly Ash'] + inputs['Silica Fume']
            scm_percent = ((inputs['Blast Furnace Slag'] + inputs['Fly Ash'] + inputs['Silica Fume']) / total_binder * 100) if total_binder > 0 else 0
            
            # Display results
            self.display_results(prediction, inputs, wc_ratio, total_binder, scm_percent)
            
            # Add to history
            self.add_to_history(prediction, inputs, wc_ratio)
            
            # Create visualization
            self.create_visualization(prediction, inputs)
            
        except Exception as e:
            messagebox.showerror("Prediction Error", f"An error occurred:\n{str(e)}")
    
    def create_feature_vector(self, inputs):
        """Create feature vector with engineered features from inputs dict"""
        # Create dataframe with single row
        X = pd.DataFrame([inputs])
        
        # Add engineered features (same as training)
        X['Water_Cement_Ratio'] = X['Water'] / (X['Cement'] + 1e-6)
        X['Total_Binder'] = X['Cement'] + X['Blast Furnace Slag'] + X['Fly Ash'] + X['Silica Fume']
        X['SCM_Percentage'] = (X['Blast Furnace Slag'] + X['Fly Ash'] + X['Silica Fume']) / (X['Total_Binder'] + 1e-6)
        X['Total_Aggregate'] = X['Coarse Aggregate'] + X['Fine Aggregate']
        X['Fine_Aggregate_Ratio'] = X['Fine Aggregate'] / (X['Total_Aggregate'] + 1e-6)
        X['Binder_Water_Ratio'] = X['Total_Binder'] / (X['Water'] + 1e-6)
        X['Aggregate_Binder_Ratio'] = X['Total_Aggregate'] / (X['Total_Binder'] + 1e-6)
        
        # Ensure correct feature order
        X = X[self.feature_names]
        
        # Return as numpy array (first row)
        return X.values[0]
    
    def display_results(self, prediction, inputs, wc_ratio, total_binder, scm_percent):
        """Display prediction results"""
        # Calculate confidence interval (approximate)
        rmse = self.metadata['performance']['RMSE']
        confidence_lower = max(0, prediction - 1.96 * rmse)
        confidence_upper = prediction + 1.96 * rmse
        
        # Compare with code formulas (simplified)
        aci_strength = self.estimate_aci_strength(inputs['Cement'], wc_ratio, inputs['Age'])
        
        results = f"""
{'='*80}
PREDICTION RESULTS
{'='*80}

PREDICTED COMPRESSIVE STRENGTH: {prediction:.2f} MPa

95% Confidence Interval: {confidence_lower:.2f} - {confidence_upper:.2f} MPa

MIX DESIGN SUMMARY
{'-'*80}
Cement:                    {inputs['Cement']:.1f} kg/m³
Blast Furnace Slag:        {inputs['Blast Furnace Slag']:.1f} kg/m³
Fly Ash:                   {inputs['Fly Ash']:.1f} kg/m³
Silica Fume:               {inputs['Silica Fume']:.1f} kg/m³
Water:                     {inputs['Water']:.1f} kg/m³
Superplasticizer:          {inputs['Superplasticizer']:.1f} kg/m³
Coarse Aggregate:          {inputs['Coarse Aggregate']:.1f} kg/m³
Fine Aggregate:            {inputs['Fine Aggregate']:.1f} kg/m³
Age:                       {inputs['Age']:.0f} days

CALCULATED PARAMETERS
{'-'*80}
Water/Cement Ratio:        {wc_ratio:.3f}
Total Binder:              {total_binder:.1f} kg/m³
SCM Content:               {scm_percent:.1f}%
Total Aggregate:           {inputs['Coarse Aggregate'] + inputs['Fine Aggregate']:.1f} kg/m³

REFERENCE COMPARISON
{'-'*80}
ACI Estimate:              {aci_strength:.2f} MPa
Difference:                {prediction - aci_strength:+.2f} MPa

STRENGTH CLASSIFICATION
{'-'*80}
Grade:                     {self.classify_strength(prediction)}

SUSTAINABILITY METRICS (Estimated)
{'-'*80}
CO₂ Footprint:             {self.estimate_co2(inputs):.1f} kg CO₂/m³
Embodied Energy:           {self.estimate_energy(inputs):.1f} MJ/m³

RECOMMENDATIONS
{'-'*80}
{self.get_recommendations(prediction, wc_ratio, scm_percent)}

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*80}
"""
        
        self.results_text.config(state=tk.NORMAL)
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(1.0, results)
        self.results_text.config(state=tk.DISABLED)
        
    def estimate_aci_strength(self, cement, wc_ratio, age):
        """Simplified ACI 318 strength estimation"""
        # Very simplified formula for reference
        f28 = 15 + (cement / 10) * (0.7 - wc_ratio) * 30
        
        # Age factor (Maturity)
        if age < 28:
            age_factor = age / (4 + 0.85 * age)
        else:
            age_factor = 1.0 + 0.1 * np.log(age / 28)
        
        return max(0, f28 * age_factor)
    
    def classify_strength(self, strength):
        """Classify concrete strength"""
        if strength < 20:
            return "Low Strength (<20 MPa)"
        elif strength < 40:
            return "Normal Strength (20-40 MPa)"
        elif strength < 60:
            return "High Strength (40-60 MPa)"
        else:
            return "Very High Strength (>60 MPa)"
    
    def estimate_co2(self, inputs):
        """Estimate CO2 footprint"""
        # Approximate CO2 emission factors (kg CO2/kg material)
        factors = {
            'Cement': 0.9,
            'Blast Furnace Slag': 0.05,
            'Fly Ash': 0.02,
            'Coarse Aggregate': 0.005,
            'Fine Aggregate': 0.005
        }
        
        total_co2 = sum(inputs.get(material, 0) * factor for material, factor in factors.items())
        return total_co2
    
    def estimate_energy(self, inputs):
        """Estimate embodied energy"""
        # Approximate energy factors (MJ/kg)
        factors = {
            'Cement': 4.5,
            'Blast Furnace Slag': 1.0,
            'Fly Ash': 0.3,
            'Coarse Aggregate': 0.1,
            'Fine Aggregate': 0.1
        }
        
        total_energy = sum(inputs.get(material, 0) * factor for material, factor in factors.items())
        return total_energy
    
    def get_recommendations(self, strength, wc_ratio, scm_percent):
        """Provide mix design recommendations"""
        recommendations = []
        
        if wc_ratio > 0.5:
            recommendations.append("• Consider reducing W/C ratio to improve strength and durability")
        
        if scm_percent < 20:
            recommendations.append("• Adding SCMs (slag/fly ash) can improve sustainability and long-term strength")
        
        if strength < 25:
            recommendations.append("• Increase cement content or reduce water for higher strength")
        
        if strength > 70:
            recommendations.append("• Excellent high-strength mix - consider applications in prestressed structures")
        
        if not recommendations:
            recommendations.append("• Mix design appears well-balanced")
        
        return '\n'.join(recommendations)
    
    def create_visualization(self, prediction, inputs):
        """Create enhanced visualization of results"""
        # Clear previous plot
        for widget in self.canvas_frame.winfo_children():
            widget.destroy()
        
        # Create figure with 4 subplots
        fig = Figure(figsize=(12, 5), dpi=100)
        
        # Plot 1: Strength comparison with confidence intervals
        ax1 = fig.add_subplot(141)
        categories = ['Predicted', 'ACI Est.', 'Dataset\nMean']
        wc_ratio = inputs['Water'] / (inputs['Cement'] + 1e-6)
        aci_est = self.estimate_aci_strength(inputs['Cement'], wc_ratio, inputs['Age'])
        values = [prediction, aci_est, 35.8]
        colors = ['#27ae60', '#3498db', '#95a5a6']
        
        bars = ax1.bar(categories, values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        
        # Add confidence interval to predicted
        rmse = self.metadata['performance']['RMSE']
        ax1.errorbar(0, prediction, yerr=1.96*rmse, fmt='none', ecolor='red', 
                    capsize=5, capthick=2, alpha=0.7, label='95% CI')
        
        ax1.set_ylabel('Strength (MPa)', fontsize=10, fontweight='bold')
        ax1.set_title('Strength Comparison', fontsize=11, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        ax1.legend(loc='upper right', fontsize=8)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}',
                    ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Plot 2: Binder composition pie chart
        ax2 = fig.add_subplot(142)
        binder_materials = []
        binder_quantities = []
        binder_colors = ['#e74c3c', '#9b59b6', '#f39c12', '#1abc9c']
        
        for material, color in zip(['Cement', 'Blast Furnace Slag', 'Fly Ash', 'Silica Fume'], binder_colors):
            if inputs[material] > 0:
                binder_materials.append(material.replace(' ', '\n'))
                binder_quantities.append(inputs[material])
        
        if binder_quantities:
            wedges, texts, autotexts = ax2.pie(binder_quantities, labels=binder_materials, 
                                                autopct='%1.1f%%', startangle=90,
                                                colors=binder_colors[:len(binder_quantities)],
                                                textprops={'fontsize': 8, 'fontweight': 'bold'})
            for autotext in autotexts:
                autotext.set_color('white')
            ax2.set_title('Binder Composition', fontsize=11, fontweight='bold')
        
        # Plot 3: W/C Ratio and strength relationship indicator
        ax3 = fig.add_subplot(143)
        wc_categories = ['Your\nMix', 'Target\nRange']
        wc_values = [wc_ratio, 0.45]  # 0.45 is a typical target
        wc_colors = ['#e74c3c' if wc_ratio > 0.5 else '#27ae60', '#3498db']
        
        bars = ax3.bar(wc_categories, wc_values, color=wc_colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        ax3.axhline(y=0.4, color='green', linestyle='--', alpha=0.5, label='Optimal')
        ax3.axhline(y=0.6, color='red', linestyle='--', alpha=0.5, label='Max Limit')
        ax3.set_ylabel('W/C Ratio', fontsize=10, fontweight='bold')
        ax3.set_title('Water/Cement Ratio', fontsize=11, fontweight='bold')
        ax3.set_ylim(0, max(0.7, wc_ratio * 1.2))
        ax3.legend(loc='upper right', fontsize=7)
        ax3.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Plot 4: Sustainability metrics
        ax4 = fig.add_subplot(144)
        co2 = self.estimate_co2(inputs)
        energy = self.estimate_energy(inputs) / 1000  # Convert to GJ
        
        metrics = ['CO₂\n(kg/m³)', 'Energy\n(GJ/m³)']
        metric_values = [co2, energy * 10]  # Scale energy for visualization
        metric_colors = ['#e67e22', '#16a085']
        
        bars = ax4.barh(metrics, metric_values, color=metric_colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        ax4.set_xlabel('Environmental Impact', fontsize=10, fontweight='bold')
        ax4.set_title('Sustainability', fontsize=11, fontweight='bold')
        ax4.grid(axis='x', alpha=0.3, linestyle='--')
        
        # Add value labels
        ax4.text(co2, 0, f'  {co2:.0f} kg', va='center', fontsize=9, fontweight='bold')
        ax4.text(energy * 10, 1, f'  {energy:.1f} GJ', va='center', fontsize=9, fontweight='bold')
        
        fig.tight_layout(pad=2.0)
        
        # Store figure for download
        self.current_figure = fig
        
        canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def add_to_history(self, prediction, inputs, wc_ratio):
        """Add prediction to history"""
        timestamp = datetime.now().strftime('%H:%M:%S')
        
        self.history_tree.insert('', 0, values=(
            timestamp,
            f"{inputs['Cement']:.0f}",
            f"{inputs['Water']:.0f}",
            f"{inputs['Age']:.0f}",
            f"{prediction:.2f} MPa",
            f"{wc_ratio:.3f}"
        ))
        
        self.prediction_history.append({
            'timestamp': timestamp,
            'inputs': inputs.copy(),
            'prediction': prediction,
            'wc_ratio': wc_ratio
        })
    
    def reset_inputs(self):
        """Reset all input fields to defaults"""
        defaults = {
            "Cement": 350,
            "Blast Furnace Slag": 0,
            "Fly Ash": 0,
            "Silica Fume": 0,
            "Water": 180,
            "Superplasticizer": 0,
            "Coarse Aggregate": 1000,
            "Fine Aggregate": 750,
            "Age": 28
        }
        
        for name, var in self.input_vars.items():
            var.set(defaults[name])
    
    def load_preset(self):
        """Load preset mix designs"""
        presets = {
            "Standard C30/37": {
                "Cement": 350, "Blast Furnace Slag": 0, "Fly Ash": 0, "Silica Fume": 0,
                "Water": 175, "Superplasticizer": 3.5,
                "Coarse Aggregate": 1050, "Fine Aggregate": 750, "Age": 28
            },
            "High Strength C50/60": {
                "Cement": 450, "Blast Furnace Slag": 50, "Fly Ash": 0, "Silica Fume": 0,
                "Water": 160, "Superplasticizer": 8,
                "Coarse Aggregate": 1000, "Fine Aggregate": 700, "Age": 28
            },
            "Eco-Friendly (50% SCM)": {
                "Cement": 200, "Blast Furnace Slag": 100, "Fly Ash": 100, "Silica Fume": 0,
                "Water": 180, "Superplasticizer": 5,
                "Coarse Aggregate": 1050, "Fine Aggregate": 750, "Age": 90
            },
            "Ultra High Performance (UHPC)": {
                "Cement": 600, "Blast Furnace Slag": 0, "Fly Ash": 100, "Silica Fume": 150,
                "Water": 160, "Superplasticizer": 30,
                "Coarse Aggregate": 800, "Fine Aggregate": 900, "Age": 28
            },
            "Early Strength": {
                "Cement": 400, "Blast Furnace Slag": 0, "Fly Ash": 0, "Silica Fume": 0,
                "Water": 160, "Superplasticizer": 6,
                "Coarse Aggregate": 1000, "Fine Aggregate": 750, "Age": 7
            }
        }
        
        # Create selection dialog
        dialog = tk.Toplevel(self.root)
        dialog.title("Load Preset Mix Design")
        dialog.geometry("300x200")
        dialog.resizable(False, False)
        
        ttk.Label(dialog, text="Select a preset:", font=('Segoe UI', 10, 'bold')).pack(pady=10)
        
        listbox = tk.Listbox(dialog, font=('Segoe UI', 9), height=4)
        for preset_name in presets.keys():
            listbox.insert(tk.END, preset_name)
        listbox.pack(padx=20, pady=10, fill=tk.BOTH, expand=True)
        
        def apply_preset():
            selection = listbox.curselection()
            if selection:
                preset_name = listbox.get(selection[0])
                preset_values = presets[preset_name]
                
                for name, value in preset_values.items():
                    if name in self.input_vars:
                        self.input_vars[name].set(value)
                
                dialog.destroy()
                messagebox.showinfo("Preset Loaded", f"'{preset_name}' mix design loaded successfully!")
        
        ttk.Button(dialog, text="Apply", command=apply_preset).pack(pady=10)
    
    def upload_batch_file(self):
        """Upload and process batch CSV/Excel file for predictions"""
        filename = filedialog.askopenfilename(
            title="Select Batch Input File",
            filetypes=[("CSV files", "*.csv"), ("Excel files", "*.xlsx"), ("All files", "*.*")]
        )
        
        if not filename:
            return
        
        try:
            # Read file
            if filename.endswith('.csv'):
                df = pd.read_csv(filename)
            else:
                df = pd.read_excel(filename)
            
            # Normalize column names - strip whitespace and handle variations
            df.columns = df.columns.str.strip()
            
            # Handle alternative column names
            column_mapping = {
                'Sand': 'Fine Aggregate',
                'Age (day)': 'Age',
                'Age(day)': 'Age',
                'age': 'Age',
                'cement': 'Cement',
                'water': 'Water',
                'Concrete compressive strength': None,  # Remove target column if present
                'Compressive Strength': None,
                'Strength': None,
                'Target': None
            }
            
            for old_name, new_name in column_mapping.items():
                if old_name in df.columns:
                    if new_name is None:
                        # Remove target/strength columns
                        df = df.drop(columns=[old_name])
                        print(f"  Removed column '{old_name}' (target variable)")
                    elif new_name not in df.columns:
                        df = df.rename(columns={old_name: new_name})
                        print(f"  Recognized '{old_name}' as '{new_name}'")
            
            # All possible columns
            all_input_cols = ['Cement', 'Blast Furnace Slag', 'Fly Ash', 'Water', 
                            'Superplasticizer', 'Coarse Aggregate', 'Fine Aggregate', 'Age', 'Silica Fume']
            
            # Required columns
            required_cols = ['Cement', 'Water', 'Age', 'Coarse Aggregate', 'Fine Aggregate']
            
            # Check if required columns exist
            missing_required = [col for col in required_cols if col not in df.columns]
            if missing_required:
                messagebox.showerror("Invalid File", 
                    f"Missing required columns:\n{', '.join(missing_required)}\n\n"
                    f"Required: Cement, Water, Age, Coarse Aggregate, Fine Aggregate (or Sand)\n\n"
                    f"Optional: Blast Furnace Slag, Fly Ash, Superplasticizer, Silica Fume\n"
                    f"(Optional columns will default to 0 if not provided)")
                return
            
            # Add missing optional columns with default value 0
            optional_cols = ['Blast Furnace Slag', 'Fly Ash', 'Superplasticizer', 'Silica Fume']
            
            for col in optional_cols:
                if col not in df.columns:
                    df[col] = 0
                    print(f"  Added missing column '{col}' with default value 0")
            
            # Process predictions
            predictions = []
            for idx, row in df.iterrows():
                inputs = {col: row[col] for col in all_input_cols}
                
                # Create feature vector
                feature_vector = self.create_feature_vector(inputs)
                feature_vector_scaled = self.scaler.transform([feature_vector])
                prediction = float(self.current_model.predict(feature_vector_scaled)[0])
                
                predictions.append(prediction)
            
            # Add predictions to dataframe
            df['Predicted_Strength_MPa'] = predictions
            df['WC_Ratio'] = df['Water'] / df['Cement']
            df['Total_Binder'] = df['Cement'] + df['Blast Furnace Slag'] + df['Fly Ash'] + df['Silica Fume']
            
            # Store batch results
            self.batch_results = df
            
            # Show summary
            summary = f"""
Batch Prediction Completed!

Total Samples: {len(df)}
Average Predicted Strength: {df['Predicted_Strength_MPa'].mean():.2f} MPa
Min Strength: {df['Predicted_Strength_MPa'].min():.2f} MPa
Max Strength: {df['Predicted_Strength_MPa'].max():.2f} MPa
Std Deviation: {df['Predicted_Strength_MPa'].std():.2f} MPa

Results are ready for download!
"""
            messagebox.showinfo("Batch Processing Complete", summary)
            
            # Switch to results tab and display batch summary
            self.notebook.select(1)
            self.display_batch_results(df)
            
        except Exception as e:
            messagebox.showerror("Processing Error", f"Failed to process batch file:\n{str(e)}")
    
    def display_batch_results(self, df):
        """Display batch results summary"""
        summary_text = f"""
{'='*80}
BATCH PREDICTION RESULTS
{'='*80}

Total Samples Processed: {len(df)}

STRENGTH STATISTICS
{'-'*80}
Mean:                      {df['Predicted_Strength_MPa'].mean():.2f} MPa
Median:                    {df['Predicted_Strength_MPa'].median():.2f} MPa
Std Deviation:             {df['Predicted_Strength_MPa'].std():.2f} MPa
Min:                       {df['Predicted_Strength_MPa'].min():.2f} MPa
Max:                       {df['Predicted_Strength_MPa'].max():.2f} MPa

MIX DESIGN STATISTICS
{'-'*80}
Avg W/C Ratio:             {df['WC_Ratio'].mean():.3f}
Avg Total Binder:          {df['Total_Binder'].mean():.1f} kg/m³
Avg Cement:                {df['Cement'].mean():.1f} kg/m³

STRENGTH DISTRIBUTION
{'-'*80}
< 20 MPa:                  {len(df[df['Predicted_Strength_MPa'] < 20])} samples
20-40 MPa:                 {len(df[(df['Predicted_Strength_MPa'] >= 20) & (df['Predicted_Strength_MPa'] < 40)])} samples
40-60 MPa:                 {len(df[(df['Predicted_Strength_MPa'] >= 40) & (df['Predicted_Strength_MPa'] < 60)])} samples
> 60 MPa:                  {len(df[df['Predicted_Strength_MPa'] >= 60])} samples

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*80}

Use 'Download Results' to export detailed results to Excel
Use 'Download Charts' to save visualization plots
"""
        
        self.results_text.config(state=tk.NORMAL)
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(1.0, summary_text)
        self.results_text.config(state=tk.DISABLED)
        
        # Create batch visualization
        self.create_batch_visualization(df)
    
    def create_batch_visualization(self, df):
        """Create visualization for batch results"""
        # Clear previous plot
        for widget in self.canvas_frame.winfo_children():
            widget.destroy()
        
        fig = Figure(figsize=(12, 5), dpi=100)
        
        # Plot 1: Strength distribution histogram
        ax1 = fig.add_subplot(131)
        ax1.hist(df['Predicted_Strength_MPa'], bins=20, color='#3498db', alpha=0.7, edgecolor='black')
        ax1.axvline(df['Predicted_Strength_MPa'].mean(), color='red', linestyle='--', 
                   linewidth=2, label=f'Mean: {df["Predicted_Strength_MPa"].mean():.1f} MPa')
        ax1.set_xlabel('Strength (MPa)', fontweight='bold')
        ax1.set_ylabel('Frequency', fontweight='bold')
        ax1.set_title('Strength Distribution', fontweight='bold')
        ax1.legend()
        ax1.grid(alpha=0.3, linestyle='--')
        
        # Plot 2: W/C Ratio vs Strength scatter
        ax2 = fig.add_subplot(132)
        scatter = ax2.scatter(df['WC_Ratio'], df['Predicted_Strength_MPa'], 
                             c=df['Predicted_Strength_MPa'], cmap='RdYlGn', 
                             alpha=0.6, edgecolor='black', s=50)
        ax2.set_xlabel('W/C Ratio', fontweight='bold')
        ax2.set_ylabel('Strength (MPa)', fontweight='bold')
        ax2.set_title('W/C Ratio vs Strength', fontweight='bold')
        ax2.grid(alpha=0.3, linestyle='--')
        plt.colorbar(scatter, ax=ax2, label='Strength (MPa)')
        
        # Plot 3: Strength categories pie chart
        ax3 = fig.add_subplot(133)
        categories = ['< 20 MPa', '20-40 MPa', '40-60 MPa', '> 60 MPa']
        counts = [
            len(df[df['Predicted_Strength_MPa'] < 20]),
            len(df[(df['Predicted_Strength_MPa'] >= 20) & (df['Predicted_Strength_MPa'] < 40)]),
            len(df[(df['Predicted_Strength_MPa'] >= 40) & (df['Predicted_Strength_MPa'] < 60)]),
            len(df[df['Predicted_Strength_MPa'] >= 60])
        ]
        colors_cat = ['#e74c3c', '#f39c12', '#3498db', '#27ae60']
        ax3.pie([c for c in counts if c > 0], 
               labels=[cat for cat, c in zip(categories, counts) if c > 0],
               autopct='%1.1f%%', colors=[col for col, c in zip(colors_cat, counts) if c > 0],
               startangle=90)
        ax3.set_title('Strength Categories', fontweight='bold')
        
        fig.tight_layout(pad=2.0)
        
        # Store figure for download
        self.current_figure = fig
        
        canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def download_results(self):
        """Download current results to Excel"""
        if self.batch_results is not None:
            # Download batch results
            filename = filedialog.asksaveasfilename(
                defaultextension=".xlsx",
                filetypes=[("Excel files", "*.xlsx"), ("CSV files", "*.csv"), ("All files", "*.*")],
                initialfile=f"batch_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
            )
            
            if filename:
                try:
                    if filename.endswith('.csv'):
                        self.batch_results.to_csv(filename, index=False)
                    else:
                        self.batch_results.to_excel(filename, index=False)
                    messagebox.showinfo("Success", f"Batch results saved to:\n{filename}")
                except Exception as e:
                    messagebox.showerror("Save Error", f"Failed to save:\n{str(e)}")
        
        elif self.prediction_history:
            # Download prediction history
            filename = filedialog.asksaveasfilename(
                defaultextension=".xlsx",
                filetypes=[("Excel files", "*.xlsx"), ("CSV files", "*.csv"), ("All files", "*.*")],
                initialfile=f"prediction_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
            )
            
            if filename:
                try:
                    records = []
                    for entry in self.prediction_history:
                        record = entry['inputs'].copy()
                        record['Predicted_Strength_MPa'] = entry['prediction']
                        record['WC_Ratio'] = entry['wc_ratio']
                        record['Timestamp'] = entry['timestamp']
                        records.append(record)
                    
                    df = pd.DataFrame(records)
                    if filename.endswith('.csv'):
                        df.to_csv(filename, index=False)
                    else:
                        df.to_excel(filename, index=False)
                    messagebox.showinfo("Success", f"History exported to:\n{filename}")
                except Exception as e:
                    messagebox.showerror("Export Error", f"Failed to export:\n{str(e)}")
        else:
            messagebox.showinfo("No Data", "No results to download!\n\nMake a prediction or upload a batch file first.")
    
    def download_charts(self):
        """Download current visualization as image"""
        if not hasattr(self, 'current_figure'):
            messagebox.showinfo("No Chart", "No visualization available!\n\nMake a prediction first.")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"), ("SVG files", "*.svg"), ("All files", "*.*")],
            initialfile=f"visualization_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        )
        
        if filename:
            try:
                self.current_figure.savefig(filename, dpi=300, bbox_inches='tight')
                messagebox.showinfo("Success", f"Chart saved to:\n{filename}")
            except Exception as e:
                messagebox.showerror("Save Error", f"Failed to save chart:\n{str(e)}")
    
    def export_history(self):
        """Export prediction history to CSV"""
        if not self.prediction_history:
            messagebox.showinfo("No Data", "No predictions to export!")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            initialfile=f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )
        
        if filename:
            try:
                records = []
                for entry in self.prediction_history:
                    record = entry['inputs'].copy()
                    record['Predicted_Strength_MPa'] = entry['prediction']
                    record['WC_Ratio'] = entry['wc_ratio']
                    record['Timestamp'] = entry['timestamp']
                    records.append(record)
                
                df = pd.DataFrame(records)
                df.to_csv(filename, index=False)
                messagebox.showinfo("Success", f"History exported to:\n{filename}")
            except Exception as e:
                messagebox.showerror("Export Error", f"Failed to export:\n{str(e)}")
    
    def clear_history(self):
        """Clear prediction history"""
        if messagebox.askyesno("Clear History", "Are you sure you want to clear all prediction history?"):
            self.prediction_history.clear()
            for item in self.history_tree.get_children():
                self.history_tree.delete(item)
            messagebox.showinfo("Cleared", "Prediction history cleared!")
    
    def show_help(self):
        """Show comprehensive help dialog"""
        help_window = tk.Toplevel(self.root)
        help_window.title("Help & User Guide")
        help_window.geometry("900x700")
        help_window.configure(bg=self.colors['bg_light'])
        
        # Make it modal
        help_window.transient(self.root)
        help_window.grab_set()
        
        # Main container
        main_frame = ttk.Frame(help_window, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Title
        title_label = ttk.Label(
            main_frame,
            text="📚 Concrete Compressive Strength Predictor - User Guide",
            font=('Segoe UI', 16, 'bold'),
            foreground=self.colors['primary']
        )
        title_label.pack(pady=(0, 20))
        
        # Scrollable text area
        text_frame = ttk.Frame(main_frame)
        text_frame.pack(fill=tk.BOTH, expand=True)
        
        scrollbar = ttk.Scrollbar(text_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        help_text = tk.Text(
            text_frame,
            wrap=tk.WORD,
            font=('Segoe UI', 10),
            bg='white',
            fg=self.colors['text_dark'],
            padx=15,
            pady=15,
            yscrollcommand=scrollbar.set
        )
        help_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=help_text.yview)
        
        # Help content
        help_content = f"""
📋 WHAT IS THIS APPLICATION?

This application uses advanced Machine Learning algorithms to predict the compressive strength of concrete mixtures. It analyzes your mix design parameters and provides accurate strength predictions along with detailed visualizations and analysis.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

🎯 KEY FEATURES

1. ALGORITHM SELECTION
   • Choose from 5 different ML algorithms:
     - Random Forest: Great for feature importance analysis
     - Gradient Boosting: Fast and accurate predictions
     - XGBoost: Best overall accuracy (R² = {self.metadata['all_results']['XGBoost']['R2']:.4f})
     - CatBoost: Excellent for complex patterns
     - Neural Network: Captures non-linear relationships
   • Each algorithm has different strengths - experiment to find what works best!

2. SINGLE PREDICTION
   • Enter your concrete mix parameters
   • Get instant strength prediction with confidence intervals
   • View 4 comprehensive analysis charts
   • See sustainability metrics and environmental impact

3. BATCH PREDICTIONS
   • Upload CSV or Excel files with multiple mix designs
   • Process hundreds of predictions at once
   • Download results with all calculated parameters
   • Statistical analysis and distribution charts

4. ADVANCED VISUALIZATIONS
   • Model Performance Comparison
   • Feature Importance Analysis
   • SHAP Value Analysis (for tree-based models)
   • Scenario Comparison
   • Environmental Impact Analysis

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📊 HOW TO USE - STEP BY STEP

STEP 1: SELECT YOUR ALGORITHM
   • Use the dropdown menu below "Mix Design Parameters"
   • View R² and RMSE scores for each algorithm
   • XGBoost is selected by default (best accuracy)

STEP 2: ENTER MIX PARAMETERS
   Required inputs (all in kg/m³):
   • Cement: Main binding material (0-600)
   • Blast Furnace Slag: SCM material (0-400)
   • Fly Ash: SCM material (0-300)
   • Silica Fume: High-performance SCM (0-50)
   • Water: Mixing water (100-250)
   • Superplasticizer: Chemical admixture (0-20)
   • Coarse Aggregate: Gravel/crushed stone (800-1200)
   • Fine Aggregate: Sand (600-900)
   • Age: Curing time in days (1-365)

STEP 3: PREDICT
   • Click "🎯 Predict Strength" button
   • View instant results with:
     - Predicted strength in MPa
     - Water/Cement ratio
     - Total binder content
     - SCM percentage
     - 4 analysis charts

STEP 4: ANALYZE RESULTS
   • Switch to "Results & Analysis" tab for detailed charts
   • View binder composition breakdown
   • Check W/C ratio against optimal ranges
   • Review sustainability metrics

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📁 BATCH PROCESSING

1. Prepare Your File:
   • Create CSV or Excel file
   • Include these columns (exact names):
     - Cement
     - Blast Furnace Slag
     - Fly Ash
     - Water
     - Superplasticizer
     - Coarse Aggregate
     - Fine Aggregate
     - Age
     - Silica Fume
   • See batch_template.csv for example

2. Upload & Process:
   • Click "📂 Upload Batch File"
   • Select your file
   • View automatic statistics and charts
   • Download results with "💾 Download Results"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

🔧 QUICK ACTIONS

• 🔄 Reset: Clear all inputs to default values
• 📋 Load Preset: Apply pre-configured mix designs
  - Standard Mix (C30/37)
  - High-Strength Mix (C60/75)
  - Green Concrete (High SCM content)

• 📂 Upload Batch: Process multiple predictions
• 💾 Download Results: Export predictions to Excel/CSV
• 📊 Download Charts: Save visualizations (PNG/PDF/SVG)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📈 UNDERSTANDING RESULTS

R² Score (Coefficient of Determination):
   • Measures prediction accuracy (0 to 1)
   • Higher is better
   • Current best model: {self.metadata['model_type']} (R² = {self.metadata['performance']['R2']:.4f})
   • > 0.90 = Excellent
   • 0.80-0.90 = Good
   • < 0.80 = Fair

RMSE (Root Mean Square Error):
   • Average prediction error in MPa
   • Lower is better
   • Current: {self.metadata['performance']['RMSE']:.2f} MPa
   • ±{self.metadata['performance']['RMSE']:.1f} MPa typical range

W/C Ratio (Water/Cement):
   • Critical parameter for strength and durability
   • Optimal range: 0.35-0.50
   • < 0.35 = Low workability
   • > 0.50 = Reduced strength/durability

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

💡 TIPS & BEST PRACTICES

1. Algorithm Selection:
   • XGBoost: Best for highest accuracy
   • Random Forest: Good for understanding feature importance
   • Neural Network: Best for very complex, non-linear patterns
   • CatBoost: Balanced performance and speed

2. Input Guidelines:
   • Keep W/C ratio between 0.35-0.50 for best results
   • Higher SCM content = better sustainability
   • Age significantly affects strength (28 days standard)
   • Validate your mix proportions sum to realistic values

3. Batch Processing:
   • Keep files under 10,000 rows for best performance
   • Ensure all required columns are present
   • Check for missing or invalid values before upload

4. Visualization:
   • Download charts at 300 DPI for presentations
   • PDF format for publications
   • PNG for reports and documentation

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

⚙️ MODEL INFORMATION

Training Data: {len(self.metadata.get('feature_names', [])) * 4731} samples from 5 datasets
Features: {len(self.metadata.get('feature_names', []))} (9 input + 7 engineered)
K-Fold CV: 5-fold cross-validation
Best Model: {self.metadata['model_type']}
Version: 2.0

Engineered Features:
   • Water/Cement Ratio
   • Total Binder
   • SCM Percentage
   • Total Aggregate
   • Fine Aggregate Ratio
   • Binder/Water Ratio
   • Aggregate/Binder Ratio

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

❓ COMMON QUESTIONS

Q: Which algorithm should I use?
A: XGBoost provides the best accuracy. Try different algorithms to compare results.

Q: Why are results different between algorithms?
A: Each algorithm learns patterns differently. Ensemble of predictions can be more reliable.

Q: Can I trust these predictions?
A: Models have R² > 0.88 on test data. However, always validate with lab testing.

Q: What if my mix is outside input ranges?
A: Predictions may be less reliable. Models work best within training data ranges.

Q: How do I improve sustainability?
A: Increase SCM content (slag, fly ash) and optimize W/C ratio.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📞 SUPPORT & FEEDBACK

For issues, suggestions, or questions:
• Check the User Guide (this window)
• Review model performance in "Model Information" tab
• Experiment with different algorithms and parameters

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Developed with Python 3.11 | Scikit-learn, XGBoost & CatBoost | Version 2.0 | {datetime.now().year}
        """
        
        help_text.insert('1.0', help_content)
        help_text.config(state='disabled')  # Make read-only
        
        # Configure text tags for formatting
        help_text.tag_configure('title', font=('Segoe UI', 12, 'bold'), foreground=self.colors['primary'])
        
        # Close button
        close_btn = tk.Button(
            main_frame,
            text="✓ Got it!",
            command=help_window.destroy,
            font=('Segoe UI', 11, 'bold'),
            bg=self.colors['success'],
            fg='white',
            bd=0,
            padx=30,
            pady=10,
            cursor='hand2',
            relief='flat'
        )
        close_btn.pack(pady=(15, 0))
        
        # Center the window
        help_window.update_idletasks()
        width = help_window.winfo_width()
        height = help_window.winfo_height()
        x = (help_window.winfo_screenwidth() // 2) - (width // 2)
        y = (help_window.winfo_screenheight() // 2) - (height // 2)
        help_window.geometry(f'{width}x{height}+{x}+{y}')
    
    def load_test_data(self):
        """Load test data for validation visualizations"""
        try:
            # Try to load from saved test data (using resource_path for PyInstaller)
            test_data_path = resource_path('models/test_data.joblib')
            if os.path.exists(test_data_path):
                test_data = joblib.load(test_data_path)
                self.X_test = test_data['X_test']
                self.y_test = test_data['y_test']
                self.y_pred_test = test_data['y_pred']
            else:
                self.X_test = None
                self.y_test = None
                self.y_pred_test = None
        except Exception as e:
            print(f"Note: Test data not available ({e})")
            self.X_test = None
            self.y_test = None
            self.y_pred_test = None
    
    def initialize_shap(self):
        """Initialize SHAP explainer for feature importance"""
        if HAS_SHAP and self.X_test is not None:
            try:
                # Create a small sample for SHAP
                sample_size = min(100, len(self.X_test))
                X_sample = self.X_test[:sample_size]
                # Convert to numpy array if DataFrame
                if isinstance(X_sample, pd.DataFrame):
                    X_sample = X_sample.values
                self.shap_explainer = shap.TreeExplainer(self.current_model)
                self.shap_values = self.shap_explainer.shap_values(X_sample)
                self.shap_data = X_sample
            except:
                self.shap_explainer = None
    
    def create_advanced_viz_tab(self, parent):
        """Create advanced visualizations tab with modern styling"""
        parent.rowconfigure(1, weight=1)
        parent.columnconfigure(0, weight=1)
        
        # Modern control panel
        control_container = ttk.Frame(parent, style='Card.TFrame', padding="20")
        control_container.grid(row=0, column=0, sticky='ew', padx=15, pady=(15, 8))
        
        # Title
        title_label = ttk.Label(control_container, text="📊 Advanced Analytics", style='Title.TLabel')
        title_label.grid(row=0, column=0, columnspan=3, sticky=tk.W, pady=(0, 15))
        
        # Resolution selector with modern styling
        res_frame = tk.Frame(control_container, bg=self.colors['bg_card'])
        res_frame.grid(row=1, column=0, columnspan=3, sticky='ew', pady=(0, 15))
        
        ttk.Label(res_frame, text="🎨 Chart Quality:", font=('Segoe UI', 10, 'bold'),
                 background=self.colors['bg_card']).pack(side=tk.LEFT, padx=(0, 10))
        
        self.dpi_var = tk.IntVar(value=150)
        dpi_combo = ttk.Combobox(res_frame, textvariable=self.dpi_var, 
                                 values=['72', '100', '150', '200', '300', '600'], 
                                 width=10, state='readonly', font=('Segoe UI', 9))
        dpi_combo.pack(side=tk.LEFT, padx=(0, 10))
        dpi_combo.set('150')
        
        ttk.Label(res_frame, text="(Higher = Better Quality)", 
                 style='Info.TLabel', background=self.colors['bg_card']).pack(side=tk.LEFT)
        
        # Modern chart buttons grid
        button_grid = tk.Frame(control_container, bg=self.colors['bg_card'])
        button_grid.grid(row=2, column=0, columnspan=3, pady=(0, 15))
        
        charts = [
            ("📈 Prediction vs Actual", self.show_pred_vs_actual, 0, 0, '#1e88e5'),
            ("📊 Residuals Analysis", self.show_residuals, 0, 1, '#43a047'),
            ("🎯 Feature Importance", self.show_feature_importance, 0, 2, '#e53935'),
            ("⏱️ Strength Development", self.show_strength_development, 1, 0, '#5e35b1'),
            ("🏗️ Code Comparison", self.show_code_comparison, 1, 1, '#00897b'),
            ("🌱 Sustainability", self.show_sustainability, 1, 2, '#fb8c00'),
            ("🏆 Model Performance", self.show_model_comparison, 2, 0, '#d32f2f')
        ]
        
        for name, command, row, col, color in charts:
            btn = tk.Button(button_grid, text=name, command=command,
                          font=('Segoe UI', 9, 'bold'),
                          bg=color,
                          fg='white',
                          activebackground=color,
                          activeforeground='white',
                          bd=0,
                          padx=15,
                          pady=10,
                          cursor='hand2',
                          relief='flat')
            btn.grid(row=row, column=col, padx=5, pady=5, sticky='ew')
            button_grid.columnconfigure(col, weight=1, uniform='chart_btn')
        
        # Download button
        download_btn = tk.Button(control_container, text="💾 Download Current Chart",
                               command=self.download_advanced_chart,
                               font=('Segoe UI', 10, 'bold'),
                               bg=self.colors['secondary'],
                               fg='white',
                               activebackground='#388e3c',
                               activeforeground='white',
                               bd=0,
                               padx=20,
                               pady=10,
                               cursor='hand2',
                               relief='flat')
        download_btn.grid(row=3, column=0, columnspan=3, pady=(5, 0))
        
        # Modern canvas frame
        viz_container = ttk.Frame(parent, style='Card.TFrame', padding="25")
        viz_container.grid(row=1, column=0, sticky='nsew', padx=15, pady=(8, 15))
        
        title_label2 = ttk.Label(viz_container, text="📈 Chart Display", style='Title.TLabel')
        title_label2.grid(row=0, column=0, sticky=tk.W, pady=(0, 15))
        
        chart_frame = tk.Frame(viz_container, bg='white', bd=1, relief='solid')
        chart_frame.grid(row=1, column=0, sticky='nsew')
        viz_container.rowconfigure(1, weight=1)
        viz_container.columnconfigure(0, weight=1)
        
        self.adv_viz_frame = chart_frame
        
        # Initial message
        info_label = tk.Label(self.adv_viz_frame, 
                             text="Select a chart from the buttons above\n\n"
                                  "📊 Advanced Analytics & Validation Charts\n"
                                  "Visualize model performance, feature importance, and predictions",
                             font=('Segoe UI', 12), 
                             fg=self.colors['text_light'],
                             bg='white')
        info_label.pack(expand=True)
    
    def show_pred_vs_actual(self):
        """Show Prediction vs Actual scatter plot"""
        if self.y_test is None or self.y_pred_test is None:
            # Clear previous and show info message instead of error dialog
            for widget in self.adv_viz_frame.winfo_children():
                widget.destroy()
            
            info_label = tk.Label(self.adv_viz_frame,
                                 text="📊 Test Data Not Available\n\n"
                                      "This chart requires model test data.\n\n"
                                      "To generate test data:\n"
                                      "Run train_model.py to retrain models\n\n"
                                      "Note: This is optional - predictions work fine without it!",
                                 font=('Segoe UI', 11),
                                 fg=self.colors['text_light'],
                                 bg='white',
                                 justify=tk.CENTER)
            info_label.pack(expand=True)
            return
        
        # Clear previous
        for widget in self.adv_viz_frame.winfo_children():
            widget.destroy()
        
        fig = Figure(figsize=(10, 8), dpi=self.dpi_var.get())
        ax = fig.add_subplot(111)
        
        # Scatter plot
        ax.scatter(self.y_test, self.y_pred_test, alpha=0.5, s=50, 
                  c='#3498db', edgecolors='black', linewidth=0.5, label='Predictions')
        
        # Perfect prediction line
        min_val = min(self.y_test.min(), self.y_pred_test.min())
        max_val = max(self.y_test.max(), self.y_pred_test.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        # +/- 10% lines
        ax.plot([min_val, max_val], [min_val*0.9, max_val*0.9], 'g:', alpha=0.5, label='±10%')
        ax.plot([min_val, max_val], [min_val*1.1, max_val*1.1], 'g:', alpha=0.5)
        
        # Calculate metrics
        r2 = 1 - np.sum((self.y_test - self.y_pred_test)**2) / np.sum((self.y_test - self.y_test.mean())**2)
        rmse = np.sqrt(np.mean((self.y_test - self.y_pred_test)**2))
        mae = np.mean(np.abs(self.y_test - self.y_pred_test))
        
        # Add stats text
        stats_text = f'R2 = {r2:.4f}\nRMSE = {rmse:.2f} MPa\nMAE = {mae:.2f} MPa\nSamples = {len(self.y_test)}'
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, 
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        ax.set_xlabel('Measured Strength (MPa)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Predicted Strength (MPa)', fontsize=12, fontweight='bold')
        ax.set_title('Prediction vs. Measured Compressive Strength\nModel Validation on Test Set', 
                    fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        fig.tight_layout()
        self.current_advanced_fig = fig
        
        canvas = FigureCanvasTkAgg(fig, master=self.adv_viz_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def show_residuals(self):
        """Show residuals analysis plot"""
        if self.y_test is None or self.y_pred_test is None:
            # Clear previous and show info message instead of error dialog
            for widget in self.adv_viz_frame.winfo_children():
                widget.destroy()
            
            info_label = tk.Label(self.adv_viz_frame,
                                 text="📊 Test Data Not Available\n\n"
                                      "This chart requires model test data.\n\n"
                                      "To generate test data:\n"
                                      "Run train_model.py to retrain models\n\n"
                                      "Note: This is optional - predictions work fine without it!",
                                 font=('Segoe UI', 11),
                                 fg=self.colors['text_light'],
                                 bg='white',
                                 justify=tk.CENTER)
            info_label.pack(expand=True)
            return
        
        # Clear previous
        for widget in self.adv_viz_frame.winfo_children():
            widget.destroy()
        
        residuals = self.y_pred_test - self.y_test
        
        fig = Figure(figsize=(12, 5), dpi=self.dpi_var.get())
        
        # Plot 1: Residuals vs Predicted
        ax1 = fig.add_subplot(121)
        ax1.scatter(self.y_pred_test, residuals, alpha=0.5, s=50, 
                   c='#e74c3c', edgecolors='black', linewidth=0.5)
        ax1.axhline(y=0, color='black', linestyle='--', linewidth=2)
        ax1.axhline(y=residuals.std(), color='green', linestyle=':', alpha=0.7, label='±1 Std Dev')
        ax1.axhline(y=-residuals.std(), color='green', linestyle=':', alpha=0.7)
        ax1.set_xlabel('Predicted Strength (MPa)', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Residuals (MPa)', fontsize=11, fontweight='bold')
        ax1.set_title('Residuals vs Predicted Values', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        # Plot 2: Residuals histogram
        ax2 = fig.add_subplot(122)
        ax2.hist(residuals, bins=30, color='#3498db', alpha=0.7, edgecolor='black')
        ax2.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
        ax2.axvline(x=residuals.mean(), color='orange', linestyle='-', linewidth=2, 
                   label=f'Mean = {residuals.mean():.2f}')
        ax2.set_xlabel('Residuals (MPa)', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax2.set_title('Residuals Distribution', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3, linestyle='--', axis='y')
        
        # Add stats
        stats_text = f'Mean: {residuals.mean():.2f} MPa\nStd Dev: {residuals.std():.2f} MPa\nMedian: {np.median(residuals):.2f} MPa'
        ax2.text(0.98, 0.97, stats_text, transform=ax2.transAxes, 
                fontsize=9, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        fig.suptitle('Residuals Analysis - Error Distribution & Bias Detection', 
                    fontsize=14, fontweight='bold', y=1.00)
        fig.tight_layout()
        self.current_advanced_fig = fig
        
        canvas = FigureCanvasTkAgg(fig, master=self.adv_viz_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def show_feature_importance(self):
        """Show feature importance plot with SHAP analysis"""
        # Clear previous
        for widget in self.adv_viz_frame.winfo_children():
            widget.destroy()
        
        # Check if SHAP is available and we have test data
        use_shap = HAS_SHAP and self.X_test is not None
        
        if use_shap:
            # Create figure with 3 subplots for SHAP
            fig = Figure(figsize=(14, 10), dpi=self.dpi_var.get())
            
            # Calculate SHAP values if not already done
            if not hasattr(self, 'shap_values') or self.shap_values is None:
                try:
                    print("Computing SHAP values...")
                    # Use smaller sample for speed
                    sample_size = min(100, len(self.X_test))
                    X_sample = self.X_test[:sample_size]
                    # Convert to numpy array if DataFrame
                    if isinstance(X_sample, pd.DataFrame):
                        X_sample = X_sample.values
                    
                    # Create SHAP explainer
                    explainer = shap.TreeExplainer(self.current_model)
                    shap_values = explainer.shap_values(X_sample)
                    
                    # Store for future use
                    self.shap_values = shap_values
                    self.shap_data = X_sample
                    self.shap_explainer = explainer
                except Exception as e:
                    print(f"SHAP error: {e}")
                    use_shap = False
            
            if use_shap and hasattr(self, 'shap_values'):
                # Plot 1: SHAP Summary Plot (Bar)
                ax1 = fig.add_subplot(221)
                shap_importance = np.abs(self.shap_values).mean(axis=0)
                indices = np.argsort(shap_importance)[::-1][:15]
                
                colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(indices)))
                bars = ax1.barh(range(len(indices)), shap_importance[indices], 
                               color=colors, edgecolor='black', linewidth=1)
                ax1.set_yticks(range(len(indices)))
                ax1.set_yticklabels([self.feature_names[i] for i in indices], fontsize=9)
                ax1.set_xlabel('Mean |SHAP Value|', fontsize=11, fontweight='bold')
                ax1.set_title('Feature Importance (Average Impact)', 
                            fontsize=12, fontweight='bold')
                ax1.grid(True, alpha=0.3, linestyle='--', axis='x')
                
                # Add value labels
                for i, (bar, val) in enumerate(zip(bars, shap_importance[indices])):
                    ax1.text(val, i, f' {val:.2f}', va='center', fontsize=8, fontweight='bold')
                
                # Plot 2: SHAP Beeswarm Plot (manual implementation)
                ax2 = fig.add_subplot(222)
                top_features = 10
                top_indices = indices[:top_features]
                
                for i, feat_idx in enumerate(top_indices):
                    shap_vals = self.shap_values[:, feat_idx]
                    # Convert DataFrame to numpy array if needed
                    if isinstance(self.shap_data, pd.DataFrame):
                        feature_vals = self.shap_data.iloc[:, feat_idx].values
                    else:
                        feature_vals = self.shap_data[:, feat_idx]
                    
                    # Normalize feature values for coloring
                    if feature_vals.max() != feature_vals.min():
                        norm_vals = (feature_vals - feature_vals.min()) / (feature_vals.max() - feature_vals.min())
                    else:
                        norm_vals = np.zeros_like(feature_vals)
                    
                    # Add jitter for visibility
                    y_pos = i + np.random.normal(0, 0.1, len(shap_vals))
                    
                    scatter = ax2.scatter(shap_vals, y_pos, c=norm_vals, cmap='coolwarm', 
                                         alpha=0.6, s=30, edgecolors='black', linewidths=0.5)
                
                ax2.set_yticks(range(top_features))
                ax2.set_yticklabels([self.feature_names[i] for i in top_indices], fontsize=9)
                ax2.set_xlabel('SHAP Value (Impact on Prediction)', fontsize=11, fontweight='bold')
                ax2.set_title('Value Distribution (Red = High, Blue = Low)', 
                            fontsize=12, fontweight='bold')
                ax2.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
                ax2.grid(True, alpha=0.3, linestyle='--', axis='x')
                
                # Plot 3: Model's built-in feature importance
                ax3 = fig.add_subplot(223)
                if hasattr(self.model, 'feature_importances_'):
                    importances = self.model.feature_importances_
                    imp_indices = np.argsort(importances)[::-1][:15]
                    
                    colors_imp = plt.cm.viridis(np.linspace(0.2, 0.9, len(imp_indices)))
                    bars = ax3.barh(range(len(imp_indices)), importances[imp_indices], 
                                   color=colors_imp, edgecolor='black', linewidth=1)
                    ax3.set_yticks(range(len(imp_indices)))
                    ax3.set_yticklabels([self.feature_names[i] for i in imp_indices], fontsize=9)
                    ax3.set_xlabel('Tree-based Importance', fontsize=11, fontweight='bold')
                    ax3.set_title('Model Feature Importance', 
                                fontsize=12, fontweight='bold')
                    ax3.grid(True, alpha=0.3, linestyle='--', axis='x')
                    
                    for i, (bar, val) in enumerate(zip(bars, importances[imp_indices])):
                        ax3.text(val, i, f' {val:.3f}', va='center', fontsize=8, fontweight='bold')
                
                # Plot 4: SHAP Dependence Plot for top feature
                ax4 = fig.add_subplot(224)
                top_feat_idx = indices[0]
                shap_vals_top = self.shap_values[:, top_feat_idx]
                # Convert DataFrame to numpy array if needed
                if isinstance(self.shap_data, pd.DataFrame):
                    feature_vals_top = self.shap_data.iloc[:, top_feat_idx].values
                else:
                    feature_vals_top = self.shap_data[:, top_feat_idx]
                
                scatter = ax4.scatter(feature_vals_top, shap_vals_top, 
                                     c=shap_vals_top, cmap='RdYlGn', 
                                     alpha=0.6, s=50, edgecolors='black', linewidths=0.5)
                ax4.set_xlabel(f'{self.feature_names[top_feat_idx]} Value', 
                              fontsize=11, fontweight='bold')
                ax4.set_ylabel('SHAP Value', fontsize=11, fontweight='bold')
                ax4.set_title(f'Dependence Plot: {self.feature_names[top_feat_idx]}', 
                            fontsize=12, fontweight='bold')
                ax4.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
                ax4.grid(True, alpha=0.3, linestyle='--')
                plt.colorbar(scatter, ax=ax4, label='SHAP Value')
                
                fig.suptitle('Feature Importance Analysis', 
                           fontsize=14, fontweight='bold', y=0.995)
                fig.tight_layout(rect=[0, 0, 1, 0.99])
                
        # Fallback to simple feature importance if SHAP not available
        if not use_shap:
            fig = Figure(figsize=(10, 8), dpi=self.dpi_var.get())
            ax = fig.add_subplot(111)
            
            # Get feature importance
            if hasattr(self.model, 'feature_importances_'):
                importances = self.model.feature_importances_
                feature_names = self.feature_names
                
                # Sort by importance
                indices = np.argsort(importances)[::-1]
                top_n = min(15, len(importances))  # Show top 15
                
                # Create bar plot
                colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, top_n))
                bars = ax.barh(range(top_n), importances[indices[:top_n]], color=colors, 
                              edgecolor='black', linewidth=1)
                ax.set_yticks(range(top_n))
                ax.set_yticklabels([feature_names[i] for i in indices[:top_n]], fontsize=10)
                ax.set_xlabel('Importance Score', fontsize=12, fontweight='bold')
                ax.set_title('Feature Importance Analysis', 
                            fontsize=14, fontweight='bold')
                ax.grid(True, alpha=0.3, linestyle='--', axis='x')
                
                # Add value labels
                for i, (bar, val) in enumerate(zip(bars, importances[indices[:top_n]])):
                    ax.text(val, i, f' {val:.3f}', va='center', fontsize=9, fontweight='bold')
                
                # Add interpretation text
                top_3 = [feature_names[i] for i in indices[:3]]
                interp_text = f'Top 3 Features:\n1. {top_3[0]}\n2. {top_3[1]}\n3. {top_3[2]}\n\nNote: Run prediction first\nfor SHAP analysis'
                ax.text(0.98, 0.02, interp_text, transform=ax.transAxes, 
                       fontsize=10, verticalalignment='bottom', horizontalalignment='right',
                       bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
                
            else:
                ax.text(0.5, 0.5, 'Feature importance not available\nfor this model type', 
                       ha='center', va='center', fontsize=14, transform=ax.transAxes)
            
            fig.tight_layout()
        
        self.current_advanced_fig = fig
        
        canvas = FigureCanvasTkAgg(fig, master=self.adv_viz_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def show_strength_development(self):
        """Show strength development curve over time"""
        # Clear previous
        for widget in self.adv_viz_frame.winfo_children():
            widget.destroy()
        
        fig = Figure(figsize=(10, 7), dpi=self.dpi_var.get())
        ax = fig.add_subplot(111)
        
        # Get current inputs or use defaults
        try:
            current_inputs = {name: var.get() for name, var in self.input_vars.items()}
        except:
            current_inputs = {
                "Cement": 350, "Blast Furnace Slag": 0, "Fly Ash": 0, "Silica Fume": 0,
                "Water": 180, "Superplasticizer": 3.5,
                "Coarse Aggregate": 1000, "Fine Aggregate": 750, "Age": 28
            }
        
        # Generate predictions for different ages
        ages = [1, 3, 7, 14, 28, 56, 90, 180, 365]
        strengths = []
        
        for age in ages:
            inputs_copy = current_inputs.copy()
            inputs_copy['Age'] = age
            feature_vector = self.create_feature_vector(inputs_copy)
            X_scaled = self.scaler.transform([feature_vector])
            strength = self.current_model.predict(X_scaled)[0]
            strengths.append(strength)
        
        # Plot strength development
        ax.plot(ages, strengths, 'o-', linewidth=3, markersize=10, 
               color='#27ae60', markeredgecolor='black', markeredgewidth=1.5, 
               label='ML Prediction')
        
        # Add reference points
        age_28_strength = strengths[ages.index(28)]
        ax.axhline(y=age_28_strength, color='red', linestyle='--', alpha=0.5, 
                  label=f'28-day: {age_28_strength:.1f} MPa')
        ax.axvline(x=28, color='blue', linestyle=':', alpha=0.5)
        
        # Add typical percentage markers
        typical_7d = age_28_strength * 0.70  # Typical 7-day is ~70% of 28-day
        ax.axhline(y=typical_7d, color='orange', linestyle=':', alpha=0.3, 
                  label=f'Typical 7d (~70%): {typical_7d:.1f} MPa')
        
        ax.set_xlabel('Curing Age (days)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Compressive Strength (MPa)', fontsize=12, fontweight='bold')
        ax.set_title('Strength Development Curve Over Time\nCurrent Mix Design', 
                    fontsize=14, fontweight='bold')
        ax.set_xscale('log')
        ax.set_xticks(ages)
        ax.set_xticklabels([str(a) for a in ages])
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--', which='both')
        
        # Add milestone annotations
        for age, strength in zip([7, 28, 90], [strengths[ages.index(a)] for a in [7, 28, 90]]):
            ax.annotate(f'{strength:.1f} MPa', xy=(age, strength), 
                       xytext=(age, strength + 5),
                       fontsize=9, fontweight='bold', ha='center',
                       bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7),
                       arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
        
        # Add mix info
        mix_info = f'Cement: {current_inputs["Cement"]:.0f} kg/m³\nW/C: {current_inputs["Water"]/current_inputs["Cement"]:.3f}'
        ax.text(0.02, 0.98, mix_info, transform=ax.transAxes, 
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        fig.tight_layout()
        self.current_advanced_fig = fig
        
        canvas = FigureCanvasTkAgg(fig, master=self.adv_viz_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def show_code_comparison(self):
        """Show code formula vs ML prediction comparison"""
        # Clear previous
        for widget in self.adv_viz_frame.winfo_children():
            widget.destroy()
        
        fig = Figure(figsize=(12, 6), dpi=self.dpi_var.get())
        
        # Get current inputs or use defaults
        try:
            current_inputs = {name: var.get() for name, var in self.input_vars.items()}
        except:
            current_inputs = {
                "Cement": 350, "Blast Furnace Slag": 0, "Fly Ash": 0, "Silica Fume": 0,
                "Water": 180, "Superplasticizer": 3.5,
                "Coarse Aggregate": 1000, "Fine Aggregate": 750, "Age": 28
            }
        
        # ML Prediction
        feature_vector = self.create_feature_vector(current_inputs)
        X_scaled = self.scaler.transform([feature_vector])
        ml_pred = self.current_model.predict(X_scaled)[0]
        
        # Code formulas
        wc_ratio = current_inputs['Water'] / (current_inputs['Cement'] + 1e-6)
        aci_pred = self.estimate_aci_strength(current_inputs['Cement'], wc_ratio, current_inputs['Age'])
        
        # Eurocode simplified (Abrams' Law based)
        fc28 = 30 * (0.5 / wc_ratio - 0.4) if wc_ratio > 0 else 30
        age_factor = (current_inputs['Age'] / (4 + 0.85 * current_inputs['Age']))
        eurocode_pred = fc28 * age_factor
        eurocode_pred = max(0, eurocode_pred)
        
        # Plot 1: Bar comparison
        ax1 = fig.add_subplot(121)
        methods = ['ML Model\n(XGBoost)', 'ACI 318\nEstimate', 'Eurocode\nApprox.']
        values = [ml_pred, aci_pred, eurocode_pred]
        colors = ['#27ae60', '#3498db', '#e74c3c']
        
        bars = ax1.bar(methods, values, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
        ax1.set_ylabel('Compressive Strength (MPa)', fontsize=12, fontweight='bold')
        ax1.set_title('Prediction Method Comparison', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3, linestyle='--', axis='y')
        
        # Add value labels
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.1f} MPa',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # Plot 2: Differences
        ax2 = fig.add_subplot(122)
        diff_aci = ml_pred - aci_pred
        diff_euro = ml_pred - eurocode_pred
        
        diffs = [0, diff_aci, diff_euro]
        colors_diff = ['#95a5a6', '#3498db' if diff_aci >= 0 else '#e74c3c', 
                      '#27ae60' if diff_euro >= 0 else '#e74c3c']
        
        bars2 = ax2.bar(methods, diffs, color=colors_diff, alpha=0.8, edgecolor='black', linewidth=2)
        ax2.axhline(y=0, color='black', linestyle='--', linewidth=2)
        ax2.set_ylabel('Difference from ML (MPa)', fontsize=12, fontweight='bold')
        ax2.set_title('Deviation from ML Prediction', fontsize=13, fontweight='bold')
        ax2.grid(True, alpha=0.3, linestyle='--', axis='y')
        
        # Add value labels
        for bar, val in zip(bars2, diffs):
            height = bar.get_height()
            va = 'bottom' if height >= 0 else 'top'
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:+.1f}',
                    ha='center', va=va, fontsize=11, fontweight='bold')
        
        # Add interpretation
        interp_text = f'Mix Parameters:\nCement: {current_inputs["Cement"]:.0f} kg/m³\nW/C: {wc_ratio:.3f}\nAge: {current_inputs["Age"]:.0f} days'
        ax1.text(0.02, 0.98, interp_text, transform=ax1.transAxes, 
                fontsize=9, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        fig.suptitle('Code Formula vs. Machine Learning Predictions\nEmpirical Standards vs. Data-Driven Model', 
                    fontsize=14, fontweight='bold')
        fig.tight_layout()
        self.current_advanced_fig = fig
        
        canvas = FigureCanvasTkAgg(fig, master=self.adv_viz_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def show_sustainability(self):
        """Show sustainability dashboard"""
        # Clear previous
        for widget in self.adv_viz_frame.winfo_children():
            widget.destroy()
        
        fig = Figure(figsize=(12, 6), dpi=self.dpi_var.get())
        
        # Get current inputs or use defaults
        try:
            current_inputs = {name: var.get() for name, var in self.input_vars.items()}
        except:
            current_inputs = {
                "Cement": 350, "Blast Furnace Slag": 0, "Fly Ash": 0, "Silica Fume": 0,
                "Water": 180, "Superplasticizer": 3.5,
                "Coarse Aggregate": 1000, "Fine Aggregate": 750, "Age": 28
            }
        
        # Calculate CO2 contributions
        co2_factors = {
            'Cement': 0.9,
            'Blast Furnace Slag': 0.05,
            'Fly Ash': 0.03,
            'Silica Fume': 0.02,
            'Coarse Aggregate': 0.01,
            'Fine Aggregate': 0.01
        }
        
        co2_contributions = {}
        for material, factor in co2_factors.items():
            co2_contributions[material] = current_inputs.get(material, 0) * factor
        
        total_co2 = sum(co2_contributions.values())
        
        # Plot 1: CO2 Pie Chart
        ax1 = fig.add_subplot(121)
        materials = [k for k, v in co2_contributions.items() if v > 0]
        contributions = [co2_contributions[k] for k in materials]
        colors_pie = ['#e74c3c', '#9b59b6', '#f39c12', '#1abc9c', '#95a5a6', '#34495e']
        
        if contributions:
            wedges, texts, autotexts = ax1.pie(contributions, autopct='%1.1f%%',
                                                colors=colors_pie[:len(materials)], startangle=90,
                                                textprops={'fontsize': 9, 'fontweight': 'bold'},
                                                pctdistance=0.85, labeldistance=1.1)
            # Set labels with better positioning
            for i, (text, wedge) in enumerate(zip(texts, wedges)):
                text.set_text(materials[i])
                text.set_fontsize(9)
                text.set_fontweight('bold')
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
            # Add legend instead of labels to avoid overlap
            ax1.legend(wedges, materials, loc='upper left', bbox_to_anchor=(0.85, 0, 0.15, 1), 
                      fontsize=9, frameon=True, fancybox=True)
            ax1.set_title(f'CO2 Footprint - Total: {total_co2:.1f} kg/m3', 
                         fontsize=12, fontweight='bold')
        
        # Plot 2: Sustainability metrics comparison
        ax2 = fig.add_subplot(122)
        
        # Calculate metrics
        total_binder = current_inputs['Cement'] + current_inputs['Blast Furnace Slag'] + current_inputs['Fly Ash'] + current_inputs['Silica Fume']
        scm_percent = ((current_inputs['Blast Furnace Slag'] + current_inputs['Fly Ash'] + current_inputs['Silica Fume']) / total_binder * 100) if total_binder > 0 else 0
        
        # Predict strength
        feature_vector = self.create_feature_vector(current_inputs)
        X_scaled = self.scaler.transform([feature_vector])
        strength = self.current_model.predict(X_scaled)[0]
        
        # Calculate efficiency (strength per CO2)
        efficiency = strength / total_co2 if total_co2 > 0 else 0
        
        # Bar chart of metrics
        metrics = ['CO2\\n(kg/m3)', 'SCM %', 'Strength\\n(MPa)', 'Efficiency\\n(MPa/kgCO2)']
        values_norm = [total_co2/5, scm_percent, strength/2, efficiency*20]  # Normalized for visualization
        actual_values = [total_co2, scm_percent, strength, efficiency]
        colors_bar = ['#e74c3c', '#27ae60', '#3498db', '#f39c12']
        
        bars = ax2.barh(metrics, values_norm, color=colors_bar, alpha=0.8, edgecolor='black', linewidth=1.5)
        ax2.set_xlabel('Normalized Score', fontsize=11, fontweight='bold')
        ax2.set_title('Sustainability Metrics', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, linestyle='--', axis='x')
        
        # Add actual values
        for i, (bar, actual) in enumerate(zip(bars, actual_values)):
            ax2.text(bar.get_width(), i, f'  {actual:.1f}', 
                    va='center', fontsize=10, fontweight='bold')
        
        # Add sustainability rating
        if scm_percent > 40:
            rating = "Excellent"
            rating_color = '#27ae60'
        elif scm_percent > 20:
            rating = "Good"
            rating_color = '#f39c12'
        else:
            rating = "Standard"
            rating_color = '#e74c3c'
        
        rating_text = f'Sustainability Rating:\\n{rating}\\n\\nSCM Content: {scm_percent:.1f}%\\nCO2 Efficiency: {efficiency:.2f}'
        ax2.text(0.98, 0.02, rating_text, transform=ax2.transAxes, 
                fontsize=10, verticalalignment='bottom', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor=rating_color, alpha=0.3))
        
        fig.suptitle('Environmental Impact & Sustainability Analysis', 
                    fontsize=13, fontweight='bold')
        fig.tight_layout()
        self.current_advanced_fig = fig
        
        canvas = FigureCanvasTkAgg(fig, master=self.adv_viz_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def show_model_comparison(self):
        """Show performance comparison of all trained models"""
        # Clear previous
        for widget in self.adv_viz_frame.winfo_children():
            widget.destroy()
        
        fig = Figure(figsize=(14, 8), dpi=self.dpi_var.get())
        
        # Get all model results from metadata
        all_results = self.metadata.get('all_results', {})
        
        if not all_results:
            # Create a message if no comparison data available
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, 'Model comparison data not available.\nRetrain models to see comparison.', 
                   ha='center', va='center', fontsize=14, transform=ax.transAxes)
            ax.axis('off')
        else:
            # Extract model names and metrics
            model_names = list(all_results.keys())
            r2_scores = [all_results[name]['R2'] for name in model_names]
            rmse_scores = [all_results[name]['RMSE'] for name in model_names]
            mae_scores = [all_results[name]['MAE'] for name in model_names]
            
            # Determine best model for highlighting
            best_model = self.metadata.get('model_type', model_names[0])
            
            # Create color scheme - highlight best model
            colors = ['#2ecc71' if name == best_model else '#3498db' for name in model_names]
            
            # Plot 1: R2 Score Comparison
            ax1 = fig.add_subplot(2, 2, 1)
            bars1 = ax1.barh(range(len(model_names)), r2_scores, color=colors, edgecolor='black', linewidth=1.5)
            ax1.set_yticks(range(len(model_names)))
            ax1.set_yticklabels(model_names, fontsize=10)
            ax1.set_xlabel('R2 Score', fontsize=10, fontweight='bold')
            ax1.set_title('R2 Score', fontsize=11, fontweight='bold')
            ax1.set_xlim(0, 1)
            ax1.grid(True, alpha=0.3, linestyle='--', axis='x')
            ax1.axvline(x=0.9, color='green', linestyle='--', linewidth=2, alpha=0.5, label='Excellent (>0.9)')
            ax1.legend(loc='lower right', fontsize=9)
            
            # Add value labels
            for i, (bar, val) in enumerate(zip(bars1, r2_scores)):
                ax1.text(val, i, f' {val:.4f}', va='center', fontsize=9, fontweight='bold')
            
            # Plot 2: RMSE Comparison
            ax2 = fig.add_subplot(2, 2, 2)
            bars2 = ax2.barh(range(len(model_names)), rmse_scores, color=colors, edgecolor='black', linewidth=1.5)
            ax2.set_yticks(range(len(model_names)))
            ax2.set_yticklabels(model_names, fontsize=10)
            ax2.set_xlabel('RMSE (MPa)', fontsize=10, fontweight='bold')
            ax2.set_title('RMSE', fontsize=11, fontweight='bold')
            ax2.grid(True, alpha=0.3, linestyle='--', axis='x')
            ax2.invert_xaxis()  # Lower is better
            
            # Add value labels
            for i, (bar, val) in enumerate(zip(bars2, rmse_scores)):
                ax2.text(val, i, f' {val:.2f}', va='center', fontsize=9, fontweight='bold')
            
            # Plot 3: MAE Comparison
            ax3 = fig.add_subplot(2, 2, 3)
            bars3 = ax3.barh(range(len(model_names)), mae_scores, color=colors, edgecolor='black', linewidth=1.5)
            ax3.set_yticks(range(len(model_names)))
            ax3.set_yticklabels(model_names, fontsize=10)
            ax3.set_xlabel('MAE (MPa)', fontsize=10, fontweight='bold')
            ax3.set_title('MAE', fontsize=11, fontweight='bold')
            ax3.grid(True, alpha=0.3, linestyle='--', axis='x')
            ax3.invert_xaxis()  # Lower is better
            
            # Add value labels
            for i, (bar, val) in enumerate(zip(bars3, mae_scores)):
                ax3.text(val, i, f' {val:.2f}', va='center', fontsize=9, fontweight='bold')
            
            # Plot 4: Overall Performance Radar/Summary
            ax4 = fig.add_subplot(2, 2, 4)
            
            # Normalize metrics for comparison (0-100 scale)
            # For R2: already 0-1, multiply by 100
            # For RMSE and MAE: convert to accuracy percentage
            max_rmse = max(rmse_scores)
            max_mae = max(mae_scores)
            
            normalized_scores = []
            for i, name in enumerate(model_names):
                r2_norm = r2_scores[i] * 100
                rmse_norm = (1 - rmse_scores[i] / max_rmse) * 100  # Inverted
                mae_norm = (1 - mae_scores[i] / max_mae) * 100     # Inverted
                avg_score = (r2_norm + rmse_norm + mae_norm) / 3
                normalized_scores.append(avg_score)
            
            # Sort by overall performance
            sorted_indices = np.argsort(normalized_scores)[::-1]
            sorted_names = [model_names[i] for i in sorted_indices]
            sorted_scores = [normalized_scores[i] for i in sorted_indices]
            sorted_colors = [colors[i] for i in sorted_indices]
            
            bars4 = ax4.barh(range(len(sorted_names)), sorted_scores, color=sorted_colors, 
                           edgecolor='black', linewidth=1.5)
            ax4.set_yticks(range(len(sorted_names)))
            ax4.set_yticklabels(sorted_names, fontsize=10)
            ax4.set_xlabel('Score', fontsize=10, fontweight='bold')
            ax4.set_title('Overall Ranking', fontsize=11, fontweight='bold')
            ax4.set_xlim(0, 100)
            ax4.grid(True, alpha=0.3, linestyle='--', axis='x')
            
            # Add value labels and ranking
            for i, (bar, val) in enumerate(zip(bars4, sorted_scores)):
                rank = i + 1
                medal = '🥇' if rank == 1 else '🥈' if rank == 2 else '🥉' if rank == 3 else f'#{rank}'
                ax4.text(val, i, f' {val:.1f}% {medal}', va='center', fontsize=9, fontweight='bold')
            
            # Add legend for best model
            legend_text = f'Best Model: {best_model}\nR2: {all_results[best_model]["R2"]:.4f}\nRMSE: {all_results[best_model]["RMSE"]:.2f} MPa\nMAE: {all_results[best_model]["MAE"]:.2f} MPa'
            fig.text(0.99, 0.01, legend_text, fontsize=9, 
                    bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8),
                    verticalalignment='bottom', horizontalalignment='right')
            
            fig.suptitle('Model Performance Comparison (Green = Best Model)', 
                        fontsize=14, fontweight='bold')
        
        fig.tight_layout(rect=[0, 0.03, 1, 0.96])
        self.current_advanced_fig = fig
        
        canvas = FigureCanvasTkAgg(fig, master=self.adv_viz_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def download_advanced_chart(self):
        """Download current advanced chart"""
        if not hasattr(self, 'current_advanced_fig'):
            messagebox.showinfo("No Chart", "No chart to download!\n\nGenerate a chart first.")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"), ("SVG files", "*.svg"), ("All files", "*.*")],
            initialfile=f"advanced_chart_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        )
        
        if filename:
            try:
                dpi = self.dpi_var.get()
                self.current_advanced_fig.savefig(filename, dpi=dpi, bbox_inches='tight')
                messagebox.showinfo("Success", f"Chart saved at {dpi} DPI to:\n{filename}")
            except Exception as e:
                messagebox.showerror("Save Error", f"Failed to save chart:\n{str(e)}")


def main():
    """Main application entry point"""
    root = tk.Tk()
    app = ConcreteStrengthApp(root)
    root.mainloop()



if __name__ == "__main__":
    main()
