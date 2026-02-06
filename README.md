# 🔋 Generative AI for Battery Performance Forecasting in EVs

A **state-of-the-art AI system** for **real-time battery performance monitoring and forecasting** for Electric Vehicles using Generative AI and Deep Learning.

---

## 🌟 Features

- **Advanced AI Models**: Ensemble forecasting (LSTM + Transformer + XGBoost), Diffusion models, Graph Neural Networks
- **Real-time Dashboard**: Live battery monitoring with interactive charts
- **Predictive Analytics**: SOC, SOH, and RUL predictions with uncertainty quantification
- **Explainable AI**: SHAP and LIME explanations for model interpretability
- **Digital Twin**: Physics-based simulation with thermal dynamics
- **REST API**: Complete API for integration
- **PDF Reports**: Automated battery performance reports

---

## 📁 Project Structure

```
Generative-AI-For-Battery-Performance/
│
├── ev_battery_forecasting/          # Core ML/AI Engine
│   ├── models/                      # AI models (GAN, VAE, LSTM, Transformer, etc.)
│   ├── training/                    # Training scripts
│   ├── data/                        # Data loaders and preprocessors
│   └── requirements.txt             # ML dependencies
│
└── battery_web_app/                 # Django Web Application
    ├── manage.py                    # Django management script
    ├── forecasting/                 # Main app with dashboard
    ├── api/                         # REST API
    ├── realtime/                    # WebSocket for real-time updates
    ├── templates/                   # HTML templates
    ├── static/                      # CSS, JavaScript files
    └── requirements.txt             # Web app dependencies
```

---

## 🚀 How to Run in VSCode

### Prerequisites
- **Python 3.8+** installed
- **VSCode** installed
- **Git** (optional, if cloning from repository)

### Step-by-Step Instructions

#### 1️⃣ Open Project in VSCode
```bash
# Open VSCode and navigate to the project folder
File → Open Folder → Select "Generative-AI-For-Battery-Performance-main"
```

#### 2️⃣ Open Terminal in VSCode
- Press **`Ctrl + ` `** (backtick) or
- Menu: **Terminal → New Terminal**

#### 3️⃣ Navigate to Web App Directory
```bash
cd battery_web_app
```

#### 4️⃣ Create Virtual Environment (Recommended)
```bash
# Create virtual environment
python -m venv venv_web

# Activate it
# On Windows:
venv_web\Scripts\activate

# On Mac/Linux:
source venv_web/bin/activate
```

#### 5️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

#### 6️⃣ Run Database Migrations
```bash
python manage.py migrate
```

#### 7️⃣ Create Admin User (Optional but Recommended)
```bash
python manage.py createsuperuser
# Follow prompts to create username and password
```

#### 8️⃣ Populate Database with Sample Data (Optional)
```bash
python populate_database.py
```

#### 9️⃣ Start the Development Server
```bash
python manage.py runserver
```

#### 🔟 Access the Application
- **Dashboard**: http://127.0.0.1:8000/
- **Admin Panel**: http://127.0.0.1:8000/admin/
- **API**: http://127.0.0.1:8000/api/

---

## 🎯 Quick Commands Summary

```bash
# Navigate to project
cd battery_web_app

# Activate virtual environment (if created)
venv_web\Scripts\activate        # Windows
source venv_web/bin/activate     # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Setup database
python manage.py migrate

# Run server
python manage.py runserver

# Access at: http://127.0.0.1:8000/
```

---

## 🤖 Training ML Models (Advanced)

If you want to train AI models from scratch:

```bash
# Navigate to ML engine
cd ev_battery_forecasting

# Create virtual environment
python -m venv venv

# Activate
venv\Scripts\activate              # Windows
source venv/bin/activate           # Mac/Linux

# Install ML dependencies
pip install -r requirements.txt

# Train forecasting models
python main_forecast.py --model lstm --train --epochs 50

# Or use advanced models
pip install -r requirements_advanced.txt
python train_advanced_models.py
```

---

## 🔧 Common Issues & Solutions

### Issue: Port 8000 already in use
**Solution**: Use a different port
```bash
python manage.py runserver 8080
```

### Issue: ModuleNotFoundError
**Solution**: Make sure you're in the correct directory and virtual environment is activated
```bash
cd battery_web_app
venv_web\Scripts\activate
pip install -r requirements.txt
```

### Issue: Database errors
**Solution**: Delete database and recreate
```bash
# Delete db.sqlite3 file
del db.sqlite3          # Windows
rm db.sqlite3           # Mac/Linux

# Re-run migrations
python manage.py migrate
```

### Issue: Static files not loading
**Solution**: Collect static files
```bash
python manage.py collectstatic
```

---

## 📊 API Endpoints

### Battery Data
- `GET /api/battery-data/` - Get all battery readings
- `POST /api/battery-data/` - Create new battery reading

### Predictions
- `POST /api/predict/` - Get AI predictions
- `GET /api/predictions/` - List all predictions

### Analytics
- `GET /api/analytics/` - Get analytics data
- `GET /api/alerts/` - Get active alerts

### Reports
- `GET /api/reports/` - List reports
- `POST /api/reports/generate/` - Generate PDF report

---

## 🌐 Dashboard Features

1. **Real-time Monitoring**: Live battery metrics (Voltage, Current, Temperature, SOC)
2. **Predictive Analytics**: AI-powered SOH and RUL forecasting
3. **Interactive Charts**: Multiple visualization types
4. **Manual Testing**: Input custom battery values
5. **PDF Reports**: Comprehensive battery reports
6. **Alert System**: Intelligent anomaly detection

---

## 📦 Dependencies

### Web Application
- Django 4.2.7
- Django REST Framework
- Django Channels (WebSocket)
- PyTorch 2.1.0
- NumPy, Pandas, Scikit-learn
- Matplotlib, Plotly (visualization)

### ML Engine
- PyTorch 2.1.0
- Transformers
- SHAP, LIME (explainability)
- PyTorch Geometric (optional, for GNN)

---

## 🎓 Project Info

**Developed by**: Pugalarasan  
**Email**: pugalarasani140@gmail.com  
**GitHub**: [@Pugalarasan1782004](https://github.com/Pugalarasan1782004)

---

## 📄 License

MIT License - see LICENSE file for details

---

## 🙏 Acknowledgments

- NASA Prognostics Center for battery datasets
- Oxford University for battery degradation data
- PyTorch and Django communities

---

**Built with ❤️ for the future of Electric Vehicles** 🔋⚡
