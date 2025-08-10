# Project Overview
## User Preferences
- **Preferred communication style**: Simple, everyday language.
- **Interface language**: English (updated from Spanish as requested).
## System Architecture
### Backend Architecture
The application follows a modular Flask architecture with specialized components:
- **Flask Web Server**: Serves the main application with Socket.IO for real-time communication.
- **SQLAlchemy ORM**: Handles database operations with support for SQLite (default) or PostgreSQL via `DATABASE_URL` environment variable.
- **Component-Based Design**: Separate modules for distinct functionalities including KPI extraction, RAG system, forecasting, and FinanceBench integration.
### Frontend Architecture
- **Real-time Interface**: Bootstrap-based dark theme UI with Socket.IO for instant messaging, featuring quick action buttons for common financial queries and chart visualization capabilities using Chart.js.
- **Responsive Design**: Mobile-friendly layout with sidebar navigation, typing indicators, and modal-based chart displays.
## External Dependencies
### Core Services
- **OpenAI API**: Natural language processing, embeddings generation, and response generation.
- **FinanceBench API**: Financial data provider (configurable via environment variables).
### Python Libraries
- **Flask & Flask-SocketIO**: Web framework and real-time communication.
- **SQLAlchemy**: Database ORM with PostgreSQL/SQLite support.
- **OpenAI Python Client**: API integration for AI services.
- **Scikit-learn**: Machine learning models for forecasting (Linear Regression, Random Forest).
- **NumPy & Pandas**: Data processing and numerical operations.
### Frontend Dependencies
- **Bootstrap 5**: UI framework with dark theme support.
- **Font Awesome**: Icon library.
- **Chart.js**: Data visualization.
- **Socket.IO Client**: Real-time communication.
## Environment Configuration
- `OPENAI_API_KEY`: Required for AI functionality.
- `DATABASE_URL`: Database connection (defaults to SQLite).
- `SESSION_SECRET`: Flask session security.
- `FINANCEBENCH_API_URL` & `FINANCEBENCH_API_KEY`: External financial data provider configurations.
## Running the Application
Make sure to set your environment variables for sensitive information before starting the application. You can run the application using the command:
```bash
python app.py