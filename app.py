import os
from pathlib import Path
from flask import Flask, render_template, jsonify
from flask_login import LoginManager
from flask_cors import CORS
from config import get_config, BaseConfig
from database import db, init_db
from models.user import User
from utils.logger import setup_logger
from utils.file_utils import ensure_directories

# Initialize Login Manager
login_manager = LoginManager()
login_manager.login_view = "auth.login"
login_manager.login_message = "Please log in to access this page."
login_manager.login_message_category = "info"


@login_manager.user_loader
def load_user(user_id):
    """Flask-Login user loader callback."""
    return User.query.get(int(user_id))


def create_app(config_class=None):
    """
    Flask Application Factory.
    Initializes configuration, extensions, blueprints, and error handlers.
    """
    app = Flask(__name__, template_folder="templates", static_folder="static")

    # Load configuration
    if config_class is None:
        config_class = get_config()
    app.config.from_object(config_class)

    # Ensure required runtime storage directories exist
    ensure_directories(
        app.config["UPLOAD_FOLDER"],
        app.config["OUTPUT_FOLDER"],
        app.config["TEMP_FOLDER"],
        app.config["BASE_DIR"] / "database",
        app.config["BASE_DIR"] / "logs"
    )

    # Configure centralized logging
    logger = setup_logger(
        name="dubsync",
        log_level=app.config.get("LOG_LEVEL", "INFO"),
        log_file=app.config.get("LOG_FILE")
    )
    app.logger = logger

    # Initialize extensions
    CORS(app)
    init_db(app)
    login_manager.init_app(app)

    # Register Blueprints
    from routes import main_bp, auth_bp, dubbing_bp, api_bp
    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(dubbing_bp)
    app.register_blueprint(api_bp)

    # Register Error Handlers
    @app.errorhandler(404)
    def page_not_found(e):
        return render_template("errors/404.html"), 404

    @app.errorhandler(500)
    def internal_server_error(e):
        app.logger.error(f"Server Error 500: {str(e)}")
        return render_template("errors/500.html"), 500

    @app.errorhandler(413)
    def request_entity_too_large(e):
        return jsonify({
            "success": False,
            "error": "File size exceeds the 50MB maximum limit."
        }), 413

    # CLI Command to initialize DB
    @app.cli.command("init-db")
    def init_db_command():
        """Initialize the database tables."""
        with app.app_context():
            db.create_all()
            print("Database initialized successfully.")

    return app


# Application entry point instance for WSGI / Gunicorn / Flask CLI
app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
