"""Production WSGI entry point for Gunicorn / PaaS deployment."""

from app import create_app

app = create_app()
