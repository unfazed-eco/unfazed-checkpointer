import os

DEPLOY_ENV = os.getenv("DEPLOY_ENV", "dev")

if DEPLOY_ENV == "test":
    DATABASE_NAME = "test_app"
else:
    DATABASE_NAME = "app"


UNFAZED_SETTINGS = {
    "LIFESPAN": ["unfazed.contrib.admin.registry.lifespan.AdminWakeup"],
    "ROOT_URLCONF": "tests.proj.entry.routes",
    "INSTALLED_APPS": [
        "unfazed_checkpointer",
        "app",
        "unfazed.contrib.admin",
        "unfazed.contrib.auth",
    ],
    "DATABASE": {
        "CONNECTIONS": {
            "default": {
                "ENGINE": "tortoise.backends.mysql",
                "CREDENTIALS": {
                    "HOST": "mysql",
                    "PORT": 3306,
                    "USER": "root",
                    "PASSWORD": "app",
                    "DATABASE": DATABASE_NAME,
                },
            },
        },
    },
    "MIDDLEWARE": [
        "unfazed.middleware.internal.common.CommonMiddleware",
        "unfazed.contrib.session.middleware.SessionMiddleware",
        "unfazed.contrib.auth.middleware.AuthenticationMiddleware",
    ],
    "LOGGING": {
        "formatters": {
            "std_format": {
                "format": "[%(asctime)s][%(levelname)-7s] [%(module)s:%(funcName)s:%(lineno)d] %(message)s"
            },
        },
        "handlers": {
            "_console": {
                "class": "logging.StreamHandler",
                "level": "DEBUG",
                "formatter": "std_format",
            }
        },
        "loggers": {
            "unfazed": {
                "handlers": ["_console"],
                "level": "INFO",
            },
        },
    },
}

PROJECT_NAME = "checkpointer"
DEFAULT_SECRET = "af73234c1a10455281c3b9e88bbaa0"
SECRET = os.getenv("SECRET", DEFAULT_SECRET)
COOKIE_DOMAIN: str = os.getenv("DOMAIN", "127.0.0.1")


UNFAZED_CONTRIB_AUTH_SETTINGS = {
    "USER_MODEL": "app.models.User",
    "SESSION_KEY": f"{PROJECT_NAME.lower()}_server_session_key",
    "BACKENDS": {
        "default": {
            "BACKEND_CLS": "unfazed.contrib.auth.backends.default.DefaultAuthBackend",
            "OPTIONS": {},
        },
    },
}

# ---------------------------- Session --------------------------------
UNFAZED_CONTRIB_SESSION_SETTINGS = {
    "SECRET": SECRET,
    "COOKIE_DOMAIN": COOKIE_DOMAIN,
    "COOKIE_SECURE": True if DEPLOY_ENV == "prod" else False,
    "ENGINE": "unfazed.contrib.session.backends.default.SigningSession",
}
# ---------------------------- Admin --------------------------------
UNFAZED_CONTRIB_ADMIN_SETTINGS = {
    "AUTH_PLUGINS": [],
    "WEBSITE_PREFIX": "/admin",
    "LOGO": "/admin/favicon.ico",
}
