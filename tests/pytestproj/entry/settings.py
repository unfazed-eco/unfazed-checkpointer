import os

DEPLOY_ENV = os.getenv("DEPLOY_ENV", "dev")

if DEPLOY_ENV == "test":
    DATABASE_NAME = "test_app"
else:
    DATABASE_NAME = "app"


UNFAZED_SETTINGS = {
    "LIFESPAN": [],
    "ROOT_URLCONF": "tests.pytestproj.entry.routes",
    "INSTALLED_APPS": ["unfazed_checkpointer"],
    "DATABASE": {
        "CONNECTIONS": {
            "default": {
                "ENGINE": "tortoise.backends.mysql",
                "CREDENTIALS": {
                    "HOST": os.getenv("MYSQL_HOST", "mysql"),
                    "PORT": os.getenv("MYSQL_PORT", 3306),
                    "USER": os.getenv("MYSQL_USER", "root"),
                    "PASSWORD": os.getenv("MYSQL_PASSWORD", "app"),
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
