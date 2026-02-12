from unfazed.route import include, path, static

patterns = [
    path("/api/admin", routes=include("unfazed.contrib.admin.routes")),
    path("/api/auth", routes=include("unfazed.contrib.auth.routes")),
    static("/admin", directory="/unfazed_checkpointer/tests/frontend/dist", html=True),
]
