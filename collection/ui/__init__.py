"""Desktop collection UI. Import Tk only when the UI is launched."""


def launch(config_path, *, demo=False):
    from .app import launch as launch_app

    launch_app(config_path, demo=demo)
