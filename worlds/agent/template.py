"""Build the VM every agent attempt starts from: Linux with ffmpeg and Python video tools.

    E2B_API_KEY=... python -m worlds.agent.template
"""

from e2b import Template, default_build_logger

NAME = "whimsical-bench-agent"

if __name__ == "__main__":
    image = (
        Template()
        .from_python_image("3.12")
        .apt_install(["ffmpeg"])
        .pip_install(["numpy", "pillow", "opencv-python-headless", "scipy"])
    )
    Template.build(
        image,
        NAME,
        cpu_count=4,
        memory_mb=4096,
        on_build_logs=default_build_logger(),
    )
