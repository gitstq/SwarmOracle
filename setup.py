from setuptools import setup, find_packages

setup(
    name="swarm-oracle",
    version="1.0.0",
    description="Lightweight Swarm Intelligence Prediction Engine",
    long_description=(
        "SwarmOracle is a zero-dependency Python CLI tool for numerical "
        "prediction, classification, and trend analysis using swarm "
        "intelligence algorithms (PSO, ACO, FA, AFSA)."
    ),
    author="SwarmOracle Team",
    license="MIT",
    packages=find_packages(),
    python_requires=">=3.6",
    entry_points={
        "console_scripts": [
            "swarm-oracle=swarm_oracle.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.6",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Mathematics",
    ],
)
