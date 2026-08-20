from setuptools import setup, find_packages

setup(
    name="xai-weather-and-climate",
    version="0.1.0",
    description="XAI Method for Weather & Climate Data",
    packages=find_packages(include=["src", "src.*"]),
)