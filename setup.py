from setuptools import setup, find_packages

setup(
    name="epitome",
    version="0.1.0",
    description="Functions to do EPITOME calls.",
    author="Eve Richardson",
    # ontologies/ holds only data files, but setuptools still treats it as a package, so declare it.
    packages=find_packages(where="src") + ["epitome.ontologies"],
    package_dir={"": "src"},
    python_requires=">=3.10",
    include_package_data=True,
    package_data={
        "epitome": ["formatted_queries.yaml"],
        "epitome.ontologies": ["*.p"],
    },
)